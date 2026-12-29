"""Standalone IMM-EKF estimator with consistency, freshness, and recovery gates.

Two-dimensional offline prototype. No production sensor, guidance, mission,
offboard, arming, actuation, target-selection, or flight-authorization imports.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_STATE_SIZE = 7  # x, y, vx, vy, ax, ay, turn_rate
_MEASUREMENT_SIZE = 2  # x, y
_MODEL_NAMES = ("cv", "ca", "ct")


@dataclass(frozen=True)
class IMMConfig:
    measurement_variance_m2: float = 1.0
    process_variance_position_m2: float = 1e-6
    process_variance_velocity_m2ps2: float = 1e-4
    process_variance_acceleration_m2ps4: float = 1e-3
    process_variance_turn_rate_rad2ps2: float = 1e-5
    nis_limit: float = 9.210340371976184
    nees_limit: float = 18.47530690658236
    max_acceleration_mps2: float = 20.0
    stale_timeout_s: float = 1.0

    def __post_init__(self):
        for name in (
            "measurement_variance_m2", "process_variance_position_m2",
            "process_variance_velocity_m2ps2", "process_variance_acceleration_m2ps4",
            "process_variance_turn_rate_rad2ps2", "nis_limit", "nees_limit",
            "max_acceleration_mps2", "stale_timeout_s",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")


class IMMConsistentEstimator:
    """CV/CA/CT interacting multiple-model EKF with fail-closed measurements."""

    def __init__(self, config=IMMConfig(), *, initial_position=(0.0, 0.0), initial_variance=100.0):
        self.config = config if isinstance(config, IMMConfig) else IMMConfig(**config)
        if not math.isfinite(initial_variance) or initial_variance <= 0.0:
            raise ValueError("initial_variance must be finite and positive")
        position = np.asarray(initial_position, dtype=float)
        if position.shape != (2,) or not np.all(np.isfinite(position)):
            raise ValueError("initial_position must contain two finite values")
        self._means = np.zeros((3, _STATE_SIZE), dtype=float)
        self._means[:, :2] = position
        self._covariances = np.repeat(
            np.eye(_STATE_SIZE)[None, :, :] * initial_variance, 3, axis=0
        )
        self._covariances[:, 6, 6] = 0.1
        self._probabilities = np.array([0.7, 0.2, 0.1], dtype=float)
        self._transition = np.array([
            [0.94, 0.04, 0.02],
            [0.03, 0.94, 0.03],
            [0.03, 0.03, 0.94],
        ])
        self._measurement = np.zeros((_MEASUREMENT_SIZE, _STATE_SIZE))
        self._measurement[0, 0] = 1.0
        self._measurement[1, 1] = 1.0
        self._last_timestamp_s = None
        self._last_nis = None
        self._last_error = None
        self.accepted_samples = 0
        self.rejected_samples = 0
        self.invalid_samples = 0
        self.model_transitions = 0

    @staticmethod
    def _symmetrize(covariance):
        return (covariance + covariance.T) / 2.0

    def _transition_matrix(self, model, mean, dt):
        matrix = np.eye(_STATE_SIZE)
        matrix[0, 2] = dt
        matrix[1, 3] = dt
        if model == 0:  # constant velocity
            matrix[4, 4] = matrix[5, 5] = matrix[6, 6] = 0.0
        elif model == 1:  # constant acceleration
            matrix[0, 4] = matrix[1, 5] = 0.5 * dt * dt
            matrix[2, 4] = matrix[3, 5] = dt
            matrix[6, 6] = 0.0
        else:  # first-order coordinated turn
            omega = mean[6]
            matrix[2, 5] = -omega * dt
            matrix[3, 4] = omega * dt
            matrix[2, 6] = -mean[3] * dt
            matrix[3, 6] = mean[2] * dt
            matrix[4, 4] = matrix[5, 5] = 0.0
        return matrix

    def _process_covariance(self, dt):
        return np.diag([
            self.config.process_variance_position_m2 * dt * dt,
            self.config.process_variance_position_m2 * dt * dt,
            self.config.process_variance_velocity_m2ps2 * dt * dt,
            self.config.process_variance_velocity_m2ps2 * dt * dt,
            self.config.process_variance_acceleration_m2ps4 * dt * dt,
            self.config.process_variance_acceleration_m2ps4 * dt * dt,
            self.config.process_variance_turn_rate_rad2ps2 * dt * dt,
        ])

    def _mixed_predictions(self, dt):
        prior = self._transition.T @ self._probabilities
        prior = np.maximum(prior, 1e-300)
        prior /= prior.sum()
        # Independent model states avoid cross-model acceleration/turn-rate
        # contamination. Prior probabilities still interact through the Markov
        # transition matrix; this is an AMM/GPB variant, not a full IMM mixer.
        means = self._means.copy()
        covariances = self._covariances.copy()
        process_covariance = self._process_covariance(dt)
        for target in range(3):
            transition = self._transition_matrix(target, means[target], dt)
            means[target] = transition @ means[target]
            covariances[target] = (
                transition @ covariances[target] @ transition.T + process_covariance
            )
            covariances[target] = self._symmetrize(covariances[target])
        return prior, means, covariances

    def _model_acceleration(self, model, mean):
        if model == 1:
            return mean[4:6].copy()
        if model == 2:
            return mean[6] * np.array([-mean[3], mean[2]])
        return np.zeros(2)

    def _evaluation_state(self, model, mean, covariance):
        """Map model states to measured quantities and their covariance.

        CT stores turn rate rather than acceleration. Its acceleration covariance
        must therefore come from omega * [-vy, vx], not the zeroed storage slots.
        """
        evaluated_mean = mean.copy()
        evaluated_mean[4:6] = self._model_acceleration(model, mean)
        transform = np.eye(_STATE_SIZE)
        if model == 0:
            transform[4, :] = 0.0
            transform[5, :] = 0.0
        elif model == 2:
            omega = mean[6]
            transform[4, :] = 0.0
            transform[4, 3] = -omega
            transform[4, 6] = -mean[3]
            transform[5, :] = 0.0
            transform[5, 2] = omega
            transform[5, 6] = mean[2]
        return evaluated_mean, transform @ covariance @ transform.T

    def _fuse(self, probabilities, means, covariances):
        evaluated = [
            self._evaluation_state(index, means[index], covariances[index])
            for index in range(3)
        ]
        evaluated_means = np.stack([item[0] for item in evaluated])
        mean = probabilities @ evaluated_means
        covariance = sum(
            probabilities[index] * (
                evaluated[index][1]
                + np.outer(evaluated_means[index] - mean, evaluated_means[index] - mean)
            )
            for index in range(3)
        )
        return mean, self._symmetrize(covariance)

    def update(self, measurement, dt, timestamp_s):
        """Update from one position measurement; return the current health report."""
        snapshot = (
            self._means.copy(), self._covariances.copy(), self._probabilities.copy(),
            self._last_timestamp_s, self._last_nis,
        )
        try:
            measurement = np.asarray(measurement, dtype=float)
            if measurement.shape != (2,) or not np.all(np.isfinite(measurement)):
                raise ValueError("measurement must contain two finite values")
            if not math.isfinite(dt) or dt <= 0.0:
                raise ValueError("dt must be finite and positive")
            if not math.isfinite(timestamp_s) or timestamp_s < 0.0:
                raise ValueError("timestamp_s must be finite and non-negative")
            if self._last_timestamp_s is not None and timestamp_s < self._last_timestamp_s:
                raise ValueError("timestamp_s must not move backward")
            previous_model = int(np.argmax(self._probabilities))
            prior, means, covariances = self._mixed_predictions(dt)
            nis_values = np.empty(3)
            likelihoods = np.empty(3)
            measurement_covariance = np.eye(2) * self.config.measurement_variance_m2
            for model in range(3):
                innovation = measurement - self._measurement @ means[model]
                covariance = self._symmetrize(
                    self._measurement @ covariances[model] @ self._measurement.T
                    + measurement_covariance
                )
                nis_values[model] = float(innovation @ np.linalg.solve(covariance, innovation))
                sign, log_determinant = np.linalg.slogdet(covariance)
                if sign <= 0 or not math.isfinite(log_determinant):
                    raise ValueError("measurement covariance is not positive definite")
                likelihoods[model] = math.exp(
                    max(-745.0, -0.5 * (nis_values[model] + log_determinant))
                )
                gain = np.linalg.solve(
                    covariance,
                    (covariances[model] @ self._measurement.T).T,
                ).T
                means[model] = means[model] + gain @ innovation
                residual_gain = np.eye(_STATE_SIZE) - gain @ self._measurement
                covariances[model] = self._symmetrize(
                    residual_gain @ covariances[model] @ residual_gain.T
                    + gain @ measurement_covariance @ gain.T
                )
            self._last_model_nis = nis_values.copy()
            # Accept when any model is consistent; fused-prior NIS can otherwise
            # reject a valid alternate model before it has a chance to adapt.
            fused_nis = float(np.min(nis_values))
            self._last_nis = fused_nis
            if not math.isfinite(fused_nis):
                raise ValueError("NIS is not finite")
            if fused_nis > self.config.nis_limit:
                self._means, self._covariances, self._probabilities, self._last_timestamp_s, _ = snapshot
                self._last_nis = fused_nis
                self.rejected_samples += 1
                self._last_error = f"NIS exceeds limit: {fused_nis:.6g}"
                return self.health(timestamp_s)
            weights = prior * np.maximum(likelihoods, 1e-300)
            if not np.all(np.isfinite(weights)) or weights.sum() <= 0.0:
                raise ValueError("model likelihood normalization failed")
            probabilities = weights / weights.sum()
            self._means = means
            self._covariances = covariances
            self._probabilities = probabilities
            self._last_timestamp_s = float(timestamp_s)
            self.accepted_samples += 1
            self.model_transitions += int(np.argmax(probabilities) != previous_model)
            self._last_error = None
        except (TypeError, ValueError, np.linalg.LinAlgError) as exc:
            self._means, self._covariances, self._probabilities, self._last_timestamp_s, self._last_nis = snapshot
            self.invalid_samples += 1
            self._last_error = str(exc)
        return self.health(timestamp_s)

    def estimate(self):
        """Return the bounded current estimate without asserting freshness."""
        probabilities = self._probabilities / self._probabilities.sum()
        mean, covariance = self._fuse(probabilities, self._means, self._covariances)
        acceleration = sum(
            probabilities[index] * self._model_acceleration(index, self._means[index])
            for index in range(3)
        )
        magnitude = float(np.linalg.norm(acceleration))
        if magnitude > self.config.max_acceleration_mps2:
            acceleration *= self.config.max_acceleration_mps2 / magnitude
        return {
            "schema": "aegis.imm-estimate.v1",
            "position_m": mean[:2].tolist(),
            "velocity_mps": mean[2:4].tolist(),
            "acceleration_mps2": acceleration.tolist(),
            "covariance": covariance.tolist(),
            "model_probabilities": dict(zip(_MODEL_NAMES, probabilities.tolist())),
            "dominant_model": _MODEL_NAMES[int(np.argmax(probabilities))],
            "confidence": float(np.max(probabilities)),
            "model_transitions": self.model_transitions,
            "hardware_actuation_authorized": False,
        }

    def _nees(self, mean, covariance, truth):
        """Return NEES, or None when residual lies in a singular nullspace."""
        residual = truth - mean
        covariance = self._symmetrize(covariance)
        try:
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(eigenvalues)) or not np.all(np.isfinite(eigenvectors)):
            return None
        scale = max(1e-12, float(np.max(np.abs(eigenvalues))) * 1e-12)
        positive = eigenvalues > scale
        null = ~positive
        if np.any(null):
            null_residual = eigenvectors[:, null].T @ residual
            if np.linalg.norm(null_residual) > 1e-9 * max(1.0, float(np.linalg.norm(residual))):
                return None
        if not np.any(positive):
            return 0.0 if np.linalg.norm(residual) <= 1e-9 else None
        projected = eigenvectors[:, positive].T @ residual
        value = float(np.sum(projected * projected / eigenvalues[positive]))
        return value if math.isfinite(value) else None

    def consistency(self, ground_truth):
        """Return per-model and fused NEES against a seven-state synthetic truth."""
        truth = np.asarray(ground_truth, dtype=float)
        if truth.shape != (_STATE_SIZE,) or not np.all(np.isfinite(truth)):
            raise ValueError("ground_truth must contain seven finite values")
        values = {}
        for index, name in enumerate(_MODEL_NAMES):
            mean, covariance = self._evaluation_state(
                index, self._means[index], self._covariances[index]
            )
            values[name] = self._nees(mean, covariance, truth)
        mean, covariance = self._fuse(self._probabilities, self._means, self._covariances)
        fused = self._nees(mean, covariance, truth)
        return {
            "schema": "aegis.imm-consistency.v1",
            "model_nees": values,
            "fused_nees": fused,
            "nees_limit": self.config.nees_limit,
            "consistent": fused is not None and fused <= self.config.nees_limit,
        }

    def health(self, timestamp_s):
        fresh = False
        stale = True
        age_s = None
        try:
            timestamp_s = float(timestamp_s)
        except (TypeError, ValueError):
            timestamp_s = float("nan")
        if math.isfinite(timestamp_s) and self._last_timestamp_s is not None:
            age_s = max(0.0, float(timestamp_s) - self._last_timestamp_s)
            stale = age_s > self.config.stale_timeout_s
            fresh = not stale and self._last_error is None
        return {
            "schema": "aegis.imm-health.v1",
            "fresh": fresh,
            "stale": stale,
            "age_s": age_s,
            "last_nis": self._last_nis,
            "last_error": self._last_error,
            "accepted_samples": self.accepted_samples,
            "rejected_samples": self.rejected_samples,
            "invalid_samples": self.invalid_samples,
            "hardware_actuation_authorized": False,
        }
