"""Full 3D IMM-EKF shadow estimator with actual model interaction.

Standalone offline prototype. No production sensor, guidance, mission, offboard,
arming, actuation, target-selection, or flight-authorization imports.

State: x, y, z, vx, vy, vz, ax, ay, az, turn_rate. CT turns in x/y.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from prototypes.forecasting.residual_wind import ResidualWindConfig, ResidualWindEstimator

_STATE_SIZE = 10
_MEASUREMENT_SIZE = 3
_MODEL_NAMES = ("cv", "ca", "ct")


@dataclass(frozen=True)
class FullIMMConfig:
    measurement_variance_m2: float = 1.0
    process_variance_position_m2: float = 1e-6
    process_variance_velocity_m2ps2: float = 1e-4
    process_variance_acceleration_m2ps4: float = 1e-3
    process_variance_turn_rate_rad2ps2: float = 1e-5
    process_noise_jerk: float | None = 5.0
    turn_rate_spectral_noise: float | None = 0.01
    ct_turn_rate_spectral_noise: float | None = None
    cv_process_noise_scale: float = 0.1
    nis_recovery_rejections: int = 3
    recovery_variance: float = 100.0
    recovery_mode: str = "reset"
    recovery_kinematics_mode: str = "zero"
    recovery_covariance_mode: str = "full"
    recovery_covariance_scale: float = 10.0
    recovery_covariance_cap: float = 1e12
    recovery_max_position_step_m: float = 100.0
    innovation_variance_floor: bool = False
    innovation_window: int = 20
    innovation_scale: float = 1.0
    wind_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wind_covariance_m2ps2: tuple[float, float, float] = (0.0, 0.0, 0.0)
    residual_wind_estimation: bool = False
    residual_wind_config: ResidualWindConfig = field(default_factory=ResidualWindConfig)
    nis_limit: float = 11.344866730144373
    nees_limit: float = 23.20925015837736
    max_acceleration_mps2: float = 20.0
    stale_timeout_s: float = 1.0

    def __post_init__(self):
        for name in (
            "measurement_variance_m2", "process_variance_position_m2",
            "process_variance_velocity_m2ps2", "process_variance_acceleration_m2ps4",
            "process_variance_turn_rate_rad2ps2", "nis_limit", "nees_limit",
            "max_acceleration_mps2", "stale_timeout_s", "cv_process_noise_scale", "recovery_variance",
            "recovery_covariance_scale", "recovery_covariance_cap", "innovation_scale", "recovery_max_position_step_m",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if len(self.wind_mps) != 3 or not all(math.isfinite(value) for value in self.wind_mps):
            raise ValueError("wind_mps must contain three finite values")
        if len(self.wind_covariance_m2ps2) != 3 or not all(math.isfinite(value) and value >= 0.0 for value in self.wind_covariance_m2ps2):
            raise ValueError("wind_covariance_m2ps2 must contain three non-negative finite values")
        if self.recovery_mode not in {"covariance_inflation", "reset"}:
            raise ValueError("recovery_mode must be covariance_inflation or reset")
        if self.recovery_kinematics_mode not in {"zero", "preserve_velocity", "preserve_all"}:
            raise ValueError("recovery_kinematics_mode must be zero, preserve_velocity, or preserve_all")
        if self.recovery_covariance_mode not in {"full", "position_only", "measurement_position"}:
            raise ValueError("recovery_covariance_mode must be full, position_only, or measurement_position")
        if isinstance(self.nis_recovery_rejections, bool) or not isinstance(self.nis_recovery_rejections, int) or self.nis_recovery_rejections <= 0:
            raise ValueError("nis_recovery_rejections must be a positive integer")
        if isinstance(self.innovation_window, bool) or not isinstance(self.innovation_window, int) or self.innovation_window <= 0:
            raise ValueError("innovation_window must be a positive integer")
        for name in ("process_noise_jerk", "turn_rate_spectral_noise", "ct_turn_rate_spectral_noise"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0.0):
                raise ValueError(f"{name} must be finite and positive when provided")


class Full3DIMMEstimator:
    """CV/CA/CT IMM with full state/covariance mixing and fail-closed updates."""

    def __init__(self, config=FullIMMConfig(), *, initial_position=(0.0, 0.0, 0.0), initial_variance=100.0):
        self.config = config if isinstance(config, FullIMMConfig) else FullIMMConfig(**config)
        if not math.isfinite(initial_variance) or initial_variance <= 0.0:
            raise ValueError("initial_variance must be finite and positive")
        position = np.asarray(initial_position, dtype=float)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("initial_position must contain three finite values")
        self._means = np.zeros((3, _STATE_SIZE), dtype=float)
        self._means[:, :3] = position
        self._covariances = np.repeat(
            np.eye(_STATE_SIZE)[None, :, :] * initial_variance, 3, axis=0
        )
        self._covariances[:, 9, 9] = 0.1
        self._probabilities = np.array([0.7, 0.2, 0.1], dtype=float)
        self._transition = np.array([
            [0.94, 0.04, 0.02],
            [0.03, 0.94, 0.03],
            [0.03, 0.03, 0.94],
        ])
        self._measurement = np.zeros((_MEASUREMENT_SIZE, _STATE_SIZE))
        self._measurement[:3, :3] = np.eye(3)
        self._last_timestamp_s = None
        self._last_nis = None
        self._last_model_nis = None
        self._last_error = None
        self.accepted_samples = 0
        self.rejected_samples = 0
        self.invalid_samples = 0
        self.model_transitions = 0
        self.recovery_reinitializations = 0
        self.recovery_position_gate_rejections = 0
        self._nis_rejection_streak = 0
        self._innovation_history = deque(maxlen=self.config.innovation_window)
        self._residual_wind = ResidualWindEstimator(self.config.residual_wind_config)

    @property
    def last_update_timestamp_s(self):
        """Timestamp of the state actually advanced by the estimator."""
        return self._last_timestamp_s

    @staticmethod
    def _symmetrize(covariance):
        return (covariance + covariance.T) / 2.0

    def _cap_covariance(self, covariance):
        covariance = self._symmetrize(covariance)
        maximum = float(np.max(np.abs(covariance)))
        if maximum > self.config.recovery_covariance_cap:
            covariance = covariance * (self.config.recovery_covariance_cap / maximum)
        return covariance

    @staticmethod
    def _model_acceleration(model, mean):
        if model == 1:
            return mean[6:9].copy()
        if model == 2:
            return np.array([mean[9] * -mean[4], mean[9] * mean[3], 0.0])
        return np.zeros(3)

    def _evaluation_state(self, model, mean, covariance):
        evaluated_mean = mean.copy()
        evaluated_mean[6:9] = self._model_acceleration(model, mean)
        transform = np.eye(_STATE_SIZE)
        if model == 0:
            transform[6:9, :] = 0.0
        elif model == 2:
            transform[6:9, :] = 0.0
            omega = mean[9]
            transform[6, 4] = -omega
            transform[6, 9] = -mean[4]
            transform[7, 3] = omega
            transform[7, 9] = mean[3]
        return evaluated_mean, self._symmetrize(transform @ covariance @ transform.T)

    def _transition_matrix(self, model, mean, dt):
        matrix = np.eye(_STATE_SIZE)
        matrix[:3, 3:6] = np.eye(3) * dt
        if model == 0:
            matrix[6:10, 6:10] = 0.0
        elif model == 1:
            matrix[:3, 6:9] = np.eye(3) * (0.5 * dt * dt)
            matrix[3:6, 6:9] = np.eye(3) * dt
            matrix[9, 9] = 0.0
        else:
            omega = mean[9]
            matrix[3, 7] = -omega * dt
            matrix[4, 6] = omega * dt
            matrix[3, 9] = -mean[4] * dt
            matrix[4, 9] = mean[3] * dt
            matrix[6:9, 6:9] = 0.0
        return matrix

    def _process_covariance(self, dt, model=None):
        covariance = np.zeros((_STATE_SIZE, _STATE_SIZE))
        jerk = (
            self.config.process_noise_jerk
            if self.config.process_noise_jerk is not None
            else self.config.process_variance_acceleration_m2ps4
        )
        if model == 0:
            jerk *= self.config.cv_process_noise_scale
        white_jerk = jerk * np.asarray([
            [dt**5 / 20.0, dt**4 / 8.0, dt**3 / 6.0],
            [dt**4 / 8.0, dt**3 / 3.0, dt**2 / 2.0],
            [dt**3 / 6.0, dt**2 / 2.0, dt],
        ])
        for axis in range(3):
            indices = [axis, axis + 3, axis + 6]
            covariance[np.ix_(indices, indices)] = white_jerk
            covariance[axis, axis] += self.config.process_variance_position_m2 * dt * dt
            covariance[axis + 3, axis + 3] += self.config.process_variance_velocity_m2ps2 * dt * dt
        spectral_noise = self.config.turn_rate_spectral_noise
        if model == 2 and self.config.ct_turn_rate_spectral_noise is not None:
            spectral_noise = self.config.ct_turn_rate_spectral_noise
        turn_noise = (
            spectral_noise * dt
            if spectral_noise is not None
            else self.config.process_variance_turn_rate_rad2ps2 * dt * dt
        )
        covariance[9, 9] = turn_noise
        wind_covariance = np.diag(np.asarray(self.config.wind_covariance_m2ps2, dtype=float))
        covariance[:3, :3] += wind_covariance * dt * dt
        covariance[3:6, 3:6] += wind_covariance
        return covariance

    def set_wind(self, wind_mps, covariance_m2ps2=(0.0, 0.0, 0.0)):
        wind = np.asarray(wind_mps, dtype=float)
        covariance = np.asarray(covariance_m2ps2, dtype=float)
        if wind.shape != (3,) or covariance.shape != (3,) or not np.all(np.isfinite(wind)) or not np.all(np.isfinite(covariance)) or np.any(covariance < 0.0):
            raise ValueError("wind and covariance must contain three finite values; covariance must be non-negative")
        wind_values = tuple(float(value) for value in wind)
        covariance_values = tuple(float(value) for value in covariance)
        if wind_values == self.config.wind_mps and covariance_values == self.config.wind_covariance_m2ps2:
            return
        self.config = replace(
            self.config, wind_mps=wind_values, wind_covariance_m2ps2=covariance_values
        )

    def _update_residual_wind(self, measurement, predicted_positions, nis_values, dt, timestamp_s):
        if not self.config.residual_wind_estimation:
            return
        best_model = int(np.argmin(nis_values))
        estimate = self._residual_wind.update(measurement - predicted_positions[best_model], dt, timestamp_s)
        if estimate["valid"]:
            self.set_wind(estimate["wind_mps"], estimate["covariance_m2ps2"])
        else:
            self.set_wind((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    def _propagate(self, model, mean, covariance, dt):
        transition = self._transition_matrix(model, mean, dt)
        propagated = transition @ mean
        if model == 2:
            x, y, z, vx, vy, vz = mean[:6]
            omega = mean[9]
            if abs(omega) > 1e-9:
                angle = omega * dt
                sine, cosine = math.sin(angle), math.cos(angle)
                propagated[0] = x + vx * sine / omega - vy * (1.0 - cosine) / omega
                propagated[1] = y + vx * (1.0 - cosine) / omega + vy * sine / omega
                propagated[2] = z + vz * dt
                propagated[3] = vx * cosine - vy * sine
                propagated[4] = vx * sine + vy * cosine
                propagated[5] = vz
        propagated[:3] += np.asarray(self.config.wind_mps, dtype=float) * dt
        covariance = self._symmetrize(
            transition @ covariance @ transition.T + self._process_covariance(dt, model)
        )
        return propagated, covariance

    def _mixed_predictions_for(self, probabilities, means, covariances, dt):
        prior = self._transition.T @ probabilities
        prior = np.maximum(prior, 1e-300)
        prior /= prior.sum()
        mixed_means = np.empty_like(means)
        mixed_covariances = np.empty_like(covariances)
        evaluated = [self._evaluation_state(index, means[index], covariances[index]) for index in range(3)]
        for destination in range(3):
            weights = self._transition[:, destination] * probabilities / prior[destination]
            weights = np.maximum(weights, 1e-300)
            weights /= weights.sum()
            mixed_mean = sum(weights[index] * evaluated[index][0] for index in range(3))
            mixed_covariance = sum(
                weights[index] * (
                    evaluated[index][1]
                    + np.outer(evaluated[index][0] - mixed_mean, evaluated[index][0] - mixed_mean)
                )
                for index in range(3)
            )
            mixed_means[destination] = mixed_mean
            mixed_covariances[destination] = self._symmetrize(mixed_covariance)
        propagated = [self._propagate(index, mixed_means[index], mixed_covariances[index], dt) for index in range(3)]
        return (
            prior,
            np.stack([item[0] for item in propagated]),
            np.stack([item[1] for item in propagated]),
        )

    def _mixed_predictions(self, dt):
        return self._mixed_predictions_for(self._probabilities, self._means, self._covariances, dt)

    def _reinitialize_after_persistent_nis(self, measurement, timestamp_s, fused_nis):
        if self.config.residual_wind_estimation:
            # Persistent inconsistency invalidates the old residual track history.
            self._residual_wind.reset()
            self.set_wind((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        if self.config.recovery_mode == "covariance_inflation":
            self._covariances *= self.config.recovery_covariance_scale
            self._covariances = np.stack([
                self._cap_covariance(covariance) for covariance in self._covariances
            ])
            self._last_error = "persistent NIS inconsistency; bounded covariance inflation"
        else:
            fused_mean, _ = self._fuse(self._probabilities, self._means, self._covariances)
            reset_step_m = float(np.linalg.norm(measurement - fused_mean[:3]))
            if reset_step_m > self.config.recovery_max_position_step_m:
                self._covariances *= self.config.recovery_covariance_scale
                self._covariances = np.stack([
                    self._cap_covariance(covariance) for covariance in self._covariances
                ])
                self.recovery_position_gate_rejections += 1
                self._last_error = "reset position gate rejected implausible measurement; covariance inflated"
            else:
                previous_means = self._means.copy()
                previous_covariances = self._covariances.copy()
                previous_probabilities = self._probabilities.copy()
                self._means = np.zeros((3, _STATE_SIZE), dtype=float)
                if self.config.recovery_kinematics_mode in {"preserve_velocity", "preserve_all"}:
                    self._means[:, 3:6] = previous_means[:, 3:6]
                    self._probabilities = previous_probabilities
                else:
                    self._probabilities = np.array([0.7, 0.2, 0.1], dtype=float)
                if self.config.recovery_kinematics_mode == "preserve_all":
                    self._means[:, 6:10] = previous_means[:, 6:10]
                self._means[:, :3] = measurement
                self._covariances = np.repeat(
                    np.eye(_STATE_SIZE)[None, :, :] * self.config.recovery_variance, 3, axis=0
                )
                if self.config.recovery_covariance_mode == "position_only":
                    for model in range(3):
                        self._covariances[model, 3:, 3:] = previous_covariances[model, 3:, 3:]
                        self._covariances[model, :3, 3:] = 0.0
                        self._covariances[model, 3:, :3] = 0.0
                else:
                    self._covariances[:, 9, 9] = 0.1
                if self.config.recovery_covariance_mode == "measurement_position":
                    self._covariances[:, :3, :3] = (
                        np.eye(3) * self.config.measurement_variance_m2
                    )
                self._covariances = np.stack([
                    self._cap_covariance(covariance) for covariance in self._covariances
                ])
                self._last_error = "persistent NIS inconsistency; bounded recovery reinitialization"
        self._last_timestamp_s = float(timestamp_s)
        self._last_nis = float(fused_nis)
        self.recovery_reinitializations += 1
        self._nis_rejection_streak = 0

    def _apply_innovation_floor(self, measurement, predicted_positions, covariances, nis_values):
        if not self.config.innovation_variance_floor:
            return covariances
        best_model = int(np.argmin(nis_values))
        self._innovation_history.append(measurement - predicted_positions[best_model])
        history = np.asarray(self._innovation_history)
        floor = np.mean(history * history, axis=0)
        for model in range(3):
            covariance = covariances[model].copy()
            covariance[:3, :3] = np.maximum(covariance[:3, :3], floor * self.config.innovation_scale)
            covariances[model] = self._cap_covariance(covariance)
        return covariances

    def update(self, measurement, dt, timestamp_s):
        snapshot = (
            self._means.copy(), self._covariances.copy(), self._probabilities.copy(),
            self._last_timestamp_s, self._last_nis, self._last_model_nis, self._last_error, self._nis_rejection_streak,
            self._innovation_history.copy(),
        )
        try:
            measurement = np.asarray(measurement, dtype=float)
            if measurement.shape != (3,) or not np.all(np.isfinite(measurement)):
                raise ValueError("measurement must contain three finite values")
            if not math.isfinite(dt) or dt <= 0.0:
                raise ValueError("dt must be finite and positive")
            if not math.isfinite(timestamp_s) or timestamp_s < 0.0:
                raise ValueError("timestamp_s must be finite and non-negative")
            if self._last_timestamp_s is not None:
                if timestamp_s <= self._last_timestamp_s:
                    raise ValueError("measurement timestamps must strictly increase")
                elapsed_s = timestamp_s - self._last_timestamp_s
                if not math.isclose(dt, elapsed_s, rel_tol=1e-9, abs_tol=1e-9):
                    raise ValueError("dt must match elapsed time since the estimator state timestamp")
            previous_model = int(np.argmax(self._probabilities))
            prior, means, covariances = self._mixed_predictions(dt)
            nis_values = np.empty(3)
            likelihoods = np.empty(3)
            predicted_positions = [self._measurement @ means[model] for model in range(3)]
            measurement_covariance = np.eye(3) * self.config.measurement_variance_m2
            for model in range(3):
                innovation = measurement - self._measurement @ means[model]
                covariance = self._symmetrize(
                    self._measurement @ covariances[model] @ self._measurement.T + measurement_covariance
                )
                np.linalg.cholesky(covariance)
                nis_values[model] = float(innovation @ np.linalg.solve(covariance, innovation))
                sign, log_determinant = np.linalg.slogdet(covariance)
                if sign <= 0 or not math.isfinite(log_determinant):
                    raise ValueError("measurement covariance is not positive definite")
                likelihoods[model] = math.exp(max(-745.0, -0.5 * (nis_values[model] + log_determinant)))
                gain = np.linalg.solve(covariance, (covariances[model] @ self._measurement.T).T).T
                means[model] = means[model] + gain @ innovation
                residual_gain = np.eye(_STATE_SIZE) - gain @ self._measurement
                covariances[model] = self._symmetrize(
                    residual_gain @ covariances[model] @ residual_gain.T
                    + gain @ measurement_covariance @ gain.T
                )
            fused_nis = float(np.min(nis_values))
            if not math.isfinite(fused_nis):
                raise ValueError("NIS is not finite")
            self._last_model_nis = nis_values.copy()
            self._last_nis = fused_nis
            if fused_nis > self.config.nis_limit:
                self._means, self._covariances, self._probabilities, self._last_timestamp_s, _, _, self._last_error, streak, _ = snapshot
                self._last_nis = fused_nis
                self.rejected_samples += 1
                self._nis_rejection_streak = streak + 1
                if self._nis_rejection_streak >= self.config.nis_recovery_rejections:
                    self._reinitialize_after_persistent_nis(measurement, timestamp_s, fused_nis)
                else:
                    self._last_error = f"NIS exceeds limit: {fused_nis:.6g}"
                return self.health(timestamp_s)
            weights = prior * np.maximum(likelihoods, 1e-300)
            if not np.all(np.isfinite(weights)) or weights.sum() <= 0.0:
                raise ValueError("model likelihood normalization failed")
            covariances = self._apply_innovation_floor(measurement, predicted_positions, covariances, nis_values)
            self._update_residual_wind(measurement, predicted_positions, nis_values, dt, timestamp_s)
            self._means = means
            self._covariances = covariances
            self._probabilities = weights / weights.sum()
            self._last_timestamp_s = float(timestamp_s)
            self._nis_rejection_streak = 0
            self.accepted_samples += 1
            self.model_transitions += int(np.argmax(self._probabilities) != previous_model)
            self._last_error = None
        except (TypeError, ValueError, np.linalg.LinAlgError) as exc:
            self._means, self._covariances, self._probabilities, self._last_timestamp_s, self._last_nis, self._last_model_nis, self._last_error, self._nis_rejection_streak, self._innovation_history = snapshot
            self.invalid_samples += 1
            self._last_error = str(exc)
        return self.health(timestamp_s)

    def _fuse(self, probabilities, means, covariances):
        evaluated = [self._evaluation_state(index, means[index], covariances[index]) for index in range(3)]
        evaluated_means = np.stack([item[0] for item in evaluated])
        mean = probabilities @ evaluated_means
        covariance = sum(
            probabilities[index] * (
                evaluated[index][1]
                + np.outer(evaluated_means[index] - mean, evaluated_means[index] - mean)
            )
            for index in range(3)
        )
        return mean, self._cap_covariance(covariance)

    def estimate(self):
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
            "schema": "aegis.full-3d-imm-estimate.v1",
            "position_m": mean[:3].tolist(),
            "velocity_mps": mean[3:6].tolist(),
            "acceleration_mps2": acceleration.tolist(),
            "covariance": covariance.tolist(),
            "model_probabilities": dict(zip(_MODEL_NAMES, probabilities.tolist())),
            "dominant_model": _MODEL_NAMES[int(np.argmax(probabilities))],
            "confidence": float(np.max(probabilities)),
            "model_transitions": self.model_transitions,
            "hardware_actuation_authorized": False,
        }

    def predict(self, horizon_s, *, step_s=0.05):
        if not math.isfinite(horizon_s) or horizon_s < 0.0:
            raise ValueError("horizon_s must be finite and non-negative")
        if not math.isfinite(step_s) or step_s <= 0.0:
            raise ValueError("step_s must be finite and positive")
        probabilities = self._probabilities.copy()
        means = self._means.copy()
        covariances = self._covariances.copy()
        steps = int(math.ceil(horizon_s / step_s)) if horizon_s > 0.0 else 0
        for _ in range(steps):
            probabilities, means, covariances = self._mixed_predictions_for(probabilities, means, covariances, step_s)
        mean, covariance = self._fuse(probabilities, means, covariances)
        return {
            "schema": "aegis.full-3d-imm-forecast.v1",
            "horizon_s": float(horizon_s),
            "effective_horizon_s": float(steps * step_s),
            "steps": steps,
            "position_m": mean[:3].tolist(),
            "velocity_mps": mean[3:6].tolist(),
            "acceleration_mps2": mean[6:9].tolist(),
            "covariance": covariance.tolist(),
            "model_probabilities": dict(zip(_MODEL_NAMES, probabilities.tolist())),
            "hardware_actuation_authorized": False,
        }

    def _nees(self, mean, covariance, truth):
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

    def _covariance_diagnostics(self, covariance):
        eigenvalues = np.linalg.eigvalsh(self._symmetrize(covariance))
        positive = eigenvalues[eigenvalues > 0.0]
        minimum = float(np.min(positive)) if positive.size else 0.0
        maximum = float(np.max(eigenvalues)) if eigenvalues.size else 0.0
        return {
            "trace": float(np.trace(covariance)),
            "eigenvalue_min": minimum,
            "eigenvalue_max": maximum,
            "condition_number": maximum / minimum if minimum > 0.0 else None,
        }

    def consistency(self, ground_truth):
        truth = np.asarray(ground_truth, dtype=float)
        if truth.shape != (_STATE_SIZE,) or not np.all(np.isfinite(truth)):
            raise ValueError("ground_truth must contain ten finite values")
        values = {}
        for index, name in enumerate(_MODEL_NAMES):
            mean, covariance = self._evaluation_state(index, self._means[index], self._covariances[index])
            values[name] = self._nees(mean, covariance, truth)
        mean, covariance = self._fuse(self._probabilities, self._means, self._covariances)
        fused = self._nees(mean, covariance, truth)
        residual = truth - mean
        blocks = {}
        for name, indices in {
            "position": slice(0, 3),
            "velocity": slice(3, 6),
            "acceleration": slice(6, 9),
            "turn_rate": slice(9, 10),
        }.items():
            block_covariance = covariance[indices, indices]
            blocks[name] = self._nees(residual[indices], block_covariance, np.zeros_like(residual[indices]))
        return {
            "schema": "aegis.full-3d-imm-consistency.v1",
            "model_nees": values,
            "fused_nees": fused,
            "fused_block_nees": blocks,
            "residual_norms": {
                "position": float(np.linalg.norm(residual[:3])),
                "velocity": float(np.linalg.norm(residual[3:6])),
                "acceleration": float(np.linalg.norm(residual[6:9])),
                "turn_rate": float(abs(residual[9])),
            },
            "covariance_diagnostics": self._covariance_diagnostics(covariance),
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
        residual_estimate = self._residual_wind.estimate(timestamp_s) if self.config.residual_wind_estimation else None
        if self.config.residual_wind_estimation and (
            stale or residual_estimate is None or not residual_estimate["valid"]
        ):
            self.set_wind((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        return {
            "schema": "aegis.full-3d-imm-health.v1",
            "fresh": fresh,
            "stale": stale,
            "age_s": age_s,
            "last_timestamp_s": self._last_timestamp_s,
            "last_nis": self._last_nis,
            "model_nis": None if self._last_model_nis is None else self._last_model_nis.tolist(),
            "accepted_samples": self.accepted_samples,
            "rejected_samples": self.rejected_samples,
            "invalid_samples": self.invalid_samples,
            "recovery_reinitializations": self.recovery_reinitializations,
            "recovery_position_gate_rejections": self.recovery_position_gate_rejections,
            "recovery_mode": self.config.recovery_mode,
            "recovery_kinematics_mode": self.config.recovery_kinematics_mode,
            "recovery_covariance_mode": self.config.recovery_covariance_mode,
            "innovation_variance_floor_enabled": self.config.innovation_variance_floor,
            "innovation_variance_floor_m2": (
                None if not self._innovation_history else np.mean(np.asarray(self._innovation_history) ** 2, axis=0).tolist()
            ),
            "wind_mps": list(self.config.wind_mps),
            "wind_covariance_m2ps2": list(self.config.wind_covariance_m2ps2),
            "residual_wind_estimation": self.config.residual_wind_estimation,
            "residual_wind_estimate": residual_estimate,
            "last_error": self._last_error,
            "hardware_actuation_authorized": False,
        }
