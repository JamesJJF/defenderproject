"""Probabilistic maneuver/wind forecasts built on the full 3D IMM shadow state.

Offline only. No controller, actuator, target-selection, or production coupling.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from prototypes.imm_estimator.estimator_3d import Full3DIMMEstimator

MAX_FORECAST_HORIZON_S = 6.0


@dataclass(frozen=True)
class WindHypothesis:
    velocity_mps: tuple[float, float, float]
    covariance_m2ps2: tuple[float, float, float]
    probability: float

    def __post_init__(self):
        values = (*self.velocity_mps, *self.covariance_m2ps2, self.probability)
        if len(values) != 7 or not all(math.isfinite(value) for value in values):
            raise ValueError("wind hypothesis values must be finite")
        if any(value < 0.0 for value in self.covariance_m2ps2):
            raise ValueError("wind covariance diagonal must be non-negative")
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("wind hypothesis probability must be in [0, 1]")


def _invalid(reason):
    return {
        "schema": "aegis.maneuver-wind-forecast.v1",
        "valid": False,
        "reason": reason,
        "position_m": None,
        "velocity_mps": None,
        "acceleration_mps2": None,
        "covariance": None,
        "hardware_actuation_authorized": False,
    }


def _fuse_forecasts(forecasts, probabilities):
    means = np.stack([np.concatenate((item["position_m"], item["velocity_mps"], item["acceleration_mps2"])) for item in forecasts])
    covariances = np.stack([np.asarray(item["covariance"])[:9, :9] for item in forecasts])
    probabilities = np.asarray(probabilities, dtype=float)
    mean = probabilities @ means
    covariance = sum(
        probabilities[index] * (
            covariances[index] + np.outer(means[index] - mean, means[index] - mean)
        )
        for index in range(len(forecasts))
    )
    covariance = 0.5 * (covariance + covariance.T)
    return mean, covariance


class ProbabilisticManeuverWindForecaster:
    def __init__(self, hypotheses=None, *, max_horizon_s=MAX_FORECAST_HORIZON_S):
        if not math.isfinite(max_horizon_s) or not 0.0 < max_horizon_s <= MAX_FORECAST_HORIZON_S:
            raise ValueError("max_horizon_s must be in (0, 6]")
        self.max_horizon_s = float(max_horizon_s)
        self.hypotheses = list(hypotheses or [WindHypothesis((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)])
        if not self.hypotheses:
            raise ValueError("at least one wind hypothesis is required")
        total = math.fsum(item.probability for item in self.hypotheses)
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError("wind probabilities must have a positive sum")
        self._probabilities = np.asarray([item.probability / total for item in self.hypotheses])

    def forecast(self, estimator: Full3DIMMEstimator, horizon_s, timestamp_s, *, step_s=0.05):
        if not math.isfinite(horizon_s) or horizon_s < 0.0 or horizon_s > self.max_horizon_s:
            raise ValueError(f"horizon_s must be in [0, {self.max_horizon_s}]")
        health = estimator.health(timestamp_s)
        if health["stale"] or not health["fresh"]:
            return _invalid(health["last_error"] or "stale or uninitialized estimator")
        forecasts = []
        for hypothesis in self.hypotheses:
            base = estimator.predict(horizon_s, step_s=step_s)
            effective_horizon = float(base["effective_horizon_s"])
            wind = np.asarray(hypothesis.velocity_mps, dtype=float)
            wind_covariance = np.diag(np.asarray(hypothesis.covariance_m2ps2, dtype=float))
            covariance = np.asarray(base["covariance"], dtype=float).copy()
            covariance[:3, :3] += wind_covariance * effective_horizon * effective_horizon
            covariance[3:6, 3:6] += wind_covariance
            forecasts.append({
                **base,
                "position_m": np.asarray(base["position_m"]) + wind * effective_horizon,
                "velocity_mps": np.asarray(base["velocity_mps"]) + wind,
                "covariance": covariance,
            })
        mean, covariance = _fuse_forecasts(forecasts, self._probabilities)
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(covariance)):
            return _invalid("non-finite fused forecast")
        return {
            "schema": "aegis.maneuver-wind-forecast.v1",
            "valid": True,
            "reason": "fresh fused forecast",
            "horizon_s": float(horizon_s),
            "effective_horizon_s": forecasts[0]["effective_horizon_s"],
            "position_m": mean[:3].tolist(),
            "velocity_mps": mean[3:6].tolist(),
            "acceleration_mps2": mean[6:9].tolist(),
            "covariance": covariance.tolist(),
            "model_probabilities": forecasts[0]["model_probabilities"],
            "wind_probabilities": self._probabilities.tolist(),
            "hardware_actuation_authorized": False,
        }
