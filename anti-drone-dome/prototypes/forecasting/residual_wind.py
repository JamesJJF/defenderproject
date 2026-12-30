"""Residual-only robust wind estimation with freshness and covariance.

Uses accepted measurement residuals only; scenario wind is never an input.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class ResidualWindConfig:
    window: int = 20
    min_samples: int = 8
    max_wind_mps: float = 30.0
    max_mad_mps: float = 50.0
    stale_timeout_s: float = 1.0

    def __post_init__(self):
        for name in ("window", "min_samples"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("max_wind_mps", "max_mad_mps", "stale_timeout_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.min_samples > self.window:
            raise ValueError("min_samples must not exceed window")


class ResidualWindEstimator:
    def __init__(self, config=ResidualWindConfig()):
        self.config = config
        self._residuals = deque(maxlen=config.window)
        self._last_timestamp_s = None
        self._last_estimate = None

    @staticmethod
    def _zero(reason):
        return {
            "schema": "aegis.residual-wind-estimate.v1",
            "valid": False,
            "reason": reason,
            "wind_mps": (0.0, 0.0, 0.0),
            "covariance_m2ps2": (0.0, 0.0, 0.0),
            "fresh": False,
            "samples": 0,
        }

    def reset(self):
        self._residuals.clear()
        self._last_timestamp_s = None
        self._last_estimate = None

    def update(self, residual, dt_s, timestamp_s):
        try:
            residual = np.asarray(residual, dtype=float)
            dt_s = float(dt_s)
            timestamp_s = float(timestamp_s)
        except (TypeError, ValueError, OverflowError):
            self.reset()
            return self._zero("invalid residual, dt, or timestamp")
        if residual.shape != (3,) or not np.all(np.isfinite(residual)) or not math.isfinite(dt_s) or dt_s <= 0.0 or not math.isfinite(timestamp_s) or timestamp_s < 0.0:
            self.reset()
            return self._zero("invalid residual, dt, or timestamp")
        if self._last_timestamp_s is not None:
            if timestamp_s <= self._last_timestamp_s:
                self.reset()
                return self._zero("timestamps must strictly increase")
            elapsed_s = timestamp_s - self._last_timestamp_s
            if not math.isclose(dt_s, elapsed_s, rel_tol=1e-9, abs_tol=1e-9):
                self.reset()
                return self._zero("dt does not match elapsed residual history time")
        self._residuals.append(residual / dt_s)
        self._last_timestamp_s = timestamp_s
        self._last_estimate = None
        self._last_estimate = self.estimate(timestamp_s)
        return self._last_estimate

    def estimate(self, timestamp_s):
        try:
            timestamp_s = float(timestamp_s)
        except (TypeError, ValueError, OverflowError):
            return self._zero("invalid estimate timestamp")
        if self._last_timestamp_s is None:
            return self._zero("insufficient residual history")
        if not math.isfinite(timestamp_s):
            return self._zero("invalid estimate timestamp")
        if timestamp_s < self._last_timestamp_s and not math.isclose(
            timestamp_s, self._last_timestamp_s, rel_tol=0.0, abs_tol=1e-12
        ):
            return self._zero("timestamp precedes latest residual")
        if self._last_estimate is not None and math.isclose(
            timestamp_s, self._last_timestamp_s, rel_tol=0.0, abs_tol=1e-12
        ):
            cached = dict(self._last_estimate)
            if "mad_mps" in cached:
                cached["mad_mps"] = list(cached["mad_mps"])
            return cached
        age = max(0.0, timestamp_s - self._last_timestamp_s)
        if age > self.config.stale_timeout_s:
            return self._zero("residual wind estimate is stale")
        if len(self._residuals) < self.config.min_samples:
            return self._zero("insufficient residual history")
        values = np.asarray(self._residuals)
        median = np.median(values, axis=0)
        mad = np.median(np.abs(values - median), axis=0)
        if np.any(mad > self.config.max_mad_mps):
            return self._zero("residual MAD exceeds wind model consistency bound")
        magnitude = float(np.linalg.norm(median))
        if magnitude > self.config.max_wind_mps:
            median = median * (self.config.max_wind_mps / magnitude)
        covariance = np.maximum((1.4826 * mad) ** 2 / len(values), 1e-6)
        return {
            "schema": "aegis.residual-wind-estimate.v1",
            "valid": True,
            "reason": "fresh robust residual wind estimate",
            "wind_mps": tuple(float(value) for value in median),
            "covariance_m2ps2": tuple(float(value) for value in covariance),
            "fresh": True,
            "samples": len(values),
            "mad_mps": mad.tolist(),
        }
