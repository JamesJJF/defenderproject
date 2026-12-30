"""Bounded adaptive conformal residuals with prequential outcome updates.

Offline validation only. Long-run coverage is not a per-engagement guarantee.
"""
from __future__ import annotations

import math

from prototypes.conformal_residual.conformal import ExactConformalCalibrator


class AdaptiveConformalCalibrator:
    def __init__(
        self,
        horizon_s: float,
        *,
        target_miscoverage: float = 0.05,
        learning_rate: float = 0.02,
        capacity: int = 1024,
        min_samples: int = 99,
        max_age_s: float = 300.0,
    ) -> None:
        if not math.isfinite(target_miscoverage) or not 0.0 < target_miscoverage < 1.0:
            raise ValueError("target_miscoverage must be in (0, 1)")
        if not math.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError("learning_rate must be finite and positive")
        self.target_miscoverage = float(target_miscoverage)
        self.miscoverage = float(target_miscoverage)
        self.learning_rate = float(learning_rate)
        self.horizon_s = float(horizon_s)
        self._exact = ExactConformalCalibrator(
            horizon_s,
            capacity=capacity,
            min_samples=min_samples,
            max_age_s=max_age_s,
        )

    def reset(self, reason="reset"):
        self.miscoverage = self.target_miscoverage
        self._exact.reset(reason)

    def quantile(self):
        # Bound adaptation away from degenerate 0%/100% quantile requests.
        level = min(0.99, max(0.01, 1.0 - self.miscoverage))
        return self._exact.quantile(level)

    def add_residual(self, timestamp_s: float, residual_m: float):
        timestamp_s = float(timestamp_s)
        residual_m = float(residual_m)
        if not math.isfinite(timestamp_s) or not math.isfinite(residual_m) or residual_m < 0.0:
            self.reset("non-finite or negative residual; history cleared")
            return {"accepted": False, "covered": None, "reason": "invalid residual"}
        quantile = self.quantile()
        covered = None
        if quantile.valid:
            covered = residual_m <= quantile.value
            miss = 0.0 if covered else 1.0
            self.miscoverage = min(
                0.99,
                max(0.01, self.miscoverage + self.learning_rate * (self.target_miscoverage - miss)),
            )
        accepted = self._exact.add_residual(timestamp_s, residual_m)
        if not accepted:
            self.miscoverage = self.target_miscoverage
        return {
            "accepted": accepted,
            "covered": covered,
            "quantile_m": quantile.value,
            "miscoverage": self.miscoverage,
            "reason": self._exact.last_reason,
        }
