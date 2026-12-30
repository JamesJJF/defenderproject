"""Standalone exact-index conformal residual calibration and coverage evaluation."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ResidualRecord:
    scenario_id: str
    seed: int
    timestamp_s: float
    horizon_s: float
    residual_m: float


@dataclass(frozen=True)
class QuantileResult:
    value: float | None
    count: int
    index: int
    coverage: float
    valid: bool
    reason: str


@dataclass(frozen=True)
class CoverageResult:
    valid: bool
    quantile: float | None
    empirical_coverage: float | None
    evaluation_count: int
    meets_target: bool
    reason: str


class ExactConformalCalibrator:
    """Bounded residual history with exact order-statistic quantiles."""

    def __init__(
        self,
        horizon_s: float,
        *,
        capacity: int = 1024,
        min_samples: int = 99,
        max_age_s: float = 300.0,
    ) -> None:
        if not math.isfinite(horizon_s) or horizon_s <= 0.0:
            raise ValueError("horizon_s must be finite and positive")
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples <= 0:
            raise ValueError("min_samples must be a positive integer")
        if not math.isfinite(max_age_s) or max_age_s <= 0.0:
            raise ValueError("max_age_s must be finite and positive")
        self.horizon_s = float(horizon_s)
        self.capacity = capacity
        self.min_samples = min_samples
        self.max_age_s = float(max_age_s)
        self.samples = deque()
        self.last_timestamp = None
        self.last_reason = "initialized"

    def reset(self, reason="reset") -> None:
        self.samples.clear()
        self.last_timestamp = None
        self.last_reason = reason

    def add_residual(self, timestamp_s: float, residual_m: float) -> bool:
        timestamp_s = float(timestamp_s)
        residual_m = float(residual_m)
        if not math.isfinite(timestamp_s) or not math.isfinite(residual_m) or residual_m < 0.0:
            self.reset("non-finite or negative residual; history cleared")
            return False
        if self.last_timestamp is not None and timestamp_s < self.last_timestamp:
            self.reset("non-monotonic timestamp; history cleared")
            return False
        self.samples.append((timestamp_s, residual_m))
        self.last_timestamp = timestamp_s
        while self.samples and timestamp_s - self.samples[0][0] > self.max_age_s:
            self.samples.popleft()
        while len(self.samples) > self.capacity:
            self.samples.popleft()
        self.last_reason = "accepted"
        return True

    def quantile(self, coverage: float = 0.95) -> QuantileResult:
        if not math.isfinite(coverage) or not 0.0 < coverage < 1.0:
            raise ValueError("coverage must be in (0, 1)")
        count = len(self.samples)
        if count < self.min_samples:
            return QuantileResult(None, count, -1, coverage, False, "insufficient calibration samples")
        values = sorted(value for _, value in self.samples)
        # Exact zero-based split-conformal index: ceil((n + 1) * coverage) - 1.
        index = min(math.ceil((count + 1) * coverage) - 1, count - 1)
        return QuantileResult(values[index], count, index, coverage, True, "quantile ready")

    def evaluate(self, residuals, coverage: float = 0.95) -> CoverageResult:
        quantile = self.quantile(coverage)
        values = [float(value) for value in residuals]
        if not values:
            return CoverageResult(False, quantile.value, None, 0, False, "no evaluation residuals")
        if not all(math.isfinite(value) and value >= 0.0 for value in values):
            raise ValueError("evaluation residuals must be finite and nonnegative")
        if not quantile.valid:
            return CoverageResult(False, None, None, len(values), False, quantile.reason)
        hits = sum(value <= quantile.value for value in values)
        empirical = hits / len(values)
        return CoverageResult(
            True,
            quantile.value,
            empirical,
            len(values),
            empirical >= coverage,
            "coverage met" if empirical >= coverage else "coverage below target",
        )


def evaluate_scenario_seed_blocked(
    calibration_records,
    evaluation_records,
    *,
    coverage: float = 0.95,
    capacity: int = 1024,
    min_samples: int = 99,
    max_age_s: float = 300.0,
) -> dict:
    """Fit per scenario/horizon and evaluate disjoint seeds without leakage."""
    if not math.isfinite(coverage) or not 0.0 < coverage < 1.0:
        raise ValueError("coverage must be in (0, 1)")
    calibration = list(calibration_records)
    evaluation = list(evaluation_records)
    for record in calibration + evaluation:
        if not isinstance(record, ResidualRecord):
            raise TypeError("records must be ResidualRecord instances")
        if not all(math.isfinite(value) for value in (record.timestamp_s, record.horizon_s, record.residual_m)):
            raise ValueError("records must contain finite timestamp, horizon, and residual")
        if record.horizon_s <= 0.0 or record.residual_m < 0.0:
            raise ValueError("records require positive horizon and nonnegative residual")

    calibration_groups = defaultdict(list)
    evaluation_groups = defaultdict(list)
    for record in calibration:
        calibration_groups[(record.scenario_id, record.horizon_s)].append(record)
    for record in evaluation:
        evaluation_groups[(record.scenario_id, record.horizon_s)].append(record)

    groups = []
    for key in sorted(calibration_groups):
        scenario, horizon = key
        calibration_seeds = {record.seed for record in calibration_groups[key]}
        evaluation_seeds = {record.seed for record in evaluation_groups.get(key, [])}
        overlap = calibration_seeds & evaluation_seeds
        if overlap:
            raise ValueError(f"calibration/evaluation seed overlap in {scenario}: {sorted(overlap)}")
        calibrator = ExactConformalCalibrator(
            horizon,
            capacity=capacity,
            min_samples=min_samples,
            max_age_s=max_age_s,
        )
        for record in sorted(calibration_groups[key], key=lambda item: item.timestamp_s):
            calibrator.add_residual(record.timestamp_s, record.residual_m)
        quantile = calibrator.quantile(coverage)
        evaluated = calibrator.evaluate(
            [record.residual_m for record in evaluation_groups.get(key, [])],
            coverage,
        )
        groups.append({
            "scenario_id": scenario,
            "horizon_s": horizon,
            "calibration_count": len(calibration_groups[key]),
            "evaluation_count": evaluated.evaluation_count,
            "quantile_m": quantile.value,
            "quantile_index": quantile.index,
            "valid": evaluated.valid,
            "empirical_coverage": evaluated.empirical_coverage,
            "meets_target": evaluated.meets_target,
            "reason": evaluated.reason,
        })
    valid_coverages = [group["empirical_coverage"] for group in groups if group["valid"]]
    return {
        "schema": "aegis.conformal-residual-coverage.v1",
        "coverage_target": coverage,
        "groups": groups,
        "overall": {
            "group_count": len(groups),
            "valid_group_count": len(valid_coverages),
            "mean_coverage": sum(valid_coverages) / len(valid_coverages) if valid_coverages else None,
            "all_passed": bool(groups) and all(group["valid"] and group["meets_target"] for group in groups),
        },
    }
