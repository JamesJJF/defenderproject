"""Standalone exact-index conformal residual validation."""

from .conformal import (
    CoverageResult,
    ExactConformalCalibrator,
    QuantileResult,
    ResidualRecord,
    evaluate_scenario_seed_blocked,
)

__all__ = [
    "CoverageResult",
    "ExactConformalCalibrator",
    "QuantileResult",
    "ResidualRecord",
    "evaluate_scenario_seed_blocked",
]
