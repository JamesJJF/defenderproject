from __future__ import annotations

import math
from unittest.mock import patch

import numpy as np
import pytest

from prototypes.forecasting.residual_wind import ResidualWindConfig, ResidualWindEstimator
from prototypes.imm_estimator.ab_benchmark_3d import aggregate_runs, metrics


def test_constant_accepted_residual_returns_robust_wind_and_covariance():
    estimator = ResidualWindEstimator(ResidualWindConfig(window=8, min_samples=4))
    wind = np.array([2.0, -1.0, 0.5])
    for index in range(8):
        estimate = estimator.update(wind * 0.05, 0.05, index * 0.05)
    assert estimate["valid"] is True
    assert estimate["fresh"] is True
    assert estimate["samples"] == 8
    assert estimate["wind_mps"] == pytest.approx(wind)
    assert all(math.isfinite(value) and value > 0.0 for value in estimate["covariance_m2ps2"])
    assert estimate["covariance_m2ps2"] == pytest.approx((1e-6, 1e-6, 1e-6))


def test_inconsistent_residual_history_fails_closed_without_zero_error_claim():
    estimator = ResidualWindEstimator(
        ResidualWindConfig(window=8, min_samples=4, max_mad_mps=0.1)
    )
    for index in range(8):
        residual = np.array([(-1.0) ** index, 0.0, 0.0])
        estimate = estimator.update(residual, 1.0, float(index))
    assert estimate["valid"] is False
    assert estimate["reason"] == "residual MAD exceeds wind model consistency bound"
    assert estimate["wind_mps"] == (0.0, 0.0, 0.0)
    assert estimate["fresh"] is False


def test_single_outlier_does_not_dominate_median_and_history_is_bounded():
    estimator = ResidualWindEstimator(ResidualWindConfig(window=4, min_samples=3))
    for index, value in enumerate((1.0, 1.0, 1e6, 1.0, 1.0)):
        estimate = estimator.update([value, 0.0, 0.0], 1.0, float(index))
    assert len(estimator._residuals) == 4
    assert estimate["valid"] is True
    assert estimate["wind_mps"][0] == pytest.approx(1.0)
    assert estimate["samples"] == 4


def test_stale_estimate_expires_and_reset_clears_history():
    estimator = ResidualWindEstimator(
        ResidualWindConfig(window=4, min_samples=2, stale_timeout_s=0.2)
    )
    estimator.update([0.2, 0.0, 0.0], 0.1, 0.1)
    assert estimator.update([0.2, 0.0, 0.0], 0.1, 0.2)["valid"] is True
    stale = estimator.estimate(0.41)
    assert stale["valid"] is False
    assert stale["reason"] == "residual wind estimate is stale"
    estimator.reset()
    cleared = estimator.estimate(0.2)
    assert cleared["valid"] is False
    assert cleared["reason"] == "insufficient residual history"
    assert len(estimator._residuals) == 0


@pytest.mark.parametrize(
    ("residual", "dt", "timestamp"),
    [
        ([math.nan, 0.0, 0.0], 0.1, 0.2),
        ([math.inf, 0.0, 0.0], 0.1, 0.2),
        ([0.0, 0.0], 0.1, 0.2),
        ([0.0, 0.0, 0.0], 0.0, 0.2),
        ([0.0, 0.0, 0.0], math.inf, 0.2),
        ([0.0, 0.0, 0.0], 0.1, math.nan),
        ([0.0, 0.0, 0.0], 0.1, -0.1),
    ],
)
def test_invalid_residual_dt_or_timestamp_resets_and_fails_closed(residual, dt, timestamp):
    estimator = ResidualWindEstimator(ResidualWindConfig(window=3, min_samples=2))
    estimator.update([0.1, 0.0, 0.0], 0.1, 0.1)
    result = estimator.update(residual, dt, timestamp)
    assert result["valid"] is False
    assert result["reason"] == "invalid residual, dt, or timestamp"
    assert len(estimator._residuals) == 0
    assert estimator._last_timestamp_s is None


@pytest.mark.parametrize("timestamp", [0.1, 0.05])
def test_duplicate_and_out_of_order_timestamps_reset_and_fail_closed(timestamp):
    estimator = ResidualWindEstimator(ResidualWindConfig(window=3, min_samples=2))
    estimator.update([0.1, 0.0, 0.0], 0.1, 0.1)
    result = estimator.update([0.1, 0.0, 0.0], 0.1, timestamp)
    assert result["valid"] is False
    assert result["reason"] == "timestamps must strictly increase"
    assert len(estimator._residuals) == 0


def test_wind_magnitude_is_bounded_and_covariance_remains_finite():
    estimator = ResidualWindEstimator(
        ResidualWindConfig(window=3, min_samples=2, max_wind_mps=2.0)
    )
    for index in range(3):
        estimate = estimator.update([3.0, 4.0, 0.0], 1.0, float(index))
    assert estimate["valid"] is True
    assert np.linalg.norm(estimate["wind_mps"]) == pytest.approx(2.0)
    assert estimate["wind_mps"] == pytest.approx((1.2, 1.6, 0.0))


def test_aggregation_excludes_invalid_wind_estimates_from_error():
    def run(valid_samples, error_rmse):
        error_samples = valid_samples if error_rmse is not None else 0
        extra = {
            "rejected_or_invalid": 0,
            "recovery_reinitializations": 0,
            "recovery_position_gate_rejections": 0,
            "psd_failures": 0,
            "nees_consistency_fraction": 1.0,
            "residual_wind_estimation_enabled": True,
            "residual_wind_samples": 10,
            "residual_wind_valid_samples": valid_samples,
            "residual_wind_valid_fraction": valid_samples / 10.0,
            "residual_wind_error_samples": error_samples,
            "residual_wind_error_rmse_mps": error_rmse,
        }
        return {"full_3d_imm": metrics([[1.0, 1.0, 1.0]], [10.0, 20.0], extra)}

    result = aggregate_runs([run(5, 2.0), run(0, None)])["full_3d_imm"]
    assert result["residual_wind_valid_fraction"] == pytest.approx(0.25)
    assert result["residual_wind_error_samples"] == 5
    assert result["residual_wind_error_rmse_mps"] == pytest.approx(2.0)

    no_valid = aggregate_runs([run(0, None), run(0, None)])["full_3d_imm"]
    assert no_valid["residual_wind_error_samples"] == 0
    assert no_valid["residual_wind_error_rmse_mps"] is None


def test_dt_must_match_elapsed_residual_history_time():
    estimator = ResidualWindEstimator(ResidualWindConfig(window=3, min_samples=2))
    estimator.update([0.1, 0.0, 0.0], 0.1, 0.1)
    result = estimator.update([0.1, 0.0, 0.0], 0.05, 0.2)
    assert result["valid"] is False
    assert result["reason"] == "dt does not match elapsed residual history time"
    assert len(estimator._residuals) == 0


def test_invalid_timestamp_types_fail_closed_and_cached_estimate_is_copied():
    estimator = ResidualWindEstimator(ResidualWindConfig(window=3, min_samples=2))
    estimator.update([0.1, 0.0, 0.0], 0.1, 0.1)
    estimator.update([0.1, 0.0, 0.0], 0.1, 0.2)
    first = estimator.estimate(0.2)
    assert first["valid"] is True
    first["mad_mps"][0] = 999.0
    second = estimator.estimate(0.2)
    assert second["mad_mps"][0] == pytest.approx(0.0)
    assert estimator.estimate("invalid")["reason"] == "invalid estimate timestamp"
    invalid = estimator.update([0.1, 0.0, 0.0], "invalid", 0.3)
    assert invalid["valid"] is False
    assert invalid["reason"] == "invalid residual, dt, or timestamp"


def test_same_timestamp_estimate_uses_cache_instead_of_recomputing_median():
    estimator = ResidualWindEstimator(ResidualWindConfig(window=3, min_samples=2))
    estimator.update([0.1, 0.0, 0.0], 0.1, 0.1)
    estimator.update([0.1, 0.0, 0.0], 0.1, 0.2)
    with patch("numpy.median", side_effect=AssertionError("unexpected recomputation")):
        cached = estimator.estimate(0.2)
        assert cached["valid"] is True
        with pytest.raises(AssertionError, match="unexpected recomputation"):
            estimator.estimate(0.21)


def test_invalid_configuration_is_rejected():
    for kwargs in (
        {"window": 0},
        {"window": True},
        {"min_samples": 0},
        {"window": 2, "min_samples": 3},
        {"max_wind_mps": 0.0},
        {"max_mad_mps": math.nan},
        {"stale_timeout_s": math.inf},
    ):
        with pytest.raises(ValueError):
            ResidualWindConfig(**kwargs)
