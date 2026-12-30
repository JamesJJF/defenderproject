from __future__ import annotations

import pytest

from prototypes.forecasting.adaptive_conformal import AdaptiveConformalCalibrator


def fill(calibrator, count=99, value=1.0):
    for index in range(count):
        result = calibrator.add_residual(float(index), value)
    return result


def test_exact_history_becomes_valid_without_future_leakage():
    calibrator = AdaptiveConformalCalibrator(3.0, min_samples=99)
    for index in range(99):
        result = calibrator.add_residual(float(index), 1.0)
        assert result["covered"] is None
    result = calibrator.add_residual(99.0, 1.0)
    assert result["covered"] is True
    assert result["quantile_m"] == 1.0


def test_adaptation_changes_miscoverage_only_after_outcome():
    calibrator = AdaptiveConformalCalibrator(3.0, min_samples=99, learning_rate=0.1)
    fill(calibrator)
    before = calibrator.miscoverage
    result = calibrator.add_residual(99.0, 100.0)
    assert result["covered"] is False
    assert calibrator.miscoverage < before


def test_nan_inf_negative_and_nonmonotonic_inputs_clear_history():
    for timestamp, residual in ((float("nan"), 1.0), (1.0, float("inf")), (1.0, -1.0), (-1.0, 1.0)):
        calibrator = AdaptiveConformalCalibrator(3.0, min_samples=2)
        fill(calibrator, 3)
        result = calibrator.add_residual(timestamp, residual)
        assert result["accepted"] is False
        assert calibrator.quantile().valid is False
        assert calibrator.miscoverage == calibrator.target_miscoverage
    calibrator = AdaptiveConformalCalibrator(3.0, min_samples=2)
    fill(calibrator, 3)
    assert calibrator.add_residual(1.0, 1.0)["accepted"] is False
    assert calibrator.quantile().valid is False


def test_miscoverage_stays_bounded_under_repeated_outliers():
    calibrator = AdaptiveConformalCalibrator(3.0, min_samples=2, learning_rate=1.0)
    fill(calibrator, 3)
    for index in range(3, 200):
        calibrator.add_residual(float(index), 1e9)
    assert 0.01 <= calibrator.miscoverage <= 0.99


def test_freshness_evicts_old_samples():
    calibrator = AdaptiveConformalCalibrator(3.0, min_samples=2, max_age_s=5.0)
    fill(calibrator, 3)
    assert calibrator.quantile().valid is True
    calibrator.add_residual(10.0, 1.0)
    assert calibrator.quantile().valid is False


def test_configuration_validation():
    with pytest.raises(ValueError):
        AdaptiveConformalCalibrator(3.0, target_miscoverage=0.0)
    with pytest.raises(ValueError):
        AdaptiveConformalCalibrator(3.0, learning_rate=0.0)
