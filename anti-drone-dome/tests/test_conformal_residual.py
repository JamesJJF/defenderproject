from pathlib import Path

import numpy as np
import pytest

from prototypes.conformal_residual import ExactConformalCalibrator, ResidualRecord, evaluate_scenario_seed_blocked


def test_exact_zero_based_quantile_index():
    calibrator = ExactConformalCalibrator(1.0, min_samples=99)
    for index in range(100):
        assert calibrator.add_residual(float(index), float(index))
    result = calibrator.quantile(0.95)
    assert result.valid
    assert result.index == 95
    assert result.value == 95.0
    assert result.count == 100


def test_history_is_bounded_and_stale_samples_are_removed():
    calibrator = ExactConformalCalibrator(1.0, capacity=3, min_samples=1, max_age_s=2.0)
    for index in range(5):
        calibrator.add_residual(float(index), float(index))
    assert [value for _, value in calibrator.samples] == [2.0, 3.0, 4.0]
    calibrator.add_residual(10.0, 10.0)
    assert [value for _, value in calibrator.samples] == [10.0]


def test_nonfinite_residual_clears_history_and_fails_closed():
    calibrator = ExactConformalCalibrator(1.0, min_samples=1)
    calibrator.add_residual(0.0, 1.0)
    assert not calibrator.add_residual(1.0, float("nan"))
    assert len(calibrator.samples) == 0
    assert not calibrator.quantile().valid


def test_nonmonotonic_timestamp_clears_history():
    calibrator = ExactConformalCalibrator(1.0, min_samples=1)
    calibrator.add_residual(2.0, 1.0)
    assert not calibrator.add_residual(1.0, 1.0)
    assert len(calibrator.samples) == 0
    assert not calibrator.quantile().valid


def test_insufficient_calibration_is_invalid_not_a_pass():
    calibrator = ExactConformalCalibrator(1.0, min_samples=99)
    for index in range(98):
        calibrator.add_residual(float(index), 1.0)
    result = calibrator.evaluate([1.0])
    assert not result.valid
    assert not result.meets_target
    assert result.reason == "insufficient calibration samples"


def test_empty_and_nonfinite_evaluation_are_rejected():
    calibrator = ExactConformalCalibrator(1.0, min_samples=1)
    calibrator.add_residual(0.0, 1.0)
    assert not calibrator.evaluate([]).valid
    with pytest.raises(ValueError):
        calibrator.evaluate([float("inf")])


def test_configuration_validation():
    with pytest.raises(ValueError):
        ExactConformalCalibrator(0.0)
    with pytest.raises(ValueError):
        ExactConformalCalibrator(1.0, capacity=0)
    with pytest.raises(ValueError):
        ExactConformalCalibrator(1.0, min_samples=0)
    with pytest.raises(ValueError):
        ExactConformalCalibrator(1.0, max_age_s=0.0)
    calibrator = ExactConformalCalibrator(1.0)
    with pytest.raises(ValueError):
        calibrator.quantile(1.0)


def _records(scenario, seeds, horizon=1.0, scale=1.0):
    return [
        ResidualRecord(scenario, seed, float(seed), horizon, scale * ((seed % 100) + 1) / 100.0)
        for seed in seeds
    ]


def test_scenario_seed_blocked_coverage_is_computed_per_group():
    calibration = _records("alpha", range(99)) + _records("beta", range(99), horizon=2.0)
    evaluation = _records("alpha", range(100, 110)) + _records("beta", range(100, 110), horizon=2.0)
    report = evaluate_scenario_seed_blocked(calibration, evaluation, coverage=0.9, min_samples=99)
    assert report["schema"] == "aegis.conformal-residual-coverage.v1"
    assert len(report["groups"]) == 2
    assert report["overall"]["all_passed"]
    for group in report["groups"]:
        assert group["calibration_count"] == 99
        assert group["evaluation_count"] == 10
        assert group["empirical_coverage"] >= 0.9
        assert group["quantile_index"] >= 0


def test_seed_overlap_is_rejected():
    with pytest.raises(ValueError, match="seed overlap"):
        evaluate_scenario_seed_blocked(
            _records("alpha", range(100)),
            _records("alpha", range(50, 60)),
            min_samples=99,
        )


def test_nonfinite_blocked_record_is_rejected():
    bad = ResidualRecord("alpha", 1, float("nan"), 1.0, 1.0)
    with pytest.raises(ValueError, match="finite"):
        evaluate_scenario_seed_blocked([bad], [], min_samples=1)


def test_blocked_insufficient_group_cannot_pass_overall():
    report = evaluate_scenario_seed_blocked(
        _records("alpha", range(10)),
        _records("alpha", range(100, 105)),
        min_samples=99,
    )
    assert not report["overall"]["all_passed"]
    assert report["overall"]["valid_group_count"] == 0
    assert report["overall"]["mean_coverage"] is None


def test_no_production_controller_imports():
    source = (
        Path(__file__).parents[1]
        / "prototypes"
        / "conformal_residual"
        / "conformal.py"
    ).read_text(encoding="utf-8")
    forbidden = ("from comms", "from integration", "from hardware", "from guidance")
    assert not any(line.startswith(forbidden) for line in source.splitlines())
