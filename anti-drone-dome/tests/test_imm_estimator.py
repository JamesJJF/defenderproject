"""IMM model, consistency, freshness, and recovery regressions."""

from pathlib import Path

import numpy as np
import pytest

from prototypes.imm_estimator import IMMConfig, IMMConsistentEstimator


def _run_cv(estimator, steps=80, dt=0.05):
    for index in range(steps):
        t = (index + 1) * dt
        estimator.update((10.0 * t, -5.0 * t), dt, t)


def _run_ca(estimator, steps=80, dt=0.05):
    for index in range(steps):
        t = (index + 1) * dt
        estimator.update((t * t, -0.5 * t * t), dt, t)


def _run_ct(estimator, steps=100, dt=0.05):
    omega = 0.4
    for index in range(steps):
        t = (index + 1) * dt
        estimator.update((25.0 * np.sin(omega * t), 25.0 * (1.0 - np.cos(omega * t))), dt, t)


def test_constant_velocity_model_dominates_and_preserves_parity():
    estimator = IMMConsistentEstimator()
    _run_cv(estimator)
    estimate = estimator.estimate()
    assert estimate["dominant_model"] == "cv"
    assert estimate["model_probabilities"]["cv"] > 0.4
    np.testing.assert_allclose(estimate["position_m"], [40.0, -20.0], atol=0.1)
    np.testing.assert_allclose(estimate["velocity_mps"], [10.0, -5.0], atol=0.1)
    np.testing.assert_allclose(estimate["acceleration_mps2"], [0.0, 0.0], atol=0.1)


def test_constant_acceleration_model_estimates_bounded_acceleration():
    estimator = IMMConsistentEstimator()
    _run_ca(estimator)
    estimate = estimator.estimate()
    assert estimate["dominant_model"] == "ca"
    assert estimate["model_probabilities"]["ca"] > 0.6
    np.testing.assert_allclose(estimate["velocity_mps"], [8.019, -4.010], atol=0.03)
    np.testing.assert_allclose(estimate["acceleration_mps2"], [2.004, -1.002], atol=0.03)
    assert estimate["model_transitions"] > 0


def test_coordinated_turn_model_is_finite_and_dominant():
    estimator = IMMConsistentEstimator()
    _run_ct(estimator)
    estimate = estimator.estimate()
    assert estimate["dominant_model"] == "ct"
    assert estimate["model_probabilities"]["ct"] > 0.5
    assert np.all(np.isfinite(estimate["acceleration_mps2"]))
    assert np.linalg.norm(estimate["velocity_mps"]) > 0.0
    covariance = np.asarray(estimate["covariance"])
    np.testing.assert_allclose(covariance, covariance.T, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(covariance)) > -1e-9


def test_nan_and_inf_measurements_preserve_known_good_state_and_timestamp():
    estimator = IMMConsistentEstimator()
    _run_cv(estimator, steps=10)
    before = estimator.estimate()
    for expected_count, bad in enumerate((float("nan"), float("inf"), float("-inf")), start=1):
        health = estimator.update((bad, 0.0), 0.05, 0.55)
        assert not health["fresh"]
        assert health["invalid_samples"] == expected_count
        after = estimator.estimate()
        np.testing.assert_allclose(after["position_m"], before["position_m"])
        np.testing.assert_allclose(after["velocity_mps"], before["velocity_mps"])
        np.testing.assert_allclose(after["covariance"], before["covariance"])
        assert after["model_probabilities"] == before["model_probabilities"]
        assert estimator._last_timestamp_s == 0.5


def test_nis_outlier_is_rejected_without_mutating_estimate_and_next_valid_recovers():
    estimator = IMMConsistentEstimator()
    _run_cv(estimator, steps=10)
    before = estimator.estimate()
    health = estimator.update((1e6, 1e6), 0.05, 0.55)
    assert not health["fresh"]
    assert health["rejected_samples"] == 1
    assert health["last_nis"] > estimator.config.nis_limit
    np.testing.assert_allclose(estimator.estimate()["position_m"], before["position_m"])
    assert estimator._last_timestamp_s == 0.5

    health = estimator.update((5.5, -2.75), 0.05, 0.55)
    assert health["fresh"]
    assert health["last_error"] is None
    assert health["accepted_samples"] == 11
    recovered = estimator.estimate()["position_m"]
    assert before["position_m"][0] < recovered[0] < 5.5
    assert before["position_m"][1] > recovered[1] > -2.75


def test_stale_health_and_valid_recovery_after_timeout():
    estimator = IMMConsistentEstimator()
    _run_cv(estimator, steps=10)
    health = estimator.health(2.0)
    assert health["stale"] and not health["fresh"]
    assert health["age_s"] == 1.5
    health = estimator.update((20.5, -10.25), 1.55, 2.05)
    assert health["fresh"] and not health["stale"]
    assert health["age_s"] == 0.0


def test_backward_and_invalid_timestamps_fail_closed():
    estimator = IMMConsistentEstimator()
    _run_cv(estimator, steps=2)
    before = estimator.estimate()
    health = estimator.update((1.0, -0.5), 0.05, 0.01)
    assert not health["fresh"]
    assert "backward" in health["last_error"]
    np.testing.assert_allclose(estimator.estimate()["position_m"], before["position_m"])
    assert estimator.health("not-a-number")["stale"]


def test_ct_consistency_uses_derived_acceleration_and_its_covariance():
    estimator = IMMConsistentEstimator()
    estimator._probabilities = np.array([0.0, 0.0, 1.0])
    estimator._means[2] = np.array([10.0, 20.0, 3.0, 4.0, 0.0, 0.0, 0.5])
    estimator._covariances[2] = np.eye(7) * 0.01
    truth = np.array([10.0, 20.0, 3.0, 4.0, -2.0, 1.5, 0.5])
    result = estimator.consistency(truth)
    assert result["fused_nees"] == pytest.approx(0.0, abs=1e-9)
    covariance = np.asarray(estimator.estimate()["covariance"])
    assert covariance[4, 6] == pytest.approx(-0.04)
    assert covariance[5, 6] == pytest.approx(0.03)
    assert covariance[4, 4] > 0.0 and covariance[5, 5] > 0.0


def test_nees_consistency_reports_low_and_high_values():
    estimator = IMMConsistentEstimator()
    truth = np.zeros(7)
    result = estimator.consistency(truth)
    assert result["schema"] == "aegis.imm-consistency.v1"
    assert result["consistent"]
    assert result["fused_nees"] == 0.0
    result = estimator.consistency(np.full(7, 1000.0))
    assert not result["consistent"]
    assert result["fused_nees"] > result["nees_limit"]


def test_acceleration_bound_is_enforced():
    estimator = IMMConsistentEstimator(IMMConfig(max_acceleration_mps2=20.0))
    estimator._means[1, 4:6] = [100.0, 100.0]
    estimator._probabilities = np.array([0.0, 1.0, 0.0])
    acceleration = estimator.estimate()["acceleration_mps2"]
    assert np.linalg.norm(acceleration) <= 20.0 + 1e-12


def test_configuration_and_truth_validation():
    with pytest.raises(ValueError):
        IMMConfig(measurement_variance_m2=0.0)
    with pytest.raises(ValueError):
        IMMConfig(max_acceleration_mps2=float("nan"))
    estimator = IMMConsistentEstimator()
    with pytest.raises(ValueError):
        estimator.consistency(np.zeros(2))


def test_prototype_has_no_production_imports():
    source = (
        Path(__file__).parents[1] / "prototypes" / "imm_estimator" / "estimator.py"
    ).read_text(encoding="utf-8")
    forbidden = ("from sensors", "from guidance", "from integration", "from comms")
    assert not any(line.startswith(forbidden) for line in source.splitlines())
