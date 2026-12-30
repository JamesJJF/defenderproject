from __future__ import annotations

import math

import numpy as np
import pytest

from prototypes.imm_estimator.estimator_3d import Full3DIMMEstimator, FullIMMConfig


def update_at(estimator, measurement, timestamp_s):
    previous = estimator.last_update_timestamp_s
    dt = 0.05 if previous is None else timestamp_s - previous
    return estimator.update(measurement, dt, timestamp_s)


def test_full_interaction_mixes_states_and_covariances():
    estimator = Full3DIMMEstimator()
    estimator._probabilities = np.array([0.5, 0.3, 0.2])
    estimator._means[:, 0] = [0.0, 10.0, 20.0]
    estimator._means[1, 6] = 2.0
    prior, means, covariances = estimator._mixed_predictions_for(
        estimator._probabilities, estimator._means, estimator._covariances, 1e-9
    )
    weights = estimator._transition[:, 0] * estimator._probabilities / prior[0]
    weights /= weights.sum()
    expected = weights @ estimator._means[:, 0]
    assert means[0, 0] == pytest.approx(expected, abs=1e-5)
    assert means[0, 0] != pytest.approx(estimator._means[0, 0])
    for covariance in covariances:
        assert np.allclose(covariance, covariance.T)
        np.linalg.cholesky(covariance)


def test_exact_coordinated_turn_propagation():
    estimator = Full3DIMMEstimator()
    mean = np.zeros(10)
    mean[:6] = [0.0, 0.0, 2.0, 1.0, 0.0, 0.5]
    mean[9] = 0.5
    covariance = np.eye(10)
    propagated, _ = estimator._propagate(2, mean, covariance, 1.0)
    omega = 0.5
    assert propagated[0] == pytest.approx(math.sin(omega) / omega)
    assert propagated[1] == pytest.approx((1.0 - math.cos(omega)) / omega)
    assert propagated[2] == pytest.approx(2.5)
    assert propagated[3] == pytest.approx(math.cos(omega))
    assert propagated[4] == pytest.approx(math.sin(omega))
    assert propagated[5] == pytest.approx(0.5)


def test_three_dimensional_measurement_update_and_forecast_are_finite():
    estimator = Full3DIMMEstimator(initial_position=(0.0, 0.0, 0.0))
    for index in range(1, 15):
        timestamp = index * 0.05
        estimator.update([timestamp, 2.0 * timestamp, -0.5 * timestamp], 0.05, timestamp)
    estimate = estimator.estimate()
    assert estimate["position_m"][0] > 0.0
    assert estimate["position_m"][1] > 0.0
    assert estimate["position_m"][2] < 0.0
    before = estimator.estimate()
    forecast = estimator.predict(0.5)
    assert forecast["steps"] == 10
    assert np.all(np.isfinite(forecast["position_m"]))
    assert np.all(np.isfinite(forecast["covariance"]))
    assert estimator.estimate() == before
    assert forecast["hardware_actuation_authorized"] is False


def test_constant_acceleration_is_estimated_and_bounded():
    estimator = Full3DIMMEstimator()
    acceleration = np.array([2.0, -1.0, 0.5])
    for index in range(1, 181):
        timestamp = index * 0.05
        position = 0.5 * acceleration * timestamp * timestamp
        estimator.update(position, 0.05, timestamp)
    estimate = estimator.estimate()
    estimated = np.asarray(estimate["acceleration_mps2"])
    assert np.linalg.norm(estimated) > 0.1
    assert np.linalg.norm(estimated) <= 20.0
    assert estimate["dominant_model"] in {"ca", "ct", "cv"}


def test_acceleration_output_limit_is_enforced():
    estimator = Full3DIMMEstimator(FullIMMConfig(max_acceleration_mps2=0.5))
    estimator._probabilities = np.array([0.0, 1.0, 0.0])
    estimator._means[1, 6:9] = [20.0, 0.0, 0.0]
    estimate = estimator.estimate()
    assert np.linalg.norm(estimate["acceleration_mps2"]) == pytest.approx(0.5)


def test_nan_inf_and_shape_errors_do_not_mutate_estimate():
    estimator = Full3DIMMEstimator()
    estimator.update([0.0, 0.0, 0.0], 0.05, 0.05)
    before = estimator.estimate()
    for invalid in ([np.nan, 0.0, 0.0], [np.inf, 0.0, 0.0], [1.0, 2.0]):
        health = estimator.update(invalid, 0.05, 0.10)
        assert health["fresh"] is False
    assert estimator.estimate() == before
    assert estimator.invalid_samples == 3


def test_duplicate_and_out_of_order_timestamps_do_not_mutate_estimate():
    estimator = Full3DIMMEstimator()
    estimator.update([1.0, 2.0, 3.0], 0.05, 1.0)
    before = estimator.estimate()
    for timestamp in (1.0, 0.5):
        health = estimator.update([2.0, 3.0, 4.0], 0.05, timestamp)
        assert health["last_error"] == "measurement timestamps must strictly increase"
    assert estimator.estimate() == before


def test_nis_outlier_is_rejected_and_valid_measurement_recovers():
    estimator = Full3DIMMEstimator()
    update_at(estimator, [0.0, 0.0, 0.0], 0.05)
    rejected = update_at(estimator, [1e6, 0.0, 0.0], 0.10)
    assert rejected["rejected_samples"] == 1
    assert rejected["fresh"] is False
    accepted = update_at(estimator, [0.1, 0.0, 0.0], 0.15)
    assert accepted["accepted_samples"] == 2
    assert accepted["fresh"] is True


def test_stale_health_and_recovery():
    estimator = Full3DIMMEstimator(FullIMMConfig(stale_timeout_s=0.2))
    estimator.update([0.0, 0.0, 0.0], 0.05, 0.05)
    assert estimator.health(0.3)["stale"] is True
    recovered = update_at(estimator, [0.1, 0.0, 0.0], 0.35)
    assert recovered["fresh"] is True
    assert recovered["stale"] is False


def test_covariance_remains_symmetric_positive_definite_under_noise():
    rng = np.random.default_rng(42)
    estimator = Full3DIMMEstimator()
    for index in range(1, 101):
        timestamp = index * 0.05
        truth = np.array([timestamp, -0.5 * timestamp, 0.2 * timestamp])
        estimator.update(truth + rng.normal(0.0, 0.1, 3), 0.05, timestamp)
        covariance = np.asarray(estimator.estimate()["covariance"])
        assert np.allclose(covariance, covariance.T, atol=1e-8)
        np.linalg.cholesky(covariance)


def test_consistency_contract_and_truth_shape():
    estimator = Full3DIMMEstimator()
    estimator.update([0.0, 0.0, 0.0], 0.05, 0.05)
    with pytest.raises(ValueError):
        estimator.consistency(np.zeros(3))
    report = estimator.consistency(np.zeros(10))
    assert report["schema"] == "aegis.full-3d-imm-consistency.v1"
    assert report["fused_nees"] is not None


def test_model_transitions_and_health_schema():
    estimator = Full3DIMMEstimator()
    for index in range(1, 101):
        timestamp = index * 0.05
        acceleration = np.array([3.0, 0.0, 0.0]) if index > 50 else np.zeros(3)
        estimator.update(0.5 * acceleration * timestamp * timestamp, 0.05, timestamp)
    health = estimator.health(5.0)
    assert health["schema"] == "aegis.full-3d-imm-health.v1"
    assert health["hardware_actuation_authorized"] is False
    assert estimator.estimate()["model_transitions"] >= 0


def test_persistent_nis_inconsistency_reinitializes_bounded_and_recovers():
    estimator = Full3DIMMEstimator(FullIMMConfig(recovery_mode="reset"))
    estimator.update([0.0, 0.0, 0.0], 0.05, 0.05)
    for index in range(3):
        health = update_at(estimator, [10.0, 0.0, 0.0], 0.10 + index * 0.05)
    assert health["recovery_reinitializations"] == 1
    assert np.all(np.isfinite(estimator.estimate()["position_m"]))
    np.linalg.cholesky(np.asarray(estimator.estimate()["covariance"]))
    recovered = update_at(estimator, [10.1, 0.0, 0.0], 0.30)
    assert recovered["fresh"] is True
    assert estimator.estimate()["position_m"][0] > 1.0


def test_covariance_inflation_preserves_mean_and_is_bounded():
    estimator = Full3DIMMEstimator(FullIMMConfig(recovery_mode="covariance_inflation", recovery_covariance_cap=1000.0))
    estimator.update([0.0, 0.0, 0.0], 0.05, 0.05)
    before = estimator.estimate()
    for index in range(12):
        update_at(estimator, [1e6, 0.0, 0.0], 0.10 + index * 0.05)
    after = estimator.estimate()
    assert after["position_m"] == before["position_m"]
    covariance = np.asarray(after["covariance"])
    assert np.max(np.abs(covariance)) <= 1000.0
    assert np.allclose(covariance, covariance.T)
    np.linalg.cholesky(covariance)
    assert estimator.recovery_reinitializations > 0
    assert estimator.health(1.0)["recovery_mode"] == "covariance_inflation"


def test_optional_wind_propagation_changes_position_not_velocity():
    mean = np.zeros(10)
    mean[:6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    covariance = np.eye(10)
    baseline, _ = Full3DIMMEstimator()._propagate(0, mean, covariance, 0.1)
    windy, _ = Full3DIMMEstimator(FullIMMConfig(wind_mps=(1.0, -2.0, 0.5)))._propagate(0, mean, covariance, 0.1)
    assert windy[:3] == pytest.approx(baseline[:3] + np.array([0.1, -0.2, 0.05]))
    assert windy[3:6] == pytest.approx(baseline[3:6])
    with pytest.raises(ValueError):
        FullIMMConfig(wind_mps=(0.0, float("nan"), 0.0))


def test_ct_specific_turn_noise_does_not_change_other_models():
    config = FullIMMConfig(turn_rate_spectral_noise=0.01, ct_turn_rate_spectral_noise=0.1)
    estimator = Full3DIMMEstimator(config)
    cv_covariance = estimator._process_covariance(0.05, 0)
    ct_covariance = estimator._process_covariance(0.05, 2)
    assert cv_covariance[9, 9] == pytest.approx(0.0005)
    assert ct_covariance[9, 9] == pytest.approx(0.005)
    with pytest.raises(ValueError):
        FullIMMConfig(ct_turn_rate_spectral_noise=-0.1)


def test_consistency_reports_block_nees_and_covariance_condition():
    estimator = Full3DIMMEstimator()
    estimator.update([0.0, 0.0, 0.0], 0.05, 0.05)
    report = estimator.consistency(np.zeros(10))
    assert set(report["fused_block_nees"]) == {"position", "velocity", "acceleration", "turn_rate"}
    assert report["covariance_diagnostics"]["condition_number"] > 0.0
    assert report["residual_norms"]["position"] >= 0.0


def test_innovation_floor_preserves_point_estimates_and_excludes_outliers():
    estimator = Full3DIMMEstimator(FullIMMConfig(innovation_variance_floor=True))
    estimator.update([0.0, 0.0, 0.0], 0.05, 0.05)
    before = estimator.estimate()
    covariances = estimator._covariances.copy()
    updated = estimator._apply_innovation_floor(
        np.array([5.0, 0.0, 0.0]),
        [np.zeros(3), np.zeros(3), np.zeros(3)],
        covariances,
        np.ones(3),
    )
    assert estimator.estimate() == before
    assert np.all(np.diag(updated[0]) >= np.diag(covariances[0]) - 1e-9)
    history_count = len(estimator._innovation_history)
    estimator.update([1e9, 0.0, 0.0], 0.05, 0.10)
    assert len(estimator._innovation_history) == history_count
    assert estimator.health(0.1)["innovation_variance_floor_enabled"] is True


def test_reset_position_gate_preserves_valid_state_and_allows_recovery():
    estimator = Full3DIMMEstimator()
    estimator.update([0.0, 0.0, 0.0], 0.05, 0.05)
    for index in range(3):
        update_at(estimator, [1e6, 0.0, 0.0], 0.10 + index * 0.05)
    assert estimator.recovery_position_gate_rejections == 1
    assert estimator.estimate()["position_m"][0] == pytest.approx(0.0, abs=1e-9)
    recovered = update_at(estimator, [0.1, 0.0, 0.0], 0.30)
    assert recovered["fresh"] is True


def test_residual_wind_uses_accepted_samples_and_propagates_covariance():
    from prototypes.forecasting.residual_wind import ResidualWindConfig

    estimator = Full3DIMMEstimator(FullIMMConfig(
        residual_wind_estimation=True,
        residual_wind_config=ResidualWindConfig(window=6, min_samples=3),
    ))
    for index in range(6):
        health = estimator.update([0.1 * index * 0.05, 0.0, 0.0], 0.05, index * 0.05)
    estimate = health["residual_wind_estimate"]
    assert estimate["valid"] is True
    assert estimate["wind_mps"][0] > 0.0
    assert all(value > 0.0 and math.isfinite(value) for value in estimate["covariance_m2ps2"])
    assert health["wind_covariance_m2ps2"] == pytest.approx(estimate["covariance_m2ps2"])
    covariance = estimator._process_covariance(0.05, 0)
    zero_wind_covariance = Full3DIMMEstimator()._process_covariance(0.05, 0)
    assert np.all(np.diag(covariance)[:6] >= np.diag(zero_wind_covariance)[:6])
    assert covariance[0, 0] > zero_wind_covariance[0, 0]
    assert covariance[3, 3] > zero_wind_covariance[3, 3]

    rejected = estimator.update([1e6, 0.0, 0.0], 0.05, 0.30)
    assert rejected["rejected_samples"] == 1
    assert len(estimator._residual_wind._residuals) == 6


def test_residual_wind_stale_health_clears_wind_and_later_valid_measurement_recovers():
    from prototypes.forecasting.residual_wind import ResidualWindConfig

    estimator = Full3DIMMEstimator(FullIMMConfig(
        residual_wind_estimation=True,
        residual_wind_config=ResidualWindConfig(
            window=3, min_samples=2, stale_timeout_s=0.1
        ),
    ))
    for index in range(3):
        estimator.update([0.0, 0.0, 0.0], 0.05, index * 0.05)
    assert estimator.health(0.10)["residual_wind_estimate"]["valid"] is True
    stale = estimator.health(0.25)
    assert stale["wind_mps"] == [0.0, 0.0, 0.0]
    assert stale["wind_covariance_m2ps2"] == [0.0, 0.0, 0.0]
    assert stale["residual_wind_estimate"]["valid"] is False
    recovered = estimator.update([0.01, 0.0, 0.0], 0.15, 0.25)
    assert recovered["fresh"] is True
    assert estimator.estimate()["hardware_actuation_authorized"] is False


def test_persistent_nis_recovery_clears_residual_wind_track_history():
    from prototypes.forecasting.residual_wind import ResidualWindConfig

    estimator = Full3DIMMEstimator(FullIMMConfig(
        residual_wind_estimation=True,
        residual_wind_config=ResidualWindConfig(window=4, min_samples=2),
    ))
    for index in range(4):
        estimator.update([0.0, 0.0, 0.0], 0.05, index * 0.05)
    assert estimator.health(0.15)["residual_wind_estimate"]["valid"] is True
    for index in range(3):
        health = update_at(estimator, [10.0, 0.0, 0.0], 0.20 + index * 0.05)
    assert health["recovery_reinitializations"] == 1
    assert health["residual_wind_estimate"]["valid"] is False
    assert health["residual_wind_estimate"]["reason"] == "insufficient residual history"
    assert health["wind_mps"] == [0.0, 0.0, 0.0]
    assert health["wind_covariance_m2ps2"] == [0.0, 0.0, 0.0]
    assert len(estimator._residual_wind._residuals) == 0


def test_invalid_wind_inputs_fail_closed_and_defaults_remain_unchanged():
    estimator = Full3DIMMEstimator()
    assert estimator.config.recovery_mode == "reset"
    assert estimator.config.innovation_variance_floor is False
    assert estimator.config.residual_wind_estimation is False
    assert estimator.config.wind_mps == (0.0, 0.0, 0.0)
    assert estimator.config.wind_covariance_m2ps2 == (0.0, 0.0, 0.0)
    before = estimator.config
    for wind, covariance in (
        ([math.nan, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ([0.0, 0.0], [0.0, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]),
        ([0.0, 0.0, 0.0], [0.0, math.inf, 0.0]),
    ):
        with pytest.raises(ValueError):
            estimator.set_wind(wind, covariance)
        assert estimator.config == before
    with pytest.raises(ValueError):
        FullIMMConfig(wind_covariance_m2ps2=(0.0, -1.0, 0.0))


def test_rejected_measurement_requires_next_dt_from_actual_state_timestamp():
    estimator = Full3DIMMEstimator()
    update_at(estimator, [0.0, 0.0, 0.0], 0.05)
    update_at(estimator, [1e6, 0.0, 0.0], 0.10)
    before = estimator.estimate()
    invalid = estimator.update([0.1, 0.0, 0.0], 0.05, 0.15)
    assert invalid["invalid_samples"] == 1
    assert "dt must match elapsed time" in invalid["last_error"]
    assert estimator.estimate() == before
    recovered = update_at(estimator, [0.1, 0.0, 0.0], 0.15)
    assert recovered["fresh"] is True
    assert estimator.last_update_timestamp_s == pytest.approx(0.15)


def test_reset_gate_uses_fused_position_not_one_model_position():
    estimator = Full3DIMMEstimator()
    estimator._means[0, :3] = [1000.0, 0.0, 0.0]
    estimator._means[1, :3] = [10.0, 0.0, 0.0]
    estimator._means[2, :3] = [10.0, 0.0, 0.0]
    estimator._probabilities = np.array([0.0, 1.0, 0.0])
    estimator._reinitialize_after_persistent_nis(np.array([10.0, 0.0, 0.0]), 0.1, 99.0)
    assert estimator.recovery_position_gate_rejections == 0
    assert estimator.estimate()["position_m"] == pytest.approx([10.0, 0.0, 0.0])


def test_identical_wind_update_avoids_config_replacement():
    estimator = Full3DIMMEstimator()
    before = estimator.config
    estimator.set_wind((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert estimator.config is before


def estimator_with_kinematics(mode):
    estimator = Full3DIMMEstimator(FullIMMConfig(recovery_kinematics_mode=mode))
    estimator._means[:, 3:6] = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
    estimator._means[:, 6:9] = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]
    estimator._means[:, 9] = [0.01, 0.02, 0.03]
    estimator._probabilities = np.array([0.2, 0.3, 0.5])
    return estimator


def test_preserve_velocity_reset_retains_only_velocity_and_probabilities():
    estimator = estimator_with_kinematics("preserve_velocity")
    velocities = estimator._means[:, 3:6].copy()
    probabilities = estimator._probabilities.copy()
    estimator._reinitialize_after_persistent_nis(np.array([10.0, 20.0, 30.0]), 1.0, 99.0)
    means = estimator._means
    assert means[:, :3] == pytest.approx(np.tile([10.0, 20.0, 30.0], (3, 1)))
    assert means[:, 3:6] == pytest.approx(velocities)
    assert means[:, 6:10] == pytest.approx(np.zeros((3, 4)))
    assert estimator._probabilities == pytest.approx(probabilities)
    covariance = np.asarray(estimator.estimate()["covariance"])
    np.linalg.cholesky(covariance)
    assert estimator.health(1.0)["recovery_kinematics_mode"] == "preserve_velocity"


def test_preserve_all_reset_retains_kinematics_and_default_zero_is_unchanged():
    estimator = estimator_with_kinematics("preserve_all")
    kinematics = estimator._means[:, 3:10].copy()
    probabilities = estimator._probabilities.copy()
    estimator._reinitialize_after_persistent_nis(np.array([10.0, 20.0, 30.0]), 1.0, 99.0)
    assert estimator._means[:, 3:10] == pytest.approx(kinematics)
    assert estimator._probabilities == pytest.approx(probabilities)

    default = estimator_with_kinematics("zero")
    default._reinitialize_after_persistent_nis(np.array([10.0, 20.0, 30.0]), 1.0, 99.0)
    assert default._means[:, 3:10] == pytest.approx(np.zeros((3, 7)))
    assert default._probabilities == pytest.approx([0.7, 0.2, 0.1])


def test_position_only_covariance_reset_preserves_nonposition_blocks():
    estimator = estimator_with_kinematics("zero")
    estimator.config = FullIMMConfig(
        recovery_covariance_mode="position_only",
        recovery_kinematics_mode="zero",
    )
    previous = estimator._covariances.copy()
    estimator._reinitialize_after_persistent_nis(np.array([10.0, 20.0, 30.0]), 1.0, 99.0)
    for model in range(3):
        covariance = estimator._covariances[model]
        assert covariance[:3, :3] == pytest.approx(np.eye(3) * 100.0)
        assert covariance[3:, 3:] == pytest.approx(previous[model, 3:, 3:])
        assert covariance[:3, 3:] == pytest.approx(np.zeros((3, 7)))
        assert covariance[3:, :3] == pytest.approx(np.zeros((7, 3)))
        assert covariance[9, 9] == pytest.approx(previous[model, 9, 9])
        np.linalg.cholesky(covariance)
    assert estimator._means[:, 3:10] == pytest.approx(np.zeros((3, 7)))


def test_measurement_position_covariance_reset_and_full_default():
    estimator = estimator_with_kinematics("zero")
    estimator.config = FullIMMConfig(
        recovery_covariance_mode="measurement_position",
        recovery_kinematics_mode="zero",
        measurement_variance_m2=2.5,
    )
    estimator._reinitialize_after_persistent_nis(np.array([10.0, 20.0, 30.0]), 1.0, 99.0)
    for covariance in estimator._covariances:
        assert covariance[:3, :3] == pytest.approx(np.eye(3) * 2.5)
        assert np.diag(covariance)[3:9] == pytest.approx(np.full(6, 100.0))
        assert covariance[9, 9] == pytest.approx(0.1)
        np.linalg.cholesky(covariance)

    default = estimator_with_kinematics("zero")
    default._reinitialize_after_persistent_nis(np.array([10.0, 20.0, 30.0]), 1.0, 99.0)
    for covariance in default._covariances:
        assert np.diag(covariance)[:9] == pytest.approx(np.full(9, 100.0))
        assert covariance[9, 9] == pytest.approx(0.1)


def test_invalid_configuration_and_prediction_inputs():
    with pytest.raises(ValueError):
        FullIMMConfig(measurement_variance_m2=0.0)
    with pytest.raises(ValueError):
        FullIMMConfig(recovery_mode="invalid")
    with pytest.raises(ValueError):
        FullIMMConfig(recovery_kinematics_mode="invalid")
    with pytest.raises(ValueError):
        FullIMMConfig(recovery_covariance_mode="invalid")
    with pytest.raises(ValueError):
        FullIMMConfig(recovery_covariance_scale=0.0)
    with pytest.raises(ValueError):
        FullIMMConfig(innovation_scale=0.0)
    with pytest.raises(ValueError):
        FullIMMConfig(innovation_window=0)
    with pytest.raises(ValueError):
        FullIMMConfig(recovery_max_position_step_m=0.0)
    estimator = Full3DIMMEstimator()
    with pytest.raises(ValueError):
        estimator.predict(-1.0)
    with pytest.raises(ValueError):
        estimator.predict(1.0, step_s=0.0)
