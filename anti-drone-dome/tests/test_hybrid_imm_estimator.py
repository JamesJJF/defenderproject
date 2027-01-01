"""Unit tests for ml.hybrid_imm_estimator.HybridIMMEstimator."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ml.hybrid_imm_estimator import HybridIMMEstimator
from ml.singer_track_estimator import SingerTrackEstimator


def _cv_samples(n=80, dt=0.05, speed=(12.0, -4.0, 0.5), start=(50.0, 20.0, 30.0)):
    out = []
    for k in range(n):
        t = k * dt
        out.append((t, np.array(start) + np.array(speed) * t))
    return out


def test_config_refuses_bad_transition_matrix():
    with pytest.raises(ValueError):
        HybridIMMEstimator(meas_std=2.0, transition_matrix=[[0.5, 0.5, 0.0], [0.2, 0.2, 0.2], [0.1, 0.2, 0.7]])
    with pytest.raises(ValueError):
        HybridIMMEstimator(meas_std=2.0, transition_matrix=[[1.1, -0.1, 0.0], [0.1, 0.8, 0.1], [0.1, 0.2, 0.7]])
    bad = [[0.9, 0.1, 0.0], [0.1, 0.8, 0.1], [0.1, float("nan"), 0.9]]
    with pytest.raises(ValueError):
        HybridIMMEstimator(meas_std=2.0, transition_matrix=bad)
    with pytest.raises(ValueError):
        HybridIMMEstimator(meas_std=2.0, transition_matrix=[[0.9, 0.1], [0.1, 0.9]])


def test_config_refuses_nonfinite_or_nonpositive_params():
    for ms in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            HybridIMMEstimator(meas_std=ms)
    with pytest.raises(ValueError):
        HybridIMMEstimator(meas_std=2.0, process_noise=0.0)
    with pytest.raises(ValueError):
        HybridIMMEstimator(meas_std=2.0, beta=-3.0)
    with pytest.raises(ValueError):
        HybridIMMEstimator(meas_std=2.0, min_mode_probability=0.5)
    with pytest.raises(ValueError):
        HybridIMMEstimator(meas_std=2.0, initial_mode_probabilities=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        HybridIMMEstimator(meas_std=2.0, betas=(4.0, float("inf"), 1.0))


def test_initial_state_contract_and_schema():
    est = HybridIMMEstimator(meas_std=2.0)
    st = est.state()
    assert st["schema"] == "aegis.hybrid_imm_state.v1"
    assert st["evidence_status"] == "design-placeholder"
    assert st["position_std_m"] is None
    assert st["track_age_s"] is None
    assert math.isclose(sum(st["mode_probabilities"]), 1.0, abs_tol=1e-12)
    singer_keys = set(SingerTrackEstimator(meas_std=2.0).state().keys())
    assert singer_keys.issubset(set(st.keys()))


def test_nonfinite_and_nonmonotonic_updates_rejected_without_state_change():
    est = HybridIMMEstimator(meas_std=2.0)
    for t, pos in _cv_samples(5, dt=0.1):
        est.update(pos, t)
    before = est.state()
    count_before = est.measurement_count
    for bad_pos, bad_t in [
        (np.array([1.0, 2.0, 3.0]), float("nan")),
        (np.array([1.0, 2.0, 3.0]), float("inf")),
        (np.array([1.0, float("nan"), 3.0]), before["measurement_time_s"] + 0.1),
        (np.array([1.0, 2.0]), before["measurement_time_s"] + 0.1),
        (np.array([1.0, 2.0, 3.0]), before["measurement_time_s"]),  # duplicate
        (np.array([1.0, 2.0, 3.0]), before["measurement_time_s"] - 0.05),  # out of order
        (np.array([1.0, 2.0, 3.0]), -0.5),  # negative
    ]:
        with pytest.raises(ValueError):
            est.update(bad_pos, bad_t)
    after = est.state()
    assert est.measurement_count == count_before
    assert np.allclose(after["position_estimate"], before["position_estimate"])
    assert after["mode_probabilities"] == pytest.approx(before["mode_probabilities"])


def test_covariance_symmetric_pd_and_probabilities_valid_over_300_updates():
    rng = np.random.default_rng(12345)
    est = HybridIMMEstimator(meas_std=2.5)
    t = 0.0
    pos = np.array([100.0, 0.0, 40.0])
    vel = np.array([15.0, 4.0, -1.0])
    for k in range(300):
        dt = float(rng.uniform(0.01, 0.15))
        t += dt
        if k > 120:
            vel += np.array([0.0, 35.0 * math.sin(0.6 * t), 12.0 * math.cos(0.4 * t)]) * dt
        pos = pos + vel * dt
        est.update(pos + rng.normal(0.0, 2.5, size=3), t)
        st = est.state()
        cov = np.array(st["covariance"])
        assert np.all(np.isfinite(cov))
        assert np.allclose(cov, cov.T, atol=1e-10)
        assert np.min(np.linalg.eigvalsh(cov)) > 0.0
        mp = st["mode_probabilities"]
        assert math.isclose(sum(mp), 1.0, abs_tol=1e-12)
        assert all(0.0 < p <= 1.0 for p in mp)
        assert math.isfinite(st["position_std_m"]) and st["position_std_m"] > 0.0


def test_cv_trajectory_selects_cv_like_mode_and_low_rmse():
    est = HybridIMMEstimator(meas_std=1.5)
    rng = np.random.default_rng(7)
    errs = []
    for t, pos in _cv_samples(100, dt=0.05):
        est.update(pos + rng.normal(0.0, 1.5, size=3), t)
        st = est.state()
        if t > 2.5:
            errs.append(np.linalg.norm(np.array(st["position_estimate"]) - pos))
    st = est.state()
    assert st["mode_probabilities"][0] > 0.6
    assert float(np.mean(errs)) < 2.0


def test_agile_maneuver_increases_non_cv_mode_probability():
    est = HybridIMMEstimator(meas_std=1.5)
    rng = np.random.default_rng(11)
    pos = np.array([100.0, 0.0, 40.0])
    vel = np.array([20.0, 0.0, 0.0])
    for k in range(60):  # 3 s straight
        t = k * 0.05
        pos = pos + vel * 0.05
        est.update(pos + rng.normal(0.0, 1.5, size=3), t)
    cv_before = est.mode_probabilities[0]
    peak_non_cv = 0.0
    for k in range(60, 140):  # strong lateral weave
        t = k * 0.05
        acc = np.array([0.0, 38.0 * math.sin(2.2 * (t - 3.0)), 0.0])
        vel = vel + acc * 0.05
        pos = pos + vel * 0.05
        est.update(pos + rng.normal(0.0, 1.5, size=3), t)
        peak_non_cv = max(peak_non_cv, 1.0 - est.mode_probabilities[0])
    assert cv_before > 0.6
    assert peak_non_cv > 0.5


def test_log_likelihood_determinant_term_penalizes_diffuse_model():
    # Construct two models with identical mean (zero innovation d^2) but very
    # different predicted position variance; the tighter model must gain share.
    est = HybridIMMEstimator(meas_std=0.5, initial_mode_probabilities=(0.3, 0.3, 0.4))
    est._initialized = True
    est._last_t = 0.0
    est._count = 1
    est._x[:] = 0.0
    est._P[:] = 0.0
    for j, pos_var in enumerate((0.05, 0.2, 50.0)):
        for axis in range(3):
            idx = (axis, axis + 3, axis + 6)
            est._P[j][np.ix_(idx, idx)] = np.diag([pos_var, 1.0, 1.0])
    est._mu[:] = [0.3, 0.3, 0.4]
    # Make transition F near identity by using tiny dt so diffusion difference dominates.
    est.update(np.zeros(3), 1e-4)
    probs = est.mode_probabilities
    # With d^2 ~ 0, model 2 (largest S determinant) must lose share relative to its prior 0.4.
    assert probs[2] < 0.4


def test_ill_conditioned_covariance_handled_without_pinv():
    est = HybridIMMEstimator(meas_std=1e-3, initial_velocity_std=1e-6, initial_acceleration_std=1e-6)
    errs = []
    for t, pos in _cv_samples(60, dt=0.02, speed=(10.0, 2.0, 0.0)):
        est.update(pos, t)
    st = est.state()
    cov = np.array(st["covariance"])
    assert np.all(np.isfinite(cov))
    assert np.min(np.linalg.eigvalsh(cov)) > 0.0
    est_pos = np.array(st["position_estimate"])
    expected = np.array([50.0 + 10.0 * 1.18, 20.0 + 2.0 * 1.18, 30.0])
    assert np.linalg.norm(est_pos - expected) < 1e-6


def test_projection_to_future_time_advances_position_and_grows_uncertainty():
    est = HybridIMMEstimator(meas_std=1.0)
    for t, pos in _cv_samples(40, dt=0.05, speed=(20.0, 0.0, 0.0)):
        est.update(pos, t)
    t_last = est.last_measurement_time_s
    st0 = est.state()
    st1 = est.state(t_last + 0.5)
    assert st1["track_age_s"] == pytest.approx(0.5)
    assert st1["position_estimate"][0] > st0["position_estimate"][0] + 5.0
    assert st1["position_std_m"] >= st0["position_std_m"]
    with pytest.raises(ValueError):
        est.state(float("nan"))


def test_dropout_coast_then_reacquisition_stays_finite():
    est = HybridIMMEstimator(meas_std=2.0)
    t, pos = 0.0, np.array([60.0, 10.0, 30.0])
    for k in range(20):
        t += 0.05
        pos = pos + np.array([18.0, 0.0, 0.0]) * 0.05
        est.update(pos, t)
    t += 2.0  # 2 s sensor dropout coast
    est.update(pos + np.array([18.0, 0.0, 0.0]) * 2.0, t)
    st = est.state()
    assert st["measurement_count"] == 21
    assert np.all(np.isfinite(st["position_estimate"]))
    assert st["position_std_m"] > 0.0 and math.isfinite(st["position_std_m"])


def test_custom_markov_matrix_and_betas_accepted():
    est = HybridIMMEstimator(
        meas_std=1.0,
        betas=(30.0, 4.0, 1.2),
        transition_matrix=((0.8, 0.2, 0.0), (0.1, 0.8, 0.1), (0.0, 0.2, 0.8)),
        process_noise_scales=(0.01, 1.0, 5.0),
    )
    for t, pos in _cv_samples(20, dt=0.1):
        est.update(pos, t)
    assert est.measurement_count == 20
