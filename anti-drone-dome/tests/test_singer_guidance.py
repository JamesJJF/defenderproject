"""Tests for Singer variable-dt track estimation and coasting guidance behavior."""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import MAX_ACCEL
from guidance.intercept import PurePursuitGuidance
from ml.environment import InterceptionEnv
from ml.singer_track_estimator import SingerTrackEstimator, singer_accel_displacement


def test_singer_estimator_tracks_constant_velocity_across_dropout_gaps():
    est = SingerTrackEstimator(meas_std=0.05, process_noise=1800.0)
    # Capture timestamps with a 0.25 s dropout gap after 0.05 s; velocity is 20 m/s.
    times = [0.0, 0.05, 0.30, 0.35, 0.40]
    for t in times:
        est.update((20.0 * t, 0.0, 0.0), t)
    st = est.state(0.45)
    assert st["position_estimate"][0] == pytest.approx(9.0, abs=0.5)
    assert st["velocity"][0] == pytest.approx(20.0, abs=1.5)
    assert st["track_age_s"] == pytest.approx(0.05)


def test_singer_estimator_coast_is_non_mutating_and_finite():
    est = SingerTrackEstimator(meas_std=2.0)
    for i in range(10):
        est.update((10.0 * i * 0.05, 3.0, 0.0), i * 0.05)
    before = est.state(0.45)
    again = est.state(0.45)
    later = est.state(0.9)
    assert before == again
    assert est.measurement_count == 10
    assert later["track_age_s"] == pytest.approx(0.45)
    assert later["position_std_m"] > before["position_std_m"]
    assert all(math.isfinite(v) for v in later["position_estimate"])


def test_singer_estimator_rejects_invalid_and_stale_measurements_without_mutation():
    est = SingerTrackEstimator(meas_std=1.0)
    est.update((0.0, 0.0, 0.0), 0.1)
    est.update((1.0, 0.0, 0.0), 0.2)
    snapshot = est.state(0.3)
    for bad_pos, bad_t in (((float("nan"), 0, 0), 0.3), ((0, 0, 0), 0.2), ((0, 0, 0), -0.1)):
        with pytest.raises(ValueError):
            est.update(bad_pos, bad_t)
    assert est.state(0.3) == snapshot


def test_singer_displacement_integral_limits():
    # Small horizon behaves like 0.5*T^2; long horizon grows linearly (T/beta).
    sa_small = singer_accel_displacement(1e-3, beta=4.0)
    assert sa_small == pytest.approx(0.5 * 1e-6, rel=1e-2)
    sa_long = singer_accel_displacement(50.0, beta=4.0)
    assert sa_long == pytest.approx(50.0 / 4.0 - 1.0 / 16.0, rel=1e-9)
    slope = (singer_accel_displacement(100.0, beta=4.0) - sa_long) / 50.0
    assert slope == pytest.approx(1.0 / 4.0, rel=1e-6)


def test_guidance_coasts_only_when_coasting_flag_explicitly_set():
    guidance = PurePursuitGuidance(terminal_law="pd", own_acc_gain=1.0)
    interceptor = {"position": (0.0, 0.0, 5.0), "velocity": (10.0, 0.0, 0.0), "acceleration": (5.0, 0.0, 0.0)}
    track = {
        "detected": False,
        "coasting": True,
        "position_estimate": (80.0, 20.0, 10.0),
        "velocity": (20.0, 5.0, 0.0),
        "acceleration": (0.0, 2.0, 0.0),
        "track_age_s": 0.2,
        "confidence": 0.35,
    }
    sp = guidance.compute_guidance(interceptor, track)
    assert sp.accel is not None and not sp.is_empty
    assert float(np.linalg.norm(np.asarray(sp.accel))) <= MAX_ACCEL + 1e-6

    no_coast = dict(track, coasting=False)
    assert guidance.compute_guidance(interceptor, no_coast).is_empty
    bare = guidance.compute_guidance(interceptor, {"detected": False})
    assert bare.is_empty


def test_default_env_controller_state_projects_track_and_preserves_raw_sensor_field():
    env = InterceptionEnv(
        pattern="direct", intruder_type="shahed136", domain_randomization=True, observation_version="v2"
    )
    env.reset(seed=123)
    for _ in range(30):
        env.step(np.zeros(3, dtype=np.float32))
    state = env.controller_state()
    track = state["track"]
    assert "position_estimate" in track and "velocity" in track
    assert state["interceptor"]["acceleration"] == tuple(float(x) for x in env._own_acceleration)
    # Controller state must never leak intruder truth velocity or acceleration.
    assert track["velocity"] != tuple(env.intruder_velocity)


def test_singer_param_validation_and_bounded_unit_cache():
    from ml.singer_track_estimator import _singer_unit_cached, singer_f_and_unit_q
    for kw in ({"beta": 0.0}, {"beta": -2.0}, {"process_noise": 0.0}, {"max_speed_mps": 0.0}, {"max_acceleration_mps2": -1.0}):
        with pytest.raises(ValueError):
            SingerTrackEstimator(meas_std=1.0, **kw)
    _singer_unit_cached.cache_clear()
    for k in range(3000):
        singer_f_and_unit_q(0.01 + k * 0.0000013, 4.0)
    assert _singer_unit_cached.cache_info().currsize <= 512


def test_guidance_own_acc_gain_bounds_validated():
    for bad in (-1.0, 3.0, float("nan")):
        with pytest.raises(ValueError):
            PurePursuitGuidance(own_acc_gain=bad)
    for ok in (0.0, 1.0, 2.0):
        PurePursuitGuidance(own_acc_gain=ok)
