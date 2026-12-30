from __future__ import annotations

import numpy as np
import pytest

from ml.environment import InterceptionEnv
from ml.kalman_track_estimator import KalmanTrackEstimator
from ml.track_estimator import TimestampedTrackEstimator


def test_kalman_estimator_converges_on_constant_velocity():
    estimator = KalmanTrackEstimator(dt=0.05, meas_std=0.1)
    for index in range(30):
        estimator.update((index * 0.05, 0.0, 0.0), index * 0.05)
    state = estimator.state()
    assert state["velocity"][0] == pytest.approx(1.0, abs=0.15)
    assert state["acceleration"][0] == pytest.approx(0.0, abs=1.0)


def test_linear_velocity_uses_measurement_timestamps():
    estimator = TimestampedTrackEstimator()
    for timestamp, position in ((0.0, (0, 0, 0)), (1.0, (1, 0, 0)), (2.0, (2, 0, 0))):
        estimator.update(position, timestamp)
    state = estimator.state(2.0)
    assert state["velocity"] == pytest.approx((1.0, 0.0, 0.0))
    assert state["acceleration"] == pytest.approx((0.0, 0.0, 0.0))


def test_quadratic_acceleration_is_evaluated_at_latest_capture():
    estimator = TimestampedTrackEstimator()
    for timestamp in range(4):
        estimator.update((0.5 * timestamp**2, 0.0, 0.0), float(timestamp))
    state = estimator.state(3.0)
    assert state["velocity"] == pytest.approx((3.0, 0.0, 0.0), abs=1e-9)
    assert state["acceleration"] == pytest.approx((1.0, 0.0, 0.0), abs=1e-9)


def test_coast_projection_does_not_consume_or_mutate_measurements():
    estimator = TimestampedTrackEstimator()
    for timestamp, position in ((0.0, (0, 0, 0)), (1.0, (1, 0, 0)), (2.0, (2, 0, 0))):
        estimator.update(position, timestamp)
    count = estimator.measurement_count
    coast = estimator.state(3.0)
    assert coast["position_estimate"] == pytest.approx((3.0, 0.0, 0.0))
    assert coast["velocity"] == pytest.approx((1.0, 0.0, 0.0))
    assert coast["track_age_s"] == 1.0
    assert estimator.measurement_count == count
    assert estimator.state(3.0) == coast


def test_invalid_stale_and_nonfinite_updates_preserve_state():
    estimator = TimestampedTrackEstimator()
    estimator.update((0, 0, 0), 1.0)
    estimator.update((1, 0, 0), 2.0)
    before = estimator.state()
    for position, timestamp in (((np.nan, 0, 0), 3.0), ((np.inf, 0, 0), 3.0), ((2, 0, 0), 2.0), ((2, 0, 0), np.inf)):
        with pytest.raises(ValueError):
            estimator.update(position, timestamp)
        assert estimator.state() == before


def test_history_and_output_bounds_are_enforced():
    estimator = TimestampedTrackEstimator(history=20, max_speed_mps=200.0, max_acceleration_mps2=20.0)
    for index in range(25):
        estimator.update((index**3, 0.0, 0.0), float(index))
    assert estimator.measurement_count == 20
    state = estimator.state()
    assert np.linalg.norm(state["velocity"]) <= 200.0
    assert np.linalg.norm(state["acceleration"]) <= 20.0
    estimator.update((0.0, 0.0, 0.0), 25.0)
    recovered = estimator.state()
    assert np.all(np.isfinite(recovered["velocity"]))
    assert np.all(np.isfinite(recovered["acceleration"]))


def _environment() -> InterceptionEnv:
    return InterceptionEnv(
        pattern="direct",
        intruder_type="consumer_quad",
        domain_randomization=False,
        observation_version="v2",
    )


def test_gym_controller_cannot_read_truth_velocity():
    env = _environment()
    env.reset(seed=20261229)
    env.environment["radar_noise_std_m"] = 1_000_000.0
    truth = np.array([1.25, -2.5, 0.75], dtype=np.float32)
    env.intruder_velocity = truth.copy()
    env._observation()
    track = env.controller_state()["track"]
    assert track["velocity"] != tuple(truth)
    assert np.all(np.isfinite(track["velocity"]))


def test_gym_controller_cannot_read_truth_acceleration():
    env = _environment()
    env.reset(seed=20261230)
    env.evasion_mps = 5.0
    previous = env.intruder_velocity.copy()
    env.step(np.zeros(3, dtype=np.float32))
    actual_acceleration = (env.intruder_velocity - previous) / env.dt
    assert np.linalg.norm(actual_acceleration) > 0.0
    track = env.controller_state()["track"]
    assert not np.allclose(track["acceleration"], actual_acceleration)


def test_gym_latency_and_controller_reads_preserve_freshness_and_count():
    env = _environment()
    env.reset(seed=7)
    env.sensor_latency_s = 0.10
    initial_count = env._track_estimator.measurement_count
    env.step(np.zeros(3, dtype=np.float32))
    first = env.controller_state()["track"]
    assert first["measurement_time_s"] == 0.0
    assert first["projected_to_time_s"] == pytest.approx(0.05)
    assert first["track_age_s"] == pytest.approx(0.05)
    assert env._track_estimator.measurement_count == initial_count
    second = env.controller_state()["track"]
    assert second == first
    assert env._track_estimator.measurement_count == initial_count
    env.step(np.zeros(3, dtype=np.float32))
    env.step(np.zeros(3, dtype=np.float32))
    newer = env.controller_state()["track"]
    assert newer["measurement_time_s"] == pytest.approx(0.05)
    assert env._track_estimator.measurement_count == initial_count + 1
    assert env.controller_state()["track"] == newer
    assert env._track_estimator.measurement_count == initial_count + 1


def test_gym_dropout_coasts_and_recovers_on_next_measurement():
    env = _environment()
    env.reset(seed=11)
    initial_count = env._track_estimator.measurement_count
    env.environment["sensor_dropout_probability"] = 1.0
    env.step(np.zeros(3, dtype=np.float32))
    dropped = env.controller_state()["track"]
    assert not dropped["detected"]
    assert dropped["track_age_s"] > 0.0
    assert env._track_estimator.measurement_count == initial_count
    env.environment["sensor_dropout_probability"] = 0.0
    env.step(np.zeros(3, dtype=np.float32))
    recovered = env.controller_state()["track"]
    assert recovered["detected"]
    assert recovered["track_age_s"] == 0.0
    assert np.all(np.isfinite(recovered["velocity"]))
    assert np.all(np.isfinite(recovered["acceleration"]))
    assert env._track_estimator.measurement_count == initial_count + 1
