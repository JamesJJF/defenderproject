from pathlib import Path

import numpy as np
import pytest

from prototypes.estimator_utils import GuardedEkfUpdater, SlidingZUPT


def test_guarded_update_accepts_finite_measurement_and_preserves_inputs():
    updater = GuardedEkfUpdater(1, 1)
    x = np.array([0.0])
    P = np.array([[1.0]])
    z = np.array([1.0])
    H = np.array([[1.0]])
    R = np.array([[0.01]])
    originals = tuple(value.copy() for value in (x, P, z, H, R))
    result = updater.update(x, P, z, H, R)
    assert result.accepted
    assert result.x[0] > 0.99
    assert result.P[0, 0] < 0.01
    assert np.isfinite(result.nis)
    for value, original in zip((x, P, z, H, R), originals):
        np.testing.assert_array_equal(value, original)


def test_guarded_update_rejects_nis_outlier_without_mutation():
    updater = GuardedEkfUpdater(1, 1)
    x = np.array([0.0])
    P = np.array([[0.01]])
    original_x = x.copy()
    original_P = P.copy()
    result = updater.update(x, P, np.array([100.0]), np.array([[1.0]]), np.array([[0.01]]))
    assert not result.accepted
    assert result.reason == "NIS gate rejected measurement"
    np.testing.assert_array_equal(result.x, original_x)
    np.testing.assert_array_equal(result.P, original_P)


def test_guarded_update_rejects_non_pd_innovation_and_recovers():
    updater = GuardedEkfUpdater(1, 1)
    rejected = updater.update(
        np.array([0.0]), np.array([[0.0]]), np.array([0.0]),
        np.array([[1.0]]), np.array([[0.0]]),
    )
    assert not rejected.accepted
    assert rejected.reason == "innovation covariance is not positive definite"
    recovered = updater.update(
        np.array([0.0]), np.array([[1.0]]), np.array([1.0]),
        np.array([[1.0]]), np.array([[0.01]]),
    )
    assert recovered.accepted
    np.linalg.cholesky(recovered.P)


@pytest.mark.parametrize("bad_index", range(5))
def test_guarded_update_rejects_nan_and_inf_without_mutation(bad_index):
    updater = GuardedEkfUpdater(1, 1)
    values = [np.array([0.0]), np.array([[1.0]]), np.array([1.0]), np.array([[1.0]]), np.array([[0.01]])]
    values[bad_index] = values[bad_index] * np.nan
    originals = tuple(value.copy() for value in values[:2])
    result = updater.update(*values)
    assert not result.accepted
    assert result.reason == "non-finite input"
    for value, original in zip((result.x, result.P), originals):
        np.testing.assert_array_equal(value, original)


def test_guarded_update_rejects_nonfinite_posterior_covariance():
    updater = GuardedEkfUpdater(1, 1)
    result = updater.update(
        np.array([0.0]), np.array([[1.0]]), np.array([0.0]),
        np.array([[1.0]]), np.array([[-1.0]]),
    )
    assert not result.accepted
    assert result.reason == "innovation covariance is not positive definite"


def test_guarded_update_random_spd_cases_remain_symmetric_and_pd():
    updater = GuardedEkfUpdater(2, 1)
    rng = np.random.default_rng(42)
    H = np.array([[1.0, 0.0]])
    R = np.array([[0.01]])
    for _ in range(100):
        A = rng.normal(size=(2, 2))
        P = A @ A.T + np.eye(2)
        x = rng.normal(size=2)
        z = H @ x + rng.normal(scale=0.01)
        result = updater.update(x, P, z, H, R)
        assert result.accepted
        np.testing.assert_allclose(result.P, result.P.T, atol=1e-12, rtol=0.0)
        np.linalg.cholesky(result.P)


def test_guarded_update_validates_shapes_and_confidence():
    updater = GuardedEkfUpdater(1, 1)
    with pytest.raises(ValueError):
        updater.update(np.zeros(2), np.eye(1), np.zeros(1), np.eye(1), np.eye(1))
    with pytest.raises(ValueError):
        updater.update(np.zeros(1), np.eye(1), np.zeros(1), np.eye(1), np.eye(1), confidence=1.0)
    with pytest.raises(ValueError):
        GuardedEkfUpdater(0, 1)


def feed(zupt, start, count, *, gyro=0.0, accel=0.0, dt=0.1):
    result = False
    for index in range(count):
        result = zupt.update(start + index * dt, (gyro, gyro, gyro), (accel, accel, accel))
    return result


def test_zupt_requires_more_than_one_sample_and_fresh_window():
    zupt = SlidingZUPT()
    assert not zupt.update(0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert not feed(zupt, 0.1, 8)
    assert feed(zupt, 0.9, 2)
    assert zupt.active
    assert zupt.sample_count == 11


def test_zupt_hysteresis_retains_and_exits_correctly():
    zupt = SlidingZUPT()
    feed(zupt, 0.0, 10)
    assert zupt.active
    assert zupt.update(1.0, (0.02, 0.02, 0.02), (0.02, 0.02, 0.02))
    assert zupt.last_reason == "hysteresis retained"
    assert not zupt.update(1.1, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0))
    assert zupt.last_reason == "motion variance exceeded exit threshold"


def test_zupt_nan_clears_history_and_recovery_rebuilds_evidence():
    zupt = SlidingZUPT()
    feed(zupt, 0.0, 10)
    assert zupt.active
    assert not zupt.update(1.0, (np.nan, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert zupt.sample_count == 0
    assert not zupt.update(1.1, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert feed(zupt, 1.2, 9)
    assert zupt.active


def test_zupt_nonmonotonic_time_clears_and_recovers():
    zupt = SlidingZUPT()
    feed(zupt, 1.0, 10)
    assert zupt.active
    assert not zupt.update(0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert zupt.last_reason == "non-monotonic timestamp; evidence cleared"
    assert feed(zupt, 2.0, 10)
    assert zupt.active


def test_zupt_stale_samples_cannot_establish_stationarity():
    zupt = SlidingZUPT()
    feed(zupt, 0.0, 10)
    assert zupt.active
    assert not zupt.update(10.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert zupt.sample_count == 1
    assert zupt.last_reason == "insufficient fresh evidence"


def test_zupt_duplicate_timestamps_do_not_create_fake_freshness():
    zupt = SlidingZUPT()
    for _ in range(20):
        assert not zupt.update(1.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def test_zupt_inputs_are_copied_not_mutated():
    zupt = SlidingZUPT()
    gyro = np.array([0.0, 0.0, 0.0])
    accel = np.array([0.0, 0.0, 0.0])
    zupt.update(0.0, gyro, accel)
    gyro[0] = 10.0
    accel[0] = -10.0
    stored_gyro, stored_accel = zupt.samples[0][1], zupt.samples[0][2]
    np.testing.assert_array_equal(stored_gyro, np.zeros(3))
    np.testing.assert_array_equal(stored_accel, np.zeros(3))


def test_zupt_config_validation():
    with pytest.raises(ValueError):
        SlidingZUPT(window_s=0.0)
    with pytest.raises(ValueError):
        SlidingZUPT(min_samples=0)
    with pytest.raises(ValueError):
        SlidingZUPT(enter_variance=-1.0)
    with pytest.raises(ValueError):
        SlidingZUPT(enter_variance=0.1, exit_variance=0.01)


def test_no_production_controller_imports():
    for name in ("covariance.py", "zupt.py"):
        source = (Path(__file__).parents[1] / "prototypes" / "estimator_utils" / name).read_text(encoding="utf-8")
        forbidden = ("from comms", "from integration", "from hardware", "from guidance")
        assert not any(line.startswith(forbidden) for line in source.splitlines())
