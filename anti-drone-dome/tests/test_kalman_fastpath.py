import numpy as np

from sensors.radar import KalmanTracker


def legacy_step(tracker, meas):
    """The pre-specialization update, retained here as an independent oracle."""
    tracker.x = tracker.F @ tracker.x
    tracker.P = tracker.F @ tracker.P @ tracker.F.T + tracker.Q
    if meas is None:
        return
    meas = np.asarray(meas, dtype=float)
    y = meas - tracker.H @ tracker.x
    S = tracker.H @ tracker.P @ tracker.H.T + tracker.R
    K = tracker.P @ tracker.H.T @ np.linalg.inv(S)
    tracker.x += K @ y
    residual_projection = np.eye(9) - K @ tracker.H
    tracker.P = (
        residual_projection @ tracker.P @ residual_projection.T
        + K @ tracker.R @ K.T
    )
    tracker.P = 0.5 * (tracker.P + tracker.P.T)


def test_specialized_measurement_update_matches_general_matrix_form():
    fast = KalmanTracker(np.array([100.0, 50.0, 80.0]), meas_std=3.0)
    reference = KalmanTracker(np.array([100.0, 50.0, 80.0]), meas_std=3.0)
    rng = np.random.default_rng(17)
    for index in range(200):
        measurement = None if index % 7 == 0 else np.array([101.0, 50.5, 80.2]) + rng.normal(0.0, 0.2, 3)
        fast.step(measurement)
        legacy_step(reference, measurement)
        np.testing.assert_allclose(fast.x, reference.x, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(fast.P, reference.P, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(fast.P, fast.P.T, atol=1e-12)
        assert np.all(np.isfinite(fast.x))
        assert np.all(np.isfinite(fast.P))
