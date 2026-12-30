"""Kalman alternative to the polynomial timestamped measurement estimator."""

from __future__ import annotations

from ml.track_estimator import TimestampedTrackEstimator
from sensors.radar import KalmanTracker


class KalmanTrackEstimator(TimestampedTrackEstimator):
    """Use the existing constant-acceleration Kalman tracker on measured positions."""

    def __init__(self, *, dt: float, meas_std: float, **options) -> None:
        super().__init__(**options)
        self._dt = float(dt)
        self._meas_std = float(meas_std)
        self._tracker = None

    def _refit(self) -> None:
        if self._tracker is None:
            self._tracker = KalmanTracker(
                self._measurements[-1][1],
                self._meas_std,
                dt=self._dt,
            )
        else:
            self._tracker.step(self._measurements[-1][1])
        self._position = self._tracker.x[:3].copy()
        self._velocity = self._bounded(self._tracker.x[3:6], self._max_speed)
        self._acceleration = self._bounded(self._tracker.x[6:9], self._max_acceleration)
