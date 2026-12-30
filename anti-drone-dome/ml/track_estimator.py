"""Timestamp-consistent velocity and acceleration from position measurements only."""

from __future__ import annotations

from collections import deque
import math

import numpy as np


class TimestampedTrackEstimator:
    """Fit bounded motion estimates to a short history of measured positions.

    Every update must use the sensor's capture clock. Velocity is evaluated at the
    latest capture time, and coasting projects that estimate without consuming a
    duplicate measurement or changing the stored history.
    """

    def __init__(self, *, history: int = 20, max_speed_mps: float = 200.0, max_acceleration_mps2: float = 20.0):
        if isinstance(history, bool) or not isinstance(history, int) or history < 3:
            raise ValueError("history must be an integer of at least three")
        for label, value in (("max_speed_mps", max_speed_mps), ("max_acceleration_mps2", max_acceleration_mps2)):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{label} must be positive and finite")
        self._measurements = deque(maxlen=history)
        self._max_speed = float(max_speed_mps)
        self._max_acceleration = float(max_acceleration_mps2)
        self._position = np.zeros(3, dtype=float)
        self._velocity = np.zeros(3, dtype=float)
        self._acceleration = np.zeros(3, dtype=float)

    @staticmethod
    def _bounded(values: np.ndarray, limit: float) -> np.ndarray:
        magnitude = float(np.linalg.norm(values))
        if magnitude > limit:
            return values * (limit / magnitude)
        return values

    @property
    def measurement_count(self) -> int:
        return len(self._measurements)

    @property
    def last_measurement_time_s(self) -> float | None:
        return self._measurements[-1][0] if self._measurements else None

    def update(self, position, timestamp_s: float) -> None:
        """Consume one new measurement; reject invalid input without mutation."""
        timestamp_s = float(timestamp_s)
        position = np.asarray(position, dtype=float)
        if not math.isfinite(timestamp_s) or timestamp_s < 0.0:
            raise ValueError("timestamp_s must be finite and non-negative")
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("position must contain three finite values")
        if self._measurements and timestamp_s <= self._measurements[-1][0]:
            raise ValueError("measurement timestamps must strictly increase")
        self._measurements.append((timestamp_s, position.copy()))
        self._refit()

    def _refit(self) -> None:
        count = len(self._measurements)
        self._position = self._measurements[-1][1].copy()
        if count == 1:
            self._velocity = np.zeros(3, dtype=float)
            self._acceleration = np.zeros(3, dtype=float)
            return
        if count == 2:
            first_time, first_position = self._measurements[0]
            last_time, last_position = self._measurements[1]
            self._velocity = (last_position - first_position) / (last_time - first_time)
            self._acceleration = np.zeros(3, dtype=float)
        else:
            times = np.asarray([item[0] for item in self._measurements], dtype=float)
            positions = np.asarray([item[1] for item in self._measurements], dtype=float)
            centered = times - times.mean()
            design = np.column_stack((np.ones(count), centered, centered * centered))
            coefficients = np.linalg.solve(design.T @ design, design.T @ positions)
            latest = times[-1] - times.mean()
            self._velocity = coefficients[1] + 2.0 * coefficients[2] * latest
            self._acceleration = 2.0 * coefficients[2]
        self._velocity = self._bounded(self._velocity, self._max_speed)
        self._acceleration = self._bounded(self._acceleration, self._max_acceleration)

    def state(self, timestamp_s: float | None = None) -> dict:
        """Return the current estimate or a non-mutating coast projection."""
        if timestamp_s is None:
            timestamp_s = self._measurements[-1][0] if self._measurements else 0.0
        timestamp_s = float(timestamp_s)
        if not math.isfinite(timestamp_s) or timestamp_s < 0.0:
            raise ValueError("timestamp_s must be finite and non-negative")
        if not self._measurements:
            return {
                "position_estimate": (0.0, 0.0, 0.0),
                "velocity": (0.0, 0.0, 0.0),
                "acceleration": (0.0, 0.0, 0.0),
                "measurement_time_s": None,
                "projected_to_time_s": timestamp_s,
                "track_age_s": None,
            }
        measurement_time = self._measurements[-1][0]
        age = max(0.0, timestamp_s - measurement_time)
        position = self._position + self._velocity * age + 0.5 * self._acceleration * age**2
        velocity = self._velocity + self._acceleration * age
        return {
            "position_estimate": tuple(position),
            "velocity": tuple(velocity),
            "acceleration": tuple(self._acceleration),
            "measurement_time_s": measurement_time,
            "projected_to_time_s": timestamp_s,
            "track_age_s": age,
        }
