"""Sliding-window zero-velocity update detection with freshness and hysteresis."""

from __future__ import annotations

from collections import deque
import math

import numpy as np


class SlidingZUPT:
    """Bounded, monotonic, hysteretic stationary detector; no mission coupling."""

    def __init__(
        self,
        *,
        window_s: float = 1.0,
        min_samples: int = 10,
        enter_variance: float = 0.01,
        exit_variance: float = 0.05,
    ) -> None:
        if not math.isfinite(window_s) or window_s <= 0.0:
            raise ValueError("window_s must be finite and positive")
        if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples <= 0:
            raise ValueError("min_samples must be a positive integer")
        for name, value in (("enter_variance", enter_variance), ("exit_variance", exit_variance)):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if exit_variance < enter_variance:
            raise ValueError("exit_variance must be >= enter_variance")
        self.window_s = float(window_s)
        self.min_samples = min_samples
        self.enter_variance = float(enter_variance)
        self.exit_variance = float(exit_variance)
        self.samples = deque()
        self.active = False
        self.last_timestamp = None
        self.last_variance = math.inf
        self.last_reason = "initialized"

    def reset(self, reason="reset") -> None:
        self.samples.clear()
        self.active = False
        self.last_timestamp = None
        self.last_variance = math.inf
        self.last_reason = reason

    def update(self, timestamp: float, gyro, accel) -> bool:
        timestamp = float(timestamp)
        gyro = np.asarray(gyro, dtype=np.float64)
        accel = np.asarray(accel, dtype=np.float64)
        if gyro.shape != (3,) or accel.shape != (3,):
            raise ValueError("gyro and accel must have shape (3,)")
        if not math.isfinite(timestamp) or not np.all(np.isfinite(gyro)) or not np.all(np.isfinite(accel)):
            self.reset("non-finite input; evidence cleared")
            return False
        if self.last_timestamp is not None and timestamp < self.last_timestamp:
            self.reset("non-monotonic timestamp; evidence cleared")
            return False

        self.samples.append((timestamp, gyro.copy(), accel.copy()))
        self.last_timestamp = timestamp
        while self.samples and timestamp - self.samples[0][0] > self.window_s:
            self.samples.popleft()
        duration = self.samples[-1][0] - self.samples[0][0] if self.samples else 0.0
        if len(self.samples) < self.min_samples or duration < 0.5 * self.window_s:
            self.active = False
            self.last_reason = "insufficient fresh evidence"
            return False

        gyro_values = np.asarray([sample[1] for sample in self.samples])
        accel_values = np.asarray([sample[2] for sample in self.samples])
        gyro_variance = float(np.var(gyro_values, axis=0).mean())
        accel_variance = float(np.var(accel_values, axis=0).mean())
        self.last_variance = max(gyro_variance, accel_variance)
        if self.active and self.last_variance > self.exit_variance:
            self.active = False
            self.last_reason = "motion variance exceeded exit threshold"
        elif not self.active and self.last_variance < self.enter_variance:
            self.active = True
            self.last_reason = "stationary variance confirmed"
        else:
            self.last_reason = "hysteresis retained" if self.active else "motion not confirmed stationary"
        return self.active

    @property
    def sample_count(self) -> int:
        return len(self.samples)
