"""Compare full-matrix and independent-axis Kalman updates on 64 channels."""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sensors.radar import KalmanTracker


def legacy_step(tracker, measurement):
    tracker.x = tracker.F @ tracker.x
    tracker.P = tracker.F @ tracker.P @ tracker.F.T + tracker.Q
    if measurement is None:
        return
    measurement = np.asarray(measurement, dtype=float)
    innovation = measurement - tracker.H @ tracker.x
    covariance = tracker.H @ tracker.P @ tracker.H.T + tracker.R
    gain = tracker.P @ tracker.H.T @ np.linalg.inv(covariance)
    tracker.x += gain @ innovation
    projection = np.eye(9) - gain @ tracker.H
    tracker.P = projection @ tracker.P @ projection.T + gain @ tracker.R @ gain.T
    tracker.P = 0.5 * (tracker.P + tracker.P.T)


def main() -> None:
    rng = np.random.default_rng(20261226)
    count = 64
    dt = 1.0 / 240.0
    positions = rng.normal(size=(count, 3))
    original = [KalmanTracker(position, 0.15, dt=dt, process_noise=5.0) for position in positions]
    optimized = [KalmanTracker(position, 0.15, dt=dt, process_noise=5.0) for position in positions]
    for index in range(20):
        measurement = None if index % 5 == 4 else rng.normal(size=(count, 3))
        for channel in range(count):
            legacy_step(original[channel], None if measurement is None else measurement[channel])
            optimized[channel].step(None if measurement is None else measurement[channel])
    max_state_error = max(
        float(np.max(np.abs(original[channel].x - optimized[channel].x)))
        for channel in range(count)
    )
    max_covariance_error = max(
        float(np.max(np.abs(original[channel].P - optimized[channel].P)))
        for channel in range(count)
    )
    if max_state_error > 1e-9 or max_covariance_error > 1e-9:
        raise AssertionError((max_state_error, max_covariance_error))

    original_timings = []
    optimized_timings = []
    for _ in range(7):
        measurement = rng.normal(size=(count, 3))
        started = time.perf_counter()
        for channel in range(count):
            legacy_step(original[channel], measurement[channel])
        original_timings.append((time.perf_counter() - started) * 1000)
        started = time.perf_counter()
        for channel in range(count):
            optimized[channel].step(measurement[channel])
        optimized_timings.append((time.perf_counter() - started) * 1000)

    print(f"channels={count}; steps_compared=20")
    print(f"max_state_error={max_state_error:.3e}")
    print(f"max_covariance_error={max_covariance_error:.3e}")
    print(f"original_9x9_median_ms={statistics.median(original_timings):.3f}")
    print(f"batched_3x3_median_ms={statistics.median(optimized_timings):.3f}")
    print(f"median_speedup={statistics.median(original_timings) / statistics.median(optimized_timings):.2f}x")


if __name__ == "__main__":
    main()
