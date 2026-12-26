"""Compare scalar and vectorized Shnidman inversion with a parity assertion."""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sensors.radar_model import SHNIDMAN_VALID, probability_of_detection, required_snr_db


def scalar_reference(snr_db, pfa=1e-6, n_pulses=20, swerling=1):
    lo_pd, hi_pd = SHNIDMAN_VALID["pd"]
    snr_at_lo = required_snr_db(lo_pd, pfa, n_pulses, swerling)
    snr_at_hi = required_snr_db(hi_pd, pfa, n_pulses, swerling)
    if snr_db <= snr_at_lo:
        return lo_pd
    if snr_db >= snr_at_hi:
        return hi_pd
    low, high = lo_pd, hi_pd
    for _ in range(60):
        mid = 0.5 * (low + high)
        if required_snr_db(mid, pfa, n_pulses, swerling) < snr_db:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def main() -> None:
    rng = np.random.default_rng(20261226)
    snr = rng.uniform(-40.0, 60.0, size=64)
    expected = np.array([scalar_reference(value) for value in snr])
    actual = probability_of_detection(snr, 1e-6, 20, 1)
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0.0)

    timings = {"scalar_60_iterations": [], "vectorized_24_iterations": []}
    for _ in range(7):
        started = time.perf_counter()
        expected = np.array([scalar_reference(value) for value in snr])
        timings["scalar_60_iterations"].append((time.perf_counter() - started) * 1000)
        started = time.perf_counter()
        probability_of_detection(snr, 1e-6, 20, 1)
        timings["vectorized_24_iterations"].append((time.perf_counter() - started) * 1000)

    for name, samples in timings.items():
        print(f"{name}: median={statistics.median(samples):.3f} ms")
    print(f"max_abs_error={np.max(np.abs(actual - expected)):.3e}")
    print(
        "median_speedup="
        f"{statistics.median(timings['scalar_60_iterations']) / statistics.median(timings['vectorized_24_iterations']):.2f}x; "
        f"targets={len(snr)}; repetitions=7"
    )


if __name__ == "__main__":
    main()
