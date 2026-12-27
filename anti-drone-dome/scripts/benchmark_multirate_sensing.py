"""A/B physical radar dwell rates against full multi-target sensor cost.

Times only ``MultiTargetRadar.scan_many``; scenario generation and output
formatting stay outside the timed region. Results are host-relative and are not
claims about target hardware or flight performance.
"""

import argparse
import io
import json
import math
import statistics
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sensors.radar import MultiTargetRadar

_DT = 1.0 / 240.0


class AlwaysDetects:
    max_range_m = 5000.0

    def p_detect(self, range_m, rcs_m2):
        return 1.0


def _percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def _frames(count, targets):
    rng = np.random.default_rng(20261226)
    positions = rng.uniform(-500.0, 500.0, size=(targets, 3))
    velocities = rng.uniform(-10.0, 10.0, size=(targets, 3))
    frames = []
    for step in range(count):
        now = step * _DT
        frames.append([
            {
                "id": f"target-{index:03d}",
                "position": tuple(positions[index] + velocities[index] * now),
                "rcs": 0.05,
            }
            for index in range(targets)
        ])
    return frames


def _validate_tracks(tracks, held):
    for track in tracks:
        measurement_time = float(track["measurement_time_s"])
        projected_time = float(track["projected_to_time_s"])
        age = float(track["track_age_s"])
        assert math.isfinite(measurement_time)
        assert math.isfinite(projected_time)
        assert math.isfinite(age) and age >= 0.0
        assert projected_time >= measurement_time
        assert np.all(np.isfinite(track["position_estimate"]))
        if held:
            assert track["coasted"] and not track["detected"]
            assert age > 0.0


def _measure(frames, targets, dwell_steps, repetitions):
    totals = []
    samples = []
    physical_scans = 0
    for _ in range(repetitions):
        radar = MultiTargetRadar(
            station_pos=(0.0, 0.0, 0.0),
            max_range=5000.0,
            noise_std=0.15,
            association_gate_m=50.0,
            max_coast_s=1.0,
            detection_model=AlwaysDetects(),
            seed=42,
            dt=_DT,
            dwell_steps=dwell_steps,
        )
        repetition_samples = []
        with redirect_stdout(io.StringIO()):
            for step, targets_in_frame in enumerate(frames):
                started = time.perf_counter()
                tracks = radar.scan_many(targets_in_frame)
                repetition_samples.append((time.perf_counter() - started) * 1000.0)
                _validate_tracks(tracks, held=step % dwell_steps != 0)
        totals.append(sum(repetition_samples) / 1000.0)
        samples.extend(repetition_samples)
        expected_scans = targets * math.ceil(len(frames) / dwell_steps)
        physical_scans = sum(channel._seq for channel in radar._channels.values())
        assert physical_scans == expected_scans

    total_median = statistics.median(totals)
    return {
        "dwell_steps": dwell_steps,
        "physical_rate_hz": 1.0 / (_DT * dwell_steps),
        "physical_scans_per_repetition": physical_scans,
        "total_channel_calls_per_repetition": targets * len(frames),
        "scan_wall_s_median": total_median,
        "frame_ms_p50": _percentile(samples, 0.50),
        "frame_ms_p95": _percentile(samples, 0.95),
        "frame_ms_p99": _percentile(samples, 0.99),
        "sensor_rtf_at_median": (len(frames) * _DT) / total_median,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=int, default=64)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--dwell", type=int, nargs="+", default=[1, 4, 12])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.targets, args.steps, args.repetitions) <= 0 or any(
        dwell <= 0 for dwell in args.dwell
    ):
        parser.error("targets, steps, repetitions, and dwell values must be positive")

    frames = _frames(args.steps, args.targets)
    results = [
        _measure(frames, args.targets, dwell, args.repetitions)
        for dwell in args.dwell
    ]
    baseline = results[0]["scan_wall_s_median"]
    for result in results:
        result["median_speedup_vs_first"] = baseline / result["scan_wall_s_median"]

    report = {
        "schema": "aegis.multirate-sensing-benchmark.v1",
        "targets": args.targets,
        "steps": args.steps,
        "repetitions": args.repetitions,
        "results": results,
        "interpretation": "Host-only scan_many timing; not board or flight performance",
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
