"""Compare synchronous sensing with bounded, latest-only queued delivery.

Paced mode completes every frame and measures queue overhead. Burst mode shows
which work is discarded under overload. Submission time is always separate from
worker processing, and discarded work is never presented as a free speedup.
Results are host-relative and are not board or flight-performance claims.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.benchmark_multirate_sensing import AlwaysDetects, _DT, _frames, _percentile
from sensors.measurement_queue import QueuedMultiTargetRadar
from sensors.radar import MultiTargetRadar


def _radar():
    return MultiTargetRadar(
        station_pos=(0.0, 0.0, 0.0),
        max_range=5000.0,
        noise_std=0.15,
        association_gate_m=50.0,
        max_coast_s=1.0,
        detection_model=AlwaysDetects(),
        seed=42,
        dt=_DT,
        dwell_steps=1,
    )


def _synchronous(frames, repetitions):
    totals = []
    samples = []
    with redirect_stdout(io.StringIO()):
        for _ in range(repetitions):
            radar = _radar()
            started_total = time.perf_counter()
            for targets in frames:
                started = time.perf_counter()
                radar.scan_many(targets)
                samples.append((time.perf_counter() - started) * 1000.0)
            totals.append(time.perf_counter() - started_total)
    return {
        "wall_s_median": statistics.median(totals),
        "frame_ms_p50": _percentile(samples, 0.50),
        "frame_ms_p95": _percentile(samples, 0.95),
        "frame_ms_p99": _percentile(samples, 0.99),
    }


def _queued(frames, repetitions, max_queue_age_s, paced):
    submit_times = []
    processing_times = []
    completion_wait = []
    completion_processing = []
    counters = []
    with redirect_stdout(io.StringIO()):
        for _ in range(repetitions):
            completions = []
            queued = QueuedMultiTargetRadar(
                _radar(),
                max_queue_age_s=max_queue_age_s,
                on_complete=completions.append,
            )
            started = time.perf_counter()
            for step, targets in enumerate(frames):
                queued.submit(targets, timestamp_s=step * _DT)
                if paced:
                    completion = queued.poll(timeout_s=30.0)
                    assert completion is not None
                    assert completion.capture_time_s == step * _DT
            submit_times.append(time.perf_counter() - started)
            assert queued.wait_until_idle(30.0)
            stats = queued.stats()
            assert queued.close(timeout_s=1.0)
            assert stats["errors"] == 0
            assert completions, "no frames completed; increase max_queue_age_ms"
            assert stats["accepted"] == (
                stats["completed"]
                + stats["dropped_superseded"]
                + stats["dropped_stale_queue"]
            )
            if paced:
                assert stats["completed"] == len(frames)
                assert stats["dropped_superseded"] == 0
                assert stats["dropped_stale_queue"] == 0
            processing_times.append(
                sum(item.processing_ms for item in completions) / 1000.0
            )
            completion_wait.extend(item.queue_wait_ms for item in completions)
            completion_processing.extend(item.processing_ms for item in completions)
            counters.append(stats)

    def median_counter(name):
        return statistics.median(counter[name] for counter in counters)

    completed = median_counter("completed")
    return {
        "submit_wall_s_median": statistics.median(submit_times),
        "worker_processing_s_median": statistics.median(processing_times),
        "completed_frames_median": completed,
        "completion_rate": completed / len(frames),
        "compute_reduction": 1.0 - completed / len(frames),
        "dropped_superseded_median": median_counter("dropped_superseded"),
        "dropped_stale_queue_median": median_counter("dropped_stale_queue"),
        "results_superseded_median": median_counter("results_superseded"),
        "queue_wait_ms_p50": _percentile(completion_wait, 0.50),
        "queue_wait_ms_p95": _percentile(completion_wait, 0.95),
        "queue_wait_ms_p99": _percentile(completion_wait, 0.99),
        "processing_ms_p50": _percentile(completion_processing, 0.50),
        "processing_ms_p95": _percentile(completion_processing, 0.95),
        "processing_ms_p99": _percentile(completion_processing, 0.99),
        "max_queue_wait_ms": max(counter["max_queue_wait_ms"] for counter in counters),
        "max_processing_ms": max(counter["max_processing_ms"] for counter in counters),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=int, default=64)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--max-queue-age-ms", type=float, default=50.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.targets, args.steps, args.repetitions) <= 0 or args.max_queue_age_ms <= 0.0:
        parser.error("targets, steps, repetitions, and max queue age must be positive")
    if not math.isfinite(args.max_queue_age_ms):
        parser.error("max queue age must be finite")

    frames = _frames(args.steps, args.targets)
    report = {
        "schema": "aegis.measurement-queue-benchmark.v1",
        "targets": args.targets,
        "steps": args.steps,
        "repetitions": args.repetitions,
        "max_queue_age_ms": args.max_queue_age_ms,
        "synchronous": _synchronous(frames, args.repetitions),
        "paced": _queued(frames, args.repetitions, args.max_queue_age_ms / 1000.0, True),
        "burst": _queued(frames, args.repetitions, args.max_queue_age_ms / 1000.0, False),
        "interpretation": (
            "Host-only timing. Paced mode measures queue overhead with no loss; "
            "burst mode measures overload behavior and discarded work. Mission-quality "
            "A/B evidence is required before selecting a dropping policy."
        ),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
