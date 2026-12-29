"""Run deterministic CV/CA/CT IMM estimator host benchmarks."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .estimator import IMMConsistentEstimator


def _run(model, steps=100, dt=0.05):
    estimator = IMMConsistentEstimator()
    timings = []
    for index in range(steps):
        t = (index + 1) * dt
        if model == "cv":
            measurement = (10.0 * t, -5.0 * t)
        elif model == "ca":
            measurement = (t * t, -0.5 * t * t)
        else:
            measurement = (25.0 * np.sin(0.4 * t), 25.0 * (1.0 - np.cos(0.4 * t)))
        started = time.perf_counter_ns()
        estimator.update(measurement, dt, t)
        timings.append((time.perf_counter_ns() - started) / 1e6)
    return estimator, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {"schema": "aegis.imm-estimator-benchmark.v1", "models": {}}
    for model in ("cv", "ca", "ct"):
        estimator, timings = _run(model)
        report["models"][model] = {
            "estimate": estimator.estimate(),
            "health": estimator.health(4.0),
            "update_ms_p50": float(np.percentile(timings, 50)),
            "update_ms_p95": float(np.percentile(timings, 95)),
            "update_ms_p99": float(np.percentile(timings, 99)),
            "update_ms_max": max(timings),
        }
    report["interpretation"] = (
        "Synthetic 2D AMM/GPB host benchmark with IMM probability transitions; "
        "not a conventional full IMM mixer and not Orin, HITL, real-time, or flight evidence."
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
