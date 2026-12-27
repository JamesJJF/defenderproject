"""A/B single-frame, mean, and robust merging on deterministic synthetic bursts.

Every method receives the same frames. MSE is measured against the known clean
scene; timing includes only the selected merge operation. Results are host-only
and are not camera-ISP, target-hardware, real-time, or flight-performance claims.
"""

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sensors.burst import merge_burst

_SEED = 20261226


def _percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def _scene(height, width):
    y, x = np.mgrid[:height, :width]
    image = 32.0 + 0.35 * x + 0.55 * y
    image += 8.0 * np.sin(x * 0.17) + 5.0 * np.cos(y * 0.13)
    image[height // 8 : height // 3, width // 8 : width // 3] = 120.0
    image[height * 2 // 3 : height * 5 // 6, width * 2 // 3 : width * 5 // 6] = 235.0
    return image.astype(np.float32)


def _burst(height, width, count, noise_std, case, rng):
    clean = _scene(height, width)
    shifts = [(0, 0)] * count
    if case in ("translated", "translated_ghost"):
        translations = ((0, 0), (1, -2), (-2, 1), (3, 2), (-1, 3), (2, -1), (0, 0), (-3, -2))
        shifts = [translations[index % len(translations)] for index in range(count)]
    noisy = clean + rng.normal(0.0, noise_std, size=(count, height, width))
    frames = np.stack([
        np.roll(frame, shift=shift, axis=(0, 1))
        for frame, shift in zip(noisy, shifts)
    ]).astype(np.float32)
    if case == "translated_ghost" and count > 1:
        ghost = np.roll(
            frames[1],
            shift=(-shifts[1][0], -shifts[1][1]),
            axis=(0, 1),
        )
        ghost[height // 3 : height // 3 + 10, width // 3 : width // 3 + 14] += 90.0
        frames[1] = np.roll(ghost, shift=shifts[1], axis=(0, 1))
    return clean, frames, shifts


def _mse(image, clean):
    return float(np.mean(np.square(np.asarray(image, dtype=np.float64) - clean)))


def _measure(operation, clean, repetitions):
    operation()
    timings = []
    image = None
    for _ in range(repetitions):
        started = time.perf_counter()
        image = operation()
        timings.append((time.perf_counter() - started) * 1000.0)
    return {
        "mse": _mse(image, clean),
        "runtime_ms_p50": _percentile(timings, 0.50),
        "runtime_ms_p95": _percentile(timings, 0.95),
        "runtime_ms_p99": _percentile(timings, 0.99),
    }


def _evaluate(case, height, width, count, noise_std, repetitions, rng):
    clean, frames, input_shifts = _burst(height, width, count, noise_std, case, rng)
    result = {
        "single": _measure(lambda: frames[0].copy(), clean, repetitions),
        "naive_mean": _measure(
            lambda: np.mean(frames, axis=0, dtype=np.float32), clean, repetitions
        ),
        "robust_merge": _measure(lambda: merge_burst(frames).image, clean, repetitions),
    }
    merged = merge_burst(frames)
    reference_shift = input_shifts[merged.reference_index]
    reference_clean = np.roll(clean, shift=reference_shift, axis=(0, 1))
    result["robust_merge"].update({
        "mse": _mse(merged.image, reference_clean),
        "reference_index": merged.reference_index,
        "reference_shift": reference_shift,
        "estimated_shifts": merged.shifts,
        "valid_fraction": merged.valid_fraction,
    })
    return {
        "case": case,
        "input_shifts": input_shifts,
        "methods": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--height", type=int, default=96)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--noise-std", type=float, default=8.0)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.height, args.width, args.frames, args.repetitions) <= 0:
        parser.error("height, width, frames, and repetitions must be positive")
    if args.height < 24 or args.width < 24:
        parser.error("height and width must be at least 24")
    if not 2 <= args.frames <= 32:
        parser.error("frames must be between 2 and 32 for ghost-case coverage")
    if not math.isfinite(args.noise_std) or args.noise_std <= 0.0:
        parser.error("noise standard deviation must be finite and positive")

    rng = np.random.default_rng(_SEED)
    cases = [
        _evaluate(
            case,
            args.height,
            args.width,
            args.frames,
            args.noise_std,
            args.repetitions,
            rng,
        )
        for case in ("stationary", "translated", "translated_ghost")
    ]
    report = {
        "schema": "aegis.burst-denoise-benchmark.v1",
        "seed": _SEED,
        "height": args.height,
        "width": args.width,
        "frames": args.frames,
        "noise_std": args.noise_std,
        "repetitions": args.repetitions,
        "host": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
        },
        "cases": cases,
        "interpretation": (
            "Host-only synthetic A/B evidence. The naive mean is intentionally "
            "unaligned; it isolates the value of alignment and ghost suppression. "
            "Real burst quality, camera-ISP interaction, and target timing remain unvalidated."
        ),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
