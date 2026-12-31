"""Run deterministic sparse-tracking and LiDAR replay smoke evidence."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .acceptance import evaluate_synthetic_acceptance
from .replay import score_lidar_replay
from .tracker import SparseTrackerConfig, score_sparse_tracks, track_sparse_points


def synthetic_tracking_fixture(
    *, frame_count: int = 6, height: int = 72, width: int = 96, seed: int = 20261230
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create global camera motion plus one independently moving textured query."""
    if frame_count < 2 or min(height, width) < 48 or width < 64:
        raise ValueError("synthetic tracking fixture dimensions are too small")
    rng = np.random.default_rng(seed)
    background = rng.normal(100.0, 25.0, size=(height, width))
    moving_patch = rng.normal(100.0, 25.0, size=(9, 9))
    initial_query = np.array([width / 2.0, height / 2.0])
    frames = np.empty((frame_count, height, width), dtype=np.float64)
    truth = np.empty((frame_count, 1, 2), dtype=np.float64)
    for frame_index in range(frame_count):
        global_shift = np.array([frame_index, -frame_index])
        moving_shift = np.array([3 * frame_index, 0])
        frame = np.roll(background, shift=(global_shift[1], global_shift[0]), axis=(0, 1)).copy()
        center = np.rint(initial_query + moving_shift).astype(int)
        frame[center[1] - 4:center[1] + 5, center[0] - 4:center[0] + 5] = moving_patch
        frames[frame_index] = frame
        truth[frame_index, 0] = initial_query + moving_shift
    moving = np.zeros((frame_count, 1), dtype=bool)
    moving[1:] = True
    return frames, initial_query[None, :], truth, moving


def synthetic_lidar_fixture(
    *, sample_count: int = 121, seed: int = 20261231
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a smooth reference trajectory and a low-noise aligned estimate."""
    if sample_count < 2:
        raise ValueError("sample_count must be at least two")
    timestamps = np.arange(sample_count, dtype=np.float64) * 0.1
    reference = np.column_stack([
        0.4 * timestamps,
        0.8 * np.sin(0.3 * timestamps),
        2.0 + 0.1 * np.cos(0.2 * timestamps),
    ])
    estimated = reference + np.random.default_rng(seed).normal(0.0, 0.01, reference.shape)
    return timestamps, estimated, reference


def load_acceptance_matrix() -> dict:
    return json.loads(Path(__file__).with_name("acceptance_matrix.json").read_text(encoding="utf-8"))


def _timings(function, repetitions: int) -> tuple[object, list[float]]:
    result = None
    elapsed_ms = []
    for _ in range(repetitions):
        started = time.perf_counter()
        result = function()
        elapsed_ms.append((time.perf_counter() - started) * 1000.0)
    return result, elapsed_ms


def run_benchmark(*, repetitions: int = 3) -> dict:
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions <= 0:
        raise ValueError("repetitions must be a positive integer")
    frames, queries, truth_positions, truth_moving = synthetic_tracking_fixture()
    config = SparseTrackerConfig()
    result, sparse_ms = _timings(lambda: track_sparse_points(frames, queries, config), repetitions)
    truth_visible = np.ones_like(truth_moving, dtype=bool)
    evaluation_mask = np.ones_like(truth_moving, dtype=bool)
    evaluation_mask[0] = False  # TAP-Vid queried-first protocol excludes the query frame.
    sparse_metrics = score_sparse_tracks(
        result,
        truth_positions,
        truth_moving,
        truth_query_visible=truth_visible,
        evaluation_mask=evaluation_mask,
    )
    sparse_metrics.update({
        "runtime_ms_p50": float(np.percentile(sparse_ms, 50)),
        "runtime_ms_max": float(np.max(sparse_ms)),
        "tracked_point_count": int(result.positions_px.shape[1]),
    })

    timestamps, estimated, reference = synthetic_lidar_fixture()
    _, lidar_ms = _timings(
        lambda: score_lidar_replay(timestamps, estimated, reference), repetitions
    )
    lidar_metrics = score_lidar_replay(timestamps, estimated, reference)
    lidar_metrics.update({
        "runtime_ms_p50": float(np.percentile(lidar_ms, 50)),
        "runtime_ms_max": float(np.max(lidar_ms)),
    })

    report = {
        "schema": "aegis.sparse-lidar-replay-evidence.v1",
        "repetitions": repetitions,
        "sparse_tracking": sparse_metrics,
        "lidar_replay": lidar_metrics,
        "baseline_comparison": "NOT_RUN_SYNTHETIC_SMOKE_ONLY",
        "interpretation": (
            "Deterministic synthetic host evidence only. This is not recorded-camera, "
            "LiDAR-SLAM, Orin, HITL, real-time, production, flight, qualification, or "
            "certification evidence. Relative image motion is not a 3D motion estimate."
        ),
    }
    report["acceptance"] = evaluate_synthetic_acceptance(report, load_acceptance_matrix())
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    text = json.dumps(run_benchmark(repetitions=args.repetitions), indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
