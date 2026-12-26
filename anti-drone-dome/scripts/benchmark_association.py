"""Compare scalar greedy and vectorized optimal radar association on one host."""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sensors.radar import MultiTargetRadar


def scalar_greedy(measured, predicted, track_ids, gate):
    """Association-cost construction and greedy selection used before this change."""
    candidates = []
    for detection_index, detection in enumerate(measured):
        for track_index, predicted_position in enumerate(predicted):
            distance = float(np.linalg.norm(detection - predicted_position))
            candidates.append((distance, detection_index, track_ids[track_index]))
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    matched_detections = set()
    matched_tracks = set()
    associations = []
    for distance, detection_index, track_id in candidates:
        if distance > gate or detection_index in matched_detections or track_id in matched_tracks:
            continue
        matched_detections.add(detection_index)
        matched_tracks.add(track_id)
        associations.append((detection_index, track_id))
    return associations


def vectorized_optimal(measured, predicted, track_ids, gate):
    distances = np.linalg.norm(
        measured[:, np.newaxis, :] - predicted[np.newaxis, :, :], axis=2
    )
    return MultiTargetRadar._optimal_assignment(distances, track_ids, gate)


def main() -> None:
    rng = np.random.default_rng(20261225)
    count = 64
    measured = rng.uniform(-500.0, 500.0, size=(count, 3))
    predicted = measured + rng.normal(0.0, 2.0, size=(count, 3))
    track_ids = [f"track-{index:03d}" for index in range(count)]
    gate = 20.0
    implementations = [("scalar_greedy", scalar_greedy), ("vectorized_optimal", vectorized_optimal)]
    timings = {name: [] for name, _ in implementations}
    results = {}
    for name, implementation in implementations:
        implementation(measured, predicted, track_ids, gate)
    for _ in range(50):
        for name, implementation in implementations:
            started = time.perf_counter()
            results[name] = implementation(measured, predicted, track_ids, gate)
            timings[name].append((time.perf_counter() - started) * 1000)

    def cost(pairs):
        lookup = {track_id: index for index, track_id in enumerate(track_ids)}
        return sum(
            np.linalg.norm(measured[index] - predicted[lookup[track_id]])
            for index, track_id in pairs
        )

    for name, pairs in results.items():
        assert len({index for index, _ in pairs}) == len(pairs)
        assert len({track for _, track in pairs}) == len(pairs)
        assert all(
            np.linalg.norm(measured[index] - predicted[track_ids.index(track)]) <= gate
            for index, track in pairs
        )
    assert cost(results["vectorized_optimal"]) <= cost(results["scalar_greedy"])
    for name, samples in timings.items():
        print(
            f"{name}: median={statistics.median(samples):.3f} ms; "
            f"p95={np.percentile(samples, 95):.3f} ms; total_cost={cost(results[name]):.6f}"
        )
    print(
        "median_speedup="
        f"{statistics.median(timings['scalar_greedy']) / statistics.median(timings['vectorized_optimal']):.2f}x; "
        f"targets={count}; repetitions=50"
    )


if __name__ == "__main__":
    main()
