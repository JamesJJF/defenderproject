"""Validate and replay safe NPZ recorded-dataset packages without pickle.

The sparse contract is a 256x256 grayscale clip with queried-first points. The
LiDAR contract is an exact-index estimated/reference trajectory pair. No external
tracker, production module, or ground-truth tracking input is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from .replay import score_lidar_replay
from .tracker import SparseTrackResult, SparseTrackerConfig, score_sparse_tracks, track_sparse_points

MANIFEST_SCHEMA = "aegis.recorded-validation-manifest.v1"
CAMPAIGN_SCHEMA = "aegis.recorded-campaign.v1"
REQUIRED_ENTRY_FIELDS = {
    "id", "kind", "path", "sha256", "license_id", "source_url", "conversion_id",
    "split", "role", "scenario", "block", "license_review",
}


def _positive_repetitions(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("repetitions must be a positive integer")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _finite_numeric(array: np.ndarray, name: str) -> np.ndarray:
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.complexfloating):
        raise ValueError(f"{name} must be real numeric data")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _load_sparse_arrays(path: Path, *, max_frames: int = 125) -> dict[str, np.ndarray]:
    arrays = _read_npz(path)
    required = {"frames", "queries", "truth_positions", "occluded"}
    if not required.issubset(arrays):
        raise ValueError(f"sparse NPZ is missing keys: {sorted(required - set(arrays))}")
    frames = _finite_numeric(arrays["frames"], "frames")
    queries = _finite_numeric(arrays["queries"], "queries")
    truth = _finite_numeric(arrays["truth_positions"], "truth_positions")
    occluded = arrays["occluded"]
    if frames.ndim != 3 or frames.shape[1:] != (256, 256):
        raise ValueError("sparse frames must have shape [frame, 256, 256]")
    frame_count = len(frames)
    if frame_count < 2:
        raise ValueError("sparse clips require at least two frames")
    if queries.ndim != 2 or queries.shape[1] != 3 or len(queries) == 0:
        raise ValueError("queries must have shape [query, 3] as frame,x,y")
    query_frames = queries[:, 0]
    if np.any(query_frames != np.floor(query_frames)) or np.any(query_frames < 0) or np.any(query_frames >= frame_count - 1):
        raise ValueError("query frames must be integer indices leaving at least one evaluation frame")
    if np.any(frame_count - query_frames > max_frames):
        raise ValueError(f"every query subclip must fit the {max_frames}-frame bounded window")
    query_count = len(queries)
    if truth.shape != (frame_count, query_count, 2):
        raise ValueError("truth_positions must have shape [frame, query, 2]")
    if occluded.shape != (frame_count, query_count) or occluded.dtype != np.bool_:
        raise ValueError("occluded must be a boolean [frame, query] array")
    if "truth_moving" in arrays:
        moving = arrays["truth_moving"]
        if moving.shape != occluded.shape or moving.dtype != np.bool_:
            raise ValueError("truth_moving must be a boolean [frame, query] array")
    return arrays


def _load_lidar_arrays(path: Path) -> dict[str, np.ndarray]:
    arrays = _read_npz(path)
    required = {"timestamps_s", "estimated_positions_m", "reference_positions_m"}
    if not required.issubset(arrays):
        raise ValueError(f"LiDAR NPZ is missing keys: {sorted(required - set(arrays))}")
    for key in required:
        _finite_numeric(arrays[key], key)
    return arrays


def validate_manifest(manifest_path: Path, *, require_datasets: bool = False) -> dict:
    """Validate provenance, hashes, licenses, and NPZ contracts before replay."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError("unexpected recorded validation manifest schema")
    entries = manifest.get("datasets")
    if not isinstance(entries, list):
        raise ValueError("manifest datasets must be a list")
    if require_datasets and not entries:
        raise ValueError("recorded campaign requires at least one dataset")
    validated = []
    identifiers = set()
    for entry in entries:
        if not isinstance(entry, dict) or not REQUIRED_ENTRY_FIELDS.issubset(entry):
            raise ValueError("every dataset entry must contain all required provenance fields")
        if entry["id"] in identifiers:
            raise ValueError("dataset IDs must be unique")
        identifiers.add(entry["id"])
        if entry["kind"] not in {"sparse", "lidar"}:
            raise ValueError("dataset kind must be sparse or lidar")
        if entry["role"] not in {"calibration", "validation", "holdout"}:
            raise ValueError("dataset role must be calibration, validation, or holdout")
        for field in ("license_id", "source_url", "conversion_id", "split", "scenario", "block"):
            if not isinstance(entry[field], str) or not entry[field].strip():
                raise ValueError(f"{field} must be a nonempty string")
        review = entry["license_review"]
        if (
            not isinstance(review, dict)
            or review.get("status") != "approved"
            or review.get("military_use_allowed") is not True
            or not isinstance(review.get("reviewer"), str)
            or not review["reviewer"].strip()
        ):
            raise ValueError("each dataset requires approved license review explicitly allowing the intended use")
        restricted = (entry["license_id"] + " " + entry["source_url"]).lower()
        if "fair" in restricted or "cowtracker" in restricted or "facebookresearch" in restricted:
            raise ValueError("restricted FAIR/external-tracker artifacts are not accepted")
        path = (manifest_path.parent / entry["path"]).resolve()
        if path.suffix.lower() != ".npz" or not path.is_file():
            raise ValueError(f"dataset must be an existing NPZ file: {entry['path']}")
        if not isinstance(entry["sha256"], str) or len(entry["sha256"]) != 64:
            raise ValueError("dataset sha256 must be a lowercase SHA-256 hex digest")
        actual_hash = sha256_file(path)
        if actual_hash != entry["sha256"].lower():
            raise ValueError(f"dataset hash mismatch for {entry['id']}")
        if entry["kind"] == "sparse":
            _load_sparse_arrays(path)
        else:
            _load_lidar_arrays(path)
        validated.append({**entry, "_resolved_path": path})
    return {
        "manifest_path": manifest_path.resolve(),
        "status": manifest.get("status", "UNSPECIFIED"),
        "datasets": validated,
    }


def _metadata(entry: dict) -> dict:
    return {key: entry[key] for key in (
        "id", "kind", "sha256", "license_id", "source_url", "conversion_id",
        "split", "role", "scenario", "block",
    )}


def _query_rows(result: SparseTrackResult, query_count: int) -> list[int]:
    return [int(np.flatnonzero(result.is_query & (result.query_index == index))[0]) for index in range(query_count)]


def run_sparse_dataset(entry: dict, *, repetitions: int = 1, matching_backend: str = "vectorized") -> dict:
    repetitions = _positive_repetitions(repetitions)
    arrays = _load_sparse_arrays(entry["_resolved_path"])
    frames = arrays["frames"]
    queries = arrays["queries"].astype(np.float64)
    truth = arrays["truth_positions"]
    occluded = arrays["occluded"]
    frame_count, query_count = occluded.shape
    positions = np.empty((frame_count, query_count, 2), dtype=np.float64)
    visible = np.zeros((frame_count, query_count), dtype=bool)
    confidence = np.zeros((frame_count, query_count), dtype=np.float64)
    relative_motion = np.zeros((frame_count, query_count), dtype=bool)
    motion_valid = np.zeros((frame_count, query_count), dtype=bool)
    evaluation_mask = np.zeros((frame_count, query_count), dtype=bool)
    for query_index, query in enumerate(queries):
        positions[:, query_index] = query[1:]
    elapsed_ms = np.zeros(repetitions, dtype=np.float64)
    tracked_point_count = 0
    config = SparseTrackerConfig(matching_backend=matching_backend)
    for query_frame in sorted(set(queries[:, 0].astype(int))):
        indices = np.flatnonzero(queries[:, 0].astype(int) == query_frame)
        group_queries = queries[indices, 1:]
        group_frames = frames[query_frame:]
        group_result = None
        for repetition in range(repetitions):
            started = time.perf_counter()
            candidate = track_sparse_points(group_frames, group_queries, config)
            elapsed_ms[repetition] += (time.perf_counter() - started) * 1000.0
            if group_result is not None:
                if not np.array_equal(candidate.query_positions(), group_result.query_positions()) or not np.array_equal(candidate.query_visible(), group_result.query_visible()):
                    raise RuntimeError("sparse replay produced nondeterministic track outputs")
            group_result = candidate
        rows = _query_rows(group_result, len(indices))
        stop = frame_count - query_frame
        positions[query_frame:, indices] = group_result.query_positions()
        visible[query_frame:, indices] = group_result.query_visible()
        confidence[query_frame:, indices] = group_result.confidence[:, rows]
        moving, valid = group_result.query_motion()
        relative_motion[query_frame:, indices] = moving
        motion_valid[query_frame:, indices] = valid
        evaluation_mask[query_frame + 1:, indices] = True
        tracked_point_count += int(group_result.positions_px.shape[1])
        if stop != len(group_frames):
            raise RuntimeError("query subclip accounting mismatch")

    assembled = SparseTrackResult(
        positions,
        visible,
        confidence,
        relative_motion,
        motion_valid,
        np.arange(query_count),
        np.ones(query_count, dtype=bool),
    )
    metrics = score_sparse_tracks(
        assembled,
        truth,
        arrays.get("truth_moving"),
        truth_query_visible=~occluded,
        evaluation_mask=evaluation_mask,
    )
    metrics.update({
        "runtime_ms_p50": float(np.percentile(elapsed_ms, 50)),
        "runtime_ms_p95": float(np.percentile(elapsed_ms, 95)),
        "runtime_ms_max": float(np.max(elapsed_ms)),
        "query_group_count": int(len(set(queries[:, 0].astype(int)))),
        "tracked_point_count": tracked_point_count,
        "window_reset_count": 0,
    })
    return {
        "schema": "aegis.sparse-recorded-replay.v1",
        "dataset": _metadata(entry),
        "repetitions": repetitions,
        "matching_backend": matching_backend,
        "metrics": metrics,
    }


def run_lidar_dataset(entry: dict, *, repetitions: int = 1) -> dict:
    repetitions = _positive_repetitions(repetitions)
    arrays = _load_lidar_arrays(entry["_resolved_path"])
    elapsed_ms = []
    metrics = None
    for _ in range(repetitions):
        started = time.perf_counter()
        candidate = score_lidar_replay(
            arrays["timestamps_s"], arrays["estimated_positions_m"], arrays["reference_positions_m"]
        )
        elapsed_ms.append((time.perf_counter() - started) * 1000.0)
        if metrics is not None and candidate != metrics:
            raise RuntimeError("LiDAR replay produced nondeterministic metrics")
        metrics = candidate
    metrics.update({
        "runtime_ms_p50": float(np.percentile(elapsed_ms, 50)),
        "runtime_ms_p95": float(np.percentile(elapsed_ms, 95)),
        "runtime_ms_max": float(np.max(elapsed_ms)),
    })
    return {
        "schema": "aegis.lidar-recorded-replay.v1",
        "dataset": _metadata(entry),
        "repetitions": repetitions,
        "metrics": metrics,
    }


def _macro_average(reports: list[dict], metrics: tuple[str, ...]) -> dict[str, float]:
    averaged = {}
    for metric in metrics:
        values = [report["metrics"].get(metric) for report in reports]
        if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
            raise ValueError(f"cannot macro-average missing/nonfinite metric {metric}")
        averaged[metric] = float(np.mean(values))
    return averaged


def run_campaign(manifest_path: Path, *, repetitions: int = 1, matching_backend: str = "vectorized") -> dict:
    validated = validate_manifest(manifest_path)
    if not validated["datasets"]:
        return {
            "schema": CAMPAIGN_SCHEMA,
            "status": validated["status"],
            "disposition": "AWAITING_DATASET",
            "reports": [],
            "macro_average": {},
            "matching_backend": matching_backend,
        }
    reports = [
        run_sparse_dataset(entry, repetitions=repetitions, matching_backend=matching_backend)
        if entry["kind"] == "sparse"
        else run_lidar_dataset(entry, repetitions=repetitions)
        for entry in validated["datasets"]
    ]
    sparse = [report for report in reports if report["dataset"]["kind"] == "sparse"]
    lidar = [report for report in reports if report["dataset"]["kind"] == "lidar"]
    macro = {}
    if sparse:
        macro["sparse"] = _macro_average(sparse, (
            "average_jaccard", "average_pts_within_thresh", "occlusion_accuracy",
            "position_rmse_px", "position_p95_px", "runtime_ms_p50",
        ))
    if lidar:
        macro["lidar"] = _macro_average(lidar, (
            "position_rmse_m", "position_p95_m", "final_position_error_m",
            "gap_fraction", "jump_fraction", "runtime_ms_p50",
        ))
    dry_run = validated["status"] == "DRY_RUN_SYNTHETIC"
    return {
        "schema": CAMPAIGN_SCHEMA,
        "status": validated["status"],
        "disposition": "DRY_RUN_COMPLETE" if dry_run else "RECORDED_REPLAY_COMPLETE",
        "reports": reports,
        "macro_average": macro,
        "matching_backend": matching_backend,
        "acceptance": "NOT_EVALUATED_REQUIRES_PAIRED_BASELINE_AND_FROZEN_HOLDOUT",
    }


def create_dry_run_package(output_dir: Path) -> Path:
    """Generate a small safe synthetic package; never label it as recorded data."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261230)
    frame_count = 6
    frames = np.empty((frame_count, 256, 256), dtype=np.float64)
    truth = np.zeros((frame_count, 2, 2), dtype=np.float64)
    moving_patch = rng.normal(100.0, 25.0, size=(9, 9))
    background = rng.normal(100.0, 25.0, size=(256, 256))
    initial_queries = np.array([[128.0, 128.0], [80.0, 100.0]])
    for index in range(frame_count):
        global_shift = np.array([index, -index])
        frame = np.roll(background, shift=(global_shift[1], global_shift[0]), axis=(0, 1)).copy()
        moving_center = initial_queries[0] + np.array([3 * index, 0])
        center = np.rint(moving_center).astype(int)
        frame[center[1] - 4:center[1] + 5, center[0] - 4:center[0] + 5] = moving_patch
        frames[index] = frame
        truth[index, 0] = moving_center
        truth[index, 1] = initial_queries[1] + global_shift
    queries = np.array([[0.0, 128.0, 128.0], [2.0, 82.0, 98.0]])
    occluded = np.zeros((frame_count, 2), dtype=bool)
    moving = np.zeros((frame_count, 2), dtype=bool)
    moving[1:, 0] = True
    sparse_path = output_dir / "synthetic_sparse.npz"
    np.savez_compressed(
        sparse_path,
        frames=frames,
        queries=queries,
        truth_positions=truth,
        occluded=occluded,
        truth_moving=moving,
        video_id=np.array("synthetic-two-query-groups"),
    )

    timestamps = np.arange(121, dtype=np.float64) * 0.1
    reference = np.column_stack([
        0.4 * timestamps,
        0.8 * np.sin(0.3 * timestamps),
        2.0 + 0.1 * np.cos(0.2 * timestamps),
    ])
    estimated = reference + np.random.default_rng(20261231).normal(0.0, 0.01, reference.shape)
    lidar_path = output_dir / "synthetic_lidar.npz"
    np.savez_compressed(
        lidar_path,
        timestamps_s=timestamps,
        estimated_positions_m=estimated,
        reference_positions_m=reference,
        replay_id=np.array("synthetic-aligned-trajectory"),
    )

    def entry(identifier, kind, path):
        return {
            "id": identifier,
            "kind": kind,
            "path": path.name,
            "sha256": sha256_file(path),
            "license_id": "CC0-1.0",
            "source_url": "local-generated://sparse-lidar-replay-dry-run",
            "conversion_id": "synthetic-generator-v1",
            "split": "dry-run",
            "role": "validation",
            "scenario": "synthetic-dry-run",
            "block": "synthetic-block-0",
            "license_review": {
                "status": "approved",
                "reviewer": "synthetic-generator",
                "military_use_allowed": True,
            },
        }

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "status": "DRY_RUN_SYNTHETIC",
        "datasets": [
            entry("dry-sparse", "sparse", sparse_path),
            entry("dry-lidar", "lidar", lidar_path),
        ],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate")
    validate.add_argument("--manifest", type=Path, required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--repetitions", type=int, default=1)
    run.add_argument("--matching-backend", choices=("vectorized", "scalar"), default="vectorized")
    dry_run = subparsers.add_parser("dry-run")
    dry_run.add_argument("--output-dir", type=Path, required=True)
    dry_run.add_argument("--repetitions", type=int, default=1)
    dry_run.add_argument("--matching-backend", choices=("vectorized", "scalar"), default="vectorized")
    args = parser.parse_args()
    if args.command == "validate":
        validated = validate_manifest(args.manifest)
        result = {"status": validated["status"], "dataset_count": len(validated["datasets"]), "disposition": "VALIDATED" if validated["datasets"] else "AWAITING_DATASET"}
    else:
        if args.command == "dry-run":
            manifest_path = create_dry_run_package(args.output_dir)
            output = args.output_dir / "campaign.json"
            repetitions = args.repetitions
        else:
            manifest_path = args.manifest
            output = args.output
            repetitions = args.repetitions
        result = run_campaign(manifest_path, repetitions=repetitions, matching_backend=args.matching_backend)
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
