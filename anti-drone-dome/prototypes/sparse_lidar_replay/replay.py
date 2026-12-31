"""Timestamp-aligned LiDAR trajectory replay validation and scoring.

Only position APE, timing gaps, and trajectory jumps are scored. Rotation,
calibration, deskewing, and map accuracy require separate evidence.
"""

from __future__ import annotations

import math

import numpy as np


def _finite_array(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def score_lidar_replay(
    timestamps_s: np.ndarray,
    estimated_positions_m: np.ndarray,
    reference_positions_m: np.ndarray,
    *,
    max_gap_s: float = 0.25,
    max_jump_m: float = 2.0,
) -> dict[str, float | int]:
    """Return exact-index position, gap, and jump metrics for a frozen replay."""
    timestamps = _finite_array(timestamps_s, "timestamps_s")
    estimated = _finite_array(estimated_positions_m, "estimated_positions_m")
    reference = _finite_array(reference_positions_m, "reference_positions_m")
    if timestamps.ndim != 1 or len(timestamps) < 2:
        raise ValueError("timestamps_s must be a one-dimensional array with at least two samples")
    if estimated.shape != (len(timestamps), 3) or reference.shape != (len(timestamps), 3):
        raise ValueError("position arrays must both have shape [timestamp, 3]")
    if not math.isfinite(max_gap_s) or max_gap_s <= 0.0:
        raise ValueError("max_gap_s must be finite and positive")
    if not math.isfinite(max_jump_m) or max_jump_m <= 0.0:
        raise ValueError("max_jump_m must be finite and positive")
    intervals = np.diff(timestamps)
    if np.any(intervals <= 0.0):
        raise ValueError("timestamps_s must be strictly increasing")

    errors = np.linalg.norm(estimated - reference, axis=1)
    estimated_steps = np.linalg.norm(np.diff(estimated, axis=0), axis=1)
    reference_steps = np.linalg.norm(np.diff(reference, axis=0), axis=1)
    excess_jumps = np.maximum(estimated_steps - reference_steps, 0.0)
    return {
        "sample_count": int(len(timestamps)),
        "duration_s": float(timestamps[-1] - timestamps[0]),
        "position_rmse_m": float(np.sqrt(np.mean(errors ** 2))),
        "position_p95_m": float(np.percentile(errors, 95)),
        "position_max_m": float(np.max(errors)),
        "final_position_error_m": float(errors[-1]),
        "gap_fraction": float(np.mean(intervals > max_gap_s)),
        "max_interval_s": float(np.max(intervals)),
        "jump_fraction": float(np.mean(excess_jumps > max_jump_m)),
        "max_excess_jump_m": float(np.max(excess_jumps)),
        "aligned_sample_fraction": 1.0,
        "nonfinite_output_count": 0,
    }
