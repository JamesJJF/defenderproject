"""Standalone confidence-masked rectified-stereo depth A/B implementation.

No production camera, calibration, guidance, mission, or actuation code is used.
The implementation is intentionally small and NumPy-only for offline evaluation.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StereoConfig:
    focal_length_px: float = 100.0
    baseline_m: float = 0.5
    max_disparity_px: int = 16
    window_radius: int = 1
    texture_variance_threshold: float = 1.0
    uniqueness_threshold: float = 0.15
    consistency_tolerance_px: int = 0
    min_depth_m: float = 0.1
    max_depth_m: float = 200.0
    rectified: bool = True
    synchronized: bool = True

    def __post_init__(self):
        for name in ("focal_length_px", "baseline_m", "min_depth_m", "max_depth_m"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.max_depth_m <= self.min_depth_m:
            raise ValueError("max_depth_m must exceed min_depth_m")
        for name in ("max_disparity_px", "window_radius", "consistency_tolerance_px"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in ("texture_variance_threshold", "uniqueness_threshold"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.uniqueness_threshold > 1.0:
            raise ValueError("uniqueness_threshold must be in [0, 1]")
        if not self.rectified or not self.synchronized:
            raise ValueError("rectified and synchronized inputs are required")


@dataclass(frozen=True)
class StereoDepthResult:
    disparity_px: np.ndarray
    depth_m: np.ndarray
    confidence: np.ndarray
    valid_mask: np.ndarray
    left_right_consistent: np.ndarray
    texture_variance: np.ndarray


def _window_sum(image: np.ndarray, radius: int) -> np.ndarray:
    size = 2 * radius + 1
    padded = np.pad(image, radius, mode="constant")
    integral = np.pad(padded, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (
        integral[size:, size:]
        - integral[:-size, size:]
        - integral[size:, :-size]
        + integral[:-size, :-size]
    )


def _window_mean(image: np.ndarray, radius: int) -> np.ndarray:
    if radius == 0:
        return image.astype(np.float64)
    # Two summed-area tables preserve exact NaN-border semantics without a
    # large stride-view: one for values, one for valid pixels per window.
    return _window_sum(image, radius) / _window_sum(np.ones_like(image), radius)


def _best_matches(left, right, max_disparity, radius, *, reverse):
    height, width = left.shape
    best = np.full((height, width), np.inf)
    second = np.full((height, width), np.inf)
    disparity = np.zeros((height, width), dtype=np.int32)
    for value in range(max_disparity + 1):
        if reverse:
            # Right at x + d corresponds to left at x; store cost at x + d.
            region = np.abs(right[:, value:] - left[:, :width - value])
            start, stop = value, width
        else:
            # Left at x corresponds to right at x - d.
            region = np.abs(left[:, value:] - right[:, :width - value])
            start, stop = value, width
        region_cost = _window_mean(region, radius)
        cost = np.full((height, width), np.inf)
        cost[radius:height - radius, start + radius:stop - radius] = (
            region_cost[radius:height - radius, radius:region_cost.shape[1] - radius]
        )
        better = cost < best
        second = np.where(better, best, np.minimum(second, cost))
        disparity = np.where(better, value, disparity)
        best = np.where(better, cost, best)
    return disparity, best, second


def _consistency(forward, backward, tolerance):
    _, width = forward.shape
    consistent = np.zeros(forward.shape, dtype=bool)
    for value in range(int(forward.max()) + 1):
        if value == 0:
            consistent = consistent | (forward == 0) & (backward == 0)
        else:
            consistent[:, value:] = consistent[:, value:] | (
                (forward[:, value:] == value)
                & (np.abs(backward[:, :width - value] - value) <= tolerance)
            )
    return consistent


def estimate_depth(left, right, config=StereoConfig(), *, apply_confidence_mask=True):
    """Estimate disparity, depth, confidence, and validity from rectified images."""
    config = config if isinstance(config, StereoConfig) else StereoConfig(**config)
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.ndim != 2 or right.ndim != 2 or left.shape != right.shape:
        raise ValueError("left and right images must be same-shaped grayscale arrays")
    if min(left.shape) < 2 * config.window_radius + 1:
        raise ValueError("image dimensions are smaller than the matching window")
    if config.max_disparity_px >= left.shape[1]:
        raise ValueError("max_disparity_px must be smaller than image width")
    if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
        raise ValueError("stereo images must contain only finite values")

    disparity, best, second = _best_matches(
        left, right, config.max_disparity_px, config.window_radius, reverse=False
    )
    backward, _, _ = _best_matches(
        right, left, config.max_disparity_px, config.window_radius, reverse=True
    )
    consistent = _consistency(disparity, backward, config.consistency_tolerance_px)
    texture = np.maximum(
        _window_mean(left * left, config.window_radius)
        - _window_mean(left, config.window_radius) ** 2,
        0.0,
    )
    ratio = np.ones_like(best)
    np.divide(best, second + 1e-12, out=ratio, where=np.isfinite(second))
    uniqueness = 1.0 - ratio
    texture_confidence = (
        np.minimum(texture / config.texture_variance_threshold, 1.0)
        if config.texture_variance_threshold > 0.0
        else np.ones_like(texture)
    )
    confidence = np.clip(uniqueness * texture_confidence, 0.0, 1.0)

    depth = np.full(left.shape, np.inf)
    positive = disparity > 0
    depth[positive] = config.focal_length_px * config.baseline_m / disparity[positive]
    x_coordinates = np.arange(left.shape[1])[None, :]
    full_overlap = (
        (x_coordinates - disparity >= config.window_radius)
        & (x_coordinates + config.window_radius < left.shape[1])
    )
    valid = (
        np.isfinite(best)
        & positive
        & np.isfinite(depth)
        & (depth >= config.min_depth_m)
        & (depth <= config.max_depth_m)
        & full_overlap
    )
    if apply_confidence_mask:
        valid &= (
            consistent
            & (uniqueness >= config.uniqueness_threshold)
            & (texture >= config.texture_variance_threshold)
        )
    return StereoDepthResult(
        disparity_px=disparity,
        depth_m=depth,
        confidence=confidence,
        valid_mask=valid,
        left_right_consistent=consistent,
        texture_variance=texture,
    )


def evaluate_result(result, ground_truth_disparity, focal_length_px, baseline_m):
    """Return coverage, disparity, and finite-depth metrics against synthetic truth."""
    truth = np.asarray(ground_truth_disparity, dtype=np.float64)
    if truth.shape != result.disparity_px.shape or not np.all(np.isfinite(truth)):
        raise ValueError("ground truth must be a same-shaped finite disparity array")
    truth_depth = np.full(truth.shape, np.inf)
    positive = truth > 0
    truth_depth[positive] = focal_length_px * baseline_m / truth[positive]
    valid = result.valid_mask & positive
    count = int(valid.sum())
    reference_count = int(positive.sum())
    if count:
        disparity_error = np.abs(result.disparity_px - truth)[valid]
        depth_error = np.abs(result.depth_m[valid] - truth_depth[valid])
        mae = float(np.mean(disparity_error))
        outliers = float(np.mean(disparity_error > 1.0))
        rmse = float(np.sqrt(np.mean(depth_error ** 2)))
        p95 = float(np.percentile(depth_error, 95))
    else:
        mae = outliers = rmse = p95 = 0.0
    return {
        "valid_samples": count,
        "reference_samples": reference_count,
        "coverage": count / max(reference_count, 1),
        "disparity_mae_px": mae,
        "disparity_outlier_fraction": outliers,
        "depth_rmse_m": rmse,
        "depth_error_p95_m": p95,
        "invalid_depth_samples": int((~np.isfinite(result.depth_m)).sum()),
    }


def run_ab(left, right, ground_truth_disparity, config=StereoConfig(), *, repetitions=3):
    """Run raw and confidence-masked estimators on identical inputs."""
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions <= 0:
        raise ValueError("repetitions must be a positive integer")
    config = config if isinstance(config, StereoConfig) else StereoConfig(**config)
    report = {"schema": "aegis.stereo-depth-ab.v1", "repetitions": repetitions}
    for name, masked in (("raw", False), ("confidence_masked", True)):
        timings = []
        result = None
        for _ in range(repetitions):
            started = time.perf_counter()
            result = estimate_depth(left, right, config, apply_confidence_mask=masked)
            timings.append((time.perf_counter() - started) * 1000.0)
        report[name] = {
            **evaluate_result(result, ground_truth_disparity, config.focal_length_px, config.baseline_m),
            "runtime_ms_p50": float(np.percentile(timings, 50)),
            "runtime_ms_max": max(timings),
        }
    report["interpretation"] = (
        "Deterministic synthetic rectified-stereo A/B evidence only. Coverage and "
        "correctness must be reviewed together. Host timing is not camera, Orin, "
        "HITL, real-time, or flight evidence."
    )
    return report
