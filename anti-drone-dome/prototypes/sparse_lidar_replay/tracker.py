"""Bounded sparse patch tracking with support context and consistency gates.

This is an independent NumPy implementation of conventional template matching,
forward/backward verification, and median support-motion estimation. It uses no
external tracker source, model weights, or generated outputs. Ground truth is
accepted only by the scoring function, never by the tracker.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SparseTrackerConfig:
    matching_backend: str = "vectorized"
    template_radius: int = 3
    search_radius: int = 8
    support_radius_px: float = 20.0
    support_spacing_px: float = 10.0
    max_support_per_query: int = 8
    max_queries: int = 32
    max_frames: int = 125
    min_texture_variance: float = 1.0
    min_ncc: float = 0.65
    min_confidence: float = 0.02
    max_fb_error_px: float = 1.0
    motion_threshold_px: float = 2.0
    min_support_for_motion: int = 3

    def __post_init__(self) -> None:
        if self.matching_backend not in {"vectorized", "scalar"}:
            raise ValueError("matching_backend must be vectorized or scalar")
        for name in (
            "template_radius",
            "search_radius",
            "max_queries",
            "max_frames",
            "min_support_for_motion",
        ):
            _positive_int(getattr(self, name), name)
        if isinstance(self.max_support_per_query, bool) or not isinstance(
            self.max_support_per_query, int
        ) or self.max_support_per_query < 0:
            raise ValueError("max_support_per_query must be a non-negative integer")
        for name in (
            "support_radius_px",
            "support_spacing_px",
            "min_texture_variance",
            "max_fb_error_px",
            "motion_threshold_px",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("min_ncc", "min_confidence"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not -1.0 <= self.min_ncc <= 1.0:
            raise ValueError("min_ncc must be in [-1, 1]")
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")
        if self.support_radius_px < self.support_spacing_px:
            raise ValueError("support_radius_px must be at least support_spacing_px")


@dataclass(frozen=True)
class SparseTrackResult:
    positions_px: np.ndarray
    visible: np.ndarray
    confidence: np.ndarray
    relative_motion: np.ndarray
    motion_valid: np.ndarray
    query_index: np.ndarray
    is_query: np.ndarray

    def query_positions(self) -> np.ndarray:
        """Return positions in [frame, query, xy] order."""
        rows = [np.flatnonzero(self.is_query & (self.query_index == i))[0]
                for i in range(int(self.query_index.max()) + 1)]
        return np.stack([self.positions_px[:, row, :] for row in rows], axis=1)

    def query_visible(self) -> np.ndarray:
        rows = [np.flatnonzero(self.is_query & (self.query_index == i))[0]
                for i in range(int(self.query_index.max()) + 1)]
        return np.stack([self.visible[:, row] for row in rows], axis=1)

    def query_motion(self) -> tuple[np.ndarray, np.ndarray]:
        rows = [np.flatnonzero(self.is_query & (self.query_index == i))[0]
                for i in range(int(self.query_index.max()) + 1)]
        moving = np.stack([self.relative_motion[:, row] for row in rows], axis=1)
        valid = np.stack([self.motion_valid[:, row] for row in rows], axis=1)
        return moving, valid


@dataclass(frozen=True)
class _Match:
    position_px: np.ndarray
    ncc: float
    confidence: float
    matched: bool


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _inside_template(point: np.ndarray, shape: tuple[int, int], radius: int) -> bool:
    x, y = np.rint(point).astype(int)
    height, width = shape
    return radius <= x < width - radius and radius <= y < height - radius


def _texture_variance(image: np.ndarray, point: np.ndarray, radius: int) -> float:
    if not _inside_template(point, image.shape, radius):
        return 0.0
    x, y = np.rint(point).astype(int)
    patch = np.asarray(image[y - radius:y + radius + 1, x - radius:x + radius + 1], dtype=np.float64)
    return float(np.var(patch))


def _subpixel_offset(values: np.ndarray) -> float:
    left, center, right = (float(value) for value in values)
    if not np.all(np.isfinite(values)):
        return 0.0
    denominator = left - 2.0 * center + right
    if denominator >= -1e-15:
        return 0.0
    offset = 0.5 * (left - right) / denominator
    return float(np.clip(offset, -0.5, 0.5)) if math.isfinite(offset) else 0.0


def _match_template(
    source: np.ndarray,
    source_point: np.ndarray,
    destination: np.ndarray,
    destination_center: np.ndarray,
    config: SparseTrackerConfig,
) -> _Match:
    if config.matching_backend == "scalar":
        return _match_template_scalar(source, source_point, destination, destination_center, config)
    invalid = _Match(np.asarray(destination_center, dtype=np.float64), -1.0, 0.0, False)
    radius = config.template_radius
    search = config.search_radius
    if not _inside_template(source_point, source.shape, radius):
        return invalid
    if not np.all(np.isfinite(destination_center)):
        return invalid
    center_x, center_y = np.rint(destination_center).astype(int)
    height, width = destination.shape
    extent = radius + search
    if not (extent <= center_x < width - extent and extent <= center_y < height - extent):
        return invalid

    source_x, source_y = np.rint(source_point).astype(int)
    template = np.asarray(
        source[source_y - radius:source_y + radius + 1, source_x - radius:source_x + radius + 1],
        dtype=np.float64,
    )
    template_zero_mean = template - template.mean()
    template_energy = float(np.sum(template_zero_mean ** 2))
    if template_energy / template.size < config.min_texture_variance:
        return invalid

    size = 2 * search + 1
    # Vectorize the bounded candidate set, not the frame/query dimensions. This
    # preserves a small, predictable temporary allocation for each point.
    region = np.asarray(
        destination[center_y - extent:center_y + extent + 1, center_x - extent:center_x + extent + 1],
        dtype=np.float64,
    )
    windows = np.lib.stride_tricks.sliding_window_view(region, template.shape)
    candidate_zero_mean = windows - windows.mean(axis=(-2, -1), keepdims=True)
    candidate_energy = np.sum(candidate_zero_mean ** 2, axis=(-2, -1))
    numerator = np.einsum("ijkl,kl->ij", candidate_zero_mean, template_zero_mean, optimize=False)
    denominator = np.sqrt(template_energy * candidate_energy)
    scores = np.full(denominator.shape, -1.0, dtype=np.float64)
    np.divide(numerator, denominator, out=scores, where=denominator > 0.0)
    flat_scores = scores.ravel()
    best_flat_index = int(np.argmax(flat_scores))
    best_index = np.unravel_index(best_flat_index, scores.shape)
    best_score = float(flat_scores[best_flat_index])
    second_score = float(np.partition(flat_scores, -2)[-2])

    best_row, best_column = best_index
    best_x = center_x - search + best_column
    best_y = center_y - search + best_row
    if 0 < best_row < size - 1 and 0 < best_column < size - 1:
        offset_x = _subpixel_offset(scores[best_row, best_column - 1:best_column + 2])
        offset_y = _subpixel_offset(scores[best_row - 1:best_row + 2, best_column])
    else:
        offset_x = offset_y = 0.0
    uniqueness = max(0.0, best_score - second_score) if math.isfinite(second_score) else 1.0
    confidence = float(np.clip(best_score, 0.0, 1.0) * np.clip(uniqueness / 0.05, 0.0, 1.0))
    return _Match(
        np.array([best_x + offset_x, best_y + offset_y], dtype=np.float64),
        float(best_score),
        confidence,
        True,
    )


def _match_template_scalar(
    source: np.ndarray,
    source_point: np.ndarray,
    destination: np.ndarray,
    destination_center: np.ndarray,
    config: SparseTrackerConfig,
) -> _Match:
    """Reference loop implementation for trusted baseline and differential A/B."""
    invalid = _Match(np.asarray(destination_center, dtype=np.float64), -1.0, 0.0, False)
    radius = config.template_radius
    search = config.search_radius
    if not _inside_template(source_point, source.shape, radius) or not np.all(np.isfinite(destination_center)):
        return invalid
    center_x, center_y = np.rint(destination_center).astype(int)
    height, width = destination.shape
    extent = radius + search
    if not (extent <= center_x < width - extent and extent <= center_y < height - extent):
        return invalid
    source_x, source_y = np.rint(source_point).astype(int)
    template = np.asarray(
        source[source_y - radius:source_y + radius + 1, source_x - radius:source_x + radius + 1],
        dtype=np.float64,
    )
    template_zero_mean = template - template.mean()
    template_energy = float(np.sum(template_zero_mean ** 2))
    if template_energy / template.size < config.min_texture_variance:
        return invalid
    size = 2 * search + 1
    scores = np.full((size, size), -np.inf, dtype=np.float64)
    best_score = -np.inf
    second_score = -np.inf
    best_index = (0, 0)
    for row, y in enumerate(range(center_y - search, center_y + search + 1)):
        for column, x in enumerate(range(center_x - search, center_x + search + 1)):
            candidate = np.asarray(
                destination[y - radius:y + radius + 1, x - radius:x + radius + 1],
                dtype=np.float64,
            )
            candidate_zero_mean = candidate - candidate.mean()
            denominator = math.sqrt(template_energy * float(np.sum(candidate_zero_mean ** 2)))
            score = float(np.sum(template_zero_mean * candidate_zero_mean) / denominator) if denominator > 0.0 else -1.0
            scores[row, column] = score
            if score > best_score:
                second_score = best_score
                best_score = score
                best_index = (row, column)
            elif score > second_score:
                second_score = score
    best_row, best_column = best_index
    best_x = center_x - search + best_column
    best_y = center_y - search + best_row
    if 0 < best_row < size - 1 and 0 < best_column < size - 1:
        offset_x = _subpixel_offset(scores[best_row, best_column - 1:best_column + 2])
        offset_y = _subpixel_offset(scores[best_row - 1:best_row + 2, best_column])
    else:
        offset_x = offset_y = 0.0
    uniqueness = max(0.0, best_score - second_score) if math.isfinite(second_score) else 1.0
    confidence = float(np.clip(best_score, 0.0, 1.0) * np.clip(uniqueness / 0.05, 0.0, 1.0))
    return _Match(
        np.array([best_x + offset_x, best_y + offset_y], dtype=np.float64),
        float(best_score),
        confidence,
        True,
    )


def _build_points(
    queries: np.ndarray,
    image_shape: tuple[int, int],
    config: SparseTrackerConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    query_count = queries.shape[0]
    if query_count == 0 or query_count > config.max_queries:
        raise ValueError(f"query count must be in [1, {config.max_queries}]")
    if not np.all(np.isfinite(queries)):
        raise ValueError("queries must contain only finite values")
    points: list[tuple[float, float]] = []
    query_indices: list[int] = []
    query_flags: list[bool] = []
    spacing = config.support_spacing_px
    reach = int(math.ceil(config.support_radius_px / spacing))
    for query_index, query in enumerate(queries):
        if not _inside_template(query, image_shape, config.template_radius):
            raise ValueError("every query must fit a complete reference template")
        points.append((float(query[0]), float(query[1])))
        query_indices.append(query_index)
        query_flags.append(True)
        candidates: list[tuple[float, float, float, float]] = []
        for offset_y in range(-reach, reach + 1):
            for offset_x in range(-reach, reach + 1):
                dx = offset_x * spacing
                dy = offset_y * spacing
                distance = math.hypot(dx, dy)
                if distance == 0.0 or distance > config.support_radius_px:
                    continue
                candidate = query + np.array([dx, dy])
                if _inside_template(candidate, image_shape, config.template_radius):
                    candidates.append((distance, dy, dx, 0.0))
        candidates.sort()
        for _, dy, dx, _ in candidates[:config.max_support_per_query]:
            points.append((float(query[0] + dx), float(query[1] + dy)))
            query_indices.append(query_index)
            query_flags.append(False)
    return (
        np.asarray(points, dtype=np.float64),
        np.asarray(query_indices, dtype=np.int64),
        np.asarray(query_flags, dtype=bool),
    )


def track_sparse_points(
    frames: np.ndarray,
    queries_xy: np.ndarray,
    config: SparseTrackerConfig = SparseTrackerConfig(),
) -> SparseTrackResult:
    """Track a bounded clip; invisible tracks retain finite predicted positions."""
    config = config if isinstance(config, SparseTrackerConfig) else SparseTrackerConfig(**config)
    frames = np.asarray(frames)
    queries = np.asarray(queries_xy, dtype=np.float64)
    if frames.ndim != 3:
        raise ValueError("frames must have shape [frame, height, width]")
    frame_count, height, width = frames.shape
    if frame_count > config.max_frames:
        raise ValueError(f"frame count exceeds the configured {config.max_frames}-frame window")
    if min(height, width) < 2 * (config.template_radius + config.search_radius) + 1:
        raise ValueError("images are too small for the configured template and search window")
    if (
        not np.issubdtype(frames.dtype, np.number)
        or np.issubdtype(frames.dtype, np.complexfloating)
        or not np.all(np.isfinite(frames))
    ):
        raise ValueError("frames must contain only finite real numeric values")
    if queries.ndim != 2 or queries.shape[1] != 2:
        raise ValueError("queries_xy must have shape [query, 2]")

    points, query_index, is_query = _build_points(queries, (height, width), config)
    point_count = len(points)
    positions = np.empty((frame_count, point_count, 2), dtype=np.float64)
    visible = np.zeros((frame_count, point_count), dtype=bool)
    confidence = np.zeros((frame_count, point_count), dtype=np.float64)
    relative_motion = np.zeros((frame_count, point_count), dtype=bool)
    motion_valid = np.zeros((frame_count, point_count), dtype=bool)
    positions[0] = points
    for index, point in enumerate(points):
        visible[0, index] = _texture_variance(frames[0], point, config.template_radius) >= config.min_texture_variance
        confidence[0, index] = float(visible[0, index])

    last_position = points.copy()
    velocity = np.zeros_like(points)
    missed_frames = np.zeros(point_count, dtype=np.int64)
    for frame_index in range(1, frame_count):
        for point_index, point in enumerate(points):
            if not visible[0, point_index]:
                positions[frame_index, point_index] = last_position[point_index]
                continue
            prediction = last_position[point_index] + velocity[point_index] * (missed_frames[point_index] + 1)
            forward = _match_template(frames[0], point, frames[frame_index], prediction, config)
            if not forward.matched:
                positions[frame_index, point_index] = prediction
                missed_frames[point_index] += 1
                continue
            backward = _match_template(frames[frame_index], forward.position_px, frames[0], point, config)
            fb_error = float(np.linalg.norm(backward.position_px - point)) if backward.matched else math.inf
            fb_confidence = max(0.0, 1.0 - fb_error / config.max_fb_error_px)
            score = min(forward.confidence, backward.confidence) * fb_confidence
            valid = (
                backward.matched
                and forward.ncc >= config.min_ncc
                and backward.ncc >= config.min_ncc
                and fb_error <= config.max_fb_error_px
                and score >= config.min_confidence
            )
            positions[frame_index, point_index] = forward.position_px if valid else prediction
            confidence[frame_index, point_index] = score if math.isfinite(score) else 0.0
            if valid:
                elapsed = missed_frames[point_index] + 1
                velocity[point_index] = (forward.position_px - last_position[point_index]) / elapsed
                last_position[point_index] = forward.position_px
                missed_frames[point_index] = 0
                visible[frame_index, point_index] = True
            else:
                missed_frames[point_index] += 1

    for frame_index in range(frame_count):
        for index in range(queries.shape[0]):
            group = np.flatnonzero(query_index == index)
            query_row = group[is_query[group]][0]
            support_rows = group[~is_query[group]]
            support_valid = visible[frame_index, support_rows]
            valid_rows = support_rows[support_valid]
            if len(valid_rows) < config.min_support_for_motion or not visible[frame_index, query_row]:
                continue
            support_displacement = positions[frame_index, valid_rows] - points[valid_rows]
            camera_displacement = np.median(support_displacement, axis=0)
            query_displacement = positions[frame_index, query_row] - points[query_row]
            residual = float(np.linalg.norm(query_displacement - camera_displacement))
            motion_valid[frame_index, query_row] = True
            relative_motion[frame_index, query_row] = residual > config.motion_threshold_px

    return SparseTrackResult(
        positions,
        visible,
        confidence,
        relative_motion,
        motion_valid,
        query_index,
        is_query,
    )


def _error_summary(errors: np.ndarray) -> tuple[float | None, float | None, float | None]:
    if errors.size == 0:
        return None, None, None
    return (
        float(np.sqrt(np.mean(errors ** 2))),
        float(np.percentile(errors, 95)),
        float(np.max(errors)),
    )


def _standard_tracking_metrics(
    errors: np.ndarray,
    predicted_visible: np.ndarray,
    truth_visible: np.ndarray,
    evaluation_mask: np.ndarray,
    thresholds_px: tuple[int, ...],
) -> dict[str, float | None]:
    """Compute TAP-Vid-style metrics for one already scaled video."""
    if not thresholds_px:
        raise ValueError("at least one standard tracking threshold is required")
    if not np.any(evaluation_mask):
        raise ValueError("evaluation_mask must select at least one point-frame")
    occlusion_accuracy = float(np.mean(predicted_visible[evaluation_mask] == truth_visible[evaluation_mask]))
    visible_count = int(np.count_nonzero(truth_visible & evaluation_mask))
    fractions = []
    jaccards = []
    metrics: dict[str, float | None] = {"occlusion_accuracy": occlusion_accuracy}
    for threshold in thresholds_px:
        if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold <= 0:
            raise ValueError("standard tracking thresholds must be positive integers")
        within = errors < threshold
        correct = within & truth_visible & evaluation_mask
        true_positives = int(np.count_nonzero(correct & predicted_visible))
        false_positives = int(np.count_nonzero(
            evaluation_mask & predicted_visible & (~truth_visible | ~within)
        ))
        fraction = float(np.count_nonzero(correct) / visible_count) if visible_count else None
        denominator = visible_count + false_positives
        jaccard = float(true_positives / denominator) if denominator else None
        metrics[f"pts_within_{threshold}"] = fraction
        metrics[f"jaccard_{threshold}"] = jaccard
        fractions.append(fraction)
        jaccards.append(jaccard)
    metrics["average_pts_within_thresh"] = float(np.mean(fractions)) if all(value is not None for value in fractions) else None
    metrics["average_jaccard"] = float(np.mean(jaccards)) if all(value is not None for value in jaccards) else None
    return metrics


def score_sparse_tracks(
    result: SparseTrackResult,
    truth_query_positions_px: np.ndarray,
    truth_query_moving: np.ndarray | None = None,
    *,
    truth_query_visible: np.ndarray | None = None,
    evaluation_mask: np.ndarray | None = None,
    thresholds_px: tuple[int, ...] = (1, 2, 4, 8, 16),
) -> dict[str, float | int | None]:
    """Score query tracks; truth is deliberately unavailable to the tracker."""
    truth = np.asarray(truth_query_positions_px, dtype=np.float64)
    predicted = result.query_positions()
    visible = result.query_visible()
    if truth.shape != predicted.shape or not np.all(np.isfinite(truth)):
        raise ValueError("truth query positions must be finite and match predicted track shape")
    errors = np.linalg.norm(predicted - truth, axis=2)
    rmse, p95, maximum = _error_summary(errors[visible])
    moving, motion_valid = result.query_motion()
    motion_accuracy = None
    if truth_query_moving is not None:
        truth_moving = np.asarray(truth_query_moving, dtype=bool)
        if truth_moving.shape != moving.shape:
            raise ValueError("truth_query_moving must match the query track shape")
        motion_accuracy = float(np.mean(moving[motion_valid] == truth_moving[motion_valid])) if np.any(motion_valid) else None
    standard_metrics: dict[str, float | None] = {}
    if truth_query_visible is not None:
        truth_visible = np.asarray(truth_query_visible)
        if truth_visible.shape != visible.shape:
            raise ValueError("truth_query_visible must match the query track shape")
        if not np.issubdtype(truth_visible.dtype, np.bool_) and not np.all(np.isfinite(truth_visible)):
            raise ValueError("truth_query_visible must contain finite visibility values")
        truth_visible = truth_visible.astype(bool)
        if evaluation_mask is None:
            selected = np.ones(visible.shape, dtype=bool)
        else:
            selected = np.asarray(evaluation_mask)
            if selected.shape != visible.shape or not np.all(np.isfinite(selected)):
                raise ValueError("evaluation_mask must be a finite query-track-shaped mask")
            selected = selected.astype(bool)
        standard_metrics = _standard_tracking_metrics(
            errors, visible, truth_visible, selected, thresholds_px
        )
    elif evaluation_mask is not None:
        raise ValueError("evaluation_mask requires truth_query_visible")
    return {
        "query_count": int(predicted.shape[1]),
        "frame_count": int(predicted.shape[0]),
        "visible_fraction": float(np.mean(visible)),
        "position_rmse_px": rmse,
        "position_p95_px": p95,
        "position_max_px": maximum,
        "motion_valid_fraction": float(np.mean(motion_valid)),
        "motion_accuracy": motion_accuracy,
        "nonfinite_output_count": int(
            np.count_nonzero(~np.isfinite(result.positions_px))
            + np.count_nonzero(~np.isfinite(result.confidence))
        ),
        **standard_metrics,
    }
