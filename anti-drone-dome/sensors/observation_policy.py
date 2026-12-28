"""Standalone observation budgeting for offline policy evaluation.

The policy selects recorded observations; it does not control cameras, guidance,
or mission commit. ``all`` mode deliberately bypasses budgets. ``budgeted`` mode
enforces both frame and token limits with uniform, salience, or hybrid sampling.
Hybrid reserves half the frame budget for uniform freshness anchors, then fills
the remaining slots by salience.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True)
class ObservationFrame:
    index: int
    timestamp_s: float
    camera_id: str
    token_cost: int = 1
    motion_score: float = 0.0
    quality: float = 1.0

    def __post_init__(self):
        if isinstance(self.index, bool) or not isinstance(self.index, int) or self.index < 0:
            raise ValueError("frame index must be a non-negative integer")
        if not math.isfinite(self.timestamp_s) or self.timestamp_s < 0.0:
            raise ValueError("frame timestamp must be finite and non-negative")
        if not self.camera_id:
            raise ValueError("camera_id must be non-empty")
        if (
            isinstance(self.token_cost, bool)
            or not isinstance(self.token_cost, int)
            or self.token_cost <= 0
        ):
            raise ValueError("token_cost must be a positive integer")
        if not math.isfinite(self.motion_score) or self.motion_score < 0.0:
            raise ValueError("motion_score must be finite and non-negative")
        if not math.isfinite(self.quality) or not 0.0 <= self.quality <= 1.0:
            raise ValueError("quality must be in [0, 1]")


@dataclass(frozen=True)
class PolicySelection:
    frames: tuple[ObservationFrame, ...]
    tokens_used: int


class ObservationPolicy:
    """Deterministic frame/token budgeting with temporal-confidence decay."""

    def __init__(
        self,
        *,
        mode: str = "budgeted",
        frame_budget: int = 8,
        token_budget: int = 1024,
        temporal_decay_s: float = 0.5,
        camera_weights: Mapping[str, float] | None = None,
        sampling_strategy: str = "uniform",
    ):
        if mode not in {"all", "budgeted"}:
            raise ValueError("mode must be 'all' or 'budgeted'")
        if sampling_strategy not in {"uniform", "salience", "hybrid"}:
            raise ValueError("sampling_strategy must be 'uniform', 'salience', or 'hybrid'")
        if isinstance(frame_budget, bool) or not isinstance(frame_budget, int) or frame_budget <= 0:
            raise ValueError("frame_budget must be a positive integer")
        if isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget <= 0:
            raise ValueError("token_budget must be a positive integer")
        if not math.isfinite(temporal_decay_s) or temporal_decay_s <= 0.0:
            raise ValueError("temporal_decay_s must be finite and positive")
        weights = dict(camera_weights if camera_weights is not None else {"eo": 1.0})
        if not weights or any(not name for name in weights):
            raise ValueError("camera_weights must contain named cameras")
        if any(not math.isfinite(value) or value <= 0.0 for value in weights.values()):
            raise ValueError("camera weights must be finite and positive")
        self.mode = mode
        self.frame_budget = frame_budget
        self.token_budget = token_budget
        self.temporal_decay_s = float(temporal_decay_s)
        self.camera_weights = MappingProxyType(weights)
        self.sampling_strategy = sampling_strategy

    def _validate_sequence(self, frames):
        frames = tuple(frames)
        indices = set()
        previous_time = -1.0
        for frame in frames:
            if not isinstance(frame, ObservationFrame):
                raise TypeError("frames must contain ObservationFrame values")
            if frame.index in indices:
                raise ValueError("frame indices must be unique")
            if frame.timestamp_s < previous_time:
                raise ValueError("frame timestamps must be non-decreasing")
            if frame.camera_id not in self.camera_weights:
                raise ValueError(f"no weight configured for camera {frame.camera_id!r}")
            indices.add(frame.index)
            previous_time = frame.timestamp_s
        return frames

    def select(self, frames) -> PolicySelection:
        """Select a deterministic timestamp-ordered subset within both budgets."""
        frames = self._validate_sequence(frames)
        if not frames:
            return PolicySelection((), 0)
        if self.mode == "all":
            return PolicySelection(frames, sum(frame.token_cost for frame in frames))

        if self.sampling_strategy == "uniform":
            candidates = self._uniform_candidates(frames)
        elif self.sampling_strategy == "salience":
            candidates = self._salience_candidates(frames)
        else:
            candidates = self._hybrid_candidates(frames)
        selected = []
        tokens_used = 0
        for frame in candidates:
            if tokens_used + frame.token_cost <= self.token_budget:
                selected.append(frame)
                tokens_used += frame.token_cost
        selected.sort(key=lambda frame: (frame.timestamp_s, frame.index))
        return PolicySelection(
            tuple(selected),
            sum(frame.token_cost for frame in selected),
        )

    def _uniform_candidates(self, frames, count=None):
        count = min(self.frame_budget if count is None else count, len(frames))
        if count == len(frames):
            return list(frames)
        if count == 1:
            return [frames[(len(frames) - 1) // 2]]
        indices = sorted({
            round(step * (len(frames) - 1) / (count - 1))
            for step in range(count)
        })
        return [frames[index] for index in indices]

    def _hybrid_candidates(self, frames):
        budget = min(self.frame_budget, len(frames))
        anchors = self._uniform_candidates(frames, (budget + 1) // 2)
        ordered = list(anchors)
        selected_indices = {frame.index for frame in anchors}
        for frame in self._salience_candidates(frames):
            if len(ordered) >= budget:
                break
            if frame.index not in selected_indices:
                ordered.append(frame)
                selected_indices.add(frame.index)
        return ordered

    def _salience_candidates(self, frames):
        remaining = set(range(len(frames)))
        ordered = []
        last_selected_time = {}
        for _ in range(min(self.frame_budget, len(frames))):
            best_index = None
            best_priority = -1.0
            for index in sorted(remaining):
                frame = frames[index]
                previous = last_selected_time.get(frame.camera_id)
                novelty = (
                    1.0
                    if previous is None
                    else 1.0 - math.exp(
                        -abs(frame.timestamp_s - previous) / self.temporal_decay_s
                    )
                )
                priority = self.camera_weights[frame.camera_id] * (
                    frame.motion_score + novelty
                )
                if priority > best_priority:
                    best_index = index
                    best_priority = priority
            if best_index is None:
                break
            chosen = frames[best_index]
            ordered.append(chosen)
            last_selected_time[chosen.camera_id] = chosen.timestamp_s
            remaining.remove(best_index)
        return ordered

    def confidence(self, frame: ObservationFrame, now_s: float) -> float:
        """Return camera-weighted quality after exponential temporal decay."""
        if not math.isfinite(now_s) or now_s < frame.timestamp_s:
            raise ValueError("confidence time must be finite and not precede the frame")
        if frame.camera_id not in self.camera_weights:
            raise ValueError(f"no weight configured for camera {frame.camera_id!r}")
        age_s = now_s - frame.timestamp_s
        weighted_quality = min(
            1.0,
            frame.quality * self.camera_weights[frame.camera_id],
        )
        return weighted_quality * math.exp(-age_s / self.temporal_decay_s)
