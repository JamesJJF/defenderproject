"""Standalone camera-delay/dropout and deterministic replay-verification A/B.

The synthetic trace contains decisions and metadata only. It has no production
camera, transport, guidance, mission-commit, offboard, arming, actuation,
target-selection, or flight-authorization coupling.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

_SCHEMA = "aegis.camera-replay-ab.v1"
_VALIDATION_SCHEMA = "aegis.camera-replay-validation.v1"
_DROP_REASONS = {"forced-dropout", "backpressure"}
_FRAME_FIELDS = {"capture_index", "frame_id", "capture_step", "delivery_step"}
_DROP_FIELDS = {"capture_index", "capture_step", "reason", "pending_depth"}
_PROOF_SCOPE = (
    "Synthetic deterministic replay consistency only; not sensor provenance, "
    "online timing, physical camera, Orin, HITL, real-time, or flight evidence."
)


@dataclass(frozen=True)
class CameraConfig:
    """Deterministic synthetic capture and render-queue configuration."""

    physics_hz: int = 120
    capture_count: int = 32
    frame_interval_steps: int = 4
    render_delay_steps: int = 8
    max_pending: int = 3
    max_age_steps: int = 12
    forced_drops: tuple[int, ...] = (7, 19)
    delay_overrides: tuple[tuple[int, int], ...] = ((2, 24), (3, 24))

    def __post_init__(self):
        for name in (
            "physics_hz", "capture_count", "frame_interval_steps",
            "render_delay_steps", "max_pending", "max_age_steps",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        forced_drops = tuple(self.forced_drops)
        overrides = tuple(tuple(item) for item in self.delay_overrides)
        if len(set(forced_drops)) != len(forced_drops) or any(
            isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < self.capture_count
            for index in forced_drops
        ):
            raise ValueError("forced_drops must contain unique valid capture indices")
        if len({index for index, _ in overrides}) != len(overrides):
            raise ValueError("delay_overrides must contain unique capture indices")
        for item in overrides:
            if len(item) != 2:
                raise ValueError("delay_overrides entries must be index/delay pairs")
            index, delay = item
            if (
                isinstance(index, bool) or not isinstance(index, int)
                or not 0 <= index < self.capture_count
                or isinstance(delay, bool) or not isinstance(delay, int)
                or delay < self.render_delay_steps
            ):
                raise ValueError("delay_overrides require valid indices and delays >= render_delay_steps")
        if set(forced_drops) & {index for index, _ in overrides}:
            raise ValueError("forced drops and delay overrides must not overlap")
        object.__setattr__(self, "forced_drops", forced_drops)
        object.__setattr__(self, "delay_overrides", overrides)


def simulate_camera(config=CameraConfig()):
    """Return delivered frames, dropped captures, and bounded-queue statistics."""
    config = config if isinstance(config, CameraConfig) else CameraConfig(**config)
    forced = set(config.forced_drops)
    delays = dict(config.delay_overrides)
    pending = []
    frames = []
    drops = []
    max_pending_depth = 0
    final_step = (
        (config.capture_count - 1) * config.frame_interval_steps
        + max([config.render_delay_steps, *delays.values()])
    )
    for step in range(final_step + 1):
        ready = sorted(
            (item for item in pending if item["ready_step"] == step),
            key=lambda item: item["capture_index"],
        )
        if ready:
            ready_ids = {item["capture_index"] for item in ready}
            pending = [item for item in pending if item["capture_index"] not in ready_ids]
            for item in ready:
                frames.append({
                    "capture_index": item["capture_index"],
                    "frame_id": len(frames),
                    "capture_step": item["capture_step"],
                    "delivery_step": step,
                })
        capture_index, capture_remainder = divmod(step, config.frame_interval_steps)
        if capture_remainder or capture_index >= config.capture_count:
            continue
        capture = {"capture_index": capture_index, "capture_step": step}
        if capture_index in forced:
            drops.append({**capture, "reason": "forced-dropout", "pending_depth": len(pending)})
        elif len(pending) >= config.max_pending:
            drops.append({**capture, "reason": "backpressure", "pending_depth": len(pending)})
        else:
            pending.append({
                **capture,
                "ready_step": step + delays.get(capture_index, config.render_delay_steps),
            })
            max_pending_depth = max(max_pending_depth, len(pending))
    if pending:
        raise RuntimeError("synthetic camera replay ended with pending frames")
    stats = {
        "max_pending_depth": max_pending_depth,
        "backpressure_drops": sum(drop["reason"] == "backpressure" for drop in drops),
        "forced_drops": sum(drop["reason"] == "forced-dropout" for drop in drops),
    }
    return frames, drops, stats


def _p95(values):
    ordered = sorted(values)
    return ordered[max(0, (95 * len(ordered) + 99) // 100 - 1)] if ordered else 0


def evaluate_ab(frames, drops, stats, config=CameraConfig()):
    """Compare arrival-reset and capture-time freshness on identical deliveries."""
    config = config if isinstance(config, CameraConfig) else CameraConfig(**config)
    ages = [frame["delivery_step"] - frame["capture_step"] for frame in frames]
    stale = [age > config.max_age_steps for age in ages]
    capture_steps = [frame["capture_step"] for frame in frames]
    return {
        "delivered_frames": len(frames),
        "dropped_captures": len(drops),
        **stats,
        "consecutive_frame_ids": all(frame["frame_id"] == index for index, frame in enumerate(frames)),
        "timestamp_gap_count": sum(
            later - earlier > config.frame_interval_steps
            for earlier, later in zip(capture_steps, capture_steps[1:])
        ),
        "arrival_reset": {
            "accepted_frames": len(frames),
            "stale_accepted_frames": sum(stale),
            "accepted_capture_age_p95_steps": _p95(ages),
            "accepted_capture_age_max_steps": max(ages, default=0),
        },
        "capture_time": {
            "accepted_frames": sum(not is_stale for is_stale in stale),
            "stale_accepted_frames": 0,
            "rejected_stale_frames": sum(stale),
            "accepted_capture_age_p95_steps": _p95([
                age for age, is_stale in zip(ages, stale) if not is_stale
            ]),
            "accepted_capture_age_max_steps": max(
                (age for age, is_stale in zip(ages, stale) if not is_stale),
                default=0,
            ),
        },
    }


def _canonical(document):
    return json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _checksum(document):
    payload = dict(document)
    payload.pop("sha256", None)
    return hashlib.sha256(_canonical(payload)).hexdigest()


def build_recording(config=CameraConfig()):
    """Build a self-contained synthetic recording and its A/B replay summary."""
    config = config if isinstance(config, CameraConfig) else CameraConfig(**config)
    frames, drops, stats = simulate_camera(config)
    document = {
        "schema": _SCHEMA,
        "config": asdict(config),
        "frames": frames,
        "drops": drops,
        "summary": evaluate_ab(frames, drops, stats, config),
        "proof_scope": _PROOF_SCOPE,
        "hardware_actuation_authorized": False,
    }
    document["sha256"] = _checksum(document)
    return document


def _mapping(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _integer(mapping, key, label, *, minimum=0):
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label}.{key} must be an integer of at least {minimum}")
    return value


def _validate_document(document):
    document = _mapping(document, "recording")
    required = {
        "schema", "config", "frames", "drops", "summary", "proof_scope",
        "hardware_actuation_authorized", "sha256",
    }
    if set(document) != required:
        raise ValueError("recording fields do not match the versioned schema")
    if document["schema"] != _SCHEMA:
        raise ValueError(f"recording schema must be {_SCHEMA}")
    if document["hardware_actuation_authorized"] is not False:
        raise ValueError("hardware actuation must remain unauthorized")
    if document["proof_scope"] != _PROOF_SCOPE:
        raise ValueError("proof_scope does not match the versioned replay contract")
    if not isinstance(document["sha256"], str) or len(document["sha256"]) != 64:
        raise ValueError("sha256 must be a 64-character digest")
    config = _mapping(document["config"], "config")
    try:
        config = CameraConfig(**config)
    except TypeError as exc:
        raise ValueError(f"invalid camera config: {exc}") from exc
    for name, fields in (("frames", _FRAME_FIELDS), ("drops", _DROP_FIELDS)):
        if not isinstance(document[name], list):
            raise ValueError(f"{name} must be a list")
        for index, item in enumerate(document[name]):
            item = _mapping(item, f"{name}[{index}]")
            if set(item) != fields:
                raise ValueError(f"{name}[{index}] fields do not match the schema")
            for key in fields - {"reason"}:
                _integer(item, key, f"{name}[{index}]")
            if name == "drops" and item["reason"] not in _DROP_REASONS:
                raise ValueError(f"drops[{index}].reason is unsupported")
    _mapping(document["summary"], "summary")
    return config


def verify_replay(document):
    """Recompute the synthetic trace, A/B metrics, and checksum; never authenticate."""
    try:
        config = _validate_document(document)
        expected_frames, expected_drops, stats = simulate_camera(config)
        expected_summary = evaluate_ab(expected_frames, expected_drops, stats, config)
        reasons = []
        if document["frames"] != expected_frames or document["drops"] != expected_drops:
            reasons.append("frame/drop trace does not match deterministic replay")
        if _canonical(document["summary"]) != _canonical(expected_summary):
            reasons.append("summary does not match deterministic replay")
        if document["sha256"] != _checksum(document):
            reasons.append("checksum does not match recording")
    except (ValueError, TypeError, RuntimeError) as exc:
        reasons = [str(exc)]
    return {
        "schema": _VALIDATION_SCHEMA,
        "valid": not reasons,
        "reasons": reasons,
        "proof_scope": (
            "Internal deterministic replay consistency only; no authenticity, camera-use, "
            "online-latency, hardware, HITL, real-time, or flight claim."
        ),
        "hardware_actuation_authorized": False,
    }
