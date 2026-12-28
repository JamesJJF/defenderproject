"""Versioned perception telemetry for an onboard companion computer."""

from __future__ import annotations

import json
import math
from numbers import Integral, Real


def _integral(value, label):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{label} must be an integer")
    return int(value)


SCHEMA = "aegis.companion-perception.v1"


def build_perception_packet(
    sequence: int,
    timestamp_ns: int,
    frame_id: str,
    image_size: tuple[int, int],
    detections: list[dict],
    *,
    source: str = "innomaker-uvc",
    model_id: str | None = None,
    timestamp_clock: str | None = None,
) -> dict:
    sequence = _integral(sequence, "sequence")
    timestamp_ns = _integral(timestamp_ns, "timestamp_ns")
    if sequence < 0 or timestamp_ns < 0:
        raise ValueError("sequence and timestamp_ns must be non-negative")
    if not isinstance(frame_id, str) or not frame_id.strip():
        raise ValueError("frame_id is required")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source is required")
    if not isinstance(image_size, (tuple, list)) or len(image_size) != 2:
        raise ValueError("image_size must contain width and height")
    width, height = (
        _integral(value, "image dimensions") for value in image_size
    )
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    normalized = []
    for detection in detections:
        confidence = detection["confidence"]
        if isinstance(confidence, bool) or not isinstance(confidence, Real):
            raise ValueError("detection confidence must be numeric")
        confidence = float(confidence)
        bbox = [float(value) for value in detection["bbox_xyxy"]]
        if len(bbox) != 4 or not all(math.isfinite(value) for value in bbox):
            raise ValueError("bbox_xyxy must contain four finite values")
        x1, y1, x2, y2 = bbox
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("detection confidence must be in [0, 1]")
        if not (0.0 <= x1 < x2 <= width and 0.0 <= y1 < y2 <= height):
            raise ValueError("detection bounding box is outside the image")
        class_id = _integral(detection["class_id"], "class_id")
        label = detection["label"]
        if not isinstance(label, str) or not label.strip():
            raise ValueError("detection label is required")
        normalized.append({
            "class_id": class_id,
            "label": label,
            "confidence": confidence,
            "bbox_xyxy": bbox,
        })
    packet = {
        "schema": SCHEMA,
        "sequence": int(sequence),
        "timestamp_ns": int(timestamp_ns),
        "frame_id": frame_id,
        "source": source,
        "image": {"width": width, "height": height},
        "detections": normalized,
    }
    if model_id is not None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        packet["model_id"] = model_id
    if timestamp_clock:
        if timestamp_clock not in {"monotonic", "recording-relative", "ptp"}:
            raise ValueError("unsupported timestamp clock")
        packet["timestamp_clock"] = timestamp_clock
    return packet


def encode_perception_packet(packet: dict) -> bytes:
    if packet.get("schema") != SCHEMA:
        raise ValueError(f"companion packet schema must be {SCHEMA}")
    return json.dumps(
        packet, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
