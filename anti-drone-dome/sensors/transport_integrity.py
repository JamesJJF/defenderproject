"""Standalone scheduled-dwell framing and transport-integrity accounting.

The codec is independent of production drivers. It preserves scheduled/actual
capture timestamps and clock domains, validates CRC-32, resynchronizes damaged
streams, and exposes all drops. CaptureSession removes partial raw recordings on
error so privacy-sensitive data is not retained after a failed run.
"""

from __future__ import annotations

import math
import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

CAPTURE_DWELL_SCHEMA = "aegis.capture-dwell.v1"
TRANSPORT_STATS_SCHEMA = "aegis.transport-integrity-stats.v1"
_MAGIC = b"AEG1"
_HEADER = struct.Struct("<4sIddB3xIdI")
_CLOCK_TO_ID = {
    "monotonic": 1,
    "simulation-relative": 2,
    "recording-relative": 3,
    "sensor-cycles": 4,
}
_ID_TO_CLOCK = {value: key for key, value in _CLOCK_TO_ID.items()}


@dataclass(frozen=True)
class CaptureFrame:
    sequence: int
    scheduled_capture_time_s: float
    actual_capture_time_s: float
    capture_clock: str
    sample_count: int
    sample_rate_hz: float
    payload: bytes

    def __post_init__(self):
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int) or self.sequence < 0:
            raise ValueError("sequence must be a non-negative integer")
        for name, value in (
            ("scheduled_capture_time_s", self.scheduled_capture_time_s),
            ("actual_capture_time_s", self.actual_capture_time_s),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.actual_capture_time_s < self.scheduled_capture_time_s:
            raise ValueError("actual capture time must not precede scheduled time")
        if self.capture_clock not in _CLOCK_TO_ID:
            raise ValueError("unsupported capture clock")
        if isinstance(self.sample_count, bool) or not isinstance(self.sample_count, int) or self.sample_count <= 0:
            raise ValueError("sample_count must be a positive integer")
        if not math.isfinite(self.sample_rate_hz) or self.sample_rate_hz <= 0.0:
            raise ValueError("sample_rate_hz must be finite and positive")
        if not math.isfinite(self.dwell_duration_s):
            raise ValueError("dwell duration must be finite")
        if not isinstance(self.payload, bytes):
            raise TypeError("payload must be bytes")

    @property
    def late_s(self):
        return self.actual_capture_time_s - self.scheduled_capture_time_s

    @property
    def dwell_duration_s(self):
        return self.sample_count / self.sample_rate_hz

    def to_dict(self):
        return {
            "schema": CAPTURE_DWELL_SCHEMA,
            "sequence": self.sequence,
            "scheduled_capture_time_s": self.scheduled_capture_time_s,
            "actual_capture_time_s": self.actual_capture_time_s,
            "capture_clock": self.capture_clock,
            "late_ms": self.late_s * 1000.0,
            "sample_count": self.sample_count,
            "sample_rate_hz": self.sample_rate_hz,
            "dwell_duration_s": self.dwell_duration_s,
            "payload_bytes": len(self.payload),
        }


def encode_frame(frame: CaptureFrame) -> bytes:
    header = _HEADER.pack(
        _MAGIC,
        frame.sequence,
        frame.scheduled_capture_time_s,
        frame.actual_capture_time_s,
        _CLOCK_TO_ID[frame.capture_clock],
        frame.sample_count,
        frame.sample_rate_hz,
        len(frame.payload),
    )
    body = header + frame.payload
    return body + struct.pack("<I", zlib.crc32(body))


class StreamingFrameParser:
    """Incrementally parse bounded CRC frames with explicit failure counters."""

    def __init__(self, *, max_payload_bytes=1_048_576, max_late_s=None, reject_late=False):
        if isinstance(max_payload_bytes, bool) or not isinstance(max_payload_bytes, int) or max_payload_bytes <= 0:
            raise ValueError("max_payload_bytes must be a positive integer")
        if max_late_s is not None and (not math.isfinite(max_late_s) or max_late_s < 0.0):
            raise ValueError("max_late_s must be finite and non-negative")
        self.max_payload_bytes = max_payload_bytes
        self.max_late_s = max_late_s
        self.reject_late = bool(reject_late)
        self._buffer = bytearray()
        self._last_sequence = None
        self.bytes_received = 0
        self.accepted_frames = 0
        self.dropped_frames = 0
        self.dropped_bytes = 0
        self.crc_errors = 0
        self.bad_frames = 0
        self.late_frames = 0
        self.missed_frames = 0
        self.resync_events = 0
        self.truncated_frames = 0

    def _resync(self, count, *, bad=False, crc=False):
        del self._buffer[:count]
        self.dropped_bytes += count
        self.dropped_frames += 1
        self.resync_events += 1
        if bad:
            self.bad_frames += 1
        if crc:
            self.crc_errors += 1

    def _drop_late(self, count):
        del self._buffer[:count]
        self.dropped_bytes += count
        self.dropped_frames += 1

    def feed(self, data):
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("stream data must be bytes-like")
        data = bytes(data)
        self.bytes_received += len(data)
        self._buffer.extend(data)
        frames = []
        while True:
            if len(self._buffer) < len(_MAGIC):
                break
            if not self._buffer.startswith(_MAGIC):
                index = self._buffer.find(_MAGIC)
                if index < 0:
                    index = max(0, len(self._buffer) - len(_MAGIC) + 1)
                self._resync(index, bad=True)
                continue
            if len(self._buffer) < _HEADER.size:
                break
            (
                _,
                sequence,
                scheduled,
                actual,
                clock_id,
                sample_count,
                sample_rate_hz,
                payload_bytes,
            ) = _HEADER.unpack_from(self._buffer)
            if payload_bytes > self.max_payload_bytes:
                self._resync(len(_MAGIC), bad=True)
                continue
            frame_size = _HEADER.size + payload_bytes + 4
            if len(self._buffer) < frame_size:
                break
            body = bytes(self._buffer[:frame_size - 4])
            expected_crc = struct.unpack_from("<I", self._buffer, frame_size - 4)[0]
            if zlib.crc32(body) != expected_crc:
                self._resync(len(_MAGIC), crc=True)
                continue
            try:
                frame = CaptureFrame(
                    sequence,
                    scheduled,
                    actual,
                    _ID_TO_CLOCK[clock_id],
                    sample_count,
                    sample_rate_hz,
                    body[_HEADER.size:],
                )
            except (KeyError, ValueError, TypeError):
                # CRC is valid, so the declared frame boundary is trustworthy.
                # Never scan this frame's payload for a new magic marker.
                self._resync(frame_size, bad=True)
                continue
            if self._last_sequence is not None:
                if sequence <= self._last_sequence:
                    self._resync(frame_size, bad=True)
                    continue
                self.missed_frames += sequence - self._last_sequence - 1
            self._last_sequence = sequence
            if self.max_late_s is not None and frame.late_s > self.max_late_s:
                self.late_frames += 1
                if self.reject_late:
                    self._drop_late(frame_size)
                    continue
            del self._buffer[:frame_size]
            self.accepted_frames += 1
            frames.append(frame)
        return frames

    def close(self):
        """Account for an unfinished frame at end of stream."""
        if self._buffer:
            self.truncated_frames += 1
            self.dropped_frames += 1
            self.dropped_bytes += len(self._buffer)
            self._buffer.clear()
        return self.stats()

    def stats(self):
        return {
            "schema": TRANSPORT_STATS_SCHEMA,
            "bytes_received": self.bytes_received,
            "accepted_frames": self.accepted_frames,
            "dropped_frames": self.dropped_frames,
            "dropped_bytes": self.dropped_bytes,
            "crc_errors": self.crc_errors,
            "bad_frames": self.bad_frames,
            "late_frames": self.late_frames,
            "missed_frames": self.missed_frames,
            "resync_events": self.resync_events,
            "truncated_frames": self.truncated_frames,
            "buffered_bytes": len(self._buffer),
        }


class CaptureSession:
    """Write framed captures and remove the partial raw file on error."""

    def __init__(self, path, *, delete_on_error=True, stream=None):
        self.path = Path(path)
        self.delete_on_error = bool(delete_on_error)
        descriptor = os.open(
            self.path,
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
            0o600,
        ) if stream is None else None
        self._stream = stream if stream is not None else os.fdopen(descriptor, "wb")
        self._closed = False

    def write(self, frame):
        if self._closed:
            raise RuntimeError("capture session is closed")
        encoded = encode_frame(frame)
        written = self._stream.write(encoded)
        if written is not None and written != len(encoded):
            raise OSError(f"short capture write: {written} of {len(encoded)} bytes")

    def close(self):
        if not self._closed:
            self._closed = True
            self._stream.close()

    def _cleanup_on_error(self):
        try:
            self.close()
        finally:
            if self.delete_on_error:
                self.path.unlink(missing_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is not None:
            self._cleanup_on_error()
        else:
            self.close()
        return False
