"""Fault-injection regressions for scheduled-dwell transport integrity."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sensors.transport_integrity import (
    CAPTURE_DWELL_SCHEMA,
    TRANSPORT_STATS_SCHEMA,
    CaptureFrame,
    CaptureSession,
    StreamingFrameParser,
    encode_frame,
)


def _frame(sequence=0, *, scheduled=1.0, actual=None, payload=b"observation"):
    return CaptureFrame(
        sequence,
        scheduled,
        scheduled + 0.004 if actual is None else actual,
        "sensor-cycles",
        160,
        16_000.0,
        payload,
    )


def test_round_trip_preserves_scheduled_dwell_metadata():
    parser = StreamingFrameParser()
    original = _frame()
    assert parser.feed(encode_frame(original)) == [original]
    metadata = original.to_dict()
    assert metadata["schema"] == CAPTURE_DWELL_SCHEMA
    assert metadata["late_ms"] == pytest.approx(4.0)
    assert metadata["dwell_duration_s"] == pytest.approx(0.01)
    assert metadata["payload_bytes"] == len(original.payload)
    assert parser.stats()["schema"] == TRANSPORT_STATS_SCHEMA
    assert parser.stats()["accepted_frames"] == 1


def test_every_split_point_produces_identical_frames():
    frames = [_frame(0), _frame(1, scheduled=2.0, payload=b"next")]
    stream = b"".join(encode_frame(frame) for frame in frames)
    for split in range(len(stream) + 1):
        parser = StreamingFrameParser()
        accepted = parser.feed(stream[:split]) + parser.feed(stream[split:])
        assert accepted == frames
        assert parser.stats()["buffered_bytes"] == 0


def test_crc_failure_is_counted_and_next_frame_recovers():
    damaged = bytearray(encode_frame(_frame(0)))
    damaged[-1] ^= 0xFF
    parser = StreamingFrameParser()
    accepted = parser.feed(damaged + encode_frame(_frame(1)))
    assert accepted == [_frame(1)]
    stats = parser.stats()
    assert stats["crc_errors"] == 1
    assert stats["dropped_frames"] >= 1
    assert stats["resync_events"] >= 1
    assert stats["accepted_frames"] == 1


def test_garbage_oversize_and_duplicate_frames_fail_closed():
    valid = encode_frame(_frame(7))
    oversized = bytearray(valid)
    oversized[40:44] = (2_000_000).to_bytes(4, "little")
    parser = StreamingFrameParser()
    accepted = parser.feed(b"garbage" + oversized + valid + valid)
    assert accepted == [_frame(7)]
    stats = parser.stats()
    assert stats["bad_frames"] >= 2
    assert stats["dropped_bytes"] > 0
    assert stats["dropped_frames"] >= 2


def test_duplicate_with_embedded_magic_cannot_inject_or_block_next_frame():
    nested = encode_frame(_frame(99))
    original = _frame(0, payload=b"AEG1" + nested)
    parser = StreamingFrameParser()
    assert parser.feed(encode_frame(original)) == [original]

    accepted = parser.feed(encode_frame(original) + encode_frame(_frame(1)))

    assert accepted == [_frame(1)]
    stats = parser.stats()
    assert stats["accepted_frames"] == 2
    assert stats["bad_frames"] == 1
    assert stats["buffered_bytes"] == 0


def test_late_rejection_and_sequence_gap_accounting():
    parser = StreamingFrameParser(max_late_s=0.002, reject_late=True)
    parser.feed(encode_frame(_frame(0, actual=1.004)))
    accepted = parser.feed(encode_frame(_frame(3, scheduled=2.0, actual=2.001)))
    assert accepted == [_frame(3, scheduled=2.0, actual=2.001)]
    stats = parser.stats()
    assert stats["late_frames"] == 1
    assert stats["missed_frames"] == 2
    assert stats["accepted_frames"] == 1
    assert stats["dropped_frames"] == 1


def test_truncated_stream_is_accounted_on_close():
    encoded = encode_frame(_frame())
    parser = StreamingFrameParser()
    assert parser.feed(encoded[:10]) == []
    stats = parser.close()
    assert stats["truncated_frames"] == 1
    assert stats["dropped_bytes"] == 10
    assert stats["buffered_bytes"] == 0


def test_successful_session_retains_complete_recording(tmp_path):
    path = tmp_path / "capture.aeg"
    with CaptureSession(path) as session:
        session.write(_frame())
    assert path.read_bytes() == encode_frame(_frame())
    parser = StreamingFrameParser()
    assert parser.feed(path.read_bytes()) == [_frame()]


def test_exception_closes_and_removes_partial_recording(tmp_path):
    path = tmp_path / "capture.aeg"
    stream = open(path, "wb")
    with pytest.raises(RuntimeError, match="injected"):
        with CaptureSession(path, stream=stream) as session:
            session.write(_frame())
            raise RuntimeError("injected")
    assert stream.closed
    assert not path.exists()


def test_write_failure_closes_and_removes_partial_recording(tmp_path):
    class FailingStream:
        def __init__(self):
            self.closed = False

        def write(self, _data):
            raise OSError("disk full")

        def close(self):
            self.closed = True

    stream = FailingStream()
    path = tmp_path / "capture.aeg"
    with pytest.raises(OSError, match="disk full"):
        with CaptureSession(path, stream=stream) as session:
            session.write(_frame())
    assert stream.closed
    assert not path.exists()


def test_short_write_closes_and_removes_partial_recording(tmp_path):
    class ShortStream:
        def __init__(self):
            self.closed = False

        def write(self, data):
            return max(0, len(data) - 1)

        def close(self):
            self.closed = True

    stream = ShortStream()
    path = tmp_path / "capture.aeg"
    with pytest.raises(OSError, match="short capture write"):
        with CaptureSession(path, stream=stream) as session:
            session.write(_frame())
    assert stream.closed
    assert not path.exists()


def test_invalid_metadata_and_session_state_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="actual capture"):
        _frame(actual=0.5)
    with pytest.raises(ValueError, match="sample_rate"):
        CaptureFrame(0, 1.0, 1.0, "monotonic", 1, 0.0, b"x")
    with pytest.raises(ValueError, match="dwell duration"):
        CaptureFrame(0, 1.0, 1.0, "monotonic", 1, 5e-324, b"x")
    session = CaptureSession(tmp_path / "capture.aeg")
    session.close()
    with pytest.raises(RuntimeError, match="closed"):
        session.write(_frame())
