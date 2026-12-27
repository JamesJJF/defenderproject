"""Response-time and fault-injection tests for bounded recording writes."""

import json
import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from integration.tactical_stream import BoundedRecordingWriter, TacticalUdpPublisher, UdpEndpoint


class _Stream:
    def __init__(self, *, error=None, short=False):
        self.records = []
        self.flushes = 0
        self.error = error
        self.short = short
        self.closed = False

    def write(self, payload):
        if self.error is not None:
            raise self.error
        if self.short:
            return len(payload) - 1
        self.records.append(payload)
        return len(payload)

    def flush(self):
        self.flushes += 1

    def close(self):
        self.closed = True


class _Socket:
    def __init__(self):
        self.payloads = []

    def sendto(self, payload, _endpoint):
        self.payloads.append(payload)


def _publisher(recording):
    publisher = TacticalUdpPublisher.__new__(TacticalUdpPublisher)
    publisher.endpoint = UdpEndpoint("127.0.0.1", 49000)
    publisher._sequence = 0
    publisher._socket = _Socket()
    publisher._recording = recording
    publisher.mission_id = "test-mission"
    return publisher


def _state():
    return {
        "mission_time_s": 1.25,
        "timestamp_clock": "simulation-relative",
        "status": "TRACKING",
        "site": "test-site",
        "guidance": "apn",
        "coordinate_frame": {
            "type": "local-tangent-plane",
            "axes": "ENU",
            "position_unit": "m",
            "velocity_unit": "m/s",
            "orientation": "xyzw",
        },
        "georeference": {
            "origin": {"latitude": 43.0, "longitude": -79.0, "altitude_m": 0.0},
            "status": "placeholder",
        },
        "terrain": {"source": "test", "collision_authoritative": True},
        "tracks": {
            "intruder": {
                "id": "track-1",
                "role": "intruder",
                "asset_id": "test-target",
                "type": "quadcopter",
                "position_enu_m": [100.0, 200.0, 50.0],
                "velocity_enu_mps": [-10.0, 0.0, 0.0],
                "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
            },
            "interceptor": None,
        },
    }


def test_nonblocking_submission_and_overflow_accounting(tmp_path):
    started = threading.Event()
    stream = _Stream()

    def slow_write():
        started.set()
        time.sleep(0.02)

    writer = BoundedRecordingWriter(
        tmp_path / "capture.jsonl",
        capacity=1,
        stream=stream,
        on_write=slow_write,
    )
    assert writer.submit(b"first\n")
    assert started.wait(1.0)
    assert writer.submit(b"second\n")
    assert not writer.submit(b"third\n")
    assert not writer.submit(b"fourth\n")
    writer.close()
    stats = writer.stats()
    assert stats["dropped_on_full"] == 2
    assert stats["dropped_on_error"] == 0
    assert stats["written"] == 2
    assert stream.records == [b"first\n", b"second\n"]
    assert stats["complete"]


def test_close_drains_records_in_submission_order(tmp_path):
    stream = _Stream()
    writer = BoundedRecordingWriter(tmp_path / "capture.jsonl", capacity=16, stream=stream)
    for index in range(10):
        assert writer.submit((json.dumps({"sequence": index}) + "\n").encode())
    writer.close()
    assert [json.loads(record)["sequence"] for record in stream.records] == list(range(10))
    assert writer.stats()["complete"]
    assert not writer.stats()["worker_alive"]


def test_write_failure_is_visible_and_counted(tmp_path):
    stream = _Stream(error=OSError("disk full"))
    writer = BoundedRecordingWriter(tmp_path / "capture.jsonl", stream=stream)
    writer.submit(b"first\n")
    deadline = time.monotonic() + 2.0
    while writer.stats()["error"] is None and time.monotonic() < deadline:
        time.sleep(0.005)
    with pytest.raises(OSError, match="disk full"):
        writer.submit(b"second\n")
    with pytest.raises(OSError, match="disk full"):
        writer.close()
    stats = writer.stats()
    assert stats["dropped_on_error"] == 1
    assert not stats["complete"]


def test_short_write_is_a_failure(tmp_path):
    stream = _Stream(short=True)
    writer = BoundedRecordingWriter(tmp_path / "capture.jsonl", stream=stream)
    writer.submit(b"first\n")
    with pytest.raises(OSError, match="short capture write"):
        writer.close()


def test_close_timeout_does_not_hide_later_drain(tmp_path):
    stream = _Stream()
    writer = BoundedRecordingWriter(
        tmp_path / "capture.jsonl",
        stream=stream,
        on_write=lambda: time.sleep(0.1),
    )
    writer.submit(b"first\n")
    with pytest.raises(TimeoutError):
        writer.close(timeout_s=0.001)
    writer.close(timeout_s=1.0)
    assert writer.stats()["complete"]
    assert stream.records == [b"first\n"]


def test_async_publish_has_lower_response_time_than_sync_flush(tmp_path):
    class SlowSyncRecording:
        def submit(self, _payload):
            time.sleep(0.005)

        def close(self):
            pass

    synchronous = _publisher(SlowSyncRecording())
    sync_samples = []
    for _ in range(5):
        started = time.perf_counter()
        synchronous.publish(_state())
        sync_samples.append(time.perf_counter() - started)

    stream = _Stream()
    writer = BoundedRecordingWriter(
        tmp_path / "capture.jsonl",
        capacity=2,
        stream=stream,
        on_write=lambda: time.sleep(0.005),
    )
    asynchronous = _publisher(writer)
    async_samples = []
    for _ in range(5):
        started = time.perf_counter()
        asynchronous.publish(_state())
        async_samples.append(time.perf_counter() - started)
    writer.close()

    assert sum(async_samples) < sum(sync_samples) / 2.0
    assert [json.loads(payload)["sequence"] for payload in asynchronous._socket.payloads] == list(range(5))
    assert writer.stats()["complete"]
