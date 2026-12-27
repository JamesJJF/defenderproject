"""Regression tests for bounded measurement delivery and timing."""

import os
import sys
import threading

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sensors.measurement_queue import LatestMeasurementQueue, QueuedMultiTargetRadar
from sensors.radar import MultiTargetRadar


class FakeClock:
    def __init__(self):
        self.value_ns = 0

    def __call__(self):
        return self.value_ns

    def advance(self, seconds):
        self.value_ns += int(seconds * 1e9)

    @property
    def seconds(self):
        return self.value_ns / 1e9


class AlwaysDetects:
    max_range_m = 5000.0

    def p_detect(self, range_m, rcs_m2):
        return 1.0


def test_completion_preserves_payload_and_monotonic_timing():
    clock = FakeClock()

    def process(payload):
        clock.advance(0.007)
        return payload

    queue = LatestMeasurementQueue(process, clock_ns=clock)
    payload = {"immutable": True}
    assert queue.submit(
        payload,
        sequence=0,
        capture_time_s=clock.seconds,
        capture_clock="monotonic",
    )
    completion = queue.poll(timeout_s=1.0)

    assert completion is not None
    assert completion.result is payload
    assert completion.capture_clock == "monotonic"
    assert completion.queue_wait_ms == 0.0
    assert completion.processing_ms == 7.0
    assert completion.end_to_end_ms == 7.0
    assert completion.to_dict()["schema"] == "aegis.measurement-timing.v1"
    assert completion.to_dict()["stage"] == "measurement"
    assert queue.stats()["completion_rate"] == 1.0
    assert queue.stats()["last_sequence"] == 0
    assert queue.stats()["queue_depth"] == 0
    assert queue.close()


def test_simulation_clock_does_not_fabricate_end_to_end_latency():
    queue = LatestMeasurementQueue(lambda payload: payload)
    queue.submit("frame", sequence=0, capture_time_s=12.0,
                 capture_clock="simulation-relative")
    completion = queue.poll(timeout_s=1.0)
    assert completion.capture_time_s == 12.0
    assert completion.end_to_end_ms is None
    assert queue.close()


def test_latest_submission_supersedes_only_pending_work():
    started = threading.Event()
    release = threading.Event()

    def process(payload):
        if payload == "first":
            started.set()
            assert release.wait(1.0)
        return payload

    queue = LatestMeasurementQueue(process)
    queue.submit("first", sequence=0, capture_time_s=0.0, capture_clock="test")
    assert started.wait(1.0)
    queue.submit("second", sequence=1, capture_time_s=1.0, capture_clock="test")
    queue.submit("third", sequence=2, capture_time_s=2.0, capture_clock="test")
    release.set()

    # Results are latest-only too: an unread older completion is replaced.
    assert queue.poll(timeout_s=1.0).result == "third"
    assert queue.poll(timeout_s=0.01) is None
    stats = queue.stats()
    assert stats["completed"] == 2
    assert stats["dropped_superseded"] == 1
    assert stats["results_superseded"] == 1
    assert stats["superseded_rate"] == 1 / 3
    assert queue.close()


def test_completion_hook_observes_every_processed_item():
    observed = []
    started = threading.Event()
    release = threading.Event()

    def process(payload):
        if payload == "first":
            started.set()
            assert release.wait(1.0)
        return payload

    queue = LatestMeasurementQueue(process, on_complete=observed.append)
    queue.submit("first", sequence=0, capture_time_s=0.0, capture_clock="test")
    assert started.wait(1.0)
    queue.submit("second", sequence=1, capture_time_s=1.0, capture_clock="test")
    release.set()
    assert queue.wait_until_idle(1.0)
    assert [completion.result for completion in observed] == ["first", "second"]
    assert queue.close()


def test_idle_waits_for_completion_hook_to_finish():
    callback_started = threading.Event()
    release_callback = threading.Event()

    def observe(_completion):
        callback_started.set()
        assert release_callback.wait(1.0)

    queue = LatestMeasurementQueue(lambda payload: payload, on_complete=observe)
    queue.submit("work", sequence=0, capture_time_s=0.0, capture_clock="test")
    assert callback_started.wait(1.0)
    assert not queue.wait_until_idle(timeout_s=0.001)
    release_callback.set()
    assert queue.wait_until_idle(timeout_s=1.0)
    assert queue.poll(timeout_s=0.01).result == "work"
    assert queue.close()


def test_capture_and_queue_staleness_are_independent():
    clock = FakeClock()
    capture_queue = LatestMeasurementQueue(
        lambda payload: payload,
        max_capture_age_s=0.05,
        clock_ns=clock,
    )
    clock.advance(0.1)
    assert not capture_queue.submit(
        "old", sequence=0, capture_time_s=0.0, capture_clock="monotonic"
    )
    assert capture_queue.stats()["dropped_stale_capture"] == 1
    assert capture_queue.stats()["accepted"] == 0
    with pytest.raises(ValueError, match="capture-age rejection"):
        capture_queue.submit(
            "wrong clock", sequence=1, capture_time_s=0.0,
            capture_clock="simulation-relative",
        )
    assert capture_queue.stats()["submitted"] == 1
    assert capture_queue.close()

    started = threading.Event()
    release = threading.Event()

    def process(payload):
        if payload == "first":
            started.set()
            assert release.wait(1.0)
        return payload

    queue = LatestMeasurementQueue(
        process, max_queue_age_s=0.05, clock_ns=clock
    )
    queue.submit("first", sequence=0, capture_time_s=0.0, capture_clock="test")
    assert started.wait(1.0)
    queue.submit("stale", sequence=1, capture_time_s=1.0, capture_clock="test")
    clock.advance(0.1)
    release.set()
    assert queue.poll(timeout_s=1.0).result == "first"
    assert queue.poll(timeout_s=0.01) is None
    assert queue.stats()["dropped_stale_queue"] == 1
    assert queue.close()


def test_duplicate_sequences_and_worker_errors_are_visible():
    queue = LatestMeasurementQueue(lambda payload: payload)
    queue.submit("first", sequence=4, capture_time_s=0.0, capture_clock="test")
    with pytest.raises(ValueError, match="strictly increase"):
        queue.submit("duplicate", sequence=4, capture_time_s=1.0, capture_clock="test")
    assert queue.stats()["submitted"] == 1
    assert queue.close()

    def fail_then_work(payload):
        if payload == "bad":
            raise ValueError("injected failure")
        return payload

    queue = LatestMeasurementQueue(fail_then_work)
    queue.submit("bad", sequence=0, capture_time_s=0.0, capture_clock="test")
    assert queue.wait_until_idle(1.0)
    assert queue.stats()["errors"] == 1
    assert "injected failure" in queue.stats()["last_error"]
    queue.submit("good", sequence=1, capture_time_s=1.0, capture_clock="test")
    assert queue.poll(timeout_s=1.0).result == "good"
    assert queue.close()


def test_close_has_a_bounded_wait_and_is_idempotent():
    started = threading.Event()
    release = threading.Event()

    def process(_payload):
        started.set()
        assert release.wait(1.0)

    queue = LatestMeasurementQueue(process)
    queue.submit("work", sequence=0, capture_time_s=0.0, capture_clock="test")
    assert started.wait(1.0)
    assert not queue.close(timeout_s=0.001)
    release.set()
    assert queue.close(timeout_s=1.0)
    assert queue.close(timeout_s=1.0)
    with pytest.raises(RuntimeError, match="closed"):
        queue.submit("late", sequence=1, capture_time_s=1.0, capture_clock="test")


def test_queued_radar_preserves_dwell_freshness():
    radar = MultiTargetRadar(
        station_pos=(0.0, 0.0, 0.0),
        max_range=500.0,
        noise_std=0.0,
        detection_model=AlwaysDetects(),
        seed=17,
        dwell_steps=2,
        max_coast_s=1.0,
        dt=0.05,
    )
    queued = QueuedMultiTargetRadar(radar)
    target = {
        "id": "target",
        "position": (100.0, 0.0, 20.0),
        "type": "consumer_quad",
        "threat_level": "MEDIUM",
        "rcs": 0.05,
    }
    queued.submit([target], timestamp_s=0.0)
    first = queued.poll(timeout_s=1.0)
    queued.submit([target], timestamp_s=0.05)
    held = queued.poll(timeout_s=1.0)
    queued.submit([target], timestamp_s=0.10)
    fresh = queued.poll(timeout_s=1.0)

    assert first.result[0]["detected"]
    assert held.result[0]["coasted"]
    assert not held.result[0]["detected"]
    assert held.result[0]["track_age_s"] == 0.05
    assert held.result[0]["measurement_time_s"] == 0.0
    assert fresh.result[0]["detected"]
    assert fresh.result[0]["track_age_s"] == 0.0
    assert queued.stats()["completed"] == 3
    assert queued.close()


def test_queued_radar_matches_synchronous_output_exactly():
    options = {
        "station_pos": (0.0, 0.0, 0.0),
        "max_range": 500.0,
        "noise_std": 0.0,
        "detection_model": AlwaysDetects(),
        "seed": 17,
        "dwell_steps": 2,
        "max_coast_s": 1.0,
        "dt": 0.05,
    }
    synchronous = MultiTargetRadar(**options)
    queued = QueuedMultiTargetRadar(MultiTargetRadar(**options))
    for step in range(6):
        target = {
            "id": "target",
            "position": (100.0 + step, 0.0, 20.0),
            "type": "consumer_quad",
            "threat_level": "MEDIUM",
            "rcs": 0.05,
        }
        timestamp = step * 0.05
        expected = synchronous.scan_many([target], timestamp_s=timestamp)
        queued.submit([target], timestamp_s=timestamp)
        completion = queued.poll(timeout_s=1.0)
        assert completion is not None
        assert completion.result == expected
        assert completion.capture_time_s == timestamp
    stats = queued.stats()
    assert stats["completed"] == 6
    assert stats["dropped_superseded"] == 0
    assert stats["dropped_stale_queue"] == 0
    assert queued.close()


def test_ten_thousand_frame_burst_is_bounded_and_accounted():
    queue = LatestMeasurementQueue(lambda payload: payload)
    count = 10_000
    for sequence in range(count):
        queue.submit(sequence, sequence=sequence, capture_time_s=float(sequence),
                     capture_clock="simulation-relative")
        if sequence % 1000 == 0:
            assert queue.stats()["queue_depth"] <= 2
    assert queue.wait_until_idle(timeout_s=10.0)
    completion = queue.poll(timeout_s=1.0)
    stats = queue.stats()
    assert completion.sequence == count - 1
    assert stats["submitted"] == count
    assert stats["accepted"] == count
    assert stats["completed"] + stats["dropped_superseded"] == count
    assert stats["last_sequence"] == count - 1
    assert stats["queue_depth"] == 0
    assert stats["errors"] == 0
    assert queue.close()
