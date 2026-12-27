"""Bounded, latest-only measurement delivery with explicit timing semantics.

Capture time belongs to the sensor clock. Queue wait and processing time use the
host monotonic clock. End-to-end latency is reported only when both use the same
monotonic clock domain; other clock domains never receive a fabricated value.

Payloads are retained by reference rather than deep-copied. Producers must treat
submitted payloads as immutable. The optional QueuedMultiTargetRadar wrapper
leaves the synchronous MultiTargetRadar API and defaults unchanged.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from sensors.radar import MultiTargetRadar

TIMING_SCHEMA = "aegis.measurement-timing.v1"
STATS_SCHEMA = "aegis.measurement-queue-stats.v1"


@dataclass(frozen=True)
class QueueCompletion:
    """One completed payload and its measured timing."""

    result: Any
    sequence: int
    stage: str
    capture_time_s: float
    capture_clock: str
    queue_wait_ms: float
    processing_ms: float
    end_to_end_ms: float | None

    def to_dict(self) -> dict:
        return {
            "schema": TIMING_SCHEMA,
            "sequence": self.sequence,
            "stage": self.stage,
            "capture_time_s": self.capture_time_s,
            "capture_clock": self.capture_clock,
            "queue_wait_ms": self.queue_wait_ms,
            "processing_ms": self.processing_ms,
            "end_to_end_ms": self.end_to_end_ms,
        }


@dataclass(frozen=True)
class _Measurement:
    payload: Any
    sequence: int
    capture_time_s: float
    capture_clock: str
    enqueue_ns: int


class LatestMeasurementQueue:
    """Run one worker with a one-item, latest-only pending queue.

    Producers never wait for the consumer. A newer submission replaces only a
    pending item, never the item already being processed. Queue age and capture
    age are independent limits. Closing abandons a pending item but lets the
    active item finish within the caller's join timeout.
    """

    def __init__(
        self,
        process: Callable[[Any], Any],
        *,
        name: str = "measurement",
        max_queue_age_s: float | None = None,
        max_capture_age_s: float | None = None,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
        on_complete: Callable[[QueueCompletion], None] | None = None,
    ):
        for label, value in (
            ("max_queue_age_s", max_queue_age_s),
            ("max_capture_age_s", max_capture_age_s),
        ):
            if value is not None and (not math.isfinite(value) or value <= 0.0):
                raise ValueError(f"{label} must be positive and finite")
        self._process = process
        self._name = str(name)
        self._max_queue_age_s = max_queue_age_s
        self._max_capture_age_s = max_capture_age_s
        self._clock_ns = clock_ns
        self._on_complete = on_complete
        self._condition = threading.Condition()
        self._pending: _Measurement | None = None
        self._active: _Measurement | None = None
        self._completed: QueueCompletion | None = None
        self._closed = False
        self._last_sequence = -1
        self._last_error: str | None = None
        self._submitted = 0
        self._accepted = 0
        self._completed_count = 0
        self._dropped_superseded = 0
        self._dropped_stale_capture = 0
        self._dropped_stale_queue = 0
        self._dropped_on_close = 0
        self._results_superseded = 0
        self._errors = 0
        self._max_queue_wait_ms = 0.0
        self._max_processing_ms = 0.0
        self._worker = threading.Thread(
            target=self._run,
            name=f"{self._name}-worker",
            daemon=True,
        )
        self._worker.start()

    @staticmethod
    def _validate(sequence: int, capture_time_s: float, capture_clock: str) -> None:
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise ValueError("sequence must be a non-negative integer")
        if not math.isfinite(capture_time_s) or capture_time_s < 0.0:
            raise ValueError("capture_time_s must be finite and non-negative")
        if not capture_clock:
            raise ValueError("capture_clock is required")

    def submit(
        self,
        payload: Any,
        *,
        sequence: int,
        capture_time_s: float,
        capture_clock: str,
    ) -> bool:
        """Queue a payload without blocking; return false for stale captures."""
        self._validate(sequence, capture_time_s, capture_clock)
        with self._condition:
            if self._closed:
                raise RuntimeError(f"{self._name} queue is closed")
            if self._max_capture_age_s is not None and capture_clock != "monotonic":
                raise ValueError(
                    "capture-age rejection requires capture_clock='monotonic'"
                )
            if sequence <= self._last_sequence:
                raise ValueError("sequence must strictly increase")
            self._last_sequence = sequence
            self._submitted += 1
            if self._max_capture_age_s is not None:
                capture_age = self._clock_ns() / 1e9 - capture_time_s
                if capture_age > self._max_capture_age_s:
                    self._dropped_stale_capture += 1
                    self._condition.notify_all()
                    return False
            if self._pending is not None:
                self._dropped_superseded += 1
            self._pending = _Measurement(
                payload=payload,
                sequence=sequence,
                capture_time_s=float(capture_time_s),
                capture_clock=capture_clock,
                enqueue_ns=self._clock_ns(),
            )
            self._accepted += 1
            self._condition.notify_all()
            return True

    def poll(self, timeout_s: float = 0.0) -> QueueCompletion | None:
        """Return the latest completed item, waiting up to timeout_s if needed."""
        if not math.isfinite(timeout_s) or timeout_s < 0.0:
            raise ValueError("timeout_s must be finite and non-negative")
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while self._completed is None:
                if self._closed or (self._pending is None and self._active is None):
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._condition.wait(remaining)
            completed, self._completed = self._completed, None
            return completed

    def wait_until_idle(self, timeout_s: float) -> bool:
        """Wait until no pending or active work remains."""
        if not math.isfinite(timeout_s) or timeout_s < 0.0:
            raise ValueError("timeout_s must be finite and non-negative")
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while self._pending is not None or self._active is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._condition.wait(remaining)
            return True

    def close(self, timeout_s: float = 1.0) -> bool:
        """Stop submission and join the worker, returning whether it exited."""
        if not math.isfinite(timeout_s) or timeout_s < 0.0:
            raise ValueError("timeout_s must be finite and non-negative")
        with self._condition:
            if not self._closed:
                self._closed = True
                if self._pending is not None:
                    self._dropped_on_close += 1
                    self._pending = None
                self._condition.notify_all()
        if threading.current_thread() is self._worker:
            return False
        self._worker.join(timeout_s)
        return not self._worker.is_alive()

    def stats(self) -> dict:
        """Return JSON-compatible counters and rates at one consistent instant."""
        with self._condition:
            stale = self._dropped_stale_capture + self._dropped_stale_queue
            return {
                "schema": STATS_SCHEMA,
                "name": self._name,
                "submitted": self._submitted,
                "accepted": self._accepted,
                "completed": self._completed_count,
                "dropped_superseded": self._dropped_superseded,
                "dropped_stale_capture": self._dropped_stale_capture,
                "dropped_stale_queue": self._dropped_stale_queue,
                "dropped_on_close": self._dropped_on_close,
                "results_superseded": self._results_superseded,
                "errors": self._errors,
                "last_error": self._last_error,
                "last_sequence": self._last_sequence,
                "queue_depth": int(self._pending is not None) + int(self._active is not None),
                "max_queue_age_s": self._max_queue_age_s,
                "max_capture_age_s": self._max_capture_age_s,
                "pending": self._pending is not None,
                "active": self._active is not None,
                "closed": self._closed,
                "worker_alive": self._worker.is_alive(),
                "max_queue_wait_ms": self._max_queue_wait_ms,
                "max_processing_ms": self._max_processing_ms,
                "completion_rate": self._completed_count / max(self._accepted, 1),
                "superseded_rate": self._dropped_superseded / max(self._submitted, 1),
                "stale_rate": stale / max(self._submitted, 1),
            }

    def _run(self) -> None:
        while True:
            with self._condition:
                while self._pending is None and not self._closed:
                    self._condition.wait()
                if self._closed:
                    return
                measurement, self._pending = self._pending, None
                self._active = measurement
                started_ns = self._clock_ns()
                queue_wait_ms = max(0.0, (started_ns - measurement.enqueue_ns) / 1e6)
                if (
                    self._max_queue_age_s is not None
                    and queue_wait_ms > self._max_queue_age_s * 1000.0
                ):
                    self._dropped_stale_queue += 1
                    self._active = None
                    self._condition.notify_all()
                    continue
                self._max_queue_wait_ms = max(self._max_queue_wait_ms, queue_wait_ms)
            try:
                result = self._process(measurement.payload)
            except Exception as exc:  # Surface failures in stats; keep draining.
                with self._condition:
                    self._errors += 1
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    self._active = None
                    self._condition.notify_all()
                continue
            ended_ns = self._clock_ns()
            processing_ms = max(0.0, (ended_ns - started_ns) / 1e6)
            end_to_end_ms = None
            if measurement.capture_clock == "monotonic":
                end_to_end_ms = max(
                    0.0,
                    ended_ns / 1e6 - measurement.capture_time_s * 1000.0,
                )
            completion = QueueCompletion(
                result=result,
                sequence=measurement.sequence,
                stage=self._name,
                capture_time_s=measurement.capture_time_s,
                capture_clock=measurement.capture_clock,
                queue_wait_ms=queue_wait_ms,
                processing_ms=processing_ms,
                end_to_end_ms=end_to_end_ms,
            )
            if self._on_complete is not None:
                try:
                    self._on_complete(completion)
                except Exception as exc:  # Metrics must not stop measurement flow.
                    with self._condition:
                        self._errors += 1
                        self._last_error = f"{type(exc).__name__}: {exc}"
                        self._condition.notify_all()
            # Completion hooks finish before the result becomes visible or the
            # worker is considered idle, so evidence recording cannot be cut short.
            with self._condition:
                if self._completed is not None:
                    self._results_superseded += 1
                self._completed = completion
                self._completed_count += 1
                self._max_processing_ms = max(self._max_processing_ms, processing_ms)
                self._active = None
                self._condition.notify_all()


class QueuedMultiTargetRadar:
    """Optional latest-only wrapper around the synchronous radar implementation."""

    def __init__(self, radar: MultiTargetRadar, **queue_options):
        self._radar = radar
        self._sequence = 0
        self._queue = LatestMeasurementQueue(self._scan, **queue_options)

    def _scan(self, payload: dict) -> list[dict]:
        return self._radar.scan_many(
            payload["targets"],
            timestamp_s=payload["timestamp_s"],
        )

    def submit(self, targets: list[dict], timestamp_s: float) -> bool:
        """Submit one simulation-relative frame without blocking the producer."""
        self._sequence += 1
        return self._queue.submit(
            {"targets": targets, "timestamp_s": timestamp_s},
            sequence=self._sequence,
            capture_time_s=timestamp_s,
            capture_clock="simulation-relative",
        )

    def poll(self, timeout_s: float = 0.0) -> QueueCompletion | None:
        return self._queue.poll(timeout_s)

    def wait_until_idle(self, timeout_s: float) -> bool:
        return self._queue.wait_until_idle(timeout_s)

    def close(self, timeout_s: float = 1.0) -> bool:
        return self._queue.close(timeout_s)

    def stats(self) -> dict:
        return self._queue.stats()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
