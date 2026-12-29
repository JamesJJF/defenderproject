"""Deterministic logical-time deferred-queue latency and overflow A/B model.

No RTOS, threading, production sensor, guidance, transport, mission, or actuation
imports. Every input event has exactly one accounted outcome.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math


SCHEMA = "aegis.deferred-queue-ab.v1"
_OUTCOMES = {
    "completed", "rejected_overflow", "dropped_overflow_oldest",
    "dropped_stale", "dropped_on_close", "close_timeout",
}


@dataclass(frozen=True)
class Event:
    event_id: int
    producer_id: int
    arrival_ns: int
    service_ns: int

    def __post_init__(self):
        for name in ("event_id", "producer_id", "arrival_ns", "service_ns"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.service_ns == 0:
            raise ValueError("service_ns must be positive")


@dataclass(frozen=True)
class DeferredConfig:
    capacity: int
    drop_policy: str = "reject_new"
    max_queue_age_ns: int | None = None
    close_deadline_ns: int | None = None

    def __post_init__(self):
        if not isinstance(self.capacity, int) or isinstance(self.capacity, bool) or self.capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        if self.drop_policy not in {"reject_new", "drop_oldest"}:
            raise ValueError("drop_policy must be reject_new or drop_oldest")
        for name in ("max_queue_age_ns", "close_deadline_ns"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer or null")


def _validate_events(events):
    ordered = sorted(events, key=lambda event: (event.arrival_ns, event.event_id))
    ids = [event.event_id for event in ordered]
    if len(ids) != len(set(ids)):
        raise ValueError("event_id values must be unique")
    return ordered


def _record(event, outcome, time_ns, *, started_ns=None, finished_ns=None):
    return {
        "event_id": event.event_id,
        "producer_id": event.producer_id,
        "arrival_ns": event.arrival_ns,
        "service_ns": event.service_ns,
        "outcome": outcome,
        "outcome_time_ns": time_ns,
        "started_ns": started_ns,
        "finished_ns": finished_ns,
    }


def _timing(records, key):
    values = [record[key] for record in records]
    if not values:
        return {"p50": None, "p95": None, "p99": None, "max": None}
    values.sort()
    return {
        "p50": _percentile(values, 50),
        "p95": _percentile(values, 95),
        "p99": _percentile(values, 99),
        "max": values[-1],
    }


def _percentile(values, percentile):
    if len(values) == 1:
        return values[0]
    position = (len(values) - 1) * percentile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return values[lower] + (values[upper] - values[lower]) * fraction


def _metrics(records, *, max_pending, close_timeouts):
    completed = [record for record in records if record["outcome"] == "completed"]
    enriched = []
    for record in completed:
        queue_wait = record["started_ns"] - record["arrival_ns"]
        end_to_end = record["finished_ns"] - record["arrival_ns"]
        enriched.append({
            **record,
            "queue_wait_ns": queue_wait,
            "end_to_end_ns": end_to_end,
        })
    counts = {outcome: sum(record["outcome"] == outcome for record in records) for outcome in _OUTCOMES}
    return {
        "submitted": len(records),
        "counts": counts,
        "completed": len(completed),
        "max_pending": max_pending,
        "close_timeouts": close_timeouts,
        "queue_wait_ns": _timing(enriched, "queue_wait_ns"),
        "service_ns": _timing(enriched, "service_ns"),
        "end_to_end_ns": _timing(enriched, "end_to_end_ns"),
    }


def run_synchronous(events):
    ordered = _validate_events(events)
    records = []
    finish = 0
    for event in ordered:
        start = max(finish, event.arrival_ns)
        finish = start + event.service_ns
        records.append(_record(event, "completed", finish, started_ns=start, finished_ns=finish))
    return {
        "metrics": _metrics(records, max_pending=0, close_timeouts=0),
        "records": records,
    }


def run_deferred(events, config):
    ordered = _validate_events(events)
    pending = deque()
    active = None
    active_start = active_finish = None
    records = []
    time_ns = 0
    index = 0
    max_pending = close_timeouts = 0

    while True:
        while index < len(ordered) and ordered[index].arrival_ns <= time_ns:
            event = ordered[index]
            index += 1
            if len(pending) >= config.capacity:
                if config.drop_policy == "reject_new":
                    records.append(_record(event, "rejected_overflow", time_ns))
                    continue
                oldest = pending.popleft()
                records.append(_record(oldest, "dropped_overflow_oldest", time_ns))
            pending.append(event)
            max_pending = max(max_pending, len(pending))

        if active is None and pending:
            if config.close_deadline_ns is not None and time_ns >= config.close_deadline_ns:
                break
            candidate = pending[0]
            age = time_ns - candidate.arrival_ns
            if config.max_queue_age_ns is not None and age > config.max_queue_age_ns:
                pending.popleft()
                records.append(_record(candidate, "dropped_stale", time_ns))
                continue
            active = pending.popleft()
            active_start = time_ns
            active_finish = active_start + active.service_ns

        next_arrival = ordered[index].arrival_ns if index < len(ordered) else math.inf
        if active is not None:
            if active_finish <= next_arrival and (
                config.close_deadline_ns is None or active_finish <= config.close_deadline_ns
            ):
                time_ns = active_finish
                records.append(_record(
                    active, "completed", active_finish,
                    started_ns=active_start, finished_ns=active_finish,
                ))
                active = None
                continue
            if config.close_deadline_ns is not None and active_finish > config.close_deadline_ns and next_arrival > config.close_deadline_ns:
                time_ns = config.close_deadline_ns
                close_timeouts += 1
                records.append(_record(active, "close_timeout", time_ns))
                active = None
                break

        if config.close_deadline_ns is not None and next_arrival > config.close_deadline_ns:
            time_ns = config.close_deadline_ns
            break
        if next_arrival is not math.inf:
            time_ns = next_arrival
            continue
        if active is None and not pending:
            break
        if active is None and pending:
            continue
        if active is not None and config.close_deadline_ns is None:
            time_ns = active_finish

    if active is not None:
        records.append(_record(active, "close_timeout", time_ns))
        close_timeouts += 1
    while pending:
        records.append(_record(pending.popleft(), "dropped_on_close", time_ns))
    while index < len(ordered):
        records.append(_record(ordered[index], "dropped_on_close", time_ns))
        index += 1
    return {
        "metrics": _metrics(records, max_pending=max_pending, close_timeouts=close_timeouts),
        "records": records,
    }


def build_report(events, config):
    ordered = _validate_events(events)
    baseline = run_synchronous(ordered)
    deferred = run_deferred(ordered, config)
    report = {
        "schema": SCHEMA,
        "configuration": {
            "capacity": config.capacity,
            "drop_policy": config.drop_policy,
            "max_queue_age_ns": config.max_queue_age_ns,
            "close_deadline_ns": config.close_deadline_ns,
        },
        "logical_time": True,
        "baseline": baseline["metrics"],
        "deferred": deferred["metrics"],
        "deferred_records": deferred["records"],
        "hardware_actuation_authorized": False,
        "rtos_integration": False,
        "production_integration": False,
        "interpretation": (
            "Deterministic logical-time A/B, not an RTOS, host wall-time, Orin, "
            "HITL, real-time, or flight result. Every drop and timeout is explicit."
        ),
    }
    validate_report(report)
    return report


def validate_report(report):
    if report["schema"] != SCHEMA:
        raise ValueError("unexpected report schema")
    records = report["deferred_records"]
    ids = [record["event_id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("every event must have one outcome")
    counts = report["deferred"]["counts"]
    if sum(counts.values()) != len(records):
        raise ValueError("outcome counts do not conserve events")
    if counts["close_timeout"] != report["deferred"]["close_timeouts"]:
        raise ValueError("close timeout counter mismatch")
    for record in records:
        if record["outcome"] not in _OUTCOMES:
            raise ValueError("unknown event outcome")
        if record["outcome_time_ns"] < record["arrival_ns"]:
            raise ValueError("outcome precedes arrival")
        if record["outcome"] == "completed":
            if record["started_ns"] < record["arrival_ns"] or record["finished_ns"] < record["started_ns"]:
                raise ValueError("invalid completed event timing")
    return True


def make_events(producers, count, *, spacing_ns, service_ns):
    if not isinstance(producers, int) or producers <= 0 or not isinstance(count, int) or count <= 0:
        raise ValueError("producers and count must be positive integers")
    if spacing_ns < 0 or service_ns <= 0:
        raise ValueError("spacing must be non-negative and service positive")
    events = []
    event_id = 0
    for producer in range(producers):
        for index in range(count):
            events.append(Event(event_id, producer, index * spacing_ns, service_ns))
            event_id += 1
    return events


def run_campaign():
    cases = []
    cases.append(("paced-underload", make_events(4, 8, spacing_ns=10_000, service_ns=1_000), DeferredConfig(8)))
    cases.append(("burst-reject-new", make_events(1, 20, spacing_ns=0, service_ns=2_000), DeferredConfig(4)))
    cases.append(("burst-drop-oldest", make_events(1, 20, spacing_ns=0, service_ns=2_000), DeferredConfig(4, drop_policy="drop_oldest")))
    cases.append(("stale-on-dequeue", make_events(1, 10, spacing_ns=0, service_ns=10_000), DeferredConfig(8, max_queue_age_ns=5_000)))
    cases.append(("close-deadline", make_events(1, 20, spacing_ns=0, service_ns=10_000), DeferredConfig(8, close_deadline_ns=5_000)))
    for producers in (1, 4, 16, 64):
        cases.append((f"scale-{producers}-producers", make_events(producers, 20, spacing_ns=1_000, service_ns=2_000), DeferredConfig(16)))
    return [build_report(events, config) | {"case": name} for name, events, config in cases]
