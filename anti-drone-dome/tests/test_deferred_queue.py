"""Deterministic deferred-queue latency, overflow, and close regressions."""

import json
from pathlib import Path

import pytest

from prototypes.deferred_queue import DeferredConfig, Event, build_report, run_campaign
from prototypes.deferred_queue.model import make_events


def test_reject_new_accounts_for_every_burst_event():
    report = build_report(make_events(1, 20, spacing_ns=0, service_ns=2_000), DeferredConfig(4))
    counts = report["deferred"]["counts"]
    assert counts["completed"] == 4
    assert counts["rejected_overflow"] == 16
    assert sum(counts.values()) == 20
    assert report["deferred"]["max_pending"] == 4
    assert report["baseline"]["completed"] == 20
    assert report["hardware_actuation_authorized"] is False


def test_drop_oldest_is_explicit_and_preserves_newest_when_possible():
    report = build_report(
        make_events(1, 20, spacing_ns=0, service_ns=2_000),
        DeferredConfig(4, drop_policy="drop_oldest"),
    )
    counts = report["deferred"]["counts"]
    assert counts["dropped_overflow_oldest"] == 16
    assert counts["rejected_overflow"] == 0
    assert counts["completed"] == 4
    assert sum(counts.values()) == 20


def test_stale_items_never_start_processing():
    report = build_report(
        make_events(1, 10, spacing_ns=0, service_ns=10_000),
        DeferredConfig(8, max_queue_age_ns=5_000),
    )
    counts = report["deferred"]["counts"]
    assert counts["completed"] == 1
    assert counts["dropped_stale"] == 7
    assert counts["rejected_overflow"] == 2
    assert sum(counts.values()) == 10


def test_close_deadline_times_out_active_and_accounts_for_pending_and_future():
    report = build_report(
        make_events(1, 20, spacing_ns=0, service_ns=10_000),
        DeferredConfig(8, close_deadline_ns=5_000),
    )
    counts = report["deferred"]["counts"]
    assert counts["close_timeout"] == 1
    assert counts["dropped_on_close"] == 7
    assert counts["rejected_overflow"] == 12
    assert sum(counts.values()) == 20


def test_paced_underload_has_no_drops_and_latency_is_finite():
    report = build_report(make_events(4, 8, spacing_ns=10_000, service_ns=1_000), DeferredConfig(8))
    counts = report["deferred"]["counts"]
    assert counts["completed"] == 32
    assert counts["rejected_overflow"] == 0
    assert counts["dropped_stale"] == 0
    assert counts["close_timeout"] == 0
    assert report["deferred"]["max_pending"] <= 8
    assert report["deferred"]["end_to_end_ns"]["p95"] >= 1_000
    json.dumps(report, allow_nan=False)


def test_stale_age_boundary_and_close_boundary_are_inclusive():
    stale = build_report(
        make_events(1, 2, spacing_ns=0, service_ns=5_000),
        DeferredConfig(2, max_queue_age_ns=5_000),
    )
    assert stale["deferred"]["counts"]["dropped_stale"] == 0
    close = build_report(
        make_events(1, 1, spacing_ns=0, service_ns=5_000),
        DeferredConfig(1, close_deadline_ns=5_000),
    )
    assert close["deferred"]["counts"]["completed"] == 1
    assert close["deferred"]["counts"]["close_timeout"] == 0


def test_campaign_scaling_conserves_every_event_and_is_deterministic():
    first = run_campaign()
    second = run_campaign()
    assert first == second
    assert len(first) == 9
    for report in first:
        counts = report["deferred"]["counts"]
        assert sum(counts.values()) == report["deferred"]["submitted"]
        json.dumps(report, allow_nan=False)


def test_duplicate_ids_and_invalid_configuration_fail_closed():
    with pytest.raises(ValueError):
        build_report([
            Event(1, 0, 0, 1),
            Event(1, 0, 0, 1),
        ], DeferredConfig(1))
    with pytest.raises(ValueError):
        DeferredConfig(0)
    with pytest.raises(ValueError):
        DeferredConfig(1, drop_policy="overwrite_silently")
    with pytest.raises(ValueError):
        Event(1, 0, 0, 0)


def test_prototype_has_no_rtos_or_production_imports():
    source = (
        Path(__file__).parents[1] / "prototypes" / "deferred_queue" / "model.py"
    ).read_text(encoding="utf-8")
    forbidden = ("import threading", "from sensors", "from guidance", "from comms", "from integration")
    assert not any(line.startswith(forbidden) for line in source.splitlines())
