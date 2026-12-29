"""Standalone deterministic deferred-queue A/B prototype."""

from .model import DeferredConfig, Event, build_report, run_campaign, validate_report

__all__ = ["DeferredConfig", "Event", "build_report", "run_campaign", "validate_report"]
