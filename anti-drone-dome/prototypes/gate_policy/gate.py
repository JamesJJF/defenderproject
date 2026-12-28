"""Standalone age/freshness/uncertainty gate-policy A/B state machine.

Decisions are informational only. This module does not issue loiter, offboard,
arming, actuation, target-selection, or mission-commit commands.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class GateConfig:
    reject_age_s: float = 0.5
    hold_age_s: float = 1.0
    heartbeat_timeout_s: float = 1.0
    nis_limit: float = 11.34486673014409
    nees_limit: float = 11.34486673014409
    persistent_inconsistency_windows: int = 2
    spoof_windows: int = 2
    clear_windows: int = 3

    def __post_init__(self):
        for name in ("reject_age_s", "hold_age_s", "heartbeat_timeout_s", "nis_limit", "nees_limit"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.hold_age_s < self.reject_age_s:
            raise ValueError("hold_age_s must be >= reject_age_s")
        for name in ("persistent_inconsistency_windows", "spoof_windows", "clear_windows"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class GateSample:
    timestamp_s: float = 0.0
    age_s: float = 0.0
    position_uncertainty_radius_m: float = 0.0
    uncertain_speed_mps: float = 0.0
    response_time_s: float = 0.0
    safe_radius_m: float = 1.0
    nis: float = 0.0
    nees: float = 0.0
    cusum_alarm: bool = False
    cusum_consecutive: int = 0
    independent_disagreement: bool = False
    heartbeat_age_s: float = 0.0


@dataclass(frozen=True)
class GateDecision:
    status: str
    allow_expansion: bool
    hold_required: bool
    reasons: tuple[str, ...]


class GatePolicy:
    """Deterministic age-only or full gate evaluation with a latched HOLD state."""

    def __init__(self, config=GateConfig(), *, full_checks=True):
        self.config = config if isinstance(config, GateConfig) else GateConfig(**config)
        self.full_checks = bool(full_checks)
        self.status = "ALLOW"
        self._clear_streak = 0
        self._inconsistency_streak = 0

    def _validate(self, sample):
        if not isinstance(sample, GateSample):
            raise ValueError("sample must be a GateSample")
        for name in (
            "timestamp_s", "age_s", "position_uncertainty_radius_m",
            "uncertain_speed_mps", "response_time_s", "nis", "nees", "heartbeat_age_s",
        ):
            value = getattr(sample, name)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not math.isfinite(sample.safe_radius_m) or sample.safe_radius_m <= 0.0:
            raise ValueError("safe_radius_m must be finite and positive")
        for name in ("cusum_alarm", "independent_disagreement"):
            if not isinstance(getattr(sample, name), bool):
                raise ValueError(f"{name} must be boolean")
        if (
            isinstance(sample.cusum_consecutive, bool)
            or not isinstance(sample.cusum_consecutive, int)
            or sample.cusum_consecutive < 0
        ):
            raise ValueError("cusum_consecutive must be a non-negative integer")
        if sample.cusum_alarm and sample.cusum_consecutive == 0:
            raise ValueError("cusum_alarm requires a positive consecutive count")
        if not sample.cusum_alarm and sample.cusum_consecutive != 0:
            raise ValueError("cusum_consecutive requires cusum_alarm")

    def _evaluate(self, sample):
        self._validate(sample)
        hold = []
        reject = []
        if sample.age_s > self.config.hold_age_s:
            hold.append("data age exceeds hold threshold")
        elif sample.age_s > self.config.reject_age_s:
            reject.append("data age exceeds expansion threshold")
        if sample.heartbeat_age_s > self.config.heartbeat_timeout_s:
            hold.append("heartbeat timeout")
        if not self.full_checks:
            return hold, reject

        uncertainty = (
            sample.position_uncertainty_radius_m
            + sample.uncertain_speed_mps * sample.response_time_s
        )
        if uncertainty >= sample.safe_radius_m:
            hold.append("uncertainty reaches safe boundary")
        inconsistent = sample.nis > self.config.nis_limit or sample.nees > self.config.nees_limit
        self._inconsistency_streak = self._inconsistency_streak + 1 if inconsistent else 0
        if inconsistent and self._inconsistency_streak >= self.config.persistent_inconsistency_windows:
            hold.append("persistent NIS/NEES inconsistency")
        elif inconsistent:
            reject.append("NIS/NEES inconsistency")
        if sample.cusum_alarm:
            if (
                sample.cusum_consecutive >= self.config.spoof_windows
                and sample.independent_disagreement
            ):
                hold.append("CUSUM alarm with independent disagreement")
            else:
                reject.append("CUSUM alarm without independent confirmation")
        return hold, reject

    def evaluate(self, sample) -> GateDecision:
        try:
            hold, reject = self._evaluate(sample)
        except ValueError as exc:
            self.status = "HOLD"
            self._clear_streak = 0
            return GateDecision("HOLD", False, True, (str(exc),))
        if hold:
            self.status = "HOLD"
            self._clear_streak = 0
            return GateDecision("HOLD", False, True, tuple(hold))
        if self.status == "HOLD":
            return GateDecision("HOLD", False, True, ("operator reset required",))
        if reject:
            self.status = "REJECT_NEW"
            self._clear_streak = 0
            return GateDecision("REJECT_NEW", False, False, tuple(reject))
        if self.status == "REJECT_NEW":
            self._clear_streak += 1
            if self._clear_streak < self.config.clear_windows:
                return GateDecision("REJECT_NEW", False, False, ("clear-window dwell",))
        self.status = "ALLOW"
        self._clear_streak = 0
        return GateDecision("ALLOW", True, False, ())

    def reset(self, sample, *, operator_authorized):
        """Reset only with a healthy sample and explicit operator authorization."""
        if not operator_authorized:
            self.status = "HOLD"
            return GateDecision("HOLD", False, True, ("operator reset required",))
        try:
            hold, reject = self._evaluate(sample)
        except ValueError as exc:
            self.status = "HOLD"
            return GateDecision("HOLD", False, True, (str(exc),))
        if hold or reject:
            self.status = "HOLD"
            return GateDecision("HOLD", False, True, tuple(hold + reject))
        self.status = "ALLOW"
        self._clear_streak = 0
        self._inconsistency_streak = 0
        return GateDecision("ALLOW", True, False, ())


def evaluate_ab(sample, config=GateConfig()):
    """Compare age-only and full policies on the same input sample."""
    baseline = GatePolicy(config, full_checks=False).evaluate(sample)
    full = GatePolicy(config, full_checks=True).evaluate(sample)
    return {
        "schema": "aegis.gate-policy-ab.v1",
        "age_only": {
            "status": baseline.status,
            "allow_expansion": baseline.allow_expansion,
            "hold_required": baseline.hold_required,
            "reasons": list(baseline.reasons),
        },
        "full_policy": {
            "status": full.status,
            "allow_expansion": full.allow_expansion,
            "hold_required": full.hold_required,
            "reasons": list(full.reasons),
        },
        "hardware_actuation_authorized": False,
    }
