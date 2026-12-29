"""Standalone early geometry/confidence terminal-law selector and objective gates.

Decisions are informational only. No production guidance, mission commit, offboard,
arming, actuation, target-selection, or flight-authorization path is used here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SelectorConfig:
    max_range_m: float = 100.0
    rearm_range_m: float = 160.0
    min_los_rate_rad_s: float = math.radians(2.0)
    min_closing_speed_mps: float = 5.0
    min_confidence: float = 0.65
    max_target_maneuver_mps2: float = 2.0

    def __post_init__(self):
        for name in (
            "max_range_m", "rearm_range_m", "min_los_rate_rad_s",
            "min_closing_speed_mps", "max_target_maneuver_mps2",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.rearm_range_m <= self.max_range_m:
            raise ValueError("rearm_range_m must exceed max_range_m")
        if not math.isfinite(self.min_confidence) or not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")


@dataclass(frozen=True)
class Selection:
    law: str
    reason: str
    range_m: float
    closing_speed_mps: float
    los_rate_rad_s: float
    confidence: float
    target_maneuver_mps2: float
    transition_count: int


def _dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def _norm(vector):
    return math.sqrt(_dot(vector, vector))


def _subtract(left, right):
    return tuple(a - b for a, b in zip(left, right))


def _cross(left, right):
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


class EarlyCrosswindSelector:
    """Latched early-ZEM selector with PD fallback for uncertain geometry."""

    def __init__(self, config=SelectorConfig()):
        self.config = config if isinstance(config, SelectorConfig) else SelectorConfig(**config)
        self._zem_latched = False
        self._transition_count = 0

    def _select(self, law, reason, metrics):
        if law != self.active_law:
            self._transition_count += 1
        self._zem_latched = law == "zem"
        return Selection(
            law=law,
            reason=reason,
            transition_count=self._transition_count,
            **metrics,
        )

    @property
    def active_law(self):
        return "zem" if self._zem_latched else "pd"

    def evaluate(self, interceptor_state, target_track):
        if not target_track.get("detected"):
            return self._select(
                "pd", "track not detected",
                {
                    "range_m": 0.0, "closing_speed_mps": 0.0,
                    "los_rate_rad_s": 0.0, "confidence": 0.0,
                    "target_maneuver_mps2": 0.0,
                },
            )
        try:
            i_pos = tuple(float(value) for value in interceptor_state["position"])
            i_vel = tuple(float(value) for value in interceptor_state["velocity"])
            t_pos = tuple(float(value) for value in target_track["position_estimate"])
            t_vel = tuple(float(value) for value in target_track.get("velocity", (0, 0, 0)))
            acceleration = tuple(
                float(value) for value in target_track.get("acceleration", (0, 0, 0))
            )
            if not all(math.isfinite(value) for value in (*i_pos, *i_vel, *t_pos, *t_vel, *acceleration)):
                raise ValueError("non-finite selector input")
            r_vec = _subtract(t_pos, i_pos)
            rng = _norm(r_vec)
            if rng <= 0.0:
                raise ValueError("selector range must be positive")
            v_rel = _subtract(t_vel, i_vel)
            r_hat = tuple(value / rng for value in r_vec)
            closing = -_dot(r_hat, v_rel)
            los_rate = _norm(_cross(r_vec, v_rel)) / (rng * rng)
            maneuver = _norm(acceleration)
            confidence = float(target_track.get(
                "confidence", target_track.get("track_confidence", 1.0)
            ))
            if not all(math.isfinite(value) for value in (closing, los_rate, maneuver, confidence)):
                raise ValueError("non-finite selector metric")
        except (KeyError, TypeError, ValueError) as exc:
            return self._select(
                "pd", f"invalid selector input: {exc}",
                {
                    "range_m": 0.0, "closing_speed_mps": 0.0,
                    "los_rate_rad_s": 0.0, "confidence": 0.0,
                    "target_maneuver_mps2": 0.0,
                },
            )
        confidence = min(max(confidence, 0.0), 1.0)
        metrics = {
            "range_m": rng,
            "closing_speed_mps": closing,
            "los_rate_rad_s": los_rate,
            "confidence": confidence,
            "target_maneuver_mps2": maneuver,
        }
        if confidence < self.config.min_confidence:
            return self._select("pd", "confidence below threshold", metrics)
        if maneuver > self.config.max_target_maneuver_mps2:
            return self._select("pd", "target maneuver exceeds trusted ZEM bound", metrics)
        if rng > self.config.rearm_range_m:
            return self._select("pd", "range reopened beyond rearm threshold", metrics)
        if closing < self.config.min_closing_speed_mps:
            return self._select("pd", "closing speed below threshold", metrics)
        if self._zem_latched:
            return self._select("zem", "ZEM latch retained", metrics)
        if rng <= self.config.max_range_m and los_rate >= self.config.min_los_rate_rad_s:
            return self._select("zem", "early high-LOS confident crossing", metrics)
        return self._select("pd", "early crossing conditions not met", metrics)


def evaluate_objectives(metrics, gates):
    """Evaluate all mission objectives independently; no weighted-score hiding."""
    result = {"schema": "aegis.selector-objective-evaluation.v1", "objectives": {}}
    try:
        if not isinstance(metrics["intercepted"], bool):
            raise TypeError("intercepted must be boolean")
        intercepted = metrics["intercepted"]
        duration = float(metrics["duration_s"])
        energy = float(metrics["energy_used"])
        saturation = float(metrics["action_saturation_fraction"])
        minimum_rate = float(gates["minimum_intercept_rate"])
        maximum_duration = float(gates["maximum_duration_p95_s"])
        maximum_energy = float(gates["maximum_energy_p95"])
        maximum_saturation = float(gates["maximum_action_saturation_fraction"])
        values = (duration, energy, saturation, minimum_rate, maximum_duration,
                  maximum_energy, maximum_saturation)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("non-finite objective value")
    except (KeyError, TypeError, ValueError) as exc:
        return {**result, "all_passed": False, "reason": str(exc)}
    result["objectives"] = {
        "intercepted": intercepted,
        "duration_within_limit": duration <= maximum_duration,
        "energy_within_limit": energy <= maximum_energy,
        "saturation_within_limit": saturation <= maximum_saturation,
    }
    result["minimum_intercept_rate_reference"] = minimum_rate
    result["all_passed"] = all(result["objectives"].values())
    return result
