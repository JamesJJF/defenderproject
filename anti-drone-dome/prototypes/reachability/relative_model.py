"""Reduced two-phase relative-state reachability diagnostic.

This is an offline conservative model, not a constant-command forecast or a
production reachability gate. Each axis uses two bounded acceleration segments.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np


@dataclass(frozen=True)
class ReachabilityConfig:
    horizon_s: float = 3.0
    dt_s: float = 0.05
    max_acceleration_mps2: float = 90.0
    acceleration_step_mps2: float = 5.0
    target_acceleration_mps2: float = 0.0
    contact_radius_m: float = 1.0

    def __post_init__(self):
        for name in ("horizon_s", "dt_s", "max_acceleration_mps2", "acceleration_step_mps2", "contact_radius_m"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.target_acceleration_mps2):
            raise ValueError("target_acceleration_mps2 must be finite")
        if self.horizon_s < self.dt_s:
            raise ValueError("horizon_s must be at least dt_s")


def two_phase_capture(position, velocity, config=ReachabilityConfig()):
    position = float(position)
    velocity = float(velocity)
    if not math.isfinite(position) or not math.isfinite(velocity):
        return {"feasible": False, "reason": "non-finite relative state", "best_terminal_distance_m": None}
    steps = int(round(config.horizon_s / config.dt_s))
    total_time = steps * config.dt_s
    acceleration_limit = config.max_acceleration_mps2 / math.sqrt(3.0)
    best = None
    best_distance = math.inf
    for first_steps in range(1, steps):
        first_time = first_steps * config.dt_s
        second_time = total_time - first_time
        for first_accel in np.arange(-acceleration_limit, acceleration_limit + 0.5 * config.acceleration_step_mps2, config.acceleration_step_mps2):
            second_accel = -(velocity + first_accel * first_time) / second_time
            if abs(second_accel) > acceleration_limit + 1e-9:
                continue
            terminal_position = (
                position
                + velocity * total_time
                + first_accel * (first_time * second_time + 0.5 * first_time * first_time)
                + 0.5 * second_accel * second_time * second_time
                + 0.5 * config.target_acceleration_mps2 * total_time * total_time
            )
            distance = abs(terminal_position)
            if distance < best_distance:
                best_distance = distance
                best = (first_time, second_time, first_accel, second_accel)
    feasible = bool(best is not None and best_distance <= config.contact_radius_m)
    return {
        "feasible": feasible,
        "reason": "two-phase capture found" if feasible else "no two-phase capture within model bounds",
        "best_terminal_distance_m": best_distance if best is not None else None,
        "first_time_s": best[0] if best else None,
        "second_time_s": best[1] if best else None,
        "first_acceleration_mps2": best[2] if best else None,
        "second_acceleration_mps2": best[3] if best else None,
        "axis_acceleration_limit_mps2": acceleration_limit,
        "hardware_actuation_authorized": False,
    }


def relative_capture_reachable(position, velocity, config=ReachabilityConfig(), target_acceleration=None):
    position = np.asarray(position, dtype=float)
    velocity = np.asarray(velocity, dtype=float)
    if position.shape != (3,) or velocity.shape != (3,) or not np.all(np.isfinite(position)) or not np.all(np.isfinite(velocity)):
        return {"feasible": False, "reason": "non-finite relative state", "axes": None, "hardware_actuation_authorized": False}
    if target_acceleration is None:
        target_acceleration = np.full(3, config.target_acceleration_mps2)
    else:
        target_acceleration = np.asarray(target_acceleration, dtype=float)
        if target_acceleration.shape != (3,) or not np.all(np.isfinite(target_acceleration)):
            return {"feasible": False, "reason": "non-finite target acceleration", "axes": None, "hardware_actuation_authorized": False}
    axes = [
        two_phase_capture(
            position[index], velocity[index], replace(config, target_acceleration_mps2=float(target_acceleration[index]))
        )
        for index in range(3)
    ]
    return {
        "schema": "aegis.two-phase-reachability.v1",
        "feasible": all(axis["feasible"] for axis in axes),
        "reason": "all axes have a two-phase capture" if all(axis["feasible"] for axis in axes) else "at least one axis lacks a two-phase capture",
        "axes": axes,
        "hardware_actuation_authorized": False,
    }
