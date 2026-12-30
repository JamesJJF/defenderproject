"""Bounded shadow terminal QP with accuracy-first PD fallback.

Offline prototype. BVLS iterations and wall-clock work are bounded and measured;
no real-time, actuator, or production authorization is implied.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time

import numpy as np
from scipy.optimize import lsq_linear


@dataclass(frozen=True)
class TerminalQPConfig:
    dt_s: float = 0.05
    horizons_s: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0)
    max_acceleration_mps2: float = 90.0
    contact_radius_m: float = 1.0
    capture_speed_mps: float = 5.0
    position_weight: float = 1000.0
    velocity_weight: float = 25.0
    effort_weight: float = 1.0
    max_iterations: int = 100
    deadline_ms: float = 50.0
    fallback_kp: float = 4.0
    fallback_kd: float = 4.0

    def __post_init__(self):
        for name in ("dt_s", "max_acceleration_mps2", "contact_radius_m", "capture_speed_mps", "position_weight", "velocity_weight", "effort_weight", "deadline_ms", "fallback_kp", "fallback_kd"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if isinstance(self.max_iterations, bool) or not isinstance(self.max_iterations, int) or self.max_iterations <= 0:
            raise ValueError("max_iterations must be a positive integer")
        if not self.horizons_s or any(not math.isfinite(value) or value < self.dt_s for value in self.horizons_s):
            raise ValueError("horizons_s must contain values >= dt_s")
        if tuple(sorted(self.horizons_s)) != self.horizons_s:
            raise ValueError("horizons_s must be sorted ascending")


@dataclass
class TerminalQPResult:
    acceleration_mps2: np.ndarray
    mode: str
    reason: str
    horizon_s: float | None
    terminal_position_error_m: float | None
    terminal_speed_mps: float | None
    solve_times_ms: list[float] = field(default_factory=list)
    iterations: list[int | None] = field(default_factory=list)
    hardware_actuation_authorized: bool = False


def _pd_fallback(position, velocity, config, reason, solve_times, iterations):
    acceleration = config.fallback_kp * position + config.fallback_kd * velocity
    norm = float(np.linalg.norm(acceleration))
    if norm > config.max_acceleration_mps2:
        acceleration *= config.max_acceleration_mps2 / norm
    return TerminalQPResult(acceleration, "PD_FALLBACK", reason, None, None, None, solve_times, iterations)


def _rollout(position, velocity, target_acceleration, controls, dt):
    position = np.asarray(position, dtype=float).copy()
    velocity = np.asarray(velocity, dtype=float).copy()
    for control in controls:
        acceleration = target_acceleration - control
        position += velocity * dt + 0.5 * acceleration * dt * dt
        velocity += acceleration * dt
    return position, velocity


def _control_response(steps, index, dt):
    remaining = steps - index
    return (
        (remaining - 0.5) * dt * dt,
        dt,
    )


def _solve_horizon(position, velocity, target_acceleration, horizon_s, config, started):
    horizon_started = time.perf_counter()
    steps = int(round(horizon_s / config.dt_s))
    variables = 3 * steps
    matrix = np.zeros((6 + variables, variables))
    target = np.zeros(6 + variables)
    matrix[6:, :] = math.sqrt(config.effort_weight) * np.eye(variables)
    for axis in range(3):
        free_position, free_velocity = _rollout(
            position[axis], velocity[axis], target_acceleration[axis], np.zeros(steps), config.dt_s
        )
        target[axis] = math.sqrt(config.position_weight) * free_position
        target[3 + axis] = math.sqrt(config.velocity_weight) * free_velocity
        for index in range(steps):
            # Exact unit-control response for the linear relative dynamics.
            control_index = axis * steps + index
            position_response, velocity_response = _control_response(steps, index, config.dt_s)
            matrix[axis, control_index] = math.sqrt(config.position_weight) * position_response
            matrix[3 + axis, control_index] = math.sqrt(config.velocity_weight) * velocity_response
    solution = lsq_linear(
        matrix,
        target,
        bounds=(-config.max_acceleration_mps2, config.max_acceleration_mps2),
        method="bvls",
        max_iter=config.max_iterations,
    )
    elapsed_ms = (time.perf_counter() - horizon_started) * 1000.0
    iterations = None if solution.nit is None else int(solution.nit)
    if not solution.success or not np.all(np.isfinite(solution.x)):
        return None, elapsed_ms, iterations, "solver failure"
    if (time.perf_counter() - started) * 1000.0 > config.deadline_ms:
        return None, elapsed_ms, iterations, "deadline exceeded"
    controls = solution.x.reshape(3, steps).T
    final_position, final_velocity = _rollout(position, velocity, target_acceleration, controls, config.dt_s)
    position_error = float(np.linalg.norm(final_position))
    speed = float(np.linalg.norm(final_velocity))
    if position_error > config.contact_radius_m:
        return None, elapsed_ms, iterations, "terminal accuracy gate failed"
    if speed > config.capture_speed_mps:
        return None, elapsed_ms, iterations, "terminal speed gate failed"
    return controls, elapsed_ms, iterations, "accepted"


def shadow_terminal_control(position, velocity, target_acceleration=None, config=TerminalQPConfig()):
    position = np.asarray(position, dtype=float)
    velocity = np.asarray(velocity, dtype=float)
    target_acceleration = np.zeros(3) if target_acceleration is None else np.asarray(target_acceleration, dtype=float)
    started = time.perf_counter()
    solve_times = []
    iterations = []
    if (
        position.shape != (3,) or velocity.shape != (3,) or target_acceleration.shape != (3,)
        or not np.all(np.isfinite(position)) or not np.all(np.isfinite(velocity)) or not np.all(np.isfinite(target_acceleration))
    ):
        return _pd_fallback(np.nan_to_num(position), np.nan_to_num(velocity), config, "non-finite relative state", solve_times, iterations)
    last_reason = "no horizon met all gates"
    for horizon_s in config.horizons_s:
        controls, elapsed_ms, iteration_count, reason = _solve_horizon(position, velocity, target_acceleration, horizon_s, config, started)
        solve_times.append(elapsed_ms)
        iterations.append(iteration_count)
        last_reason = reason
        if controls is not None:
            final_position, final_velocity = _rollout(position, velocity, target_acceleration, controls, config.dt_s)
            return TerminalQPResult(
                controls[0].copy(),
                "SHADOW_QP_ACCEPTED",
                reason,
                horizon_s,
                float(np.linalg.norm(final_position)),
                float(np.linalg.norm(final_velocity)),
                solve_times,
                iterations,
            )
    return _pd_fallback(position, velocity, config, last_reason, solve_times, iterations)
