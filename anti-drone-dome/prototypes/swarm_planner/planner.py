"""Standalone two-or-more-drone pursuit/corner mission planner.

Decision-support simulation only. There is no autonomous target selection,
mission commit, offboard command, arming, actuation, or flight authorization.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


COOLDOWN_EPSILON_S = 1e-9


@dataclass(frozen=True)
class DroneConfig:
    drone_id: str
    role: str = "primary"
    law: str = "pd"
    strategy: str = "pursuit"
    position_m: tuple[float, float] = (0.0, 0.0)
    velocity_mps: tuple[float, float] = (0.0, 0.0)
    max_speed_mps: float = 28.0
    max_acceleration_mps2: float = 14.0
    energy_budget: float = 18000.0
    handoff_cooldown_s: float = 2.0

    def __post_init__(self):
        if not self.drone_id or self.role not in {"primary", "reserve"}:
            raise ValueError("drone_id and primary/reserve role are required")
        if self.law not in {"pd", "zem", "early"}:
            raise ValueError("law must be pd, zem, or early")
        if self.strategy not in {"pursuit", "corner"}:
            raise ValueError("strategy must be pursuit or corner")
        for name in ("max_speed_mps", "max_acceleration_mps2", "energy_budget", "handoff_cooldown_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        values = (*self.position_m, *self.velocity_mps)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("initial position and velocity must be finite")


@dataclass(frozen=True)
class ThreatProfile:
    position_m: tuple[float, float]
    velocity_mps: tuple[float, float]
    acceleration_mps2: tuple[float, float] = (0.0, 0.0)
    confidence: float = 1.0
    crosswind_mps: float = 0.0
    evasion_mps: float = 0.0
    prior: str = "baseline"

    def __post_init__(self):
        values = (*self.position_m, *self.velocity_mps, *self.acceleration_mps2, self.crosswind_mps, self.evasion_mps)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("threat vectors must be finite")
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")


@dataclass
class DroneState:
    config: DroneConfig
    position: np.ndarray
    velocity: np.ndarray
    previous_position: np.ndarray
    energy_spent_j: float = 0.0
    active: bool = False
    status: str = "STANDBY"
    mode: str = "PD_FALLBACK"
    stall_steps: int = 0
    cooldown_remaining_s: float = 0.0
    handoffs: int = 0


class SwarmPlanner:
    """Bounded deterministic multi-drone simulator with explicit safety telemetry."""

    def __init__(self, drones, threat, *, min_separation_m=8.0, max_steps=2400, dt=0.05, reacquire_enabled=False, reacquire_timeout_steps=200):
        if not 2 <= len(drones) <= 4:
            raise ValueError("two to four drones are required")
        if min_separation_m <= 0.0 or max_steps <= 0 or dt <= 0.0:
            raise ValueError("separation, steps, and dt must be positive")
        if not isinstance(reacquire_enabled, bool) or not isinstance(reacquire_timeout_steps, int) or reacquire_timeout_steps <= 0:
            raise ValueError("reacquire_enabled and a positive integer timeout are required")
        self.reacquire_enabled = reacquire_enabled
        self.reacquire_timeout_steps = reacquire_timeout_steps
        self.threat = threat
        self.min_separation_m = float(min_separation_m)
        self.max_steps = int(max_steps)
        self.dt = float(dt)
        self.states = []
        for config in drones:
            if not isinstance(config, DroneConfig):
                raise ValueError("drone configurations must be DroneConfig instances")
            position = np.asarray(config.position_m, dtype=float)
            self.states.append(DroneState(
                config=config,
                position=position.copy(),
                velocity=np.asarray(config.velocity_mps, dtype=float),
                previous_position=position.copy(),
                active=config.role == "primary",
                status="PURSUING" if config.role == "primary" else "STANDBY",
            ))
        if not any(state.active for state in self.states):
            raise ValueError("at least one primary drone is required")
        self.target_position = np.asarray(threat.position_m, dtype=float)
        self.target_velocity = np.asarray(threat.velocity_mps, dtype=float)
        self.target_acceleration = np.asarray(threat.acceleration_mps2, dtype=float)
        self.time_s = 0.0
        self.step_index = 0
        self.status = "RUNNING"
        self.total_energy_spent_j = 0.0
        self.handoff_events = 0
        self.deconfliction_clamps = 0
        self.comm_fault_holds = 0
        self.aborted_drones = 0
        self.closest_pair_distance_m = float("inf")
        self.collision_events = 0
        self.stale_steps = 0
        self.reacquire_active = False
        self.reacquire_steps = 0
        self.reacquire_events = 0
        self.reacquired = 0

    def _aimpoint(self, state):
        lead_time = 1.0 if state.config.strategy == "corner" else 0.0
        return self.target_position + self.target_velocity * lead_time

    @staticmethod
    def _clip(vector, limit):
        magnitude = float(np.linalg.norm(vector))
        return vector * (limit / magnitude) if magnitude > limit else vector

    def _acceleration(self, state):
        config = state.config
        r_vec = self._aimpoint(state) - state.position
        rng = float(np.linalg.norm(r_vec))
        if rng < 1e-9:
            return np.zeros(2)
        r_hat = r_vec / rng
        v_rel = self.target_velocity - state.velocity
        law = config.law
        if law == "early":
            closing = -float(np.dot(r_hat, v_rel))
            los_rate = float(np.linalg.norm(np.cross(r_vec, v_rel))) / max(rng * rng, 1e-9)
            law = "zem" if (
                rng <= 100.0 and closing >= 5.0 and los_rate >= math.radians(2.0)
                and self.threat.confidence >= 0.65
            ) else "pd"
        if law == "zem":
            closing = max(-float(np.dot(r_hat, v_rel)), 0.1)
            t_go = float(np.clip(rng / max(closing, 1.0), 0.06, 6.0))
            zem = r_vec + v_rel * t_go + 0.5 * self.target_acceleration * t_go * t_go
            return self._clip(self.target_acceleration + 3.0 * zem / (t_go * t_go), config.max_acceleration_mps2)
        desired_speed = min(config.max_speed_mps, rng)
        desired_velocity = r_hat * desired_speed
        return self._clip(3.0 * (desired_velocity - state.velocity), config.max_acceleration_mps2)

    def _demote(self, state, status):
        state.active = False
        state.status = status
        state.cooldown_remaining_s = state.config.handoff_cooldown_s
        self.aborted_drones += 1

    def _promote_reserve(self, state):
        if state.active or state.cooldown_remaining_s > COOLDOWN_EPSILON_S or state.energy_spent_j >= state.config.energy_budget:
            return
        state.active = True
        state.status = "PURSUING"
        state.mode = "PD_FALLBACK"
        state.stall_steps = 0
        state.cooldown_remaining_s = 0.0
        state.handoffs += 1
        self.handoff_events += 1

    def _update_roles(self):
        primary = next((state for state in self.states if state.active), None)
        if primary is None:
            for state in self.states:
                if state.config.role == "reserve":
                    self._promote_reserve(state)
                    if state.active:
                        break
            return
        r_vec = self._aimpoint(primary) - primary.position
        progress = np.linalg.norm(r_vec) < np.linalg.norm(self._aimpoint(primary) - primary.previous_position)
        primary.stall_steps = 0 if progress else primary.stall_steps + 1
        if primary.stall_steps >= 40:
            self._demote(primary, "STALLED")
            for state in self.states:
                if state.config.role == "reserve":
                    self._promote_reserve(state)
                    if state.active:
                        break

    @staticmethod
    def _swept_distance(a0, a1, b0, b1):
        delta_a = a1 - a0
        delta_b = b1 - b0
        relative = delta_a - delta_b
        denominator = float(np.dot(relative, relative))
        fraction = 0.0 if denominator <= 1e-12 else float(np.clip(np.dot(b0 - a0, relative) / denominator, 0.0, 1.0))
        return float(np.linalg.norm((a0 + fraction * delta_a) - (b0 + fraction * delta_b)))

    def _apply_separation_constraints(self):
        for index, left in enumerate(self.states):
            for right in self.states[index + 1:]:
                distance = self._swept_distance(
                    left.previous_position, left.position, right.previous_position, right.position,
                )
                self.closest_pair_distance_m = min(self.closest_pair_distance_m, distance)
                if distance < self.min_separation_m:
                    self.deconfliction_clamps += 1
                    if distance < 1.0:
                        self.collision_events += 1
                        self.status = "COLLISION_HOLD"
                        return
                    separation = left.position - right.position
                    norm = float(np.linalg.norm(separation))
                    if norm > 1e-9:
                        correction = separation / norm * 0.5
                        left.position = left.position + correction
                        right.position = right.position - correction

    def _reacquire(self):
        if not self.reacquire_active:
            self.reacquire_active = True
            self.reacquire_steps = 0
            self.reacquire_events += 1
        self.reacquire_steps += 1
        self.comm_fault_holds += 1
        if self.reacquire_steps > self.reacquire_timeout_steps:
            self.status = "REACQUIRE_FAILED"
            return
        center = self.target_position.copy()
        for state in self.states:
            state.previous_position = state.position.copy()
        for index, state in enumerate(self.states):
            if not state.active:
                continue
            state.status = "REACQUIRE"
            state.mode = "REACQUIRE"
            angle = self.reacquire_steps * 0.35 + index * math.pi
            radius = min(5.0 + 0.5 * self.reacquire_steps, 30.0 + 5.0 * index)
            aim = center + np.array([math.cos(angle) * radius, math.sin(angle) * radius])
            delta = aim - state.position
            distance = float(np.linalg.norm(delta))
            if distance > 1e-9:
                desired = delta / distance * state.config.max_speed_mps
                state.velocity = self._clip(
                    3.0 * (desired - state.velocity), state.config.max_acceleration_mps2
                )
            state.position = state.position + state.velocity * self.dt
            energy = (0.15 + 0.85 * float(np.linalg.norm(state.velocity) / state.config.max_speed_mps)) * self.dt
            state.energy_spent_j += energy
            self.total_energy_spent_j += energy
        self._apply_separation_constraints()
        if self.status != "RUNNING":
            return
        self.step_index += 1
        self.time_s += self.dt

    def step(self, *, target_detected=True, target_measurement=None):
        if self.status != "RUNNING":
            return self.summary()
        if self.step_index >= self.max_steps:
            self.status = "TIMEOUT"
            return self.summary()
        if not target_detected:
            self.stale_steps += 1
            if self.reacquire_enabled:
                self._reacquire()
            else:
                self.comm_fault_holds += 1
                for state in self.states:
                    state.mode = "PD_FALLBACK"
                    state.status = "COMM_HOLD"
                self.step_index += 1
                self.time_s += self.dt
            return self.summary()
        self.stale_steps = 0
        if self.reacquire_active:
            self.reacquired += 1
            self.reacquire_active = False
            self.reacquire_steps = 0
        for state in self.states:
            if state.active:
                state.status = "PURSUING"
                state.mode = "PD_FALLBACK"
        if target_measurement is not None:
            measurement = np.asarray(target_measurement, dtype=float)
            if measurement.shape != (2,) or not np.all(np.isfinite(measurement)):
                for state in self.states:
                    state.mode = "PD_FALLBACK"
                    state.status = "COMM_HOLD"
                self.comm_fault_holds += 1
                return self.summary()
            self.target_position = measurement
        else:
            self.target_position = self.target_position + self.target_velocity * self.dt
        self.target_velocity = self.target_velocity + self.target_acceleration * self.dt
        self._update_roles()
        for state in self.states:
            state.cooldown_remaining_s = max(0.0, state.cooldown_remaining_s - self.dt)
            state.previous_position = state.position.copy()
            if not state.active:
                continue
            acceleration = self._acceleration(state)
            state.velocity = self._clip(state.velocity + acceleration * self.dt, state.config.max_speed_mps)
            state.position = state.position + state.velocity * self.dt
            energy = (0.15 + 0.85 * float(np.linalg.norm(acceleration) / state.config.max_acceleration_mps2)) * self.dt
            state.energy_spent_j += energy
            self.total_energy_spent_j += energy
            if state.energy_spent_j >= state.config.energy_budget:
                self._demote(state, "ENERGY_EXHAUSTED")
        self._apply_separation_constraints()
        if self.status != "RUNNING":
            return self.summary()
        for state in self.states:
            if state.active and float(np.linalg.norm(self.target_position - state.position)) <= 1.0:
                state.status = "INTERCEPTED"
                self.status = "INTERCEPTED"
                return self.summary()
        self.step_index += 1
        self.time_s += self.dt
        return self.summary()

    def run(self, *, fault_steps=()):
        while self.status == "RUNNING":
            self.step(target_detected=self.step_index not in set(fault_steps))
        return self.summary()

    def summary(self):
        return {
            "schema": "aegis.swarm-mission.v1",
            "status": self.status,
            "time_s": self.time_s,
            "total_energy_spent_j": self.total_energy_spent_j,
            "handoff_events": self.handoff_events,
            "deconfliction_clamps": self.deconfliction_clamps,
            "comm_fault_holds": self.comm_fault_holds,
            "reacquire_events": self.reacquire_events,
            "reacquired": self.reacquired,
            "reacquire_steps": self.reacquire_steps,
            "aborted_drones": self.aborted_drones,
            "closest_pair_distance_m": self.closest_pair_distance_m,
            "collision_events": self.collision_events,
            "drones": [{
                "drone_id": state.config.drone_id,
                "role": state.config.role,
                "law": state.config.law,
                "strategy": state.config.strategy,
                "active": state.active,
                "status": state.status,
                "mode": state.mode,
                "position_m": state.position.tolist(),
                "velocity_mps": state.velocity.tolist(),
                "energy_spent_j": state.energy_spent_j,
                "handoffs": state.handoffs,
            } for state in self.states],
            "target_position_m": self.target_position.tolist(),
            "hardware_actuation_authorized": False,
        }


def recommended_swarm(threat):
    """Return deterministic role/law/strategy assignments for a known threat profile."""
    if threat.crosswind_mps >= 7.0 and threat.confidence >= 0.65:
        laws = ("early", "pd")
    elif threat.evasion_mps >= 8.0 or threat.confidence < 0.65:
        laws = ("pd", "pd")
    else:
        laws = ("pd", "early")
    return (
        DroneConfig("ALPHA", role="primary", law=laws[0], strategy="corner"),
        DroneConfig("BRAVO", role="reserve", law=laws[1], strategy="pursuit", position_m=(0.0, 20.0)),
    )


def threat_from_profile(profile):
    profiles = {
        "crosswind-crossing": ThreatProfile(
            position_m=(120.0, 0.0), velocity_mps=(-10.0, 10.0),
            confidence=0.95, crosswind_mps=11.0, evasion_mps=7.0, prior="crosswind",
        ),
        "degraded-track": ThreatProfile(
            position_m=(90.0, 10.0), velocity_mps=(-4.0, 2.0),
            confidence=0.45, crosswind_mps=3.0, evasion_mps=4.0, prior="degraded",
        ),
        "agile-pop-up": ThreatProfile(
            position_m=(85.0, 15.0), velocity_mps=(-7.0, 6.0),
            acceleration_mps2=(1.0, -0.5), confidence=0.8,
            crosswind_mps=5.0, evasion_mps=15.0, prior="agile",
        ),
        "baseline-direct": ThreatProfile(
            position_m=(100.0, 0.0), velocity_mps=(-2.0, 0.0),
            confidence=1.0, prior="baseline",
        ),
    }
    if profile not in profiles:
        raise ValueError("unknown threat profile")
    return profiles[profile]


def available_profiles():
    return ("baseline-direct", "crosswind-crossing", "degraded-track", "agile-pop-up")


def config_as_dict(config):
    return asdict(config)
