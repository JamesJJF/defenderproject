"""Offline APN observation-policy replay on identical target recordings.

Outcomes are counterfactual point-mass replay results, not recorded mission
outcomes or flight evidence. No production controller or commit path is changed.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from dataclasses import dataclass

import numpy as np

from guidance.intercept import PurePursuitGuidance
from guidance.setpoint import ned_to_enu
from sensors.observation_policy import ObservationFrame, ObservationPolicy

_RECORDING_SCHEMA = "aegis.observation-recording.v1"
_REPORT_SCHEMA = "aegis.observation-policy-replay.v1"


def _vector(values, name):
    array = np.asarray(values, dtype=float)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain three finite ENU components")
    return tuple(float(value) for value in array)


@dataclass(frozen=True)
class RecordedTargetFrame:
    observation: ObservationFrame
    position_enu_m: tuple[float, float, float]
    velocity_enu_mps: tuple[float, float, float]
    acceleration_enu_mps2: tuple[float, float, float]

    def __post_init__(self):
        if not isinstance(self.observation, ObservationFrame):
            raise TypeError("observation must be an ObservationFrame")
        object.__setattr__(self, "position_enu_m", _vector(self.position_enu_m, "position"))
        object.__setattr__(self, "velocity_enu_mps", _vector(self.velocity_enu_mps, "velocity"))
        object.__setattr__(self, "acceleration_enu_mps2", _vector(self.acceleration_enu_mps2, "acceleration"))


@dataclass(frozen=True)
class ReplayRecording:
    recording_id: str
    initial_position_enu_m: tuple[float, float, float]
    initial_velocity_enu_mps: tuple[float, float, float]
    frames: tuple[RecordedTargetFrame, ...]

    def __post_init__(self):
        object.__setattr__(self, "frames", tuple(self.frames))
        if not self.recording_id:
            raise ValueError("recording_id must be non-empty")
        object.__setattr__(
            self,
            "initial_position_enu_m",
            _vector(self.initial_position_enu_m, "initial position"),
        )
        object.__setattr__(
            self,
            "initial_velocity_enu_mps",
            _vector(self.initial_velocity_enu_mps, "initial velocity"),
        )
        if not self.frames:
            raise ValueError("recording requires at least one target frame")
        ObservationPolicy(mode="all", camera_weights=self.camera_weights).select(
            frame.observation for frame in self.frames
        )

    @property
    def camera_weights(self):
        return {frame.observation.camera_id: 1.0 for frame in self.frames}

    @property
    def duration_s(self):
        return self.frames[-1].observation.timestamp_s - self.frames[0].observation.timestamp_s

    def to_dict(self):
        return {
            "schema": _RECORDING_SCHEMA,
            "recording_id": self.recording_id,
            "initial_position_enu_m": self.initial_position_enu_m,
            "initial_velocity_enu_mps": self.initial_velocity_enu_mps,
            "frames": [
                {
                    "observation": {
                        "index": frame.observation.index,
                        "timestamp_s": frame.observation.timestamp_s,
                        "camera_id": frame.observation.camera_id,
                        "token_cost": frame.observation.token_cost,
                        "motion_score": frame.observation.motion_score,
                        "quality": frame.observation.quality,
                    },
                    "position_enu_m": frame.position_enu_m,
                    "velocity_enu_mps": frame.velocity_enu_mps,
                    "acceleration_enu_mps2": frame.acceleration_enu_mps2,
                }
                for frame in self.frames
            ],
        }

    def fingerprint(self):
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def recording_from_dict(payload) -> ReplayRecording:
    if payload.get("schema") != _RECORDING_SCHEMA:
        raise ValueError(f"recording schema must be {_RECORDING_SCHEMA}")
    frames = []
    for item in payload["frames"]:
        observation = ObservationFrame(**item["observation"])
        frames.append(RecordedTargetFrame(
            observation,
            item["position_enu_m"],
            item["velocity_enu_mps"],
            item["acceleration_enu_mps2"],
        ))
    return ReplayRecording(
        payload["recording_id"],
        payload["initial_position_enu_m"],
        payload["initial_velocity_enu_mps"],
        tuple(frames),
    )


def synthetic_recording(frame_count=180, dt_s=1.0 / 30.0) -> ReplayRecording:
    """Create a deterministic maneuvering-target recording for offline A/B runs."""
    if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count < 2:
        raise ValueError("frame_count must be an integer of at least two")
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError("dt_s must be finite and positive")
    frames = []
    for index in range(frame_count):
        now = index * dt_s
        position = (30.0 - 3.0 * now, 8.0 - 0.5 * now + 1.5 * math.sin(0.8 * now), 10.0)
        velocity = (-3.0, -0.5 + 1.2 * math.cos(0.8 * now), 0.0)
        acceleration = (0.0, -0.96 * math.sin(0.8 * now), 0.0)
        observation = ObservationFrame(
            index=index,
            timestamp_s=now,
            camera_id="eo",
            motion_score=abs(acceleration[1]),
        )
        frames.append(RecordedTargetFrame(observation, position, velocity, acceleration))
    return ReplayRecording(
        "synthetic-maneuver-v1",
        (0.0, 0.0, 10.0),
        (5.0, 0.0, 0.0),
        tuple(frames),
    )


def _percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def _timing(values_ms):
    return {
        "p50": _percentile(values_ms, 0.50) if values_ms else 0.0,
        "p95": _percentile(values_ms, 0.95) if values_ms else 0.0,
        "p99": _percentile(values_ms, 0.99) if values_ms else 0.0,
        "max": max(values_ms, default=0.0),
        "samples_ms": values_ms,
    }


def _track(frame, confidence):
    return {
        "detected": True,
        "position_estimate": frame.position_enu_m,
        "velocity": frame.velocity_enu_mps,
        "acceleration": frame.acceleration_enu_mps2,
        "confidence": confidence,
    }


def replay_apn(recording, policy=None):
    """Replay one recording with every-frame or policy-selected observations."""
    if not isinstance(recording, ReplayRecording):
        raise TypeError("recording must be a ReplayRecording")
    if policy is not None and not isinstance(policy, ObservationPolicy):
        raise TypeError("policy must be an ObservationPolicy or None")
    selection_started = time.perf_counter()
    selection = (
        policy.select(frame.observation for frame in recording.frames)
        if policy is not None
        else None
    )
    policy_selection_ms = (time.perf_counter() - selection_started) * 1000.0
    selected_indices = (
        {frame.index for frame in selection.frames}
        if selection is not None
        else {frame.observation.index for frame in recording.frames}
    )
    selected_count = 0
    tokens_used = 0

    guidance = PurePursuitGuidance()
    position = np.asarray(recording.initial_position_enu_m, dtype=float)
    velocity = np.asarray(recording.initial_velocity_enu_mps, dtype=float)
    held = None
    minimum_separation = math.inf
    final_separation = math.inf
    confidences = []
    observation_ages = []
    guidance_ms = []
    iteration_ms = []
    outcome = "timeout"
    started_time = recording.frames[0].observation.timestamp_s
    ended_time = started_time
    iterations = 0

    for index, current in enumerate(recording.frames):
        iteration_started = time.perf_counter()
        observation = current.observation
        ended_time = observation.timestamp_s
        iterations += 1
        separation = float(np.linalg.norm(position - np.asarray(current.position_enu_m)))
        minimum_separation = min(minimum_separation, separation)
        final_separation = separation
        if separation <= 1.0:
            outcome = "intercepted"
            iteration_ms.append((time.perf_counter() - iteration_started) * 1000.0)
            break
        if math.hypot(current.position_enu_m[0], current.position_enu_m[1]) <= 2.0:
            outcome = "breach"
            iteration_ms.append((time.perf_counter() - iteration_started) * 1000.0)
            break

        if observation.index in selected_indices:
            held = current
            selected_count += 1
            tokens_used += observation.token_cost
        confidence = 0.0
        if held is not None:
            age_s = observation.timestamp_s - held.observation.timestamp_s
            observation_ages.append(age_s)
            confidence = (
                policy.confidence(held.observation, observation.timestamp_s)
                if policy is not None
                else 1.0
            )
        confidences.append(confidence)
        interceptor = {
            "position": position,
            "velocity": velocity,
            "energy_remaining_fraction": 1.0,
        }
        target = _track(held, confidence) if held is not None else {"detected": False}
        guidance_started = time.perf_counter()
        setpoint = guidance.compute_guidance(interceptor, target)
        guidance_ms.append((time.perf_counter() - guidance_started) * 1000.0)
        acceleration = (
            np.asarray(ned_to_enu(setpoint.accel), dtype=float)
            if setpoint.accel is not None
            else np.zeros(3, dtype=float)
        )
        if index + 1 < len(recording.frames):
            dt_s = recording.frames[index + 1].observation.timestamp_s - observation.timestamp_s
            velocity = velocity + acceleration * dt_s
            speed = float(np.linalg.norm(velocity))
            if speed > 40.0:
                velocity *= 40.0 / speed
            position = position + velocity * dt_s
        iteration_ms.append((time.perf_counter() - iteration_started) * 1000.0)

    return {
        "outcome": outcome,
        "duration_s": ended_time - started_time,
        "iterations": iterations,
        "selected_frames": selected_count,
        "tokens_used": tokens_used,
        "minimum_separation_m": minimum_separation,
        "final_separation_m": final_separation,
        "maximum_observation_age_s": max(observation_ages, default=0.0),
        "mean_confidence": statistics.fmean(confidences) if confidences else 0.0,
        "policy_selection_ms": policy_selection_ms,
        "guidance_latency": _timing(guidance_ms),
        "iteration_latency": _timing(iteration_ms),
    }


def compare_policies(recording, variants):
    """Run named policy variants on one identical recording object."""
    results = {
        name: replay_apn(recording, policy)
        for name, policy in variants.items()
    }
    return {
        "schema": _REPORT_SCHEMA,
        "recording": {
            "recording_id": recording.recording_id,
            "sha256": recording.fingerprint(),
            "frames": len(recording.frames),
            "duration_s": recording.duration_s,
        },
        "variants": results,
        "interpretation": (
            "Counterfactual point-mass APN replay on identical exogenous target "
            "recordings. Outcomes are not recorded mission results or flight evidence. "
            "Iteration latency excludes one-time offline policy selection, which is "
            "reported separately; raw samples and p50/p95/p99/max are retained."
        ),
    }
