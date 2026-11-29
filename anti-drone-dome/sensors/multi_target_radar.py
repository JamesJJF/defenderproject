"""Independent constant-acceleration tracks for a multi-target radar scan.

``RadarNode`` intentionally preserves its single-target API. This composition
uses its detection physics while owning one tracker per target id, so a swarm
coordinator can consume measured tracks instead of ground-truth states.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from sensors.radar import KalmanTracker, RadarNode

_DT = 1.0 / 240.0
_MAX_TARGETS = 64


class MultiTargetRadar:
    """Bounded, deterministic multi-target radar with optional frame latency."""

    def __init__(
        self,
        *,
        station_pos=(0.0, -10.0, 3.0),
        protected_center=(0.0, 0.0, 0.0),
        max_range: float = 25.0,
        elev_max_deg: float = 60.0,
        min_vel: float = 0.5,
        noise_std: float = 0.15,
        process_noise: float = 5.0,
        acceleration_alpha: float = 0.08,
        dt: float = _DT,
        latency_steps: int = 0,
        false_alarm_probability: float = 0.0,
        seed: int | None = None,
        detection_model=None,
    ):
        if latency_steps < 0:
            raise ValueError("latency_steps must be non-negative")
        if not 0.0 <= false_alarm_probability <= 1.0:
            raise ValueError("false_alarm_probability must be in [0, 1]")
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        self._physics = RadarNode(
            station_pos=station_pos,
            protected_center=protected_center,
            max_range=max_range,
            elev_max_deg=elev_max_deg,
            min_vel=min_vel,
            noise_std=noise_std,
            process_noise=process_noise,
            acceleration_alpha=acceleration_alpha,
            latency_steps=0,
            false_alarm_probability=0.0,
            seed=seed,
            detection_model=detection_model,
        )
        self._noise_std = float(noise_std)
        self._process_noise = float(process_noise)
        self._acceleration_alpha = float(acceleration_alpha)
        self._dt = float(dt)
        self._latency_steps = int(latency_steps)
        self._false_alarm_probability = float(false_alarm_probability)
        self._rng = np.random.default_rng(seed)
        self._tracks: dict[str, dict] = {}
        self._latency_queue = deque()
        self._last_delivered: list[dict] = []
        self._scan_calls = 0

    @property
    def tracked_target_count(self) -> int:
        return len(self._tracks)

    def last_tracks(self) -> list[dict]:
        return [dict(track) for track in self._last_delivered]

    def reset_latency(self) -> None:
        self._latency_queue.clear()
        self._last_delivered = []

    def _measurement_time_s(self) -> float:
        return max(0.0, (self._scan_calls - 1) * self._dt)

    def _new_tracker(self, position: np.ndarray) -> KalmanTracker:
        return KalmanTracker(
            position,
            self._noise_std,
            dt=self._dt,
            process_noise=self._process_noise,
            acceleration_alpha=self._acceleration_alpha,
        )

    def _track_output(self, target: dict, state: dict, *, coasted: bool) -> dict:
        tracker = state["tracker"]
        hits = state["hits"]
        return {
            "detected": True,
            "source": "RADAR",
            "id": target["id"],
            "type": target.get("type", "unknown"),
            "threat_level": target.get("threat_level", "MEDIUM"),
            "position_estimate": tracker.pos,
            "velocity": tracker.vel,
            "acceleration": tracker.acc,
            "position_variance_m2": tracker.position_variance_m2,
            "confidence": min(1.0, hits / 15.0),
            "locked": state["locked"],
            "coasted": coasted,
            "measurement_time_s": self._measurement_time_s(),
        }

    def scan_many(self, targets: list[dict]) -> list[dict]:
        """Measure one target set and return independent tracks, never truth rows.

        Each target requires ``id`` and ``position``. Optional fields are
        ``type``, ``threat_level``, and ``rcs``. Target velocity is deliberately
        not read: velocity and acceleration come only from each Kalman tracker.
        """
        if len(targets) > _MAX_TARGETS:
            raise ValueError(f"a scan is bounded to {_MAX_TARGETS} targets")
        ids = [target.get("id") for target in targets]
        if len(ids) != len(set(ids)) or any(not isinstance(i, str) or not i for i in ids):
            raise ValueError("target ids must be unique non-empty strings")

        self._scan_calls += 1
        output: list[dict] = []
        for target in targets:
            position = np.asarray(target["position"], dtype=float)
            if position.shape != (3,) or not np.all(np.isfinite(position)):
                raise ValueError(f"target {target['id']} position must be finite ENU xyz")
            state = self._tracks.get(target["id"])
            if state is None:
                state = {
                    "tracker": None,
                    "hits": 0,
                    "locked": False,
                    "misses": 0,
                    "previous_measurement": None,
                    "previous_time_s": None,
                    "velocity_seeded": False,
                }
                self._tracks[target["id"]] = state

            in_beam, range_m, _, _ = self._physics._in_beam(position)
            rcs = max(float(target.get("rcs", 0.05)), 1e-4)
            detected = bool(
                in_beam
                and self._rng.random() <= self._physics._detection_model.p_detect(range_m, rcs)
            )
            if detected:
                measurement = position + self._rng.normal(0.0, self._noise_std, 3)
                if state["tracker"] is None:
                    state["tracker"] = self._new_tracker(measurement)
                elif not state["velocity_seeded"] and state["previous_measurement"] is not None:
                    elapsed = max(
                        self._measurement_time_s() - state["previous_time_s"],
                        _DT,
                    )
                    # Bootstrap from sensor samples only; never read target velocity.
                    state["tracker"].x[3:6] = (
                        measurement - state["previous_measurement"]
                    ) / elapsed
                    state["velocity_seeded"] = True
                state["tracker"].step(measurement)
                state["previous_measurement"] = measurement
                state["previous_time_s"] = self._measurement_time_s()
                state["hits"] = min(state["hits"] + 1, 30)
                state["locked"] = state["locked"] or state["hits"] >= 15
                state["misses"] = 0
                output.append(self._track_output(target, state, coasted=False))
            else:
                state["misses"] += 1
                if state["tracker"] is not None:
                    state["tracker"].step(None)
                if state["locked"] and state["misses"] <= 30:
                    output.append(self._track_output(target, state, coasted=True))

        if self._false_alarm_probability and self._rng.random() < self._false_alarm_probability:
            angle = self._rng.uniform(0.0, 2.0 * np.pi)
            distance = self._rng.uniform(0.1 * self._physics.max_range, self._physics.max_range)
            false_position = (
                float(self._physics.station_pos[0] + distance * np.cos(angle)),
                float(self._physics.station_pos[1] + distance * np.sin(angle)),
                float(self._rng.uniform(1.0, 0.25 * self._physics.max_range)),
            )
            output.append({
                "detected": True,
                "source": "RADAR",
                "id": f"false-alarm-{self._scan_calls}",
                "type": "false_alarm",
                "threat_level": "LOW",
                "position_estimate": false_position,
                "velocity": (0.0, 0.0, 0.0),
                "acceleration": (0.0, 0.0, 0.0),
                "position_variance_m2": max(self._noise_std**2, 25.0),
                "confidence": 0.05,
                "false_alarm": True,
                "measurement_time_s": self._measurement_time_s(),
            })

        self._latency_queue.append(output)
        if len(self._latency_queue) <= self._latency_steps:
            self._last_delivered = []
            return []
        delivered = self._latency_queue.popleft()
        self._last_delivered = [dict(track) for track in delivered]
        return [dict(track) for track in delivered]
