"""Independent constant-acceleration tracks with gated one-to-one association.

``RadarNode`` intentionally preserves its single-target API. This composition
uses its detection physics while owning measurement-driven tracks. Simulator
truth IDs are accepted only for input validation and scoring; they are never
used as association keys. Output IDs are internal, opaque track identifiers.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from sensors.radar import KalmanTracker, RadarNode

_DT = 1.0 / 240.0
_MAX_TARGETS = 64
_MAX_COAST_MISSES = 30


def _minimum_cost_assignment_scalar(cost: list[list[float]]) -> list[tuple[int, int]]:
    """Portable scalar fallback for environments without SciPy."""
    if not cost or not cost[0]:
        return []
    rows = len(cost)
    cols = len(cost[0])
    transposed = rows > cols
    if transposed:
        cost = [list(column) for column in zip(*cost)]
        rows, cols = cols, rows

    u = [0.0] * (rows + 1)
    v = [0.0] * (cols + 1)
    p = [0] * (cols + 1)
    way = [0] * (cols + 1)
    for i in range(1, rows + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (cols + 1)
        used = [False] * (cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, cols + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment = [(p[j] - 1, j - 1) for j in range(1, cols + 1) if p[j] > 0]
    if transposed:
        return sorted((col, row) for row, col in assignment)
    return sorted(assignment)


def _minimum_cost_assignment(cost: list[list[float]]) -> list[tuple[int, int]]:
    """Return an exact minimum-cost assignment with rectangular support."""
    if not cost or not cost[0]:
        return []
    matrix = np.asarray(cost, dtype=float)
    if matrix.ndim != 2 or any(len(row) != matrix.shape[1] for row in cost):
        raise ValueError("assignment cost must be a rectangular matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("assignment costs must be finite")
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:
        return _minimum_cost_assignment_scalar(cost)
    rows, columns = linear_sum_assignment(matrix)
    return sorted((int(row), int(column)) for row, column in zip(rows, columns))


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
        self._next_track_id = 1
        self._total_created = 0
        self._total_deleted = 0
        self._dropped_measurements = 0

    @property
    def tracked_target_count(self) -> int:
        return len(self._tracks)

    def last_tracks(self) -> list[dict]:
        return [dict(track) for track in self._last_delivered]

    def metrics(self) -> dict[str, int]:
        """Bounded lifecycle counters, not identity or accuracy claims."""
        return {
            "active_tracks": len(self._tracks),
            "total_created": self._total_created,
            "total_deleted": self._total_deleted,
            "dropped_measurements": self._dropped_measurements,
        }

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

    def _track_output(self, track_id: str, state: dict, *, coasted: bool) -> dict:
        tracker = state["tracker"]
        return {
            "detected": not coasted,
            "source": "RADAR",
            "id": track_id,
            "type": state["type"],
            "threat_level": state["threat_level"],
            "position_estimate": tracker.pos,
            "velocity": tracker.vel,
            "acceleration": tracker.acc,
            "position_variance_m2": tracker.position_variance_m2,
            "confidence": min(1.0, state["hits"] / 15.0),
            "locked": state["locked"],
            "coasted": coasted,
            # Coasting reuses the last real measurement, never a fresh timestamp.
            "measurement_time_s": state["previous_time_s"],
        }

    def _associate(self, measurements: list[dict]) -> tuple[dict[int, str], set[str]]:
        """Globally optimal gated assignment with covariance-aware cost.

        Log innovation variance penalizes uncertain tracks, preventing a wide
        gate from stealing a measurement from a more confident track.
        """
        track_ids = sorted(self._tracks)
        ungated = 1e12
        if not track_ids or not measurements:
            return {}, set()
        track_positions = np.asarray([
            self._tracks[track_id]["tracker"].pos for track_id in track_ids
        ])
        variances = np.asarray([
            self._tracks[track_id]["tracker"].position_variance_m2
            for track_id in track_ids
        ])
        measurement_positions = np.asarray([
            measurement["position"] for measurement in measurements
        ])
        distances = np.linalg.norm(
            measurement_positions[:, np.newaxis, :] - track_positions[np.newaxis, :, :],
            axis=2,
        )
        gates = np.maximum(1.0, 4.0 * np.sqrt(variances))
        innovation_variances = np.maximum(variances + self._noise_std**2, 1e-12)
        gated = np.isfinite(distances) & (distances <= gates[np.newaxis, :])
        cost = np.where(
            gated,
            distances + np.log(innovation_variances)[np.newaxis, :],
            ungated,
        )

        assignments: dict[int, str] = {}
        for index, column in _minimum_cost_assignment(cost.tolist()):
            if cost[index][column] < ungated:
                assignments[index] = track_ids[column]
        return assignments, set(assignments.values())

    def scan_many(self, targets: list[dict]) -> list[dict]:
        """Measure one target set and associate detections without truth IDs.

        Each target requires ``id`` and ``position`` for validation and external
        scoring. The ID is deliberately not used for track association. Target
        velocity and acceleration are never read.
        """
        if len(targets) > _MAX_TARGETS:
            raise ValueError(f"a scan is bounded to {_MAX_TARGETS} targets")
        ids = [target.get("id") for target in targets]
        if len(ids) != len(set(ids)) or any(not isinstance(i, str) or not i for i in ids):
            raise ValueError("target ids must be unique non-empty strings")

        self._scan_calls += 1
        measurements: list[dict] = []
        for target in targets:
            position = np.asarray(target["position"], dtype=float)
            if position.shape != (3,) or not np.all(np.isfinite(position)):
                raise ValueError(f"target {target['id']} position must be finite ENU xyz")
            in_beam, range_m, _, _ = self._physics._in_beam(position)
            rcs = max(float(target.get("rcs", 0.05)), 1e-4)
            detected = bool(
                in_beam
                and self._rng.random() <= self._physics._detection_model.p_detect(range_m, rcs)
            )
            if detected:
                measurements.append({
                    "position": position + self._rng.normal(0.0, self._noise_std, 3),
                    "type": target.get("type", "unknown"),
                    "threat_level": target.get("threat_level", "MEDIUM"),
                })

        if self._false_alarm_probability and self._rng.random() < self._false_alarm_probability:
            angle = self._rng.uniform(0.0, 2.0 * np.pi)
            distance = self._rng.uniform(0.1 * self._physics.max_range, self._physics.max_range)
            measurements.append({
                "position": np.array([
                    float(self._physics.station_pos[0] + distance * np.cos(angle)),
                    float(self._physics.station_pos[1] + distance * np.sin(angle)),
                    float(self._rng.uniform(1.0, 0.25 * self._physics.max_range)),
                ]),
                "type": "false_alarm",
                "threat_level": "LOW",
                "false_alarm": True,
            })

        for state in self._tracks.values():
            if state["tracker"] is not None:
                state["tracker"].step(None)
            state["misses"] += 1

        assignments, _ = self._associate(measurements)
        output: list[dict] = []
        for index, track_id in assignments.items():
            measurement = measurements[index]
            state = self._tracks[track_id]
            tracker = state["tracker"]
            if not state["velocity_seeded"] and state["previous_measurement"] is not None:
                elapsed = max(
                    self._measurement_time_s() - state["previous_time_s"],
                    _DT,
                )
                tracker.x[3:6] = (
                    measurement["position"] - state["previous_measurement"]
                ) / elapsed
                state["velocity_seeded"] = True
            tracker.step(measurement["position"])
            state["previous_measurement"] = measurement["position"]
            state["previous_time_s"] = self._measurement_time_s()
            state["hits"] = min(state["hits"] + 1, 30)
            state["locked"] = state["locked"] or state["hits"] >= 15
            state["misses"] = 0
            state["type"] = measurement["type"]
            state["threat_level"] = measurement["threat_level"]
            output.append(self._track_output(track_id, state, coasted=False))

        expired = []
        for track_id, state in self._tracks.items():
            if track_id in assignments.values():
                continue
            if state["misses"] > _MAX_COAST_MISSES:
                expired.append(track_id)
            elif state["locked"]:
                output.append(self._track_output(track_id, state, coasted=True))
        for track_id in expired:
            del self._tracks[track_id]
            self._total_deleted += 1

        for index, measurement in enumerate(measurements):
            if index in assignments:
                continue
            if len(self._tracks) >= _MAX_TARGETS:
                self._dropped_measurements += 1
                continue
            track_id = f"track-{self._next_track_id}"
            self._next_track_id += 1
            self._tracks[track_id] = {
                "tracker": self._new_tracker(measurement["position"]),
                "hits": 1,
                "locked": False,
                "misses": 0,
                "previous_measurement": measurement["position"],
                "previous_time_s": self._measurement_time_s(),
                "velocity_seeded": False,
                "type": measurement["type"],
                "threat_level": measurement["threat_level"],
            }
            self._total_created += 1
            output.append(self._track_output(track_id, self._tracks[track_id], coasted=False))

        self._latency_queue.append(output)
        if len(self._latency_queue) <= self._latency_steps:
            self._last_delivered = []
            return []
        delivered = self._latency_queue.popleft()
        self._last_delivered = [dict(track) for track in delivered]
        return [dict(track) for track in delivered]
