"""
Pulse-Doppler ground radar with a constant-acceleration Kalman tracker.

BEFORE: Omniscient sensor at dome centre; velocity = raw finite-difference of
        noisy position (noise_std 0.3 m -> velocity spikes of 100s m/s).

AFTER:  Physical station on south dome perimeter (0, -10, 3) — 3 m mast.
        Coverage: 360 deg azimuth, 0-60 deg elevation (anti-drone cone).
        Clutter fence: rejects returns with radial velocity < 0.5 m/s.
        9-state Kalman filter ([position, velocity, acceleration]) stabilises
        the complete motion estimate used by APN guidance. Delayed tracks are
        timestamped and projected to the current sensor time before reuse.
"""

import math
import time
from collections import deque
import numpy as np

def _linear_sum_assignment_fallback(cost_matrix):
    """Exact rectangular minimum-cost assignment without SciPy (Kuhn-Munkres).

    Equivalent semantics to ``scipy.optimize.linear_sum_assignment``:
    - O(rows^2 * cols) augmenting-path Hungarian algorithm (transpose handled for wide/tall).
    - Returns (row_ind, col_ind) int64 arrays with row_ind sorted ascending.
    - Raises ValueError on non-2D or non-finite cost matrices (SciPy contract).
    """
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if cost.ndim != 2:
        raise ValueError("cost matrix must be two-dimensional")
    if not np.all(np.isfinite(cost)):
        raise ValueError("cost matrix must be finite")
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    transposed = n_rows > n_cols
    m = cost.T if transposed else cost
    n = m.shape[0]  # n <= m guaranteed
    rows_list = [[float(x) for x in m[i]] for i in range(n)]
    m_cols = m.shape[1]
    u = [0.0] * (n + 1)
    v = [0.0] * (m_cols + 1)
    p = [0] * (m_cols + 1)
    way = [0] * (m_cols + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (m_cols + 1)
        used = [False] * (m_cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            row = rows_list[i0 - 1]
            ui = u[i0]
            delta = float("inf")
            j1 = 0
            for j in range(1, m_cols + 1):
                if not used[j]:
                    cur = row[j - 1] - ui - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

    pairs = []
    for j in range(1, m_cols + 1):
        if p[j] != 0:
            a_row, b_col = p[j] - 1, j - 1
            pairs.append((b_col, a_row) if transposed else (a_row, b_col))
    pairs.sort(key=lambda pair: pair[0])
    return (
        np.array([r for r, _ in pairs], dtype=np.int64),
        np.array([c for _, c in pairs], dtype=np.int64),
    )


try:
    from scipy.optimize import linear_sum_assignment as _scipy_linear_sum_assignment
except ImportError:
    _scipy_linear_sum_assignment = None

linear_sum_assignment = (
    _scipy_linear_sum_assignment if _scipy_linear_sum_assignment is not None else _linear_sum_assignment_fallback
)

from sensors.radar_model import RadarDetectionModel

_DT        = 1.0 / 240.0   # physics timestep
_PROC_NOISE = 5.0           # continuous white-jerk spectral density, tunes Q
_ACC_ALPHA  = 0.08          # retained API setting for scenario compatibility


class KalmanTracker:
    """
    9-state constant-acceleration Kalman filter.
    State      : [x, y, z, vx, vy, vz, ax, ay, az]
    Measurement: [x, y, z]  (noisy radar position return)

    Process noise follows the discrete white-jerk model. This preserves the
    cross-covariance between position, velocity, and acceleration that a
    diagonal approximation loses, and allows a genuine predict-only coast.
    """

    def __init__(
        self,
        pos0: np.ndarray,
        meas_std: float,
        dt: float = _DT,
        process_noise: float = _PROC_NOISE,
        acceleration_alpha: float = _ACC_ALPHA,
    ):
        self.dt = dt
        self.x = np.array(
            [*pos0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=float,
        )
        self.P = np.diag(
            [meas_std**2] * 3
            + [100.0] * 3
            + [64.0] * 3
        )

        self.F = np.eye(9)
        self.F[0:3, 3:6] = np.eye(3) * dt
        self.F[0:3, 6:9] = np.eye(3) * (0.5 * dt**2)
        self.F[3:6, 6:9] = np.eye(3) * dt

        self.H = np.zeros((3, 9))
        self.H[:, 0:3] = np.eye(3)

        q = float(process_noise)
        self.Q = np.zeros((9, 9))
        white_jerk = q * np.asarray([
            [dt**5 / 20.0, dt**4 / 8.0, dt**3 / 6.0],
            [dt**4 / 8.0, dt**3 / 3.0, dt**2 / 2.0],
            [dt**3 / 6.0, dt**2 / 2.0, dt],
        ])
        for axis in range(3):
            indices = [axis, axis + 3, axis + 6]
            self.Q[np.ix_(indices, indices)] = white_jerk
        self.R = np.eye(3) * (meas_std**2)
        self._acceleration_alpha = float(acceleration_alpha)
        self._F_axis = np.array([
            [1.0, dt, 0.5 * dt**2],
            [0.0, 1.0, dt],
            [0.0, 0.0, 1.0],
        ])
        self._Q_axis = white_jerk
        self._R_diag = np.diag(self.R).copy()

    def step(self, meas: np.ndarray | None):
        """Advance one filter interval, optionally applying a measurement."""
        self.x = self.F @ self.x
        self._P_axes = (
            np.einsum("ij,ajk,lk->ail", self._F_axis, self._P_axes, self._F_axis)
            + self._Q_axis[None]
        )
        if meas is None:
            return

        meas = np.asarray(meas, dtype=float)
        # The three motion axes are independent, so use one 3x3 covariance
        # per axis rather than repeating the equivalent full 9x9 update.
        innovation = meas - self.x[:3]
        innovation_variance = self._P_axes[:, 0, 0] + self._R_diag
        gain = self._P_axes[:, :, 0] / innovation_variance[:, None]
        self.x += (gain.T * innovation[None, :]).reshape(9)
        # Joseph form remains symmetric and positive semi-definite under
        # long runs and very low measurement noise.
        residual_projection = np.eye(3)[None] - gain[:, :, None] * np.array([1.0, 0.0, 0.0])
        self._P_axes = (
            np.einsum("aij,ajk,alk->ail", residual_projection, self._P_axes, residual_projection)
            + self._R_diag[:, None, None] * gain[:, :, None] * gain[:, None, :]
        )
        self._P_axes = 0.5 * (self._P_axes + self._P_axes.transpose(0, 2, 1))

    @property
    def P(self):
        """Full 9x9 covariance, reconstructed only when requested."""
        covariance = np.zeros((9, 9))
        for axis in range(3):
            indices = [axis, axis + 3, axis + 6]
            covariance[np.ix_(indices, indices)] = self._P_axes[axis]
        return covariance

    @P.setter
    def P(self, covariance):
        covariance = np.asarray(covariance, dtype=float)
        if covariance.shape != (9, 9):
            raise ValueError("covariance must be a 9x9 matrix")
        if not np.all(np.isfinite(covariance)):
            raise ValueError("covariance must contain only finite values")
        off_axis = covariance.copy()
        for axis in range(3):
            indices = [axis, axis + 3, axis + 6]
            off_axis[np.ix_(indices, indices)] = 0.0
        if not np.allclose(off_axis, 0.0, rtol=0.0, atol=1e-12):
            raise ValueError(
                "covariance cross-axis correlations are incompatible with the independent-axis model"
            )
        self._P_axes = np.zeros((3, 3, 3))
        for axis in range(3):
            indices = [axis, axis + 3, axis + 6]
            self._P_axes[axis] = covariance[np.ix_(indices, indices)]

    @property
    def pos(self) -> tuple: return tuple(self.x[:3])
    @property
    def vel(self) -> tuple: return tuple(self.x[3:6])
    @property
    def acc(self) -> tuple: return tuple(self.x[6:9])
    @property
    def position_variance_m2(self) -> float:
        return float(np.mean(self._P_axes[:, 0, 0]))


class RadarNode:
    """
    Pulse-Doppler radar.

    Parameters
    ----------
    station_pos    : antenna (x,y,z) — default south perimeter 3 m mast
    protected_center : dome centre (reference for bearing prints)
    max_range      : instrumented range (m)
    elev_max_deg   : upper elevation limit  (60 deg anti-drone cone)
    min_vel        : clutter fence — min detectable radial velocity (m/s)
    noise_std      : 1-sigma position measurement noise (m)
    """

    def __init__(
        self,
        station_pos      = (0.0, -10.0, 3.0),
        protected_center = (0.0,   0.0, 0.0),
        max_range: float   = 25.0,
        elev_max_deg: float = 60.0,
        min_vel: float     = 0.5,
        noise_std: float   = 0.15,
        process_noise: float = _PROC_NOISE,
        acceleration_alpha: float = _ACC_ALPHA,
        dwell_steps: int = 1,
        latency_steps: int = 0,
        false_alarm_probability: float = 0.0,
        seed: int | None = None,
        detection_model=None,
        time_step: float = _DT,
    ):
        if time_step <= 0.0:
            raise ValueError("radar time_step must be positive")
        self._dt = float(time_step)
        self.station_pos      = np.array(station_pos,      dtype=float)
        self.protected_center = np.array(protected_center, dtype=float)
        self.max_range        = max_range
        self._elev_max        = math.radians(elev_max_deg)
        self._min_vel         = min_vel
        self._noise_std       = noise_std
        self._process_noise = float(process_noise)
        self._acceleration_alpha = float(acceleration_alpha)
        self._dwell_steps = int(dwell_steps)
        self._latency_steps = int(latency_steps)
        self._false_alarm_probability = float(false_alarm_probability)
        if self._dwell_steps <= 0 or self._latency_steps < 0:
            raise ValueError("radar dwell_steps must be positive and latency non-negative")
        if not 0.0 <= self._false_alarm_probability <= 1.0:
            raise ValueError("false_alarm_probability must be in [0, 1]")
        # Detection physics. Defaults to the radar range equation plus
        # Shnidman's P_d, which couples P_d to P_fa through the detection
        # threshold. The curve this replaced was piecewise-linear in
        # range/max_range with no radar equation behind it, and let P_d and
        # P_fa be set independently - physically impossible.
        self._detection_model = detection_model or RadarDetectionModel(
            max_range_m=self.max_range,
        )
        self._rng = np.random.default_rng(seed)
        self._scan_calls = 0
        self._latency_queue = deque()
        self._held_result = {"detected": False, "seq": 0}
        self._last_delivered_track: dict | None = None

        self._tracker: KalmanTracker | None = None
        self._hits       = 0
        self._seq        = 0
        self._first      = True
        self._locked     = False   # True once track is confirmed — skips probabilistic gate
        self._miss_count = 0       # consecutive misses while locked
        self.last_detection_time: float | None = None
        self._track_history: list = []   # list of (x,y,z) detected positions

    # ------------------------------------------------------------------
    def _in_beam(self, t: np.ndarray) -> tuple[bool, float, float, float]:
        """Return (in_beam, range_m, elevation_rad, bearing_deg)."""
        delta = t - self.station_pos
        rng   = float(np.linalg.norm(delta))
        if delta.shape != (3,) or not np.all(np.isfinite(delta)):
            return False, rng, 0.0, 0.0
        if rng < 0.1 or rng > self.max_range:
            return False, rng, 0.0, 0.0

        horiz   = math.sqrt(delta[0]**2 + delta[1]**2)
        elev    = math.atan2(delta[2], horiz)
        bearing = math.degrees(math.atan2(delta[1], delta[0])) % 360.0

        if elev < 0.0 or elev > self._elev_max:
            return False, rng, elev, bearing   # outside elevation cone

        if t[2] < 0.5:                         # ground-hugging blind spot
            return False, rng, elev, bearing

        return True, rng, elev, bearing

    def _doppler_ok(self, t: np.ndarray) -> bool:
        """Radial velocity must clear the clutter fence.
        Skip gate for first 8 hits so Kalman velocity estimate can converge."""
        if self._tracker is None or self._hits < 8:
            return True
        vel = np.array(self._tracker.vel)
        u   = (t - self.station_pos)
        u  /= (np.linalg.norm(u) + 1e-9)
        return abs(float(np.dot(vel, u))) >= self._min_vel

    def get_last_track(self) -> dict | None:
        """Return a delivered track projected to the current radar clock."""
        if self._last_delivered_track is None:
            return None
        track = dict(self._last_delivered_track)
        measurement_time = float(track.get(
            "measurement_time_s",
            self._scan_calls * self._dt,
        ))
        current_time = self._scan_calls * self._dt
        age = max(0.0, current_time - measurement_time)
        position = np.asarray(track["position_estimate"], dtype=float)
        velocity = np.asarray(
            track.get("velocity", (0.0, 0.0, 0.0)),
            dtype=float,
        )
        acceleration = np.asarray(
            track.get("acceleration", (0.0, 0.0, 0.0)),
            dtype=float,
        )
        position = position + velocity * age + 0.5 * acceleration * age**2
        velocity = velocity + acceleration * age
        track["position_estimate"] = tuple(position)
        track["velocity"] = tuple(velocity)
        track["track_age_s"] = age
        track["projected_to_time_s"] = current_time
        if "position_variance_m2" in track:
            track["position_variance_m2"] = float(
                track["position_variance_m2"]
                + self._process_noise * age**2
            )
        track["coasted"] = True
        return track

    def reset_latency(self):
        """Discard delayed outputs when radar availability changes."""
        self._latency_queue.clear()
        self._held_result = {"detected": False, "seq": self._seq}
        self._last_delivered_track = None

    def _link_margin_db(self, range_m: float, target_rcs: float) -> float:
        """Relative radar link margin: 0 dB at max range for reference RCS."""
        rcs_term = 10.0 * math.log10(max(target_rcs, 1e-4) / 0.05)
        range_term = 40.0 * math.log10(
            self.max_range / max(float(range_m), 1.0)
        )
        return rcs_term + range_term

    def _measurement_time_s(self) -> float:
        """Simulation epoch of the state sampled by the current scan call."""
        return max(0.0, (self._scan_calls - 1) * self._dt)

    # ------------------------------------------------------------------
    def scan(self, true_pos: tuple, target_rcs: float = 0.05) -> dict:
        """Apply dwell, false-alarm, and latency behavior around one radar frame."""
        self._scan_calls += 1
        if (self._scan_calls - 1) % self._dwell_steps:
            held = dict(self._held_result)
            held["held_for_dwell"] = True
            return held
        result = self._scan_now(true_pos, target_rcs)
        if (
            not result.get("detected")
            and self._rng.random() < self._false_alarm_probability
        ):
            bearing = self._rng.uniform(0.0, 2.0 * math.pi)
            distance = self._rng.uniform(0.1 * self.max_range, self.max_range)
            altitude = self._rng.uniform(1.0, 0.25 * self.max_range)
            position = (
                float(self.station_pos[0] + distance * math.cos(bearing)),
                float(self.station_pos[1] + distance * math.sin(bearing)),
                float(self.station_pos[2] + altitude),
            )
            result = {
                "detected": True,
                "false_alarm": True,
                "seq": result["seq"],
                "position_estimate": position,
                "velocity": (0.0, 0.0, 0.0),
                "acceleration": (0.0, 0.0, 0.0),
                "confidence": 0.05,
                "measurement_time_s": self._measurement_time_s(),
                "position_variance_m2": max(self._noise_std**2, 25.0),
            }
        self._latency_queue.append(result)
        if len(self._latency_queue) <= self._latency_steps:
            delayed = {"detected": False, "seq": result["seq"], "latency_pending": True}
        else:
            delayed = self._latency_queue.popleft()
        delayed = dict(delayed)
        delayed["latency_steps"] = self._latency_steps
        self._held_result = delayed
        if delayed.get("detected"):
            self._last_delivered_track = dict(delayed)
        return delayed

    def _scan_now(self, true_pos: tuple, target_rcs: float = 0.05) -> dict:
        """Run one radar frame using range/RCS-driven detection physics.

        ``target_rcs`` is radar cross-section in m². Detection probability is
        computed from SNR, false-alarm probability, pulse integration, and the
        configured Swerling model; it is not a square-root RCS approximation.

        SEARCHING mode uses probabilistic acquisition and a Doppler gate.
        LOCKED mode updates the Kalman filter every in-beam frame and loses
        lock after 30 consecutive beam misses.
        """
        self._seq += 1
        t = np.array(true_pos, dtype=float)
        if not math.isfinite(target_rcs) or target_rcs <= 0.0:
            return {"detected": False, "seq": self._seq}

        in_beam, rng, elev, bearing_deg = self._in_beam(t)

        # ── LOCKED track — just update Kalman, no probability roll ──────
        if self._locked:
            if not in_beam:
                self._miss_count += 1
                if self._miss_count > 30:         # lost track
                    self._locked     = False
                    self._hits       = 0
                    self._miss_count = 0
                    print("RADAR: Track lost")
                # Return coasted prediction while beam is blocked
                if self._tracker:
                    self._tracker.step(None)
                return {"detected": False, "seq": self._seq}

            self._miss_count = 0
            meas = t + self._rng.normal(0.0, self._noise_std, 3)
            self._tracker.step(meas)
            self.last_detection_time = time.time()
            self._track_history.append(self._tracker.pos)
            if len(self._track_history) > 200:
                self._track_history.pop(0)
            link_margin = self._link_margin_db(rng, target_rcs)
            return {
                "detected"          : True,
                "seq"               : self._seq,
                "range"             : rng,
                "bearing_deg"       : bearing_deg,
                "elevation_deg"     : math.degrees(elev),
                "snr"               : float(link_margin),
                "link_margin_db"    : float(link_margin),
                "locked"            : True,
                "position_estimate" : self._tracker.pos,
                "velocity"          : self._tracker.vel,
                "acceleration"      : self._tracker.acc,
                "measurement_time_s": self._measurement_time_s(),
                "position_variance_m2": self._tracker.position_variance_m2,
            }

        # ── SEARCHING mode — probabilistic acquisition ───────────────────
        if not in_beam:
            self._hits = max(0, self._hits - 2)
            if self._tracker:
                self._tracker.step(None)
            return {"detected": False, "seq": self._seq}

        p_det = self._detection_model.p_detect(rng, max(target_rcs, 1e-4))

        if self._rng.random() > p_det:
            self._hits = max(0, self._hits - 1)
            if self._tracker:
                self._tracker.step(None)
            return {"detected": False, "seq": self._seq}

        if not self._doppler_ok(t):
            if self._tracker:
                self._tracker.step(None)
            return {"detected": False, "seq": self._seq, "clutter_rejected": True}

        meas = t + self._rng.normal(0.0, self._noise_std, 3)

        if self._tracker is None:
            self._tracker = KalmanTracker(
                meas,
                self._noise_std,
                dt=self._dt * self._dwell_steps,
                process_noise=self._process_noise,
                acceleration_alpha=self._acceleration_alpha,
            )
            if self._first:
                print(f"RADAR: Track acquired — range {rng:.1f} m  "
                      f"bearing {bearing_deg:.1f} deg  elev {math.degrees(elev):.1f} deg")
                self._first = False
        else:
            self._tracker.step(meas)

        self._hits = min(self._hits + 1, 30)
        self.last_detection_time = time.time()
        self._track_history.append(self._tracker.pos)
        if len(self._track_history) > 200:
            self._track_history.pop(0)

        # Promote to locked track once confidence is high
        if self._hits >= 15 and not self._locked:
            self._locked = True
            print("RADAR: Track LOCKED")

        link_margin = self._link_margin_db(rng, target_rcs)

        return {
            "detected"          : True,
            "seq"               : self._seq,
            "range"             : rng,
            "bearing_deg"       : bearing_deg,
            "elevation_deg"     : math.degrees(elev),
            "snr"               : float(link_margin),
            "link_margin_db"    : float(link_margin),
            "position_estimate" : self._tracker.pos,
            "velocity"          : self._tracker.vel,
            "acceleration"      : self._tracker.acc,
            "measurement_time_s": self._measurement_time_s(),
            "position_variance_m2": self._tracker.position_variance_m2,
        }

    def get_track_history(self) -> list:
        """Return list of (x,y,z) detected positions in detection order."""
        return list(self._track_history)

    def track_confidence(self) -> float:
        return min(1.0, self._hits / 15.0)


class MultiTargetRadar:
    """Measurement channels plus deterministic multi-target track association.

    ``RadarNode`` remains the single-target API used by the original engagement.
    This wrapper gives each physical return its own detection channel, then
    associates the *noisy estimates* with local tracks by predicted position.
    Scenario target IDs are used only to select a measurement channel and are
    never exposed to the coordinator. Returned ``track-*`` IDs are sensor-local.
    """

    def __init__(
        self,
        *,
        association_gate_m: float = 20.0,
        max_coast_s: float = 1.0,
        dt: float = _DT,
        **radar_kwargs,
    ):
        if association_gate_m <= 0.0 or max_coast_s < 0.0 or dt <= 0.0:
            raise ValueError("association gate, coast time, and dt must be valid")
        self.association_gate_m = float(association_gate_m)
        self.max_coast_s = float(max_coast_s)
        self.dt = float(dt)
        self._radar_kwargs = dict(radar_kwargs)
        self._seed = self._radar_kwargs.pop("seed", None)
        self._channels: dict[str, RadarNode] = {}
        self._tracks: dict[str, dict] = {}
        self._last_update: dict[str, float] = {}
        self._next_track = 1
        self._time_s = 0.0

    def _channel(self, target_id: str) -> RadarNode:
        channel = self._channels.get(target_id)
        if channel is None:
            options = dict(self._radar_kwargs)
            options["time_step"] = self.dt
            if self._seed is not None:
                options["seed"] = int(self._seed) + len(self._channels)
            channel = RadarNode(**options)
            self._channels[target_id] = channel
        return channel

    @staticmethod
    def _project(track: dict, timestamp_s: float) -> dict:
        projected = dict(track)
        previous_time = float(track.get("projected_to_time_s", timestamp_s))
        age = max(0.0, float(timestamp_s) - previous_time)
        position = np.asarray(track["position_estimate"], dtype=float)
        velocity = np.asarray(track.get("velocity", (0.0, 0.0, 0.0)), dtype=float)
        acceleration = np.asarray(
            track.get("acceleration", (0.0, 0.0, 0.0)), dtype=float
        )
        projected["position_estimate"] = tuple(
            position + velocity * age + 0.5 * acceleration * age**2
        )
        projected["velocity"] = tuple(velocity + acceleration * age)
        projected["track_age_s"] = float(track.get("track_age_s", 0.0)) + age
        projected["previous_time_s"] = float(track.get("measurement_time_s", previous_time))
        projected["projected_to_time_s"] = float(timestamp_s)
        return projected

    @staticmethod
    def _public(track: dict) -> dict:
        public = dict(track)
        public["detected"] = not public.get("coasted", False)
        public["position_estimate"] = tuple(
            float(v) for v in public["position_estimate"]
        )
        public["velocity"] = tuple(float(v) for v in public["velocity"])
        public["acceleration"] = tuple(
            float(v) for v in public.get("acceleration", (0.0, 0.0, 0.0))
        )
        return public

    @staticmethod
    def _greedy_assignment(distances, track_ids, gate):
        """Original deterministic nearest-neighbor assignment fallback."""
        candidates = []
        for detection_index, row in enumerate(distances):
            for track_index, distance in enumerate(row):
                candidates.append((float(distance), detection_index, track_ids[track_index]))
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))

        matched_detections = set()
        matched_tracks = set()
        associations = []
        for distance, detection_index, track_id in candidates:
            if not np.isfinite(distance) or distance > gate:
                continue
            if detection_index in matched_detections or track_id in matched_tracks:
                continue
            matched_detections.add(detection_index)
            matched_tracks.add(track_id)
            associations.append((detection_index, track_id))
        return associations

    @staticmethod
    def _optimal_assignment(distances, track_ids, gate):
        """Minimum-cost one-to-one assignment, accepting only gated pairs."""
        valid = np.isfinite(distances) & (distances <= gate)
        # Every valid pair costs less than every rejected pair, so the solver
        # maximizes accepted matches before minimizing their total distance.
        rejected_cost = max(float(gate), 1.0) * 1e6
        rows, columns = linear_sum_assignment(np.where(valid, distances, rejected_cost))
        return [
            (int(row), track_ids[int(column)])
            for row, column in zip(rows, columns)
            if valid[row, column]
        ]

    def _associate(self, detections, previous, now):
        if not detections or not previous:
            return [], set(), set()
        track_ids = list(previous)
        measured = np.asarray([
            detection["position_estimate"] for detection in detections
        ], dtype=float)
        predicted = np.asarray([
            self._project(track, now)["position_estimate"]
            for track in previous.values()
        ], dtype=float)
        distances = np.linalg.norm(
            measured[:, np.newaxis, :] - predicted[np.newaxis, :, :], axis=2
        )
        # Optimal assignment is always available (SciPy or exact built-in fallback).
        associations = self._optimal_assignment(distances, track_ids, self.association_gate_m)
        matched_detections = {index for index, _ in associations}
        matched_tracks = {track_id for _, track_id in associations}
        return associations, matched_detections, matched_tracks

    def scan_many(self, targets: list[dict], timestamp_s: float | None = None) -> list[dict]:
        """Return associated measurements, never scenario ground-truth state.

        Each target mapping needs ``id`` and ``position``; ``rcs``, ``type``,
        and ``threat_level`` are optional measurement metadata. Association is
        always globally optimal (SciPy or exact built-in Hungarian fallback),
        with one measurement per track and one track per measurement.
        """
        if timestamp_s is None:
            self._time_s += self.dt
        else:
            timestamp_s = float(timestamp_s)
            if not math.isfinite(timestamp_s) or timestamp_s < 0.0:
                raise ValueError("timestamp_s must be finite and non-negative")
            if timestamp_s < self._time_s:
                raise ValueError("timestamp_s must not move backwards")
            self._time_s = timestamp_s
        now = self._time_s
        detections = []
        for target in targets:
            position = np.asarray(target["position"], dtype=float)
            if position.shape != (3,) or not np.all(np.isfinite(position)):
                raise ValueError("target position must contain three finite values")
            rcs = float(target.get("rcs", 0.05))
            if not math.isfinite(rcs) or rcs <= 0.0:
                raise ValueError("target rcs must be finite and positive")
            channel = self._channel(str(target["id"]))
            result = channel.scan(tuple(position), target_rcs=rcs)
            # A held dwell frame repeats an earlier observation, not a new
            # measurement. Let the associated track coast instead of stamping
            # it with the current time and applying a duplicate update.
            if result.get("held_for_dwell") or not result.get("detected"):
                continue
            result = dict(result)
            latency_s = channel._latency_steps * self.dt
            result["measurement_time_s"] = now - latency_s
            result["track_age_s"] = latency_s
            result["projected_to_time_s"] = now
            result.setdefault("confidence", channel.track_confidence())
            result["type"] = target.get("type", "unknown")
            result["threat_level"] = target.get("threat_level", "MEDIUM")
            detections.append(result)

        previous = self._tracks
        associations, matched_detections, matched_tracks = self._associate(
            detections, previous, now
        )

        updated: dict[str, dict] = {}
        last_update: dict[str, float] = {}
        for track_id, track in previous.items():
            if track_id in matched_tracks:
                continue
            coasted = self._project(track, now)
            if now - self._last_update[track_id] <= self.max_coast_s:
                coasted["coasted"] = True
                # Time-scaled decay: 0.95 per nominal self.dt regardless of how
                # often scan_many() is called with explicit timestamps.
                prev_time = float(track.get("projected_to_time_s", now))
                elapsed_s = max(0.0, now - prev_time)
                decay = math.exp(math.log(0.95) * (elapsed_s / self.dt))
                base_conf = float(track.get("confidence", 0.5))
                if not math.isfinite(base_conf):
                    base_conf = 0.0
                coasted["confidence"] = max(0.0, min(1.0, base_conf * decay))
                updated[track_id] = coasted
                last_update[track_id] = self._last_update[track_id]

        for detection_index, track_id in associations:
            track = dict(detections[detection_index])
            track["id"] = track_id
            track["coasted"] = False
            updated[track_id] = track
            last_update[track_id] = now

        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detections:
                continue
            track_id = f"track-{self._next_track:03d}"
            self._next_track += 1
            track = dict(detection)
            track["id"] = track_id
            track["coasted"] = False
            updated[track_id] = track
            last_update[track_id] = now

        self._tracks = updated
        self._last_update = last_update
        return [self._public(updated[track_id]) for track_id in sorted(updated)]
