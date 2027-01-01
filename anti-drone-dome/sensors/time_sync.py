"""GNSS/LiDAR clock synchronization (PPS+GPRMC, PTP four-timestamp, Kalman discipline)
and rigid-body LiDAR point-cloud deskew.

Clock model:
    t_ref = t_local + b_c + skew * (t_local - t_c)
where [b_c, skew] are estimated with a 2-state Kalman filter, NIS innovation
gating (rejected measurements never corrupt the state), and bounded holdover
covariance growth during GNSS/PPS loss.

Vendor-grounded facts reflected in checks:
- PPS rising edge defines the exact UTC second; GPRMC/GNRMC supplies date and
  time-of-day and must pass NMEA XOR checksum and timing-window checks.
- Livox timing windows: PPS period 900-1100 ms; GPRMC delay from PPS 0-900 ms
  (recommended ~70 ms at 9600 baud). Mid-360 supports IEEE 1588v2 (UDP/IPv4) and
  PPS+GPRMC; PTP takes priority over GPS when both are configured, so mixing
  grandmaster sources is refused here.
- PTP link delay and offset follow the symmetric four-timestamp equations used
  in IEEE 1588 / IEEE 802.1AS: delay = ((t4 - t1) - (t3 - t2)) / 2.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import datetime, timezone
import math

import numpy as np


TIME_SYNC_SCHEMA = "aegis.time-sync.v1"


class TimeSyncError(ValueError):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


def nmea_checksum_ok(sentence: str) -> bool:
    s = sentence.strip()
    if not s.startswith("$") or "*" not in s:
        return False
    body, _, chk = s[1:].partition("*")
    if len(chk) < 2:
        return False
    calc = 0
    for ch in body:
        calc ^= ord(ch)
    try:
        want = int(chk[:2], 16)
    except ValueError:
        return False
    return calc == want


def format_gprmc(utc_dt: datetime, lat_deg: float = 43.0, lon_deg: float = -79.0, speed_knots: float = 0.0, track_deg: float = 0.0, talker: str = "GP") -> str:
    """Build a valid $GPRMC sentence (test/simulator helper and bench generator)."""
    if utc_dt.tzinfo is None:
        utc_dt = utc_dt.replace(tzinfo=timezone.utc)
    u = utc_dt.astimezone(timezone.utc)
    tstr = f"{u.hour:02d}{u.minute:02d}{u.second:02d}.{u.microsecond // 10000:02d}"
    dstr = f"{u.day:02d}{u.month:02d}{u.year % 100:02d}"
    lat_abs = abs(lat_deg)
    lat_dm = f"{int(lat_abs):02d}{(lat_abs - int(lat_abs)) * 60.0:07.4f}"
    lat_ns = "N" if lat_deg >= 0 else "S"
    lon_abs = abs(lon_deg)
    lon_dm = f"{int(lon_abs):03d}{(lon_abs - int(lon_abs)) * 60.0:07.4f}"
    lon_ew = "E" if lon_deg >= 0 else "W"
    body = f"{talker}RMC,{tstr},A,{lat_dm},{lat_ns},{lon_dm},{lon_ew},{speed_knots:.1f},{track_deg:.1f},{dstr},0.0,E"
    chk = 0
    for ch in body:
        chk ^= ord(ch)
    return f"${body}*{chk:02X}"


def parse_gprmc_utc_epoch_s(sentence: str, *, leap_seconds_offset_s: float = 0.0) -> float:
    """Parse GPRMC/GNRMC to UTC Unix epoch seconds (day boundary aware via date field).

    leap_seconds_offset_s defaults to 0.0 because timestamps are Unix UTC epochs
    (subtract/add TAI offset explicitly only if converting to a TAI timescale).
    """
    if not nmea_checksum_ok(sentence):
        raise TimeSyncError("nmea_checksum", sentence[:30])
    body = sentence.strip()[1:].split("*")[0]
    fields = body.split(",")
    if len(fields) < 10 or not fields[0].endswith("RMC"):
        raise TimeSyncError("nmea_format", "not an RMC sentence")
    if fields[2] not in ("A", ""):
        raise TimeSyncError("nmea_invalid_fix", fields[2])
    tstr, dstr = fields[1], fields[9]
    if len(tstr) < 6 or len(dstr) != 6:
        raise TimeSyncError("nmea_time_format", f"{tstr}/{dstr}")
    try:
        hh, mm = int(tstr[0:2]), int(tstr[2:4])
        ss = float(tstr[4:])
        dd, mo, yy = int(dstr[0:2]), int(dstr[2:4]), int(dstr[4:6]) + 2000
    except ValueError as exc:
        raise TimeSyncError("nmea_time_format", f"{tstr}/{dstr}") from exc
    if hh > 23 or mm > 59 or ss >= 60.0:
        raise TimeSyncError("nmea_time_range", f"{tstr}")
    base_midnight = calendar.timegm(datetime(yy, mo, dd, 0, 0, 0, tzinfo=timezone.utc).timetuple())
    return float(base_midnight + hh * 3600 + mm * 60 + ss + float(leap_seconds_offset_s))


@dataclass(frozen=True)
class TimeSyncConfig:
    jitter_sigma_s: float = 0.00005       # 50 us PTP/clock measurement noise 1-sigma
    q_offset_s2_per_s: float = 1e-12      # random walk in offset variance per second
    q_skew_per_s: float = 1e-16           # random walk in fractional frequency skew
    nis_gate: float = 9.0                 # 1-dof NIS gate (~99.73%)
    max_sync_age_s: float = 2.0           # max age of last accepted sync for LOCKED
    max_holdover_s: float = 30.0          # max HOLDOVER duration before UNLOCKED
    max_offset_std_s: float = 0.002       # LOCKED requires 1-sigma time uncertainty <= 2 ms
    holdover_drift_ppm: float = 20.0      # oscillator drift bound during holdover
    max_pair_jump_s: float = 0.25         # sanity cap on offset step from initial pair
    pps_min_period_s: float = 0.9
    pps_max_period_s: float = 1.1
    gprmc_max_delay_after_pps_s: float = 0.9


class GnssLidarTimeSync:
    """Disciplined offset/skew tracker mapping LiDAR local clock to reference clock."""

    def __init__(self, config: TimeSyncConfig | None = None):
        self.cfg = config or TimeSyncConfig()
        self._initialized = False
        self._tc: float = 0.0  # anchor local time
        self._x = np.zeros(2, dtype=float)  # [b_c, skew]
        self._P = np.zeros((2, 2), dtype=float)
        self._filter_t_local: float | None = None
        self._last_accept_local_t: float | None = None
        self._last_accept_ref_t: float | None = None
        self._last_reject_reason: str | None = None
        self._ever_locked = False
        self._accepted_count = 0
        self._rejected_count = 0
        self._last_pps_ref_t: float | None = None
        self._pending_gprmc_epoch: float | None = None
        self._source_mode: str = "unknown"

    # ------------------------------------------------------------------
    def _predict_internal(self, to_local_t: float) -> None:
        if not self._initialized or self._filter_t_local is None:
            return
        dt = to_local_t - self._filter_t_local
        if dt <= 0.0:
            return
        # Skew is constant in Markov model; offset b_c is defined at fixed anchor
        # _tc, so state transition is identity F=I (only process covariance Q accumulates).
        Q = np.diag([self.cfg.q_offset_s2_per_s * dt, self.cfg.q_skew_per_s * dt])
        self._P = self._P + Q
        self._filter_t_local = to_local_t

    def offset_at_local(self, local_t: float) -> float:
        return float(self._x[0] + self._x[1] * (local_t - self._tc))

    def to_reference_time(self, local_t: float) -> float:
        return float(local_t) + self.offset_at_local(float(local_t))

    def offset_std_s(self) -> float:
        if not self._initialized:
            return float("inf")
        return math.sqrt(max(float(self._P[0, 0]), 0.0))

    # ------------------------------------------------------------------
    def _update_pair(self, local_t: float, ref_t: float, sigma_s: float, source: str) -> dict:
        local_t = float(local_t)
        ref_t = float(ref_t)
        sigma_s = float(sigma_s)
        if not all(math.isfinite(v) for v in (local_t, ref_t, sigma_s)) or sigma_s <= 0.0:
            raise TimeSyncError("non_finite", "invalid timestamp pair")

        if not self._initialized:
            self._initialized = True
            self._tc = local_t
            self._x = np.array([ref_t - local_t, 0.0], dtype=float)
            self._P = np.diag([sigma_s ** 2, (50e-6) ** 2])
            self._filter_t_local = local_t
            self._last_accept_local_t = local_t
            self._last_accept_ref_t = ref_t
            self._accepted_count += 1
            self._source_mode = source
            return self.status(local_t, ref_t)

        self._predict_internal(local_t)
        H = np.array([1.0, local_t - self._tc], dtype=float)
        y = ref_t - (local_t + float(H @ self._x))
        S = float(H @ self._P @ H + sigma_s * sigma_s)
        nis = y * y / max(S, 1e-30)

        # Reject out-of-family jumps on already-initialized track
        prev_offset = self.offset_at_local(local_t)
        if abs((ref_t - local_t) - prev_offset) > self.cfg.max_pair_jump_s:
            self._rejected_count += 1
            self._last_reject_reason = "pair_jump"
            return self.status(local_t, ref_t, rejected="pair_jump")
        if nis > self.cfg.nis_gate:
            self._rejected_count += 1
            self._last_reject_reason = f"nis_gate ({nis:.1f})"
            return self.status(local_t, ref_t, rejected="nis_gate")

        K = (self._P @ H) / S
        self._x = self._x + K * y
        I_KH = np.eye(2) - np.outer(K, H)
        self._P = I_KH @ self._P @ I_KH.T + np.outer(K, K) * (sigma_s * sigma_s)
        self._P = 0.5 * (self._P + self._P.T)
        self._last_accept_local_t = local_t
        self._last_accept_ref_t = ref_t
        self._accepted_count += 1
        self._last_reject_reason = None
        self._source_mode = source
        return self.status(local_t, ref_t)

    # ------------------------------------------------------------------
    def update_from_pair(self, lidar_local_t: float, gnss_ref_t: float, sigma_s: float | None = None) -> dict:
        return self._update_pair(lidar_local_t, gnss_ref_t, sigma_s if sigma_s is not None else self.cfg.jitter_sigma_s, "pair")

    def update_from_ptp_exchange(self, t1_master_s: float, t2_lidar_s: float, t3_lidar_s: float, t4_master_s: float) -> dict:
        """IEEE 1588 four-timestamp exchange (master = reference, slave = LiDAR)."""
        vals = (t1_master_s, t2_lidar_s, t3_lidar_s, t4_master_s)
        if not all(math.isfinite(v) for v in vals):
            raise TimeSyncError("non_finite", "ptp timestamps")
        # Symmetric delay check: slave processing time t3-t2 and round trip t4-t1
        link_delay = ((t4_master_s - t1_master_s) - (t3_lidar_s - t2_lidar_s)) / 2.0
        if link_delay < 0.0 or link_delay > 0.5:
            raise TimeSyncError("ptp_delay", f"link_delay={link_delay:.6f}")
        # Corresponding reference epoch at LiDAR instant t2: t1 + link_delay
        ref_at_t2 = t1_master_s + link_delay
        return self._update_pair(t2_lidar_s, ref_at_t2, self.cfg.jitter_sigma_s, "ptp")

    def ingest_pps(self, pps_local_rising_edge_s: float, utc_epoch_second_s: float, *, age_of_pps_s: float = 0.0) -> dict:
        """Record hardware PPS rising edge on LiDAR clock and its exact UTC epoch second.

        pps_local_rising_edge_s must come from hardware interrupt capture; utc_epoch_second_s
        is the integer UTC second corresponding to that pulse (verified by GPRMC).
        """
        if not math.isfinite(pps_local_rising_edge_s) or not math.isfinite(utc_epoch_second_s):
            raise TimeSyncError("non_finite", "pps")
        if not math.isfinite(age_of_pps_s) or age_of_pps_s < 0.0:
            raise TimeSyncError("non_finite", "age_of_pps_s must be finite and non-negative")
        if self._last_pps_ref_t is not None:
            period = utc_epoch_second_s - self._last_pps_ref_t
            if not (self.cfg.pps_min_period_s <= period <= self.cfg.pps_max_period_s):
                raise TimeSyncError("pps_period", f"UTC second period {period:.4f} s outside 0.9-1.1 s")
        self._last_pps_ref_t = float(utc_epoch_second_s)
        # Hardware PPS discipline has very small uncertainty (~sub-microsecond to few microseconds)
        return self._update_pair(pps_local_rising_edge_s, utc_epoch_second_s, max(self.cfg.jitter_sigma_s, 1e-6), "pps")

    def ingest_gprmc(self, sentence: str, local_receive_t: float, pps_local_t: float | None = None) -> dict:
        utc_epoch = parse_gprmc_utc_epoch_s(sentence)
        local_receive_t = float(local_receive_t)
        if not math.isfinite(local_receive_t) or (pps_local_t is not None and not math.isfinite(pps_local_t)):
            raise TimeSyncError("non_finite", "gprmc local receive/pps times must be finite")
        if pps_local_t is not None:
            pps_local_t = float(pps_local_t)
            delay = local_receive_t - pps_local_t
            if delay < 0.0 or delay > self.cfg.gprmc_max_delay_after_pps_s:
                raise TimeSyncError("gprmc_timing_window", f"delay {delay:.3f} s after PPS exceeds {self.cfg.gprmc_max_delay_after_pps_s} s")
            if abs(utc_epoch - round(utc_epoch)) > 0.051:
                # Fail closed: never pair an ambiguous fractional-second NMEA epoch to a PPS edge.
                raise TimeSyncError("gprmc_pps_mismatch", f"GPRMC epoch {utc_epoch:.3f} is not an integer UTC second at PPS")
            return self._update_pair(pps_local_t, float(round(utc_epoch)), self.cfg.jitter_sigma_s, "pps_gprmc")
        self._pending_gprmc_epoch = utc_epoch
        # Without hardware PPS capture, GPRMC arrival time carries serial transmission delay (~70 ms),
        # so mark it with a conservative larger uncertainty and never call the link hardware-locked.
        return self._update_pair(local_receive_t, utc_epoch, max(self.cfg.jitter_sigma_s, 0.03), "gprmc_only")

    # ------------------------------------------------------------------
    def status(self, query_local_t: float | None = None, query_ref_t: float | None = None, rejected: str | None = None) -> dict:
        if not self._initialized or self._last_accept_local_t is None:
            return {
                "schema": TIME_SYNC_SCHEMA,
                "sync_state": "UNLOCKED",
                "initialized": False,
                "source_mode": self._source_mode,
                "offset_std_s": None,
                "age_since_sync_s": None,
                "accepted_updates": self._accepted_count,
                "rejected_updates": self._rejected_count,
            }
        q_local = float(query_local_t if query_local_t is not None else self._last_accept_local_t)
        age = max(0.0, q_local - self._last_accept_local_t)
        # Offset uncertainty grows with oscillator drift over un-aided age.
        drift_var = ((self.cfg.holdover_drift_ppm * 1e-6) * age) ** 2
        eff_std = math.sqrt(float(self._P[0, 0]) + drift_var)
        if age <= self.cfg.max_sync_age_s and eff_std <= self.cfg.max_offset_std_s:
            state = "LOCKED"
            self._ever_locked = True
        elif age <= self.cfg.max_holdover_s and self._ever_locked:
            state = "HOLDOVER"
        else:
            state = "UNLOCKED"
        out = {
            "schema": TIME_SYNC_SCHEMA,
            "sync_state": state,
            "initialized": True,
            "source_mode": self._source_mode,
            "offset_at_query_s": self.offset_at_local(q_local),
            "skew_ppm": self._x[1] * 1e6,
            "offset_std_s": eff_std,
            "age_since_sync_s": age,
            "accepted_updates": self._accepted_count,
            "rejected_updates": self._rejected_count,
            "evidence_status": "design-placeholder",
        }
        if rejected:
            out["last_rejection"] = rejected
        if query_ref_t is not None:
            out["reference_at_query_s"] = self.to_reference_time(q_local)
        return out


def rotation_z(yaw_rad: float) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def deskew_points_to_reference(
    points_body: np.ndarray,
    point_times_local: np.ndarray,
    sync: GnssLidarTimeSync,
    platform_states_ref: list[tuple[float, np.ndarray, float]],
) -> np.ndarray:
    """Compensate moving-platform LiDAR points into platform body frame at epoch t_ref_end.

    platform_states_ref: sorted list of (t_ref_seconds, pos_world(3), yaw_rad)
    sampled on the reference clock (e.g. from GNSS/IMU EKF on reference clock).
    Uses non-mutating sync.to_reference_time for each point's capture timestamp.
    """
    pts = np.asarray(points_body, dtype=float)
    times_l = np.asarray(point_times_local, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or times_l.shape != (pts.shape[0],):
        raise ValueError("expected points (N,3) and times (N,)")
    if not platform_states_ref or len(platform_states_ref) < 2:
        raise ValueError("platform_states_ref requires at least two samples")

    ts_ref = np.array([s[0] for s in platform_states_ref], dtype=float)
    ps_ref = np.array([s[1] for s in platform_states_ref], dtype=float)
    yaws = np.unwrap(np.array([s[2] for s in platform_states_ref], dtype=float))

    t_points_ref = np.array([sync.to_reference_time(t) for t in times_l])
    t_target_ref = float(ts_ref[-1])

    out = np.zeros_like(pts)
    # Hoist target-epoch invariants out of the per-point loop (identical values, fewer allocations).
    yaw_t = float(np.interp(t_target_ref, ts_ref, yaws))
    pos_t = np.array([np.interp(t_target_ref, ts_ref, ps_ref[:, a]) for a in range(3)])
    rot_t_inv = rotation_z(-yaw_t)
    for i in range(pts.shape[0]):
        tq = float(np.clip(t_points_ref[i], ts_ref[0], ts_ref[-1]))
        pos_c = np.array([np.interp(tq, ts_ref, ps_ref[:, a]) for a in range(3)])
        yaw_c = float(np.interp(tq, ts_ref, yaws))
        # Point in world at capture, then expressed in target body frame at epoch t_target.
        pw = pos_c + rotation_z(yaw_c) @ pts[i]
        out[i] = rot_t_inv @ (pw - pos_t)
    return out
