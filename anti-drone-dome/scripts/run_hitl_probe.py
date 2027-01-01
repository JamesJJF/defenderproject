#!/usr/bin/env python3
"""Non-arming MAVLink probe and SITL-only flight calibration for AEGIS/HITL prep.

Schema: aegis.mavlink-probe.v1

Safety rules:
- Default mode `non_arming` NEVER sends arm/disarm or flight-mode commands. It only
  requests message intervals (MAV_CMD_SET_MESSAGE_INTERVAL), requests ATTITUDE via
  MAV_CMD_REQUEST_MESSAGE (used for command ACK RTT), and exchanges TIMESYNC frames.
- Mode `sitl_flight` refuses unless ALL hold:
  * `--confirm-sitl-arm` passed explicitly on CLI;
  * `--profile` JSON loads via hardware.profile and has mode == "sitl";
  * HEARTBEAT autopilot == MAV_AUTOPILOT_PX4 (PX4 SITL only).
- Serial connections fail closed with `serial_backend_unavailable` when pyserial
  is not installed (no silent fallback to simulated numbers).
- Flight mode lands and confirms HEARTBEAT armed bit cleared before reporting
  `safe_disarmed_confirmed=True`. Never claims physical flight readiness.

Pure stdlib + pymavlink (no numpy/scipy/pyserial required) so it runs inside WSL
PX4 SITL environments as well as the repository venv.
"""
from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("MAVLINK20", "1")
os.environ.setdefault("MAVLINK_DIALECT", "common")
import math
import statistics
import time
from collections import Counter, deque
from pathlib import Path

from pymavlink import mavutil

mavutil.mavlink20()

PROBE_SCHEMA = "aegis.mavlink-probe.v1"
MASK_POS_ONLY = 0b110111111000  # ignore vx,vy,vz,ax,ay,az,yaw,yaw_rate


def percentile(vals, p):
    if not vals:
        return None
    s = sorted(float(v) for v in vals)
    k = max(0, min(len(s) - 1, int(math.ceil(p / 100.0 * len(s))) - 1))
    return s[k]


def _summary_ms(vals_ms):
    if not vals_ms:
        return {"count": 0}
    return {
        "count": len(vals_ms),
        "mean_ms": statistics.fmean(vals_ms),
        "p50_ms": percentile(vals_ms, 50),
        "p95_ms": percentile(vals_ms, 95),
        "p99_ms": percentile(vals_ms, 99),
        "max_ms": max(vals_ms),
    }


def _lsq_slope(x, y):
    n = len(x)
    if n < 2:
        return 0.0
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sxx = sum((v - mx) ** 2 for v in x)
    if sxx <= 1e-12:
        return 0.0
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx


def _detrend_stats(xs_s, ys_ms):
    if len(xs_s) < 3:
        return {"count": len(ys_ms)}
    slope = _lsq_slope(xs_s, ys_ms)  # ms of offset change per second of host monotonic time
    mx = statistics.fmean(xs_s)
    my = statistics.fmean(ys_ms)
    intercept = my - slope * mx
    resid = [abs(y - (intercept + slope * x)) for x, y in zip(xs_s, ys_ms)]
    return {
        "linear_drift_ms_per_s": slope,
        "clock_rate_difference_ppm": slope * 1000.0,
        "linear_detrended_abs_residual_ms": _summary_ms(resid),
        "note": "PX4 SITL uses Gazebo simulation time; linear drift_ms_per_s reflects (real_time_factor - 1)*1000 clock-rate difference vs host monotonic, while detrended residual measures TIMESYNC jitter/filter noise.",
    }


def _write_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def _open_connection(args, out_base):
    conn_str = args.connection
    is_serial = conn_str.startswith("serial:") or (":" not in conn_str and conn_str.upper().startswith("COM"))
    if is_serial:
        try:
            import serial  # noqa: F401
        except ImportError:
            payload = {
                "schema": PROBE_SCHEMA, "connected": False, "fail_closed": True,
                "error": "serial_backend_unavailable",
                "detail": "pyserial is not installed in this environment; no probe data synthesized.",
                "connection": conn_str, "armed_at_any_point": False, "hardware_actuation_authorized": False,
            }
            _write_json(out_base, payload)
            print("FAIL CLOSED: serial_backend_unavailable", flush=True)
            return None
        dev, baud = conn_str, 57600
        if conn_str.startswith("serial:"):
            parts = conn_str.split(":")
            dev = parts[1]
            if len(parts) > 2:
                baud = int(parts[2])
        return mavutil.mavlink_connection(dev, baud=baud, source_system=250, source_component=190)
    return mavutil.mavlink_connection(conn_str, source_system=250, source_component=190)


def _request_streams(conn, streams):
    tgt_sys, tgt_comp = conn.target_system, conn.target_component
    for msg_name, rate in streams.items():
        mid = getattr(mavutil.mavlink, "MAVLINK_MSG_ID_" + msg_name, None)
        if mid is not None:
            conn.mav.command_long_send(
                tgt_sys, tgt_comp, mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
                0, float(mid), 1e6 / float(rate), 0, 0, 0, 0, 0,
            )


class LinkStats:
    def __init__(self):
        self.counts = Counter()
        self.seq_last = {}
        self.seq_gaps = Counter()
        self.seq_out_of_order = Counter()
        self.last_hb_mono = None
        self.max_hb_gap_s = 0.0
        self.armed_at_any_point = False
        self.last_armed = None
        self.cmd_ack_results = Counter()
        self.set_interval_results = Counter()
        self.pending_cmd = {}
        self.cmd_ack_rtts_ms = []
        self.ts_rtts_ms = []
        self.ts_offsets_ms = []
        self.ts_abs_s = []
        self.ts_rel_s = []
        self.pending_ts = {}
        self.ts_unmatched = 0
        self.gps_times = []
        self.sys_times = []
        self.gps_minus_boot_ms = []
        self.sys_time_latest = None  # (time_boot_ms, recv_mono_ns)
        self.heartbeat_autopilot = None
        self.heartbeat_type = None
        self.pos_samples_ned = []
        self.bad_data_count = 0
        self.gap_types = Counter()
        self.oo_types = Counter()
        self.prev_tc1_ns = None
        self.tc1_steps_ms = []
        self.host_step_ms = []
        self.prev_ts_recv_ns = None  # (mono_ns, x, y, z)

    def ingest(self, msg, recv_mono_ns):
        mtype = msg.get_type()
        self.counts[mtype] += 1
        key = (msg.get_srcSystem(), msg.get_srcComponent())
        if mtype == "BAD_DATA":
            self.bad_data_count += 1
            return
        hdr = getattr(msg, "_header", None)
        seq = hdr.get("seq") if isinstance(hdr, dict) else (getattr(hdr, "seq", None) if hdr is not None else None)
        if seq is not None and msg.get_srcSystem() != 0:
            if key in self.seq_last:
                last = self.seq_last[key]
                if seq == (last + 1) & 0xFF:
                    pass
                elif seq <= last and (last - seq) < 128:
                    self.seq_out_of_order[key] += 1
                    self.oo_types[f"{mtype}@{key[0]}.{key[1]}"] += 1
                else:
                    g = (seq - last - 1) & 0xFF
                    self.seq_gaps[key] += g
                    self.gap_types[f"{mtype}@{key[0]}.{key[1]}"] += g
            self.seq_last[key] = seq

        if mtype == "HEARTBEAT":
            if self.last_hb_mono is not None:
                self.max_hb_gap_s = max(self.max_hb_gap_s, (recv_mono_ns - self.last_hb_mono) / 1e9)
            self.last_hb_mono = recv_mono_ns
            armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            self.armed_at_any_point = self.armed_at_any_point or armed
            self.last_armed = armed
            self.heartbeat_autopilot = int(msg.autopilot)
            self.heartbeat_type = int(msg.type)
        elif mtype == "TIMESYNC":
            if msg.tc1 != 0:
                if self.prev_ts_recv_ns is not None:
                    self.host_step_ms.append((recv_mono_ns - self.prev_ts_recv_ns) / 1e6)
                self.prev_ts_recv_ns = recv_mono_ns
                if self.prev_tc1_ns is not None and msg.tc1 > self.prev_tc1_ns:
                    self.tc1_steps_ms.append((msg.tc1 - self.prev_tc1_ns) / 1e6)
                self.prev_tc1_ns = msg.tc1
            if msg.tc1 != 0 and msg.ts1 in self.pending_ts:
                send_ns = self.pending_ts.pop(msg.ts1)
                rtt_ns = recv_mono_ns - send_ns
                off_ns = (msg.ts1 + rtt_ns * 0.5) - msg.tc1
                self.ts_rtts_ms.append(rtt_ns / 1e6)
                self.ts_offsets_ms.append(off_ns / 1e6)
                self.ts_abs_s.append(recv_mono_ns / 1e9)
            elif msg.tc1 != 0:
                self.ts_unmatched += 1
        elif mtype == "COMMAND_ACK":
            cmd = int(msg.command)
            res = int(msg.result)
            self.cmd_ack_results[f"{cmd}:{res}"] = self.cmd_ack_results.get(f"{cmd}:{res}", 0) + 1
            if cmd == mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL:
                self.set_interval_results[str(res)] += 1
            if cmd in self.pending_cmd and self.pending_cmd[cmd]:
                sent_ns = self.pending_cmd[cmd].popleft()
                self.cmd_ack_rtts_ms.append((recv_mono_ns - sent_ns) / 1e6)
        elif mtype == "GPS_RAW_INT":
            tu = int(msg.time_usec)
            self.gps_times.append({"time_usec": tu, "time_kind": "epoch_unix" if tu > 1e15 else "boot_relative", "fix_type": int(msg.fix_type), "satellites": int(msg.satellites_visible)})
            if self.sys_time_latest is not None:
                sb_ms, s_mono = self.sys_time_latest
                est_sys_boot_ms_now = sb_ms + (recv_mono_ns - s_mono) / 1e6
                if tu <= 1e15:
                    self.gps_minus_boot_ms.append((tu / 1000.0) - est_sys_boot_ms_now)
        elif mtype == "SYSTEM_TIME":
            self.sys_times.append({"time_unix_usec": int(msg.time_unix_usec), "time_boot_ms": int(msg.time_boot_ms)})
            self.sys_time_latest = (int(msg.time_boot_ms), recv_mono_ns)
        elif mtype == "LOCAL_POSITION_NED":
            self.pos_samples_ned.append((recv_mono_ns, float(msg.x), float(msg.y), float(msg.z)))


def _drain(conn, stats, duration_s):
    t_end = time.monotonic_ns() + int(duration_s * 1e9)
    while time.monotonic_ns() < t_end:
        m = conn.recv_match(blocking=True, timeout=0.02)
        if m is not None:
            stats.ingest(m, time.monotonic_ns())


def run_non_arming(conn, args):
    out_path = args.out
    stats = LinkStats()
    # Warmup 2.0 s: connect + request streams
    _request_streams(conn, {"HIGHRES_IMU": 100, "LOCAL_POSITION_NED": 50, "GLOBAL_POSITION_INT": 40, "ATTITUDE": 50, "SCALED_PRESSURE": 20, "SYSTEM_TIME": 10, "GPS_RAW_INT": 10})
    _drain(conn, stats, 2.0)
    # Reset measurement window after warmup so rates reflect steady state
    stats = LinkStats()

    dur = float(args.duration_s)
    t_start = time.monotonic_ns()
    next_ts = t_start + 0.05
    next_cmd = t_start + 0.1
    while time.monotonic_ns() - t_start < dur * 1e9:
        now_ns = time.monotonic_ns()
        if now_ns >= next_ts:
            ts1 = int(time.monotonic_ns())
            conn.mav.timesync_send(0, ts1)
            stats.pending_ts[ts1] = now_ns
            next_ts = now_ns + int(1e8)  # 10 Hz TIMESYNC
        if now_ns >= next_cmd:
            conn.mav.command_long_send(
                conn.target_system, conn.target_component,
                mavutil.mavlink.MAV_CMD_REQUEST_MESSAGE, 0,
                float(mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE), 0, 0, 0, 0, 0, 0,
            )
            stats.pending_cmd.setdefault(mavutil.mavlink.MAV_CMD_REQUEST_MESSAGE, deque()).append(now_ns)
            next_cmd = now_ns + int(2e8)  # 5 Hz ACK RTT probes
        m = conn.recv_match(blocking=True, timeout=0.01)
        if m is not None:
            stats.ingest(m, time.monotonic_ns())

    elapsed_s = (time.monotonic_ns() - t_start) / 1e9
    rates = {k: v / elapsed_s for k, v in sorted(stats.counts.items())}
    med_off = statistics.median(stats.ts_offsets_ms) if stats.ts_offsets_ms else 0.0
    detrended = [abs(o - med_off) for o in stats.ts_offsets_ms]
    drift_ppm = None
    if len(stats.ts_offsets_ms) >= 10:
        # offset_ms = (host - ap) clock offset; slope in ms per second = drift ms/s -> ppm = slope*1000
        drift_ppm = _lsq_slope(list(range(len(stats.ts_offsets_ms))), stats.ts_offsets_ms) / 0.1 * 1000.0

    payload = {
        "schema": PROBE_SCHEMA,
        "mode": "non_arming",
        "scope": "px4_sitl_software_udp_loopback" if "udp" in args.connection else "external_mavlink_link",
        "connection": args.connection,
        "profile_id": args.profile_id,
        "connected": True,
        "evidence_scope_note": "SITL software-loopback measurements only. MAVLink TIMESYNC over loopback achieves sub-ms RTT; physical serial/radio links and PTP/PPS hardware measurements are separate and required for HITL sign-off.",
        "duration_s": elapsed_s,
        "heartbeat": {
            "received": stats.counts.get("HEARTBEAT", 0) > 0,
            "autopilot_type": stats.heartbeat_autopilot,
            "vehicle_type": stats.heartbeat_type,
            "max_gap_s": stats.max_hb_gap_s,
        },
        "armed_at_any_point": stats.armed_at_any_point,
        "hardware_actuation_authorized": False,
        "message_rates_hz_measured": rates,
        "sequence_tracking": {
            "note": "Tracked per (srcSystem, srcComponent), not per message type.",
            "gaps_by_link": {f"{k[0]}.{k[1]}": v for k, v in stats.seq_gaps.items()},
            "out_of_order_by_link": {f"{k[0]}.{k[1]}": v for k, v in stats.seq_out_of_order.items()},
            "gap_message_types_top": stats.gap_types.most_common(12),
            "out_of_order_types_top": stats.oo_types.most_common(12),
            "bad_data_count": stats.bad_data_count,
            "links_seen": len(stats.seq_last),
        },
        "timesync_mavlink_v2": {
            "units": "int64 nanoseconds on wire; ts1 set to host time.monotonic_ns()",
            "rtt_ms": _summary_ms(stats.ts_rtts_ms),
            "offset_host_minus_ap_boot_ms": _summary_ms(stats.ts_offsets_ms),
            "median_offset_ms": med_off,
            "abs_offset_deviation_from_median_ms": _summary_ms(detrended),
            "clock_drift_ppm_estimate": drift_ppm,
            "linear_detrend_analysis": _detrend_stats(stats.ts_abs_s, stats.ts_offsets_ms),
            "unmatched_responses": stats.ts_unmatched,
            "accuracy_class": "ms-level_over_udp_timesync_needs_PTP_or_PPS_for_sub_ms",
            "clock_step_quantization": {
                "tc1_step_ms_p50": percentile(stats.tc1_steps_ms, 50),
                "host_step_ms_p50": percentile(stats.host_step_ms, 50),
                "ratio_p50": (percentile(stats.tc1_steps_ms, 50) / percentile(stats.host_step_ms, 50)) if stats.host_step_ms and percentile(stats.host_step_ms, 50) else None,
            },
        },
        "command_ack_rtt_ms": _summary_ms(stats.cmd_ack_rtts_ms),
        "command_ack_results": stats.cmd_ack_results,
        "set_message_interval_ack_results": stats.set_interval_results,
        "time_fields_classification": {
            "gps_raw_int_time_usec": stats.gps_times[-1] if stats.gps_times else None,
            "gps_epoch_count": sum(1 for g in stats.gps_times if g["time_kind"] == "epoch_unix"),
            "gps_boot_relative_count": sum(1 for g in stats.gps_times if g["time_kind"] == "boot_relative"),
            "system_time_last": stats.sys_times[-1] if stats.sys_times else None,
            "system_time_epoch_count": sum(1 for s in stats.sys_times if s["time_unix_usec"] > 1e15),
            "gps_minus_system_boot_ms_abs_summary": _summary_ms([abs(v) for v in stats.gps_minus_boot_ms]),
        },
    }
    _write_json(out_path, payload)
    print(f"NON-ARMING PROBE OK: TIMESYNC RTT mean={payload['timesync_mavlink_v2']['rtt_ms'].get('mean_ms')} ms p95={payload['timesync_mavlink_v2']['rtt_ms'].get('p95_ms')} ms armed_at_any_point={stats.armed_at_any_point}", flush=True)
    return 0 if not stats.armed_at_any_point else 1


def _position_target_send(conn, x, y, z, t_boot_ms):
    conn.mav.set_position_target_local_ned_send(
        int(t_boot_ms) & 0xFFFFFFFF, conn.target_system, conn.target_component,
        mavutil.mavlink.MAV_FRAME_LOCAL_NED, MASK_POS_ONLY,
        float(x), float(y), float(z), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    )


def _planned_pos_ned(t_s, start_xyz, alt_m=20.0, side_m=20.0, speed_mps=5.0):
    """C2-smooth envelope-matched SITL trajectory (velocity=0 at segment joins):
    - 0..18 s: smooth cosine climb to alt_m (peak climb rate pi*alt/(2*18) ~ 1.75 m/s)
    - 18..52 s (34 s): smooth closed circle loop of radius R=16 m returning to origin with zero velocity
    - 52..64 s: stationary hover at origin (12 s) for position-hold precision calibration
    """
    x0, y0, z0 = start_xyz
    z_goal = z0 - alt_m
    climb_t = 18.0
    if t_s <= climb_t:
        u = max(0.0, t_s) / climb_t
        s = 0.5 - 0.5 * math.cos(math.pi * u)
        return x0, y0, z0 + (z_goal - z0) * s
    loop_t = 34.0
    radius = 16.0
    tau = t_s - climb_t
    if tau < loop_t:
        u = tau / loop_t
        # Quintic smoothstep: s(0)=0, s(1)=1, s'(0)=s'(1)=0
        s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
        phi = 2.0 * math.pi * s
        # Relative circle in NED starting at origin with tangent along +East initially
        dx_n = radius * math.sin(phi)
        dy_e = radius * (1.0 - math.cos(phi))
        return x0 + dx_n, y0 + dy_e, z_goal
    return x0, y0, z_goal


def run_sitl_flight(conn, args):
    if not args.confirm_sitl_arm:
        payload = {
            "schema": PROBE_SCHEMA, "mode": "sitl_flight", "connected": True,
            "refused": True, "error": "missing_--confirm-sitl-arm_flag",
            "armed_at_any_point": False, "hardware_actuation_authorized": False,
        }
        _write_json(args.out, payload)
        print("REFUSED: --confirm-sitl-arm required", flush=True)
        return 3
    if args.profile_obj.mode != "sitl":
        payload = {
            "schema": PROBE_SCHEMA, "mode": "sitl_flight", "connected": True,
            "refused": True, "error": "non_sitl_profile_forbidden",
            "profile_mode": args.profile_obj.mode,
            "armed_at_any_point": False, "hardware_actuation_authorized": False,
        }
        _write_json(args.out, payload)
        print("REFUSED: non-sitl profile", flush=True)
        return 4

    # Initial local position from heartbeat drain
    init_stats = LinkStats()
    _request_streams(conn, {"HIGHRES_IMU": 100, "LOCAL_POSITION_NED": 50, "ATTITUDE": 50, "SCALED_PRESSURE": 20, "SYSTEM_TIME": 10, "GPS_RAW_INT": 10})
    _drain(conn, init_stats, 3.0)
    if not init_stats.pos_samples_ned:
        _write_json(args.out, {"schema": PROBE_SCHEMA, "mode": "sitl_flight", "error": "no_local_position_ned", "armed_at_any_point": init_stats.armed_at_any_point})
        return 5
    if init_stats.heartbeat_autopilot != mavutil.mavlink.MAV_AUTOPILOT_PX4:
        _write_json(args.out, {"schema": PROBE_SCHEMA, "mode": "sitl_flight", "refused": True, "error": "autopilot_not_px4_sitl", "autopilot": init_stats.heartbeat_autopilot})
        return 6

    _, x0, y0, z0 = init_stats.pos_samples_ned[-1]
    start_xyz = (x0, y0, z0)
    stats = LinkStats()
    stats.heartbeat_autopilot = init_stats.heartbeat_autopilot

    # Continuous 40 Hz OFFBOARD setpoint streaming through pre-stream, mode switch, arm, and flight
    # so PX4 never sees an offboard setpoint gap during arming.
    ref_rows, meas_rows = [], []
    timesync_during = []
    offboard_seen = False
    armed_seen = False
    max_alt_enu_m = 0.0
    dur_s = float(args.flight_duration_s)
    t_zero = time.monotonic_ns()
    period = 0.025  # 40 Hz
    next_sp = t_zero
    next_flight_ts = t_zero + int(1e8)
    mode_sent = False
    arm_sent = False

    while time.monotonic_ns() - t_zero < dur_s * 1e9:
        now_ns = time.monotonic_ns()
        t_rel = (now_ns - t_zero) / 1e9
        if not mode_sent and t_rel >= 2.0:
            conn.set_mode("OFFBOARD")  # pymavlink px4_map -> base 29, main 6, sub 0
            mode_sent = True
        if not arm_sent and t_rel >= 2.3:
            conn.mav.command_long_send(
                conn.target_system, conn.target_component, mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            )
            arm_sent = True

        if now_ns >= next_sp:
            # Trajectory starts climbing after arm command (t_rel >= 2.5)
            t_traj = max(0.0, t_rel - 2.5)
            px, py, pz = _planned_pos_ned(t_traj, start_xyz)
            _position_target_send(conn, px, py, pz, now_ns // 1000000)
            ref_rows.append((t_rel, py - y0, px - x0, -(pz - z0)))
            next_sp += period
            if next_sp < now_ns - 0.05:
                next_sp = now_ns + period
        if now_ns >= next_flight_ts:
            ts1 = int(time.monotonic_ns())
            conn.mav.timesync_send(0, ts1)
            stats.pending_ts[ts1] = now_ns
            next_flight_ts = now_ns + int(2e8)

        m = conn.recv_match(blocking=True, timeout=0.0015)
        if m is not None:
            before = len(stats.ts_offsets_ms)
            stats.ingest(m, time.monotonic_ns())
            if m.get_type() == "HEARTBEAT":
                if bool(m.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED):
                    armed_seen = True
                if int((m.custom_mode >> 16) & 0xFF) == 6:
                    offboard_seen = True
            if len(stats.ts_offsets_ms) > before:
                timesync_during.append(stats.ts_offsets_ms[-1])
            if m.get_type() == "LOCAL_POSITION_NED":
                t_meas = (time.monotonic_ns() - t_zero) / 1e9
                meas_rows.append((t_meas, m.y - y0, m.x - x0, -(m.z - z0)))
                max_alt_enu_m = max(max_alt_enu_m, -(m.z - z0))

    # Land and confirm disarm via HEARTBEAT armed flag cleared
    conn.set_mode("LAND")  # pymavlink px4_map -> base 29, main 4 (AUTO), sub 6 (LAND)
    land_start = time.monotonic_ns()
    safe_disarmed = False
    landed_state = None
    while time.monotonic_ns() - land_start < 40.0 * 1e9:
        m = conn.recv_match(blocking=True, timeout=0.05)
        if m is not None:
            if m.get_type() == "EXTENDED_SYS_STATE":
                landed_state = int(m.landed_state)
            if m.get_type() == "HEARTBEAT":
                armed = bool(m.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                if not armed:
                    safe_disarmed = True
                    break
        # continue setpoint stream briefly not needed in AUTO.LAND
        time.sleep(0.01)
    if not safe_disarmed:
        conn.mav.command_long_send(
            conn.target_system, conn.target_component, mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
            0, 0.0, 21196.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        extra_end = time.monotonic_ns() + 5.0 * 1e9
        while time.monotonic_ns() < extra_end and not safe_disarmed:
            m = conn.recv_match(blocking=True, timeout=0.05)
            if m is not None and m.get_type() == "HEARTBEAT":
                if not (m.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED):
                    safe_disarmed = True

    # Write CSV logs (strictly increasing timestamps)
    ref_path = Path(args.reference_out)
    cand_path = Path(args.candidate_out)
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    ref_lines = ["time_s,x_m,y_m,z_m"]
    last_t = -1.0
    for t, x, y, z in ref_rows:
        t = max(t, last_t + 1e-6)
        ref_lines.append(f"{t:.6f},{x:.6f},{y:.6f},{z:.6f}")
        last_t = t
    ref_path.write_text("\n".join(ref_lines) + "\n", encoding="utf-8")

    cand_lines = ["time_s,x_m,y_m,z_m"]
    last_t = -1.0
    for t, x, y, z in meas_rows:
        t = max(t, last_t + 1e-6)
        cand_lines.append(f"{t:.6f},{x:.6f},{y:.6f},{z:.6f}")
        last_t = t
    cand_path.write_text("\n".join(cand_lines) + "\n", encoding="utf-8")

    payload = {
        "schema": PROBE_SCHEMA,
        "mode": "sitl_flight",
        "scope": "px4_sitl_gazebo_software_loopback_simulated_flight",
        "connection": args.connection,
        "profile_id": args.profile_obj.profile_id,
        "profile_mode": args.profile_obj.mode,
        "explicit_sitl_arm_flag_used": True,
        "offboard_mode_confirmed_via_heartbeat": offboard_seen,
        "armed_confirmed_via_heartbeat": armed_seen,
        "max_altitude_agl_estimate_m": max_alt_enu_m,
        "autopilot_type_confirmed_px4": init_stats.heartbeat_autopilot == mavutil.mavlink.MAV_AUTOPILOT_PX4,
        "start_local_ned_m": list(start_xyz),
        "altitude_agl_target_m": 20.0,
        "square_side_m": 20.0,
        "setpoint_rate_hz": 40.0,
        "flight_logging_duration_s": dur_s,
        "armed_at_any_point": True,  # simulated PX4 motors armed in Gazebo SITL by design
        "safe_disarmed_confirmed_via_heartbeat": safe_disarmed,
        "landed_state_code": landed_state,
        "safe_to_power_off": safe_disarmed,
        "hardware_actuation_authorized": False,
        "reference_csv": str(ref_path),
        "measured_csv": str(cand_path),
        "reference_sample_count": len(ref_rows),
        "measured_sample_count": len(meas_rows),
        "message_rates_hz_measured": {k: v / dur_s for k, v in sorted(stats.counts.items())},
        "timesync_during_flight": {
            "rtt_ms": _summary_ms(stats.ts_rtts_ms),
            "median_offset_ms": statistics.median(stats.ts_offsets_ms) if stats.ts_offsets_ms else None,
            "abs_deviation_from_median_ms": _summary_ms([abs(o - statistics.median(stats.ts_offsets_ms)) for o in stats.ts_offsets_ms]) if stats.ts_offsets_ms else {"count": 0},
            "linear_detrend_analysis": _detrend_stats(stats.ts_abs_s, stats.ts_offsets_ms),
        },
        "command_ack_rtt_ms": _summary_ms(stats.cmd_ack_rtts_ms),
        "gps_lidar_note": "PX4 SITL x500 (4001_gz_x500) has no physical LiDAR; simulated GNSS/barometer/IMU via EKF2 measured. LiDAR timing synchronization is validated in the synthetic digital twin and specified for HITL hardware bench.",
    }
    _write_json(args.out, payload)
    print(f"SITL FLIGHT DONE: samples ref={len(ref_rows)} meas={len(meas_rows)} safe_disarmed_confirmed={safe_disarmed}", flush=True)
    return 0 if (safe_disarmed and offboard_seen and armed_seen and max_alt_enu_m > 8.0) else 7


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--connection", default="udpin:0.0.0.0:14540")
    p.add_argument("--mode", choices=("non_arming", "sitl_flight"), default="non_arming")
    p.add_argument("--duration-s", type=float, default=22.0)
    p.add_argument("--heartbeat-timeout-s", type=float, default=60.0)
    p.add_argument("--flight-duration-s", type=float, default=68.0)
    p.add_argument("--confirm-sitl-arm", action="store_true")
    p.add_argument("--profile", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--reference-out", default="/tmp/sitl_reference_enu.csv")
    p.add_argument("--candidate-out", default="/tmp/sitl_measured_enu.csv")
    args = p.parse_args()
    args.profile_obj = None
    args.profile_id = None
    if args.profile:
        import sys
        app_root = str(Path(__file__).resolve().parent.parent)
        if app_root not in sys.path:
            sys.path.insert(0, app_root)
        try:
            from hardware.profile import load_hardware_profile
            args.profile_obj = load_hardware_profile(args.profile)
            args.profile_id = args.profile_obj.profile_id
        except Exception as exc:
            _write_json(args.out, {"schema": PROBE_SCHEMA, "error": "invalid_hardware_profile", "detail": str(exc), "connected": False})
            print(f"REFUSED: invalid profile {exc}", flush=True)
            return 4

    conn = _open_connection(args, args.out)
    if conn is None:
        return 2
    hb = conn.wait_heartbeat(timeout=float(args.heartbeat_timeout_s))
    if hb is None:
        _write_json(args.out, {"schema": PROBE_SCHEMA, "connected": False, "error": "heartbeat_timeout", "heartbeat_timeout_s": float(args.heartbeat_timeout_s), "armed_at_any_point": False})
        print("NO HEARTBEAT", flush=True)
        return 1
    if args.mode == "non_arming":
        return run_non_arming(conn, args)
    return run_sitl_flight(conn, args)


if __name__ == "__main__":
    import sys
    sys.exit(main())
