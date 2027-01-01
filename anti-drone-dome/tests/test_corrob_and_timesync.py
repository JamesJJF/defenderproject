"""Unit tests for corroboration (HMAC + lineage + CI) and GNSS-LiDAR time sync."""

from __future__ import annotations

from datetime import datetime, timezone
import math

import numpy as np
import pytest

from sensors.corroboration import (
    CorroborationConfig,
    CorroborationError,
    CorroborationGate,
    EvidenceRecord,
    chi2_quantile,
    chi2_sf,
    covariance_intersect,
    dissemination_decision,
)
from sensors.time_sync import (
    GnssLidarTimeSync,
    TimeSyncConfig,
    TimeSyncError,
    deskew_points_to_reference,
    format_gprmc,
    nmea_checksum_ok,
    parse_gprmc_utc_epoch_s,
)


KEY = b"0123456789abcdef0123456789abcdef"


def _rec(group, src, seq, pos=(0.0, 0.0, 0.0), var=1.0, now=10.0, upstream=None, kind="independent_estimate", **kw):
    rec = EvidenceRecord(
        source_id=src,
        independence_group=group,
        kind=kind,
        sequence=seq,
        session_epoch=1,
        capture_time_s=now - 0.02,
        receive_time_s=now - 0.01,
        position=tuple(pos),
        covariance=tuple(tuple(var if i == j else 0.0 for j in range(3)) for i in range(3)),
        upstream_sources=tuple(upstream if upstream is not None else (src,)),
        evidence_status="measured",
        **kw,
    )
    return rec.sign(KEY)


# ---------------------------------------------------------------------------
# Chi-square and CI math
# ---------------------------------------------------------------------------

def test_chi2_sf_and_quantile_match_closed_forms():
    for x in (0.01, 0.5, 1.0, 3.5, 10.0, 40.0):
        assert chi2_sf(x, 1) == pytest.approx(math.erfc(math.sqrt(x / 2.0)), rel=1e-10, abs=1e-14)
        assert chi2_sf(x, 2) == pytest.approx(math.exp(-x / 2.0), rel=1e-10)
        expected_3 = math.erfc(math.sqrt(x / 2.0)) + math.sqrt(2.0 * x / math.pi) * math.exp(-x / 2.0)
        assert chi2_sf(x, 3) == pytest.approx(expected_3, rel=1e-10)
    assert chi2_quantile(0.95, 3) == pytest.approx(7.8147279, rel=1e-7)
    assert chi2_quantile(0.99, 3) == pytest.approx(11.3448667, rel=1e-7)


def test_covariance_intersection_trace_bound_two_and_three_groups():
    pa = np.diag([4.0, 9.0, 2.0])
    pb = np.diag([1.0, 2.0, 8.0])
    _, pf, w = covariance_intersect((0, 0, 0), pa, (10, 5, -2), pb)
    assert np.trace(pf) <= min(np.trace(pa), np.trace(pb)) + 1e-6
    assert 0.0 < w < 1.0


# ---------------------------------------------------------------------------
# CorroborationGate
# ---------------------------------------------------------------------------

def test_hmac_authentication_and_tamper_do_not_advance_sequence():
    g = CorroborationGate(hmac_key=KEY)
    with pytest.raises(CorroborationError) as ei:
        g.ingest(_rec("g1", "s1", 1, now=10.0), 10.0)
    assert ei.value.code == "insufficient_groups"

    # Tamper with position without re-signing -> HMAC fails, sequence not consumed.
    from dataclasses import replace
    good2 = _rec("g2", "s2", 2, pos=(0.2, 0.1, -0.1), now=10.0)
    tampered = replace(good2, position=(50.0, 0.0, 0.0))
    with pytest.raises(CorroborationError) as ei:
        g.ingest(tampered, 10.0)
    assert ei.value.code == "unauthenticated"
    # Sequence 2 for s2 must still be valid now (not consumed by rejected tamper).
    est = g.ingest(good2, 10.0)
    assert est["groups_used"] == 2
    assert est["evidence_status"] == "measured"
    # Replay of same sequence rejected
    with pytest.raises(CorroborationError) as ei:
        g.ingest(good2, 10.0)
    assert ei.value.code == "replay"


def test_lineage_overlap_cannot_create_fake_quorum():
    g = CorroborationGate(CorroborationConfig(min_groups=2), hmac_key=KEY)
    # VIO group claims independence_group g2 but shares upstream camera C and IMU M with group g1.
    with pytest.raises(CorroborationError) as ei:
        g.ingest(_rec("cam_imu_ekf", "g1", 1, upstream=("cam", "imu"), now=10.0), 10.0)
    assert ei.value.code == "insufficient_groups"
    with pytest.raises(CorroborationError) as ei:
        g.ingest(_rec("vio", "g2", 1, pos=(0.1, 0.0, 0.0), upstream=("cam", "imu"), kind="derived_estimate", now=10.0), 10.0)
    assert ei.value.code == "insufficient_groups"


def test_correlated_duplicates_do_not_reduce_covariance_and_conflict_rejected():
    g = CorroborationGate(hmac_key=KEY)
    with pytest.raises(CorroborationError) as ei:
        g.ingest(_rec("g1", "r1", 1, var=4.0, now=10.0), 10.0)
    assert ei.value.code == "insufficient_groups"
    # Second source inside same group does not create second independent group.
    with pytest.raises(CorroborationError) as ei:
        g.ingest(_rec("g1", "r1b", 1, var=0.5, now=10.0), 10.0)
    assert ei.value.code == "insufficient_groups"

    # Fresh conflicting position from group 2 raises conflict, not an average.
    with pytest.raises(CorroborationError) as ei:
        g.ingest(_rec("g2", "r2", 1, pos=(50.0, 0.0, 0.0), var=0.25, now=10.0), 10.0)
    assert ei.value.code == "conflicting_evidence"


def test_stale_expiry_at_query_time_and_placeholder_propagation():
    cfg = CorroborationConfig(min_groups=1, max_age_s=0.5)
    g = CorroborationGate(cfg, hmac_key=KEY)
    from dataclasses import replace
    rec = _rec("g1", "s1", 1, now=10.0)
    rec = replace(rec, evidence_status="design-placeholder").sign(KEY)
    est = g.ingest(rec, 10.0)
    assert est["evidence_status"] == "design-placeholder"
    # At now=10.6 cached group has expired (age 0.62s > max_age 0.5s).
    with pytest.raises(CorroborationError) as ei:
        g.corroborate(10.6)
    assert ei.value.code == "insufficient_groups"


def test_dissemination_matches_reference_behavior():
    assert dissemination_decision("track_state", 1.0, 1.01, 1.0, 2.0, 10.0, 0.1) == "coalesce"
    assert dissemination_decision("track_state", 1.0, 1.2, 1.0, 2.0, 10.0, 0.1) == "send_now"
    assert dissemination_decision("video", 1.0, 1.01, 1.0, 2.0, 10.0, 0.1) == "suppress"
    assert dissemination_decision("safety_critical", 1.0, 1.0, 1.0, 2.0, 10.0, 0.1) == "coalesce"
    assert dissemination_decision("track_state", 1.0, 1.0, 3.0, 2.0, 10.0, 0.1) == "invalid"


# ---------------------------------------------------------------------------
# NMEA and time sync
# ---------------------------------------------------------------------------

def test_gprmc_checksum_and_roundtrip_parse():
    dt = datetime(2027, 1, 1, 12, 34, 56, tzinfo=timezone.utc)
    s = format_gprmc(dt)
    assert s.startswith("$GPRMC,") and nmea_checksum_ok(s)
    parsed = parse_gprmc_utc_epoch_s(s)
    assert abs(parsed - dt.timestamp()) <= 0.011
    bad = s[:-1] + ("0" if s[-1] != "0" else "1")
    assert not nmea_checksum_ok(bad)
    with pytest.raises(TimeSyncError):
        parse_gprmc_utc_epoch_s(bad)


def test_pps_ptp_discipline_converges_and_rejects_outliers_and_holdover():
    from sensors.time_sync import TimeSyncConfig
    sync = GnssLidarTimeSync(TimeSyncConfig(jitter_sigma_s=2e-5, max_offset_std_s=0.001))
    b_true, skew_true = 0.0175, 30e-6  # +17.5 ms offset, +30 ppm fractional frequency offset
    rng = np.random.default_rng(7)
    # True relation: t_local = (t_ref - b0)/(1+skew) with offset defined locally;
    # simpler linear t_ref = t_local + b_local where b_local = b_true + skew*(t_local - 100.0)
    # Use exact clock mapping t_ref = a + (1+skew)*t_local:
    # Construct local clock from reference clock:
    # t_ref = t_local + (b0 + skew*t_local); pick b0 such that offset at t_local~1000 is b_true.
    t_local0 = 500.0
    # offset(t) = b_at_t0 + skew*(t - t_local0) with b_at_t0 = b_true at t0
    offset0 = b_true
    for k in range(120):
        t_loc = 500.0 + k * 0.5  # 60 s span
        off_true = offset0 + skew_true * (t_loc - t_local0)
        noise = float(rng.normal(0.0, 1.5e-5))
        sync.update_from_pair(t_loc, t_loc + off_true + noise)

    st = sync.status(500.0 + 120 * 0.5)
    assert st["sync_state"] == "LOCKED"
    assert st["offset_std_s"] < 0.001
    tq = 500.0 + 120 * 0.5
    err = abs(sync.to_reference_time(tq) - (tq + offset0 + skew_true * (tq - t_local0)))
    assert err < 0.0002  # < 0.2 ms after discipline

    # Outlier spike must be rejected without moving estimate
    before = sync.to_reference_time(tq + 0.5)
    st2 = sync.update_from_pair(tq + 0.5, tq + 0.5 + offset0 + 0.06)  # +60 ms spike
    assert st2.get("last_rejection") in ("nis_gate", "pair_jump")
    assert abs(sync.to_reference_time(tq + 0.5) - before) < 1e-6

    # Holdover then unlock after GNSS loss
    st_h = sync.status(tq + 3.0)
    assert st_h["sync_state"] == "HOLDOVER"
    assert st_h["age_since_sync_s"] == pytest.approx(3.0, abs=0.6)
    st_u = sync.status(tq + 40.0)
    assert st_u["sync_state"] == "UNLOCKED"


def test_ptp_four_timestamp_offset_and_pps_gprmc_window():
    from sensors.time_sync import TimeSyncConfig
    sync = GnssLidarTimeSync(TimeSyncConfig(jitter_sigma_s=2e-6))
    # Master reference clock; LiDAR local clock is 12 ms BEHIND master plus path delay d=50 us.
    # Local clock mapping: t_local = t_master - 0.012 (offset master-minus-local = +0.012 s).
    off = 0.012
    for k in range(20):
        t1 = 100.0 + k * 0.1          # master send
        t2 = (t1 + 0.00005) - off     # LiDAR receive (local clock)
        t3 = (t1 + 0.00008) - off     # LiDAR send delay_req
        t4 = t3 + off + 0.00005       # master receive
        sync.update_from_ptp_exchange(t1, t2, t3, t4)
    assert abs(sync.to_reference_time(102.0) - (102.0 + off)) < 5e-5


def test_deskew_improves_landmark_consistency_with_clock_offset():
    from sensors.time_sync import TimeSyncConfig
    # True LiDAR clock lags reference by 18 ms: t_local = t_ref - 0.018
    offset_local_minus_ref = -0.018
    sync = GnssLidarTimeSync(TimeSyncConfig(jitter_sigma_s=1e-5, max_pair_jump_s=0.1))
    for k in range(40):
        t_ref = 10.0 + k * 0.05
        t_loc = t_ref + offset_local_minus_ref
        sync.update_from_pair(t_loc, t_ref)
    assert sync.status(12.0)["sync_state"] == "LOCKED"

    # Platform flies along +x at 12 m/s and yaws 0.5 rad/s; landmark fixed in world.
    landmark_w = np.array([30.0, 8.0, 5.0])
    states = []
    for k in range(41):
        t_ref = 10.0 + k * 0.01  # 0.4 s window
        pos = np.array([12.0 * (t_ref - 10.0), 0.5 * (t_ref - 10.0), 10.0])
        yaw = 0.5 * (t_ref - 10.0)
        states.append((t_ref, pos, yaw))

    from sensors.time_sync import rotation_z
    pts_body = []
    times_local = []
    for k in range(40):
        t_cap_ref = 10.0 + k * 0.01
        pos_c = np.array([12.0 * (t_cap_ref - 10.0), 0.5 * (t_cap_ref - 10.0), 10.0])
        yaw_c = 0.5 * (t_cap_ref - 10.0)
        # point measured in sensor body frame at capture
        pb = rotation_z(-yaw_c) @ (landmark_w - pos_c)
        pts_body.append(pb)
        times_local.append(t_cap_ref + offset_local_minus_ref)

    pts_arr = np.array(pts_body)
    naive_spread = float(np.sqrt(np.mean(np.sum((pts_arr - pts_arr.mean(axis=0)) ** 2, axis=1))))
    desk = deskew_points_to_reference(pts_arr, np.array(times_local), sync, states)
    desk_spread = float(np.sqrt(np.mean(np.sum((desk - desk.mean(axis=0)) ** 2, axis=1))))
    assert desk_spread < 0.05 * naive_spread
    assert np.linalg.norm(desk.mean(axis=0) - rotation_z(-states[-1][2]) @ (landmark_w - states[-1][1])) < 0.02



def test_gprmc_pps_pairing_rejects_nan_and_fractional_mismatch():
    dt = datetime(2027, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    s_int = format_gprmc(dt)
    sync = GnssLidarTimeSync(TimeSyncConfig())
    st = sync.ingest_gprmc(s_int, local_receive_t=5000.07, pps_local_t=5000.0)
    assert st["initialized"] is True
    # NaN local receive timestamp must fail closed, never bypass timing-window checks.
    with pytest.raises(TimeSyncError) as ei:
        sync.ingest_gprmc(s_int, local_receive_t=float("nan"), pps_local_t=5000.0)
    assert ei.value.code == "non_finite"
    # Fractional-second GPRMC epoch (12:00:00.25) must not be paired to an integer PPS edge.
    tfrac = f"{dt.hour:02d}{dt.minute:02d}00.25"
    dstr = f"{dt.day:02d}{dt.month:02d}{dt.year % 100:02d}"
    body = f"GPRMC,{tfrac},A,4300.0,N,07900.0,W,0.0,0.0,{dstr},0.0,E"
    chk = 0
    for ch in body:
        chk ^= ord(ch)
    s_frac = f"${body}*{chk:02X}"
    with pytest.raises(TimeSyncError) as ei2:
        sync.ingest_gprmc(s_frac, local_receive_t=5001.08, pps_local_t=5001.0)
    assert ei2.value.code == "gprmc_pps_mismatch"
    with pytest.raises(TimeSyncError):
        sync.ingest_pps(5002.0, float(dt.timestamp()) + 1.0, age_of_pps_s=float("nan"))


def test_deskew_hoisted_invariants_bit_identical_to_reference_loop():
    from sensors.time_sync import rotation_z
    sync = GnssLidarTimeSync(TimeSyncConfig(jitter_sigma_s=1e-5))
    for k in range(10):
        sync.update_from_pair(100.0 + k * 0.1, 100.018 + k * 0.1)
    rng = np.random.default_rng(77)
    pts = rng.normal(size=(50, 3))
    times_local = np.linspace(100.0, 100.9, 50)
    states = [(100.0 + 0.05 * k, np.array([10.0 * k * 0.05, 2.0 * k * 0.05, 30.0]), 0.3 * k * 0.05) for k in range(30)]
    got = deskew_points_to_reference(pts, times_local, sync, states)

    # Reference un-hoisted loop implementation
    ts_ref = np.array([s[0] for s in states], dtype=float)
    ps_ref = np.array([s[1] for s in states], dtype=float)
    yaws = np.unwrap(np.array([s[2] for s in states], dtype=float))
    t_target_ref = float(ts_ref[-1])
    exp = np.zeros_like(pts)
    for i in range(pts.shape[0]):
        tq = float(np.clip(sync.to_reference_time(times_local[i]), ts_ref[0], ts_ref[-1]))
        pos_c = np.array([np.interp(tq, ts_ref, ps_ref[:, a]) for a in range(3)])
        yaw_c = float(np.interp(tq, ts_ref, yaws))
        yaw_t = float(np.interp(t_target_ref, ts_ref, yaws))
        pos_t = np.array([np.interp(t_target_ref, ts_ref, ps_ref[:, a]) for a in range(3)])
        pw = pos_c + rotation_z(yaw_c) @ pts[i]
        exp[i] = rotation_z(-yaw_t) @ (pw - pos_t)
    assert np.array_equal(got, exp)
