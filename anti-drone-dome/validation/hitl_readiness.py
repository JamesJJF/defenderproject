"""Fail-closed HITL and flight readiness validator (aegis.hitl-readiness.v1).

Principles:
- Simulation, SITL, and software-loopback results can prove software/SITL readiness,
  NEVER physical sensor calibration, physical timing sync, or physical link RTT.
- Evidence provenance strings containing simulation/sitl/loopback/synthetic/fixture
  are rejected when physical hardware evidence is required.
- Every catalog scenario in SCENARIO_REPORT_ORDER gets explicit blocking reasons.
- `hardware_actuation_authorized` is ALWAYS False from this software tool.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

from navigation.mission_config import SCENARIO_REPORT_ORDER, scenario_timing_profile

HITL_READINESS_SCHEMA = "aegis.hitl-readiness.v1"

REQUIRED_PHYSICAL_SENSORS = (
    "gnss_ublox", "imu_arkv6x", "lidar_livox", "barometer_arkv6x",
    "camera_u20cam", "time_sync_pps_ptp",
)
PHYSICAL_LINK_MEDIA = {
    "ethernet_100base_tx", "ethernet_1000base_t", "mavlink_serial_uart",
    "mavlink_radio_telemetry", "mavlink_udp_ethernet",
}
_NON_PHYSICAL_TOKENS = ("simulation", "sitl", "loopback", "synthetic", "digital_twin", "mock", "fixture", "wsl")


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _provenance_is_physical(ev) -> bool:
    if not isinstance(ev, dict):
        return False
    if ev.get("fixture_only") is True:
        return False
    scope = str(ev.get("scope", "")).lower()
    if not scope.startswith("physical_"):
        return False
    return not any(tok in scope for tok in _NON_PHYSICAL_TOKENS)


def _check_800_campaigns(campaign_summary: dict | None, nav_summary: dict | None) -> list[str]:
    reasons = []
    if not isinstance(campaign_summary, dict):
        reasons.append("missing_intercept_campaign_summary")
    else:
        suites = campaign_summary.get("suites", {})
        for seed_key in ("1000", "4000000"):
            for variant in ("legacy_baseline", "fixed_v1", "adaptive_mission"):
                ov = suites.get(seed_key, {}).get(variant, {}).get("overall", {})
                if ov.get("episodes") != 800:
                    reasons.append(f"incomplete_intercept_suite:{variant}:seed{seed_key}")
                sc = suites.get(seed_key, {}).get(variant, {}).get("scenarios", {})
                for sid in SCENARIO_REPORT_ORDER:
                    if sc.get(sid, {}).get("episodes") != 100:
                        reasons.append(f"incomplete_scenario_episodes:{variant}:{sid}")
                        break
    if not isinstance(nav_summary, dict):
        reasons.append("missing_navigation_campaign_summary")
    else:
        for mission in ("terrain_follow", "obstacle_evade", "gnss_denied"):
            for stack in ("baseline", "improved"):
                ov = nav_summary.get("missions", {}).get(mission, {}).get(stack, {}).get("overall", {})
                if ov.get("episodes") != 800:
                    reasons.append(f"incomplete_nav_suite:{mission}:{stack}")
                sc = nav_summary.get("missions", {}).get(mission, {}).get(stack, {}).get("scenarios", {})
                for sid in SCENARIO_REPORT_ORDER:
                    if sc.get(sid, {}).get("episodes") != 100:
                        reasons.append(f"incomplete_nav_scenario:{mission}:{stack}:{sid}")
                        break
    return reasons


def assess_hitl_readiness(
    *,
    campaign_summary: dict | None,
    nav_summary: dict | None,
    sitl_non_arming: dict | None,
    sitl_flight: dict | None,
    link_loopback: dict | None,
    hardware_profile_data: dict,
    physical_evidence: dict | None = None,
) -> dict:
    sitl_reasons = _check_800_campaigns(campaign_summary, nav_summary)

    if not isinstance(sitl_non_arming, dict) or sitl_non_arming.get("connected") is not True:
        sitl_reasons.append("sitl_non_arming_probe_not_connected")
    else:
        if sitl_non_arming.get("armed_at_any_point") is not False:
            sitl_reasons.append("sitl_non_arming_probe_saw_armed_state")
        rtt_p95 = sitl_non_arming.get("timesync_mavlink_v2", {}).get("rtt_ms", {}).get("p95_ms")
        if not _is_num(rtt_p95) or rtt_p95 > 50.0:
            sitl_reasons.append("sitl_timesync_rtt_p95_above_50ms_lab_limit")

    if not isinstance(sitl_flight, dict):
        sitl_reasons.append("missing_sitl_flight_calibration")
    else:
        if sitl_flight.get("all_sitl_lab_gates_passed") is not True:
            sitl_reasons.append("sitl_flight_profile_gates_failed")
        if sitl_flight.get("safe_disarmed_confirmed_via_heartbeat") is not True:
            sitl_reasons.append("sitl_disarm_not_confirmed_via_heartbeat")

    if not isinstance(link_loopback, dict):
        sitl_reasons.append("missing_link_loopback_benchmark")
    else:
        coal = link_loopback.get("coalesced_corroborated", {}).get("safety_critical_probes", {})
        if coal.get("connectivity_continuity_target_gap_0p2s_met") is not True:
            sitl_reasons.append("coalesced_link_continuity_gate_failed")

    sitl_ready = not sitl_reasons

    # ---- Physical props-off bench gates (never satisfied by simulation) ----
    bench_reasons = []
    if not sitl_ready:
        bench_reasons.extend(sitl_reasons)
    if not isinstance(physical_evidence, dict):
        bench_reasons.append("physical_sensor_calibration_evidence_missing_no_hardware_connected")
        bench_reasons.append("physical_gnss_lidar_time_sync_measurement_missing")
        bench_reasons.append("physical_link_round_trip_measurement_missing")
        bench_reasons.append("props_removed_ack_not_recorded")
    else:
        if not _provenance_is_physical(physical_evidence):
            bench_reasons.append("physical_evidence_provenance_rejected_non_physical_scope")
        sensors_cal = physical_evidence.get("sensors_calibrated", {})
        for sname in REQUIRED_PHYSICAL_SENSORS:
            entry = sensors_cal.get(sname)
            if not isinstance(entry, dict):
                bench_reasons.append(f"missing_physical_calibration:{sname}")
                continue
            if entry.get("evidence_status") != "measured":
                bench_reasons.append(f"calibration_not_measured_status:{sname}")
            if entry.get("passed") is not True or not entry.get("calibration_hash"):
                bench_reasons.append(f"calibration_failed_or_no_hash:{sname}")

        ts_ev = physical_evidence.get("time_sync", {})
        if not isinstance(ts_ev, dict) or ts_ev.get("evidence_status") != "measured":
            bench_reasons.append("time_sync_not_measured_status")
        else:
            rms_ms = ts_ev.get("gnss_lidar_time_error_rms_ms")
            skew_ms = ts_ev.get("max_cross_sensor_skew_ms")
            if not _is_num(rms_ms) or rms_ms > 1.0:
                bench_reasons.append("gnss_lidar_time_sync_rms_above_1ms_bench_limit")
            if not _is_num(skew_ms) or skew_ms > 2.0:
                bench_reasons.append("cross_sensor_skew_above_2ms_bench_limit")

        rtt_ev = physical_evidence.get("link_rtt", {})
        if not isinstance(rtt_ev, dict) or rtt_ev.get("evidence_status") != "measured":
            bench_reasons.append("physical_link_rtt_not_measured_status")
        else:
            if rtt_ev.get("medium") not in PHYSICAL_LINK_MEDIA:
                bench_reasons.append("physical_link_medium_not_recognized")
            rt_p95 = rtt_ev.get("round_trip_p95_s")
            if not _is_num(rt_p95) or rt_p95 > 0.05:
                bench_reasons.append("physical_link_rtt_p95_above_50ms_bench_limit")
            if not _is_num(rtt_ev.get("loss_rate")) or rtt_ev["loss_rate"] > 0.01:
                bench_reasons.append("physical_link_loss_above_1pct")
            if not _is_num(rtt_ev.get("max_heartbeat_gap_s")) or rtt_ev["max_heartbeat_gap_s"] > 0.5:
                bench_reasons.append("physical_heartbeat_gap_above_0p5s")

        if physical_evidence.get("props_removed_confirmed") is not True:
            bench_reasons.append("props_removed_ack_not_recorded")

    hitl_bench_ready = not bench_reasons

    # ---- Full flight readiness (strict superset; never overrides blue_rev3 read-only safety) ----
    flight_reasons = list(bench_reasons)
    safety = hardware_profile_data.get("safety", {})
    if hardware_profile_data.get("mode") != "flight_approved" and not (
        safety.get("actuation_enabled") is True and safety.get("physical_execution_allowed") is True
    ):
        flight_reasons.append("hardware_profile_not_flight_approved_blue_rev3_is_readonly_actuation_disabled")
    if hardware_profile_data.get("autopilot", {}).get("offboard_commands_enabled") is not True:
        flight_reasons.append("offboard_commands_disabled_in_hardware_profile")

    hil_cl = (physical_evidence or {}).get("hil_closed_loop", {}) if isinstance(physical_evidence, dict) else {}
    if not isinstance(hil_cl, dict) or hil_cl.get("evidence_status") != "measured" or hil_cl.get("passed") is not True:
        flight_reasons.append("closed_loop_hil_hardware_in_loop_test_not_passed_with_measured_evidence")
    elif hil_cl.get("human_commit_verified") is not True:
        flight_reasons.append("human_on_the_loop_commit_not_verified_in_hil")

    # Require explicit measured thermal/power sign-off whenever compute validation is required (BLUE Rev 3 requires it)
    if hardware_profile_data.get("compute", {}).get("power_and_thermal_validation_required") is True:
        thermal_ok = (
            isinstance(physical_evidence, dict)
            and isinstance(physical_evidence.get("power_and_thermal"), dict)
            and physical_evidence["power_and_thermal"].get("evidence_status") == "measured"
            and physical_evidence["power_and_thermal"].get("passed") is True
        )
        if not thermal_ok:
            flight_reasons.append("companion_power_and_thermal_validation_not_measured")

    # Per-scenario timing/skew/corroboration budgets evaluated against available physical measurements
    per_scenario = {}
    for sid in SCENARIO_REPORT_ORDER:
        tp = scenario_timing_profile(sid)
        sc_reasons = list(flight_reasons)
        if isinstance(physical_evidence, dict):
            rtt_ev = physical_evidence.get("link_rtt", {})
            if isinstance(rtt_ev, dict) and _is_num(rtt_ev.get("round_trip_p95_s")):
                if rtt_ev["round_trip_p95_s"] > tp["max_round_trip_s"]:
                    sc_reasons.append(f"scenario_round_trip_p95_exceeds_proposed_lab_budget_{tp['max_round_trip_s']*1000:.0f}ms")
            ts_ev = physical_evidence.get("time_sync", {})
            if isinstance(ts_ev, dict) and _is_num(ts_ev.get("max_cross_sensor_skew_ms")):
                if ts_ev["max_cross_sensor_skew_ms"] > tp["max_cross_sensor_skew_s"] * 1000.0:
                    sc_reasons.append(f"scenario_cross_sensor_skew_exceeds_proposed_lab_budget_{tp['max_cross_sensor_skew_s']*1000:.2f}ms")
        # Always block when lab timing thresholds are design-placeholder (unvalidated on hardware)
        sc_reasons.append("scenario_lab_timing_thresholds_proposed_not_hardware_validated")

        nav_improved = (nav_summary or {}).get("missions", {}).get("terrain_follow", {}).get("improved", {}).get("scenarios", {}).get(sid, {})
        int_adapt = (campaign_summary or {}).get("suites", {}).get("4000000", {}).get("adaptive_mission", {}).get("scenarios", {}).get(sid, {})
        per_scenario[sid] = {
            "blocking_reasons": sorted(set(sc_reasons)),
            "scenario_timing_profile": tp,
            "sim_reference_numbers": {
                "adaptive_intercept_rate_seed4000000": int_adapt.get("rate"),
                "terrain_follow_improved_completion_rate": nav_improved.get("completion_rate"),
            },
            "flight_ready_for_scenario": False if sc_reasons else True,
        }

    # Deduplicate preserving order in top-level lists
    sitl_reasons = list(dict.fromkeys(sitl_reasons))
    bench_reasons = list(dict.fromkeys(bench_reasons))
    flight_reasons = list(dict.fromkeys(flight_reasons))

    return {
        "schema": HITL_READINESS_SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_profile_id": hardware_profile_data.get("profile_id"),
        "hardware_profile_mode": hardware_profile_data.get("mode"),
        "sitl_ready": bool(sitl_ready),
        "sitl_blocking_reasons": sitl_reasons,
        "hitl_bench_props_off_ready": bool(hitl_bench_ready),
        "hitl_bench_blocking_reasons": bench_reasons,
        "flight_ready": bool(not flight_reasons) and all(v["flight_ready_for_scenario"] for v in per_scenario.values()),
        "flight_blocking_reasons": flight_reasons,
        "hardware_actuation_authorized": False,
        "human_on_the_loop_commit_required": True,
        "blue_rev3_profile_unmodified": hardware_profile_data.get("mode") == "hardware_readonly" and safety.get("actuation_enabled") is False,
        "per_scenario": per_scenario,
    }
