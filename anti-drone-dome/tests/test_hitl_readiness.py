"""Fail-closed HITL readiness validator and interconnection spec tests."""

from __future__ import annotations

import json
from pathlib import Path

from navigation.mission_config import SCENARIO_REPORT_ORDER
from validation.hitl_interconnect import build_hitl_interconnect_spec, render_hitl_markdown
from validation.hitl_readiness import assess_hitl_readiness

APP = Path(__file__).resolve().parent.parent


def _full_800_suite(k=700):
    return {
        "episodes": 800, "intercepts": k, "intercept_rate": k / 800.0,
    }


def _scenario_block(field="episodes"):
    return {sid: {"episodes": 100, "rate": 0.9, "completion_rate": 0.9} for sid in SCENARIO_REPORT_ORDER}


def _campaign_fixture():
    suites = {}
    for seed in ("1000", "4000000"):
        suites[seed] = {}
        for v in ("legacy_baseline", "fixed_v1", "adaptive_mission"):
            suites[seed][v] = {"overall": _full_800_suite(), "scenarios": _scenario_block()}
    return {"suites": suites}


def _nav_fixture():
    missions = {}
    for m in ("terrain_follow", "obstacle_evade", "gnss_denied"):
        missions[m] = {}
        for st in ("baseline", "improved"):
            missions[m][st] = {"overall": {"episodes": 800}, "scenarios": _scenario_block()}
    return {"missions": missions}


def _sitl_fixture():
    non_arm = {
        "connected": True, "armed_at_any_point": False,
        "timesync_mavlink_v2": {"rtt_ms": {"p95_ms": 0.8}},
    }
    flight = {"all_sitl_lab_gates_passed": True, "safe_disarmed_confirmed_via_heartbeat": True}
    loop = {"coalesced_corroborated": {"safety_critical_probes": {"connectivity_continuity_target_gap_0p2s_met": True}}}
    return non_arm, flight, loop


def _blue_rev3():
    return json.loads((APP / "hardware_profiles" / "blue_rev3.json").read_text(encoding="utf-8"))


def _physical_fixture():
    """In-memory test input with physical-shaped fields (never written as hardware evidence)."""
    return {
        "scope": "physical_bench_props_off",
        "props_removed_confirmed": True,
        "sensors_calibrated": {
            s: {"evidence_status": "measured", "passed": True, "calibration_hash": f"sha256-{s}"}
            for s in ("gnss_ublox", "imu_arkv6x", "lidar_livox", "barometer_arkv6x", "camera_u20cam", "time_sync_pps_ptp")
        },
        "time_sync": {"evidence_status": "measured", "gnss_lidar_time_error_rms_ms": 0.2, "max_cross_sensor_skew_ms": 0.4},
        "link_rtt": {"evidence_status": "measured", "medium": "ethernet_100base_tx", "round_trip_p95_s": 0.005, "loss_rate": 0.0, "max_heartbeat_gap_s": 0.1},
        "hil_closed_loop": {"evidence_status": "measured", "passed": True, "human_commit_verified": True},
        "power_and_thermal": {"evidence_status": "measured", "passed": True},
    }


def test_today_no_physical_evidence_blocks_flight_and_bench():
    non_arm, flight, loop = _sitl_fixture()
    res = assess_hitl_readiness(
        campaign_summary=_campaign_fixture(), nav_summary=_nav_fixture(),
        sitl_non_arming=non_arm, sitl_flight=flight, link_loopback=loop,
        hardware_profile_data=_blue_rev3(), physical_evidence=None,
    )
    assert res["sitl_ready"] is True
    assert res["hitl_bench_props_off_ready"] is False
    assert res["flight_ready"] is False
    assert res["hardware_actuation_authorized"] is False
    assert res["blue_rev3_profile_unmodified"] is True
    assert list(res["per_scenario"].keys()) == SCENARIO_REPORT_ORDER
    for sid in SCENARIO_REPORT_ORDER:
        assert len(res["per_scenario"][sid]["blocking_reasons"]) > 0


def test_simulation_provenance_cannot_satisfy_physical_gates():
    non_arm, flight, loop = _sitl_fixture()
    fake = _physical_fixture()
    fake["scope"] = "simulation_sitl_loopback"
    res = assess_hitl_readiness(
        campaign_summary=_campaign_fixture(), nav_summary=_nav_fixture(),
        sitl_non_arming=non_arm, sitl_flight=flight, link_loopback=loop,
        hardware_profile_data=_blue_rev3(), physical_evidence=fake,
    )
    assert res["hitl_bench_props_off_ready"] is False
    assert "physical_evidence_provenance_rejected_non_physical_scope" in res["hitl_bench_blocking_reasons"]

    # design-placeholder sensor calibration status also rejected
    fake2 = _physical_fixture()
    fake2["sensors_calibrated"]["lidar_livox"]["evidence_status"] = "design-placeholder"
    res2 = assess_hitl_readiness(
        campaign_summary=_campaign_fixture(), nav_summary=_nav_fixture(),
        sitl_non_arming=non_arm, sitl_flight=flight, link_loopback=loop,
        hardware_profile_data=_blue_rev3(), physical_evidence=fake2,
    )
    assert res2["hitl_bench_props_off_ready"] is False
    assert any("lidar_livox" in r for r in res2["hitl_bench_blocking_reasons"])


def test_positive_fixture_logic_and_blue_rev3_readonly_guard():
    non_arm, flight, loop = _sitl_fixture()
    # Even with all measured physical fixture evidence, blue_rev3 hardware_readonly keeps flight_ready False
    res_ro = assess_hitl_readiness(
        campaign_summary=_campaign_fixture(), nav_summary=_nav_fixture(),
        sitl_non_arming=non_arm, sitl_flight=flight, link_loopback=loop,
        hardware_profile_data=_blue_rev3(), physical_evidence=_physical_fixture(),
    )
    assert res_ro["hitl_bench_props_off_ready"] is True
    assert res_ro["flight_ready"] is False
    assert res_ro["hardware_actuation_authorized"] is False

    # A separate reviewed flight profile (fixture dict in memory only, never written to repo) can pass flight_ready
    prof = _blue_rev3()
    prof["profile_id"] = "fixture-reviewed-flight-profile-only"
    prof["mode"] = "flight_approved"
    prof["autopilot"]["offboard_commands_enabled"] = True
    prof["safety"]["actuation_enabled"] = True
    prof["safety"]["physical_execution_allowed"] = True
    # But scenario proposed lab timing thresholds are still design-placeholder until hardware-validated -> blocked
    res_fp = assess_hitl_readiness(
        campaign_summary=_campaign_fixture(), nav_summary=_nav_fixture(),
        sitl_non_arming=non_arm, sitl_flight=flight, link_loopback=loop,
        hardware_profile_data=prof, physical_evidence=_physical_fixture(),
    )
    assert res_fp["hitl_bench_props_off_ready"] is True
    # per_scenario adds design-placeholder timing threshold gate so flight_ready stays fail-closed
    assert res_fp["flight_ready"] is False
    assert res_fp["hardware_actuation_authorized"] is False


def test_interconnect_spec_schema_and_markdown():
    spec = build_hitl_interconnect_spec()
    assert spec["schema"] == "aegis.hitl-interconnect.v1"
    assert spec["safety_invariants"]["blue_rev3_mode"] == "hardware_readonly"
    assert list(spec["per_scenario_timing_profiles"].keys()) == SCENARIO_REPORT_ORDER
    md = render_hitl_markdown(spec)
    for sid in SCENARIO_REPORT_ORDER:
        assert f"`{sid}`" in md
    assert "1588v2" in md and "TTL" in md
