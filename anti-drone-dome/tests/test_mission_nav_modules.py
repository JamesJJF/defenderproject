"""Unit tests for mission config, adaptive intercept adapter, inertial filter, and nav twin."""

from __future__ import annotations

import math

import numpy as np
import pytest

from navigation.mission_config import (
    MissionContext,
    MissionTuning,
    SCENARIO_REPORT_ORDER,
    build_mission_config,
    scenario_timing_profile,
)
from navigation.intercept_config_adapter import (
    AdaptiveInterceptController,
    context_from_fixed_scenario,
    context_from_scenario_priors,
    env_kwargs_for_config,
)
from navigation.inertial_filter import InertialNavFilter
from navigation.nav_twin import cylinder_signed_clearance, run_navigation_episode
from ml.scenario_curriculum import EngagementScenario


def _ctx(**kw):
    base = dict(
        mission="intercept", threat_class="shahed136", threat_max_speed_mps=55.0,
        evasion_capability_mps=8.0, wind_speed_mps=6.0, crosswind_speed_mps=3.0,
        terrain_ruggedness=0.3, radar_noise_std_m=1.5, dropout_prob=0.05,
        sensor_latency_s=0.08, gnss_health="nominal", dem_available=True,
        time_sync_source="pps_gprmc", link_rtt_p95_s=0.02, min_round_trip_budget_s=0.03,
    )
    base.update(kw)
    return MissionContext(**base)


def _scenario(**kw):
    base = dict(
        scenario_id="label-should-not-matter", intruder_type="shahed136", profile="direct",
        waypoints=((0.0, 0.0, 40.0), (400.0, 0.0, 40.0)), interceptor_start=(-200.0, 0.0, 40.0),
        wind_mps=(3.0, 1.0, 0.0), sensor_latency_s=0.08, sensor_dropout_probability=0.05,
        radar_noise_std_m=1.5, evasion_mps=8.0, difficulty=0.5,
    )
    base.update(kw)
    return EngagementScenario(**base)


def test_report_order_and_timing_profiles():
    assert SCENARIO_REPORT_ORDER == [
        "compound-edge", "spiral-noisy", "agile-pop-up", "remote-launch",
        "degraded-track", "crosswind-crossing", "terrain-mask-low", "baseline-direct",
    ]
    p = scenario_timing_profile("terrain-mask-low")
    assert p["threshold_status"] == "proposed_lab_thresholds_not_flight_certified"
    assert p["evidence_status"] == "design-placeholder"
    with pytest.raises(ValueError):
        scenario_timing_profile("not-a-scenario")


def test_mission_config_no_label_branching_and_bounds():
    c1 = _ctx(evasion_capability_mps=16.0)
    a = build_mission_config(c1)
    b = build_mission_config(c1)
    assert a.to_dict() == b.to_dict()
    assert a.evidence["status"] == "design-placeholder"
    assert a.schema == "aegis.mission-config.v1"

    # scenario_id label never enters context: identical physical priors -> identical config
    s1 = _scenario(scenario_id="compound-edge")
    s2 = _scenario(scenario_id="baseline-direct")
    cfg_a = build_mission_config(context_from_scenario_priors(s1, gnss_health="nominal"), MissionTuning(agility_noise_scale=1.0))
    cfg_b = build_mission_config(context_from_scenario_priors(s2, gnss_health="nominal"), MissionTuning(agility_noise_scale=1.0))
    assert cfg_a.to_dict() == cfg_b.to_dict()

    # GNSS health changes navigation/corroboration behaviour, not intercept N-prime domain
    denied = build_mission_config(_ctx(mission="gnss_denied", gnss_health="denied"))
    spoof = build_mission_config(_ctx(mission="terrain_follow", gnss_health="spoof_suspect"))
    assert denied.mission == "gnss_denied"
    assert isinstance(spoof.corroboration, dict)


def test_mission_config_rejects_invalid_context():
    with pytest.raises(ValueError):
        build_mission_config(_ctx(dropout_prob=1.5))
    with pytest.raises(ValueError):
        build_mission_config(_ctx(gnss_health="magic"))


def test_adaptive_intercept_env_kwargs_and_bounds():
    sc = _scenario(evasion_mps=14.0)
    cfg = context_from_fixed_scenario(sc, MissionTuning(agility_noise_scale=1.0))
    ek = env_kwargs_for_config(cfg)
    assert set(ek["singer_estimator_params"]) == {"beta", "process_noise", "max_acceleration_mps2"}
    ctrl = AdaptiveInterceptController(cfg)
    assert ctrl.max_coast_s > 0.0
    import inspect
    src = inspect.getsource(AdaptiveInterceptController.predict)
    assert "scenario_id" not in src


def test_opt_in_lead_cap_and_process_noise_are_bounded_and_default_safe():
    default_cfg = context_from_fixed_scenario(_scenario(), MissionTuning())
    assert default_cfg.interceptor["terminal_law"] == "pd"
    assert default_cfg.interceptor["lead_cap_s"] == 4.0
    default_ctrl = AdaptiveInterceptController(default_cfg)
    assert default_ctrl.guidance._terminal_law == "pd"
    assert default_ctrl.guidance._lead_cap_s == 4.0

    tuned = context_from_fixed_scenario(_scenario(), MissionTuning(
        base_process_noise=200.0,
        base_beta=3.0,
        terminal_law="lead_pursuit",
        lead_cap_s=12.0,
    ))
    assert tuned.estimator["process_noise"] == 200.0
    assert tuned.estimator["beta"] == 3.0
    assert tuned.interceptor["terminal_law"] == "lead_pursuit"
    assert tuned.interceptor["lead_cap_s"] == 12.0
    tuned_ctrl = AdaptiveInterceptController(tuned)
    assert tuned_ctrl.guidance._terminal_law == "lead_pursuit"
    assert tuned_ctrl.guidance._lead_cap_s == 12.0

    with pytest.raises(ValueError, match="terminal_law"):
        build_mission_config(_ctx(), MissionTuning(terminal_law="auto"))
    for bad_cap in (0.0, float("nan"), 12.1):
        with pytest.raises(ValueError, match="lead_cap_s"):
            build_mission_config(_ctx(), MissionTuning(lead_cap_s=bad_cap))


def test_inertial_filter_propagation_and_updates():
    f = InertialNavFilter([0.0, 0.0, 50.0], [0.0, 0.0, 0.0], accel_noise_std=0.05)
    f.P = np.array([np.diag([4.0, 4.0, 0.25])] * 3)
    f.predict([0.0, 0.0, 2.0], 1.0)
    assert np.allclose(f.position, [0.0, 0.0, 51.0], atol=1e-9)
    assert np.allclose(f.velocity, [0.0, 0.0, 2.0], atol=1e-9)
    v0 = float(f.P[0][0, 0])
    f.update_position([0.0, 0.0, 51.0], (1.0, 1.0, 1.0))
    assert float(f.P[0][0, 0]) < v0


def test_cylinder_signed_clearance_exact():
    # Cylinder center (0,0) radius 10, top_z=100; point (20,0,50): horizontal dist 10
    assert math.isclose(cylinder_signed_clearance(20, 0, 50, 0, 0, 10, 100), 10.0, abs_tol=1e-9)
    # Above top at same xy: dz = 15
    assert math.isclose(cylinder_signed_clearance(0, 0, 115, 0, 0, 10, 100), 15.0, abs_tol=1e-9)
    # Corner diagonal: dr=3, dz=4 -> 5
    assert math.isclose(cylinder_signed_clearance(13, 0, 104, 0, 0, 10, 100), 5.0, abs_tol=1e-9)
    # Deep inside center: dr=-10, dz=-50 -> -10
    assert math.isclose(cylinder_signed_clearance(0, 0, 50, 0, 0, 10, 100), -10.0, abs_tol=1e-9)


def test_nav_episode_determinism_and_input_validation():
    sc = _scenario(profile="nap_earth")
    a = run_navigation_episode(sc, "baseline-direct", "terrain_follow", "improved", 12345, duration_s=6.0).to_dict()
    b = run_navigation_episode(sc, "baseline-direct", "terrain_follow", "improved", 12345, duration_s=6.0).to_dict()
    assert a == b
    with pytest.raises(ValueError):
        run_navigation_episode(sc, "baseline-direct", "bad_mission", "improved", 1)
    with pytest.raises(ValueError):
        run_navigation_episode(sc, "baseline-direct", "terrain_follow", "magic", 1)
