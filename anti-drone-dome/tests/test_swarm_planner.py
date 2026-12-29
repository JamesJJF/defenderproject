"""Swarm role, corner, collision, communication, and energy regressions."""

from pathlib import Path

import numpy as np
import pytest

from prototypes.swarm_planner import (
    DroneConfig,
    SwarmPlanner,
    ThreatProfile,
    available_profiles,
    recommended_swarm,
    threat_from_profile,
)


def test_two_drone_corner_and_pursuit_intercepts_with_distinct_laws_and_energy():
    threat = threat_from_profile("baseline-direct")
    drones = recommended_swarm(threat)
    planner = SwarmPlanner(drones, threat)
    report = planner.run()
    assert report["schema"] == "aegis.swarm-mission.v1"
    assert report["status"] == "INTERCEPTED"
    assert len(report["drones"]) == 2
    assert report["drones"][0]["law"] == "pd"
    assert report["drones"][1]["law"] == "early"
    assert report["drones"][0]["strategy"] == "corner"
    assert report["drones"][1]["strategy"] == "pursuit"
    assert report["total_energy_spent_j"] == pytest.approx(
        sum(drone["energy_spent_j"] for drone in report["drones"])
    )
    assert report["total_energy_spent_j"] > 0.0
    assert report["collision_events"] == 0
    assert report["hardware_actuation_authorized"] is False


def test_crosswind_and_degraded_threats_get_different_recommended_laws():
    crosswind = recommended_swarm(threat_from_profile("crosswind-crossing"))
    degraded = recommended_swarm(threat_from_profile("degraded-track"))
    agile = recommended_swarm(threat_from_profile("agile-pop-up"))
    assert crosswind[0].law == "early" and crosswind[1].law == "pd"
    assert degraded[0].law == degraded[1].law == "pd"
    assert agile[0].law == agile[1].law == "pd"
    assert crosswind[0].strategy == "corner" and degraded[0].strategy == "corner"


def test_co_located_drones_collision_hold_prevents_intercept():
    threat = threat_from_profile("baseline-direct")
    drones = (
        DroneConfig("A", position_m=(0.0, 0.0)),
        DroneConfig("B", role="reserve", position_m=(0.0, 0.0)),
    )
    planner = SwarmPlanner(drones, threat)
    report = planner.run()
    assert report["status"] == "COLLISION_HOLD"
    assert report["collision_events"] == 1
    assert report["closest_pair_distance_m"] < 1.0


def test_reserve_promotes_only_after_stall_and_handoff_is_bounded():
    threat = ThreatProfile(position_m=(100.0, 0.0), velocity_mps=(2.0, 0.0))
    drones = (
        DroneConfig("PRIMARY-STALL", role="primary", position_m=(0.0, 0.0), max_speed_mps=0.001),
        DroneConfig("RESERVE", role="reserve", position_m=(0.0, 20.0)),
    )
    planner = SwarmPlanner(drones, threat)
    planner.states[0].stall_steps = 40
    planner.step()
    assert planner.states[1].active is True
    assert planner.handoff_events == 1
    assert planner.states[1].handoffs == 1


def test_communication_hold_stops_motion_and_valid_measurement_recovers():
    threat = threat_from_profile("baseline-direct")
    planner = SwarmPlanner(recommended_swarm(threat), threat)
    initial = planner.states[0].position.copy()
    planner.step(target_detected=False)
    assert planner.comm_fault_holds == 1
    np.testing.assert_allclose(planner.states[0].position, initial)
    assert planner.states[0].status == "COMM_HOLD"
    planner.step(target_detected=True, target_measurement=(100.0, 0.0))
    assert planner.comm_fault_holds == 1
    assert planner.states[0].status != "COMM_HOLD"


def test_configuration_and_profile_validation():
    with pytest.raises(ValueError):
        DroneConfig("A", law="unknown")
    with pytest.raises(ValueError):
        DroneConfig("A", max_speed_mps=0.0)
    with pytest.raises(ValueError):
        threat_from_profile("unknown")
    with pytest.raises(ValueError):
        SwarmPlanner((DroneConfig("ONLY",),), threat_from_profile("baseline-direct"))
    assert set(available_profiles()) == {
        "baseline-direct", "crosswind-crossing", "degraded-track", "agile-pop-up",
    }


def test_reacquisition_searches_and_recovers_without_duplicate_events():
    threat = threat_from_profile("baseline-direct")
    planner = SwarmPlanner(recommended_swarm(threat), threat, reacquire_enabled=True)
    initial = planner.states[0].position.copy()
    planner.step(target_detected=False)
    assert planner.states[0].status == "REACQUIRE"
    assert planner.reacquire_events == 1
    assert not np.allclose(planner.states[0].position, initial)
    planner.step(target_detected=True, target_measurement=(100.0, 0.0))
    assert planner.reacquired == 1
    assert planner.states[0].status == "PURSUING"
    planner.step(target_detected=True, target_measurement=(100.0, 0.0))
    assert planner.reacquired == 1


def test_reacquisition_timeout_fails_closed():
    threat = threat_from_profile("baseline-direct")
    planner = SwarmPlanner(
        recommended_swarm(threat), threat,
        reacquire_enabled=True, reacquire_timeout_steps=2,
    )
    planner.step(target_detected=False)
    planner.step(target_detected=False)
    report = planner.step(target_detected=False)
    assert report["status"] == "REACQUIRE_FAILED"
    assert report["reacquired"] == 0


def test_reacquisition_checks_swept_collision_between_active_drones():
    threat = ThreatProfile(position_m=(1000.0, 0.0), velocity_mps=(0.0, 0.0))
    drones = (DroneConfig("A"), DroneConfig("B"))
    planner = SwarmPlanner(drones, threat, reacquire_enabled=True)
    report = planner.step(target_detected=False)
    assert report["status"] == "COLLISION_HOLD"
    assert report["collision_events"] == 1
    assert report["closest_pair_distance_m"] == pytest.approx(0.0)
    assert report["hardware_actuation_authorized"] is False


def test_reacquisition_applies_non_collision_separation_constraints():
    threat = ThreatProfile(position_m=(1000.0, 0.0), velocity_mps=(0.0, 0.0))
    drones = (DroneConfig("A"), DroneConfig("B", position_m=(4.0, 0.0)))
    planner = SwarmPlanner(drones, threat, reacquire_enabled=True)
    report = planner.step(target_detected=False)
    assert report["status"] == "RUNNING"
    assert report["collision_events"] == 0
    assert report["deconfliction_clamps"] == 1
    assert report["closest_pair_distance_m"] < planner.min_separation_m


def test_demoted_reserve_observes_cooldown_during_four_drone_handoffs():
    threat = ThreatProfile(position_m=(1000.0, 0.0), velocity_mps=(0.0, 0.0))
    drones = (
        DroneConfig("A", max_speed_mps=0.001),
        DroneConfig("B", role="reserve", position_m=(0.0, 20.0), max_speed_mps=0.001, handoff_cooldown_s=0.2),
        DroneConfig("C", role="reserve", position_m=(0.0, 40.0), max_speed_mps=0.001, handoff_cooldown_s=0.2),
        DroneConfig("D", role="reserve", position_m=(0.0, 60.0), max_speed_mps=0.001, handoff_cooldown_s=0.2),
    )
    planner = SwarmPlanner(drones, threat, dt=0.05)
    planner.states[0].stall_steps = 40
    planner.step()
    assert planner.states[1].active is True
    planner.states[1].stall_steps = 40
    planner.states[1].previous_position = planner.states[1].position + np.array([1.0, 0.0])
    planner.step()
    assert planner.states[1].active is False
    assert planner.states[1].cooldown_remaining_s > 0.0
    assert planner.states[2].active is True
    assert planner.states[3].active is False
    planner.states[2].stall_steps = 40
    planner.states[2].previous_position = planner.states[2].position + np.array([1.0, 0.0])
    planner.step()
    assert planner.states[3].active is True
    planner.states[3].stall_steps = 40
    planner.states[3].previous_position = planner.states[3].position + np.array([1.0, 0.0])
    planner.step()
    assert not any(state.active for state in planner.states)
    planner.step()
    assert not any(state.active for state in planner.states)
    planner.step()
    assert planner.states[1].active is True
    assert planner.states[1].handoffs == 2
    assert planner.states[2].active is False
    assert planner.states[3].active is False
    planner.states[1].previous_position = planner.states[1].position + np.array([1.0, 0.0])
    planner.step()
    assert planner.states[1].active is True
    assert planner.states[1].stall_steps == 1


def test_energy_exhaustion_starts_configured_handoff_cooldown():
    threat = ThreatProfile(position_m=(1000.0, 0.0), velocity_mps=(0.0, 0.0))
    drones = (
        DroneConfig("A", energy_budget=0.01, handoff_cooldown_s=0.3),
        DroneConfig("B", role="reserve", position_m=(0.0, 20.0)),
    )
    planner = SwarmPlanner(drones, threat)
    planner.step()
    assert planner.states[0].status == "ENERGY_EXHAUSTED"
    assert planner.states[0].cooldown_remaining_s == pytest.approx(0.3)


def test_prototype_has_no_production_imports():
    source = (
        Path(__file__).parents[1] / "prototypes" / "swarm_planner" / "planner.py"
    ).read_text(encoding="utf-8")
    forbidden = ("from sensors", "from guidance", "from integration", "from comms")
    assert not any(line.startswith(forbidden) for line in source.splitlines())
