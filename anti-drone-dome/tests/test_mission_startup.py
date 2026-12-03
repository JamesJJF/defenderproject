from dataclasses import replace

import main
from scenarios import PAD_OFFSETS, get_environment_for_pattern
from swarm.scenario import get_swarm_scenario


def test_operator_pad_selection_changes_world_enu_start():
    starts = {key: main._pad_start_enu(key) for key in PAD_OFFSETS}

    assert len({start[1] for start in starts.values()}) == len(PAD_OFFSETS)
    for key, offset in PAD_OFFSETS.items():
        assert starts[key] == (0.0, -(main._DOME_RADIUS + offset), main.PAD_GROUND_Z_M)
    assert main._pad_start_enu("unknown") == starts["mid"]


def test_swarm_startup_constructs_radar_with_clear_environment_defaults(monkeypatch):
    scenario = replace(get_swarm_scenario("saturation_6v4"), duration_limit_s=0.0)
    observed = {}

    class FakeWorld:
        def __init__(self, *args, **kwargs):
            self.client = -1

    class FakeBody:
        def __init__(self, *args, **kwargs):
            pass

        def set_target(self, *args):
            pass

    class FakeRadar:
        def __init__(self, **options):
            observed.update(options)

    monkeypatch.setattr("swarm.scenario.get_swarm_scenario", lambda _scenario_id: scenario)
    monkeypatch.setattr(main, "PhysicsWorld", FakeWorld)
    monkeypatch.setattr(main, "Drone", FakeBody)
    monkeypatch.setattr(main, "LoiteringMunition", FakeBody)
    monkeypatch.setattr(main, "MultiTargetRadar", FakeRadar)

    assert main._run_swarm_mission(scenario.scenario_id) == 0

    environment = get_environment_for_pattern("direct")
    assert observed["max_range"] == environment["radar_max_range_m"]
    assert observed["elev_max_deg"] == environment["radar_elevation_max_deg"]
    assert observed["noise_std"] == environment["radar_noise_std_m"]
    assert observed["process_noise"] == environment["radar_process_noise"]
    assert observed["dwell_steps"] == environment["radar_dwell_steps"]
    assert observed["latency_steps"] == environment["radar_latency_steps"]
