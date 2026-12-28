"""Regression tests for measured multi-target swarm sensing."""

import os
import sys
from dataclasses import replace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sensors.radar import MultiTargetRadar
from swarm.scenario import get_swarm_scenario


class AlwaysDetects:
    max_range_m = 5000.0

    def p_detect(self, range_m, rcs_m2):
        return 1.0


def _target(target_id, position, threat_level="MEDIUM"):
    return {
        "id": target_id,
        "type": "consumer_quad",
        "threat_level": threat_level,
        "position": position,
        "rcs": 0.05,
    }


def _radar(noise_std=0.0, max_coast_s=0.1, dwell_steps=1):
    return MultiTargetRadar(
        station_pos=(0.0, 0.0, 0.0),
        max_range=500.0,
        noise_std=noise_std,
        detection_model=AlwaysDetects(),
        seed=17,
        dt=0.05,
        max_coast_s=max_coast_s,
        dwell_steps=dwell_steps,
    )


def test_measurements_use_sensor_ids_and_not_exact_ground_truth():
    radar = _radar(noise_std=0.5)
    truth = (100.0, 0.0, 20.0)
    tracks = radar.scan_many([_target("thr-secret", truth)], timestamp_s=0.0)
    assert len(tracks) == 1
    assert tracks[0]["id"] == "track-001"
    assert tracks[0]["id"] != "thr-secret"
    assert not np.allclose(tracks[0]["position_estimate"], truth)
    assert "position" not in tracks[0]


def test_global_association_is_stable_when_input_order_reverses():
    radar = _radar()
    first = radar.scan_many([
        _target("thr-a", (100.0, 0.0, 20.0)),
        _target("thr-b", (-100.0, 0.0, 20.0)),
    ], timestamp_s=0.0)
    by_sign = {np.sign(track["position_estimate"][0]): track["id"] for track in first}
    second = radar.scan_many([
        _target("thr-b", (-101.0, 0.0, 20.0)),
        _target("thr-a", (101.0, 0.0, 20.0)),
    ], timestamp_s=0.05)
    assert len(second) == 2
    assert {np.sign(track["position_estimate"][0]): track["id"] for track in second} == by_sign


def test_missing_measurements_coast_then_expire():
    radar = _radar(max_coast_s=0.1)
    radar.scan_many([_target("thr-a", (100.0, 0.0, 20.0))], timestamp_s=0.0)
    coasted = radar.scan_many([], timestamp_s=0.05)
    assert len(coasted) == 1 and coasted[0]["coasted"]
    assert not coasted[0]["detected"]
    assert coasted[0]["previous_time_s"] == 0.0
    assert coasted[0]["track_age_s"] >= 0.05
    second_coast = radar.scan_many([], timestamp_s=0.10)
    assert len(second_coast) == 1
    assert not second_coast[0]["detected"]
    assert second_coast[0]["previous_time_s"] == 0.0
    assert radar.scan_many([], timestamp_s=0.15) == []


def test_multi_target_rejects_negative_timestamp():
    radar = _radar()
    with pytest.raises(ValueError, match="non-negative"):
        radar.scan_many([], timestamp_s=-0.01)


def test_multi_target_rejects_reversed_timestamp():
    radar = _radar()
    radar.scan_many([], timestamp_s=0.05)
    with pytest.raises(ValueError, match="must not move backwards"):
        radar.scan_many([], timestamp_s=0.04)


def test_held_dwell_measurements_coast_without_refreshing_age():
    radar = _radar(max_coast_s=1.0, dwell_steps=2)
    first = radar.scan_many(
        [_target("thr-a", (100.0, 0.0, 20.0))], timestamp_s=0.0
    )[0]
    held = radar.scan_many(
        [_target("thr-a", (101.0, 0.0, 20.0))], timestamp_s=0.05
    )[0]

    assert first["detected"]
    assert not held["detected"]
    assert held["coasted"]
    assert held["measurement_time_s"] == first["measurement_time_s"] == 0.0
    assert held["previous_time_s"] == 0.0
    assert held["projected_to_time_s"] == 0.05
    assert held["track_age_s"] == 0.05
    assert held["position_estimate"] == first["position_estimate"]

    fresh = radar.scan_many(
        [_target("thr-a", (102.0, 0.0, 20.0))], timestamp_s=0.10
    )[0]
    assert fresh["detected"]
    assert not fresh["coasted"]
    assert fresh["measurement_time_s"] == 0.10
    assert fresh["track_age_s"] == 0.0
    assert fresh["position_estimate"] == (102.0, 0.0, 20.0)


def test_channel_filter_uses_the_outer_simulation_timestep():
    radar = _radar()
    tracks = []
    for index in range(40):
        tracks = radar.scan_many(
            [_target("thr-a", (100.0 + index, 0.0, 20.0))],
            timestamp_s=index * 0.05,
        )
    # One metre per 0.05 s is 20 m/s. The former hard-coded 1/240 s
    # channel clock inflated this by roughly 12x and sent guidance diverging.
    assert 10.0 < tracks[0]["velocity"][0] < 40.0


def test_headless_runner_consumes_associated_tracks(monkeypatch):
    import swarm.runner as runner

    observed = []
    base = runner.MultiTargetRadar

    class RecordingRadar(base):
        def scan_many(self, targets, timestamp_s=None):
            tracks = super().scan_many(targets, timestamp_s=timestamp_s)
            observed.append(tracks)
            return tracks

    monkeypatch.setattr(runner, "MultiTargetRadar", RecordingRadar)
    scenario = get_swarm_scenario("saturation_6v4")
    coordinator = replace(
        scenario.coordinator,
        compute={"radar": {"detection_model": AlwaysDetects(), "noise_std": 0.0}},
    )
    scenario = replace(scenario, coordinator=coordinator)
    runner.run_scenario(scenario, seed=42, max_time_s=0.2)

    assert observed
    sensor_ids = {track["id"] for scan in observed for track in scan}
    truth_ids = {threat.id for threat in scenario.threats}
    assert sensor_ids
    assert sensor_ids.isdisjoint(truth_ids)
    assert all(track_id.startswith("track-") for track_id in sensor_ids)


def test_optimal_assignment_improves_greedy_outcome():
    distances = np.array([[1.0, 2.0], [1.1, 100.0]])
    track_ids = ["track-a", "track-b"]
    greedy = MultiTargetRadar._greedy_assignment(distances, track_ids, 200.0)
    optimal = MultiTargetRadar._optimal_assignment(distances, track_ids, 200.0)
    greedy_cost = sum(distances[index, track_ids.index(track)] for index, track in greedy)
    optimal_cost = sum(distances[index, track_ids.index(track)] for index, track in optimal)
    assert greedy_cost == 101.0
    assert optimal_cost == 3.1
    assert optimal == [(0, "track-b"), (1, "track-a")]


def test_assignment_handles_empty_ungated_and_nonfinite_matrices():
    track_ids = ["track-a", "track-b"]
    for assignment in (
        MultiTargetRadar._greedy_assignment,
        MultiTargetRadar._optimal_assignment,
    ):
        assert assignment(np.empty((0, 2)), track_ids, 5.0) == []
        assert assignment(np.empty((2, 0)), [], 5.0) == []
        assert assignment(np.full((2, 2), 6.0), track_ids, 5.0) == []
        assert assignment(np.full((2, 2), np.nan), track_ids, 5.0) == []


def test_optimal_assignment_matches_exhaustive_minimum():
    from itertools import permutations

    matrices = [
        np.array([[4.0, 2.0, 8.0], [2.0, 3.0, 7.0], [3.0, 1.0, 6.0]]),
        np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
    ]
    track_ids = ["a", "b", "c"]
    for matrix in matrices:
        ids = track_ids[: matrix.shape[1]]
        rows, columns = matrix.shape
        if rows <= columns:
            expected = min(
                sum(matrix[row, choice[row]] for row in range(rows))
                for choice in permutations(range(columns), rows)
            )
        else:
            expected = min(
                sum(matrix[choice[column], column] for column in range(columns))
                for choice in permutations(range(rows), columns)
            )
        pairs = MultiTargetRadar._optimal_assignment(matrix, ids, 100.0)
        actual = sum(matrix[index, ids.index(track)] for index, track in pairs)
        assert actual == expected
        assert len({index for index, _ in pairs}) == len(pairs)
        assert len({track for _, track in pairs}) == len(pairs)
