"""Multi-target radar association, latency, and truth-isolation tests."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sensors.multi_target_radar import MultiTargetRadar, _minimum_cost_assignment, _minimum_cost_assignment_scalar


def _target(identifier, position, *, threat_level="MEDIUM"):
    return {
        "id": identifier,
        "type": "consumer_quad",
        "threat_level": threat_level,
        "position": tuple(position),
        "rcs": 0.05,
    }


def test_tracks_are_independent_and_do_not_copy_truth():
    radar = MultiTargetRadar(noise_std=0.5, seed=7)
    truth_a = (5.0, 0.0, 5.0)
    truth_b = (-5.0, 2.0, 8.0)
    tracks = radar.scan_many([_target("a", truth_a), _target("b", truth_b)])
    assert len(tracks) == 2
    assert all(track["id"].startswith("track-") for track in tracks)
    assert all(track["source"] == "RADAR" for track in tracks)
    assert all("position_variance_m2" in track for track in tracks)
    positions = [track["position_estimate"] for track in tracks]
    assert any(not np.allclose(position, truth_a) for position in positions)
    assert any(not np.allclose(position, truth_b) for position in positions)


def test_latency_withholds_complete_sensor_frames():
    radar = MultiTargetRadar(noise_std=0.0, latency_steps=2, seed=1)
    target = _target("a", (5.0, 0.0, 5.0))
    assert radar.scan_many([target]) == []
    assert radar.scan_many([target]) == []
    assert len(radar.scan_many([target])) == 1


def test_seeded_measurements_are_deterministic():
    targets = [_target("a", (5.0, 0.0, 5.0)), _target("b", (-5.0, 2.0, 8.0))]
    first = MultiTargetRadar(noise_std=0.4, seed=42).scan_many(targets)
    second = MultiTargetRadar(noise_std=0.4, seed=42).scan_many(targets)
    assert first == second


def test_locked_track_coasts_then_expires():
    radar = MultiTargetRadar(noise_std=0.0, seed=2)
    inside = _target("a", (5.0, 0.0, 5.0))
    for _ in range(15):
        tracks = radar.scan_many([inside])
    assert tracks[0]["locked"]
    outside = _target("a", (100.0, 0.0, 5.0))
    coasted = radar.scan_many([outside])[0]
    assert coasted["coasted"]
    assert not coasted["detected"]
    assert coasted["measurement_time_s"] == 14 * radar._dt
    assert coasted["measurement_time_s"] != radar._measurement_time_s()
    for _ in range(31):
        tracks = radar.scan_many([outside])
    assert tracks == []


def test_duplicate_ids_and_excess_targets_fail_closed():
    radar = MultiTargetRadar(noise_std=0.0)
    target = _target("same", (5.0, 0.0, 5.0))
    try:
        radar.scan_many([target, target])
        raise AssertionError("duplicate ids must fail")
    except ValueError:
        pass
    try:
        radar.scan_many([_target(str(i), (5.0, 0.0, 5.0)) for i in range(65)])
        raise AssertionError("unbounded scans must fail")
    except ValueError:
        pass


def test_duplicate_candidates_cannot_claim_one_track():
    radar = MultiTargetRadar(noise_std=0.0, seed=4)
    radar.scan_many([_target("origin", (5.0, 0.0, 5.0))])
    tracks = radar.scan_many([
        _target("copy-a", (5.0, 0.0, 5.0)),
        _target("copy-b", (5.1, 0.0, 5.0)),
    ])
    assert len(tracks) == 2
    assert radar._tracks["track-1"]["hits"] == 2
    assert radar._tracks["track-2"]["hits"] == 1


def test_crossing_targets_keep_unique_one_to_one_assignments():
    radar = MultiTargetRadar(noise_std=0.0, seed=8)
    radar.scan_many([
        _target("left", (-1.0, 0.0, 5.0)),
        _target("right", (1.0, 0.0, 5.0)),
    ])
    tracks = radar.scan_many([
        _target("left", (1.0, 0.0, 5.0)),
        _target("right", (-1.0, 0.0, 5.0)),
    ])
    assert len(tracks) == 2
    assert len({track["id"] for track in tracks}) == 2
    assert all(track["id"].startswith("track-") for track in tracks)


def test_long_run_churn_is_bounded_and_deletes_expired_tracks():
    radar = MultiTargetRadar(noise_std=0.0, seed=10)
    for index in range(80):
        radar.scan_many([_target(f"churn-{index}", (index * 2.0, 0.0, 5.0))])
    metrics = radar.metrics()
    assert metrics["active_tracks"] <= 64
    assert metrics["total_deleted"] > 0
    assert metrics["total_created"] >= metrics["total_deleted"]


def test_gospa_id_switch_and_reacquisition_metrics():
    from sensors.tracking_metrics import gospa, id_switches, reacquisition_latencies

    truth = [{"id": "a", "position": (0.0, 0.0, 0.0)}]
    estimated = [
        {"id": "track-1", "position": (1.0, 0.0, 0.0)},
        {"id": "track-2", "position": (2.0, 0.0, 0.0)},
    ]
    result = gospa(truth, estimated, cutoff=5.0, alpha=2.0)
    assert result["localization"] == 1.0
    assert result["cardinality"] == 2.5
    assert result["total"] == 3.5
    associations = [
        {"a": "track-1"},
        {"a": "track-2"},
        {"a": None},
        {"a": "track-1"},
    ]
    assert id_switches(associations) == 1
    assert reacquisition_latencies(associations) == [1]


def test_hungarian_assignment_beats_greedy():
    cost = [[66, 74, 80], [4, 10, 26], [51, 42, 24]]
    assignment = _minimum_cost_assignment(cost)
    total = sum(cost[row][column] for row, column in assignment)
    assert total == 100
    assert len({row for row, _ in assignment}) == 3
    assert len({column for _, column in assignment}) == 3


def test_assignment_handles_rectangular_and_empty_matrices():
    wide = _minimum_cost_assignment([[1, 2, 3], [4, 5, 6]])
    assert len(wide) == 2
    tall = _minimum_cost_assignment([[1, 2], [3, 4], [5, 6]])
    assert len(tall) == 2
    assert _minimum_cost_assignment([]) == []
    assert _minimum_cost_assignment([[]]) == []


def test_vectorized_assignment_matches_exhaustive_optimum():
    from itertools import permutations

    matrices = [
        [[0, 1, 2], [2, 0, 1], [1, 2, 0]],
        [[4, 2, 2, 1], [2, 4, 1, 2], [2, 1, 4, 2]],
        [[1, 2], [3, 4], [5, 6], [7, 8]],
        [[1, 2, 3, 4], [4, 3, 2, 1]],
    ]
    for matrix in matrices:
        rows, cols = len(matrix), len(matrix[0])
        assignment = _minimum_cost_assignment(matrix)
        actual = sum(matrix[row][column] for row, column in assignment)
        if rows <= cols:
            expected = min(
                sum(matrix[row][choice[row]] for row in range(rows))
                for choice in permutations(range(cols), rows)
            )
        else:
            expected = min(
                sum(matrix[choice[column]][column] for column in range(cols))
                for choice in permutations(range(rows), cols)
            )
        scalar_assignment = _minimum_cost_assignment_scalar(matrix)
        scalar_actual = sum(matrix[row][column] for row, column in scalar_assignment)
        assert actual == expected
        assert scalar_actual == expected
        assert len({row for row, _ in assignment}) == len(assignment)
        assert len({column for _, column in assignment}) == len(assignment)
        assert len({row for row, _ in scalar_assignment}) == len(scalar_assignment)
        assert len({column for _, column in scalar_assignment}) == len(scalar_assignment)


def test_assignment_rejects_nonfinite_and_ragged_costs():
    import pytest

    with pytest.raises(ValueError):
        _minimum_cost_assignment([[1.0, float("nan")]])
    with pytest.raises(ValueError):
        _minimum_cost_assignment([[1.0, 2.0], [3.0]])


def test_uncertain_track_cannot_steal_a_measurement():
    radar = MultiTargetRadar(noise_std=0.1)
    low = radar._new_tracker(np.zeros(3))
    low.P = np.eye(9) * 0.01
    high = radar._new_tracker(np.zeros(3))
    high.P = np.eye(9) * 100.0
    radar._tracks = {
        "high": {"tracker": high},
        "low": {"tracker": low},
    }
    assignments, used = radar._associate([{"position": np.zeros(3)}])
    assert assignments == {0: "low"}
    assert used == {"low"}
