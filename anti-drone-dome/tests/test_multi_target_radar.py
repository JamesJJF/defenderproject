"""Multi-target radar association, latency, and truth-isolation tests."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sensors.multi_target_radar import MultiTargetRadar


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
    assert {track["id"] for track in tracks} == {"a", "b"}
    assert all(track["source"] == "RADAR" for track in tracks)
    assert all("position_variance_m2" in track for track in tracks)
    assert any(not np.allclose(track["position_estimate"], truth_a) for track in tracks if track["id"] == "a")
    assert any(not np.allclose(track["position_estimate"], truth_b) for track in tracks if track["id"] == "b")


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
    assert radar.scan_many([outside])[0]["coasted"]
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
