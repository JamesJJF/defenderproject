"""Fail-closed sensor validation and fusion freshness regressions."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from guidance.setpoint import GuidanceSetpoint  # noqa: E402
from sensors.fusion import TrackFusion  # noqa: E402
from sensors.radar import MultiTargetRadar, RadarNode  # noqa: E402
from sensors.radar_model import (  # noqa: E402
    RadarDetectionModel,
    probability_of_detection,
)


class AlwaysDetects:
    max_range_m = 5000.0

    def p_detect(self, range_m, rcs_m2):
        return 1.0


@pytest.mark.parametrize("range_m", [-1.0, float("nan"), float("inf"), -float("inf")])
def test_detection_model_rejects_invalid_range(range_m):
    assert RadarDetectionModel(max_range_m=25.0).p_detect(range_m, 0.05) == 0.0


@pytest.mark.parametrize("rcs_m2", [0.0, -1.0, float("nan"), float("inf"), -float("inf")])
def test_detection_model_rejects_invalid_rcs(rcs_m2):
    assert RadarDetectionModel(max_range_m=25.0).p_detect(10.0, rcs_m2) == 0.0


def test_nan_snr_fails_closed_without_changing_infinite_limits():
    assert probability_of_detection(float("nan"), 1e-6, 20, 1) == 0.0
    assert probability_of_detection(-np.inf, 1e-6, 20, 1) == 0.1
    assert probability_of_detection(np.inf, 1e-6, 20, 1) == 0.99
    values = probability_of_detection(np.array([np.inf, np.nan]), 1e-6, 20, 1)
    np.testing.assert_allclose(values, [0.99, 0.0])


@pytest.mark.parametrize("component", [np.nan, np.inf, -np.inf])
def test_radar_rejects_nonfinite_positions(component):
    radar = RadarNode(max_range=5000.0, noise_std=0.0, seed=3)
    result = radar._scan_now((component, 0.0, 5.0))
    assert not result["detected"]
    assert radar._tracker is None


@pytest.mark.parametrize("rcs_m2", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_radar_rejects_invalid_rcs(rcs_m2):
    radar = RadarNode(max_range=5000.0, noise_std=0.0, seed=3)
    result = radar._scan_now((100.0, 0.0, 5.0), target_rcs=rcs_m2)
    assert not result["detected"]
    assert radar._tracker is None


def test_multi_target_rejects_invalid_measurements():
    radar = MultiTargetRadar(
        station_pos=(0.0, 0.0, 0.0),
        max_range=500.0,
        noise_std=0.0,
        detection_model=AlwaysDetects(),
        seed=17,
    )
    target = {
        "id": "bad-position",
        "position": (np.nan, 0.0, 5.0),
        "rcs": 0.05,
    }
    with pytest.raises(ValueError, match="position"):
        radar.scan_many([target])
    target["position"] = (100.0, 0.0, 5.0)
    target["rcs"] = np.nan
    with pytest.raises(ValueError, match="rcs"):
        radar.scan_many([target])
    target["rcs"] = 0.05
    with pytest.raises(ValueError, match="timestamp_s"):
        radar.scan_many([target], timestamp_s=np.nan)


def test_fusion_preserves_oldest_measurement_and_conservative_age():
    radar_track = {
        "detected": True,
        "position_estimate": (95.0, 0.0, 10.0),
        "velocity": (50.0, 0.0, 0.0),
        "measurement_time_s": 0.9,
        "position_variance_m2": 0.04,
    }
    camera_track = {
        "detected": True,
        "position_estimate": (75.0, 0.0, 10.0),
        "velocity": (50.0, 0.0, 0.0),
        "measurement_time_s": 0.5,
        "position_variance_m2": 1.0,
        "confidence": 0.8,
    }
    fused = TrackFusion().update(radar_track, camera_track, 0.9, 1.0)
    assert fused["measurement_time_s"] == 0.5
    assert fused["track_age_s"] == 0.5
    assert fused["projected_to_time_s"] == 1.0
    assert fused["position_estimate"][0] == pytest.approx(100.0)


def test_guidance_setpoint_accepts_empty_and_finite_commands():
    assert GuidanceSetpoint().is_empty
    setpoint = GuidanceSetpoint(
        position=(1.0, 2.0, 3.0),
        velocity=(4.0, 5.0, 6.0),
        accel=(7.0, 8.0, 9.0),
        yaw=0.1,
        yaw_rate=0.2,
    )
    assert not setpoint.is_empty


@pytest.mark.parametrize(
    "kwargs",
    [
        {"position": (np.nan, 0.0, 0.0)},
        {"velocity": (np.inf, 0.0, 0.0)},
        {"accel": (-np.inf, 0.0, 0.0)},
        {"yaw": np.nan},
        {"yaw_rate": np.inf},
        {"position": (1.0, 2.0)},
    ],
)
def test_guidance_setpoint_rejects_malformed_commands(kwargs):
    with pytest.raises(ValueError):
        GuidanceSetpoint(**kwargs)
