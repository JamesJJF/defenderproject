"""Unit tests for RAIM integrity gate and sensor calibration suite."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sensors.calibration_suite import (
    allan_deviation,
    calibrate_accelerometer,
    calibrate_camera_pinhole,
    calibrate_gyro_bias,
    calibrate_lidar_clock_offset,
)
from sensors.integrity import IntegrityGate


def test_integrity_gate_rejects_spoof_step_latches_and_recovers():
    gate = IntegrityGate(gate_probability=0.99, latch_after_rejects=3, recover_after_clean=4)
    S = np.diag([4.0, 4.0, 9.0])
    for _ in range(20):
        out = gate.check((0.5, -0.3, 0.4), S)
        assert out["accepted"] is True
    # Large spoof step -> rejected from first frame
    first = gate.check((40.0, 0.0, 0.0), S)
    assert first["accepted"] is False
    assert gate.latched is False
    gate.check((38.0, 1.0, 0.0), S)
    latch_out = gate.check((39.0, -1.0, 0.0), S)
    assert gate.latched is True and latch_out["latched"] is True
    # Even a moderate clean-ish innovation stays rejected while latched
    stay = gate.check((0.1, 0.0, 0.0), S)
    assert stay["accepted"] is False
    # Recovery after clean fixes
    for _ in range(4):
        gate.check((0.05, 0.02, -0.01), S)
    assert gate.latched is False
    clean = gate.check((0.05, 0.0, 0.0), S)
    assert clean["accepted"] is True
    assert clean["horizontal_protection_level_m"] > 0


def test_accelerometer_calibration_recovers_scale_misalignment_and_bias():
    rng = np.random.default_rng(3)
    true_b = np.array([0.35, -0.42, 0.28])
    # 200 random orientations on gravity sphere
    dirs = rng.normal(size=(200, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    g = 9.81 * dirs
    m_meas_inv = np.linalg.inv(np.diag([1.03, 0.97, 1.04]))
    meas = (g - true_b) @ m_meas_inv.T + rng.normal(0, 0.03, size=g.shape)
    res = calibrate_accelerometer(meas, g)
    assert res["calibrated_rmse_mps2"] < res["raw_rmse_mps2"] * 0.2
    # reported metric is 3D vector-norm RMSE (= sqrt(3) * per-axis sigma)
    assert res["calibrated_rmse_mps2"] / math.sqrt(3.0) < 0.032
    assert res["evidence"]["status"] == "design-placeholder"
    assert res["evidence"]["provenance"] == "simulation"


def test_gyro_bias_and_allan_deviation():
    rng = np.random.default_rng(9)
    dt = 0.01
    n = 20000  # 200 s
    bias_true = np.array([0.012, -0.008, 0.005])
    rates = bias_true + rng.normal(0, 0.02, size=(n, 3))
    out = calibrate_gyro_bias(rates, dt)
    assert np.allclose(out["bias_rad_s"], bias_true, atol=0.0005)
    assert out["allan_deviation_rad_s_x_axis"]["1"] < 0.01  # white noise averages down
    ad = allan_deviation(rates[:, 0], dt, taus_s=(0.1, 1.0, 10.0))
    assert ad["1"] < ad["0.1"]  # averaging reduces white-noise Allan deviation
    with pytest.raises(ValueError):
        allan_deviation(rates[:, 0], float("nan"))
    with pytest.raises(ValueError):
        allan_deviation(rates[:, 0], dt, taus_s=(float("nan"),))
    with pytest.raises(ValueError):
        calibrate_gyro_bias(rates, float("nan"))


def test_lidar_clock_offset_calibration_and_observability_guard():
    t_ref = np.linspace(0.0, 20.0, 4000)  # 200 Hz reference velocity
    vel_ref = np.column_stack([
        4.0 * np.sin(2.0 * np.pi * 0.7 * t_ref),
        3.0 * np.cos(2.0 * np.pi * 1.1 * t_ref),
        0.5 * np.sin(2.0 * np.pi * 1.7 * t_ref),
    ])
    b_true = 0.0183  # LiDAR clock is 18.3 ms behind reference -> t_ref = t_local + 0.0183
    t_lidar_local = np.linspace(0.2, 19.7, 1000) - b_true
    # LiDAR velocity at its local timestamps reflects motion at true reference time t_local + b_true
    t_equiv_ref = t_lidar_local + b_true
    vel_lidar = np.column_stack([
        4.0 * np.sin(2.0 * np.pi * 0.7 * t_equiv_ref),
        3.0 * np.cos(2.0 * np.pi * 1.1 * t_equiv_ref),
        0.5 * np.sin(2.0 * np.pi * 1.7 * t_equiv_ref),
    ])
    out = calibrate_lidar_clock_offset(t_lidar_local, vel_lidar, t_ref, vel_ref)
    assert abs(out["offset_s_lidar_to_reference"] - b_true) < 0.0003
    assert out["velocity_rmse_at_offset_mps"] < 0.02

    with pytest.raises(ValueError):
        calibrate_lidar_clock_offset(t_lidar_local, np.ones_like(vel_lidar), t_ref, np.ones_like(vel_ref))


def test_camera_pinhole_dlt_calibration_recovers_intrinsics():
    rng = np.random.default_rng(11)
    fx, fy, cx, cy = 800.0, 815.0, 640.0, 360.0
    # Camera at (0, 0, 10) looking down (-z world): R_wc = diag(1, -1, -1)? Build proper rotation:
    # Camera frame x=world x, y=-world y, z=-world z -> det = -1 invalid; rotate around x by pi: x->x, y->-y, z->-z det=+1!
    r_wc = np.diag([1.0, -1.0, -1.0])
    r_cw = r_wc.T
    cam_pos_w = np.array([2.0, -3.0, 20.0])
    pts = rng.uniform(-15.0, 15.0, size=(60, 3))
    pts[:, 2] = rng.uniform(-2.0, 2.0, size=60)
    pts_c = (pts - cam_pos_w) @ r_cw.T
    uv_clean = np.column_stack([fx * pts_c[:, 0] / pts_c[:, 2] + cx, fy * pts_c[:, 1] / pts_c[:, 2] + cy])
    uv = uv_clean + rng.normal(0.0, 0.4, size=uv_clean.shape)
    out = calibrate_camera_pinhole(pts, uv)
    k_est = np.array(out["intrinsic_matrix_K"])
    assert k_est[0, 0] == pytest.approx(fx, rel=0.03)
    assert k_est[1, 1] == pytest.approx(fy, rel=0.03)
    assert k_est[0, 2] == pytest.approx(cx, abs=25.0)
    assert k_est[1, 2] == pytest.approx(cy, abs=25.0)
    assert out["reprojection_rmse_px"] < 1.0
