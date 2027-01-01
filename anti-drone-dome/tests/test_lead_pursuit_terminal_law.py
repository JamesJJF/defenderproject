"""Unit tests for the opt-in lead_pursuit terminal law in guidance/intercept.py."""

from __future__ import annotations

import numpy as np
import pytest

from guidance.intercept import PurePursuitGuidance
from guidance.setpoint import enu_to_ned, los_yaw_ned


def _straight_case():
    i_state = {"position": (0.0, 0.0, 50.0), "velocity": (0.0, 0.0, 0.0)}
    track = {
        "detected": True,
        "position_estimate": (300.0, 50.0, 60.0),
        "velocity": (20.0, 0.0, 0.0),
        "acceleration": (0.0, 0.0, 0.0),
        "confidence": 0.9,
        "track_confidence": 0.9,
    }
    return i_state, track


def test_lead_pursuit_setpoint_finite_local_ned_and_diagnostics():
    g = PurePursuitGuidance(terminal_law="lead_pursuit", adaptive=False)
    i_state, track = _straight_case()
    sp = g.compute_guidance(i_state, track)
    assert sp.frame == "LOCAL_NED"
    assert g.last_diagnostics["terminal_law"] == "lead_pursuit"
    assert g.last_diagnostics["terminal_lead_cap_s"] == 4.0
    tgo = g.last_diagnostics["terminal_time_to_go_s"]
    assert np.isfinite(tgo) and tgo > 0.0
    assert np.isfinite(g.last_diagnostics["terminal_desired_closing_mps"])
    assert g.last_diagnostics["terminal_desired_closing_mps"] > 0.0
    # Velocity/accel commands are finite and command velocity points toward bounded lead.
    v = np.asarray(sp.velocity, dtype=float)
    a = np.asarray(sp.accel, dtype=float)
    assert np.all(np.isfinite(v)) and np.all(np.isfinite(a))
    assert float(np.linalg.norm(v)) > 1.0
    # APN setpoint velocity = lead_hat * command_speed (mid-course approach speed),
    # while terminal acceleration uses the capped desired_closing for v_des.
    i_pos = np.asarray(i_state["position"], dtype=float)
    p_intercept = np.asarray(track["position_estimate"], dtype=float) + np.asarray(track["velocity"], dtype=float) * 4.0
    d_vec = p_intercept - i_pos
    v_des = d_vec * (68.0 / float(np.linalg.norm(d_vec)))
    assert np.allclose(v, np.asarray(enu_to_ned(tuple(v_des)), dtype=float), atol=1e-9)
    # yaw is toward bounded lead point
    expected_yaw = los_yaw_ned(tuple(i_pos), tuple(p_intercept))
    assert np.isclose(sp.yaw, expected_yaw, atol=1e-9)


def test_lead_cap_changes_bounded_lead_direction():
    i_state, track = _straight_case()
    g1 = PurePursuitGuidance(terminal_law="lead_pursuit", adaptive=False, lead_cap_s=1.0)
    g4 = PurePursuitGuidance(terminal_law="lead_pursuit", adaptive=False, lead_cap_s=4.0)
    v1 = np.asarray(g1.compute_guidance(i_state, track).velocity, dtype=float)
    v4 = np.asarray(g4.compute_guidance(i_state, track).velocity, dtype=float)
    assert not np.allclose(v1, v4)
    assert g1.last_diagnostics["terminal_lead_cap_s"] == 1.0
    assert g4.last_diagnostics["terminal_lead_cap_s"] == 4.0


def test_existing_terminal_laws_still_validate_and_pd_unchanged_shape():
    for law in ("pd", "zem", "auto"):
        g = PurePursuitGuidance(terminal_law=law)
        assert g._terminal_law == law
    with pytest.raises(ValueError):
        PurePursuitGuidance(terminal_law="bogus")
    g = PurePursuitGuidance(terminal_law="pd")
    sp = g.compute_guidance(*_straight_case())
    assert g.last_diagnostics["terminal_law"] == "pd"
    assert "terminal_time_to_go_s" not in g.last_diagnostics
    assert sp.frame == "LOCAL_NED"
    assert np.all(np.isfinite(np.asarray(sp.accel, dtype=float)))


def test_lead_pursuit_terminal_speed_is_capped_near_contact():
    # Stationary target at 5 m: desired closing is clamped to ~2.6 m/s, NOT 68 m/s.
    g = PurePursuitGuidance(terminal_law="lead_pursuit", adaptive=False)
    i_state = {"position": (0.0, 0.0, 50.0), "velocity": (0.0, 0.0, 0.0)}
    track = {
        "detected": True,
        "position_estimate": (5.0, 0.0, 50.0),
        "velocity": (0.0, 0.0, 0.0),
        "acceleration": (0.0, 0.0, 0.0),
        "confidence": 0.9,
        "track_confidence": 0.9,
    }
    sp = g.compute_guidance(i_state, track)
    # Pure-terminal setpoint carries only accel (velocity is None by contract).
    assert sp.velocity is None
    a = np.asarray(sp.accel, dtype=float)
    assert np.all(np.isfinite(a))
    # terminal desired closing is the PD clamp, ~2.6 m/s at 5 m range (not 68 m/s)
    assert g.last_diagnostics["terminal_desired_closing_mps"] == pytest.approx(2.6, abs=1e-9)
    # terminal acceleration uses capped v_des: 4.0 * (2.6 * d_hat - i_vel)
    expected_a_enu = np.array([10.4, 0.0, 0.0])
    assert np.allclose(a, np.asarray(enu_to_ned(tuple(expected_a_enu)), dtype=float), atol=1e-9)


def test_lead_pursuit_rejects_bad_knobs():
    with pytest.raises(ValueError):
        PurePursuitGuidance(terminal_law="lead_pursuit", lead_cap_s=0.0)
    with pytest.raises(ValueError):
        PurePursuitGuidance(terminal_law="lead_pursuit", acc_lead_cap_s=0.0)
    with pytest.raises(ValueError):
        PurePursuitGuidance(terminal_law="lead_pursuit", lead_acc_gain=-0.1)
    with pytest.raises(ValueError):
        PurePursuitGuidance(terminal_law="lead_pursuit", lead_vel_gain=0.0)
