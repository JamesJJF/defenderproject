from __future__ import annotations

import numpy as np
import pytest

from prototypes.reachability.relative_model import ReachabilityConfig, relative_capture_reachable, two_phase_capture
from prototypes.reachability.shadow_terminal_qp import (
    TerminalQPConfig,
    _control_response,
    _rollout,
    shadow_terminal_control,
)


def test_two_phase_capture_has_bounded_segments_and_zero_terminal_velocity():
    config = ReachabilityConfig(horizon_s=2.0, max_acceleration_mps2=30.0, contact_radius_m=0.1)
    result = two_phase_capture(2.0, 0.0, config)
    assert result["feasible"] is True
    first = result["first_time_s"]
    second = result["second_time_s"]
    a1 = result["first_acceleration_mps2"]
    a2 = result["second_acceleration_mps2"]
    assert abs(a1) <= result["axis_acceleration_limit_mps2"]
    assert abs(a2) <= result["axis_acceleration_limit_mps2"]
    assert a1 * first + a2 * second == pytest.approx(0.0)


def test_reachability_rejects_impossible_and_nonfinite_states():
    config = ReachabilityConfig(horizon_s=0.2, max_acceleration_mps2=1.0, contact_radius_m=0.01)
    assert two_phase_capture(100.0, 0.0, config)["feasible"] is False
    assert relative_capture_reachable([np.nan, 0.0, 0.0], [0.0, 0.0, 0.0], config)["feasible"] is False


def test_analytic_control_response_matches_direct_rollout():
    steps = 8
    for index in range(steps):
        basis = np.zeros(steps)
        basis[index] = 1.0
        free_position, free_velocity = _rollout(1.0, 0.5, 0.0, np.zeros(steps), 0.05)
        final_position, final_velocity = _rollout(1.0, 0.5, 0.0, basis, 0.05)
        position_response, velocity_response = _control_response(steps, index, 0.05)
        assert position_response == pytest.approx(free_position - final_position)
        assert velocity_response == pytest.approx(free_velocity - final_velocity)


def test_qp_zero_state_is_accepted_without_control():
    result = shadow_terminal_control(np.zeros(3), np.zeros(3))
    assert result.mode == "SHADOW_QP_ACCEPTED"
    assert np.linalg.norm(result.acceleration_mps2) == pytest.approx(0.0, abs=1e-8)
    assert result.hardware_actuation_authorized is False


def test_qp_capture_satisfies_accuracy_and_speed_gates():
    result = shadow_terminal_control(np.array([2.0, 0.0, 0.0]), np.zeros(3))
    assert result.mode == "SHADOW_QP_ACCEPTED"
    assert result.terminal_position_error_m <= 1.0
    assert result.terminal_speed_mps <= 5.0
    assert np.all(np.isfinite(result.acceleration_mps2))
    assert np.all(np.abs(result.acceleration_mps2) <= 90.0)


def test_qp_rejects_infeasible_accuracy_and_uses_bounded_pd():
    config = TerminalQPConfig(max_acceleration_mps2=1e-6, contact_radius_m=1e-6, capture_speed_mps=1e-6)
    result = shadow_terminal_control(np.array([100.0, 0.0, 0.0]), np.zeros(3), config=config)
    assert result.mode == "PD_FALLBACK"
    assert np.linalg.norm(result.acceleration_mps2) <= config.max_acceleration_mps2


def test_qp_nonfinite_input_fails_to_finite_pd():
    result = shadow_terminal_control(np.array([np.nan, 0.0, 0.0]), np.zeros(3))
    assert result.mode == "PD_FALLBACK"
    assert np.all(np.isfinite(result.acceleration_mps2))


def test_qp_deadline_falls_back_without_unbounded_work():
    config = TerminalQPConfig(deadline_ms=1e-9)
    result = shadow_terminal_control(np.array([2.0, 0.0, 0.0]), np.zeros(3), config=config)
    assert result.mode == "PD_FALLBACK"
    assert result.reason == "deadline exceeded"
    assert len(result.solve_times_ms) >= 1


def test_qp_solver_iteration_cap_is_bounded():
    config = TerminalQPConfig(max_iterations=1)
    result = shadow_terminal_control(np.array([2.0, 0.0, 0.0]), np.zeros(3), config=config)
    assert result.mode in {"SHADOW_QP_ACCEPTED", "PD_FALLBACK"}
    assert all(value is None or value <= 1 for value in result.iterations)


def test_configuration_rejects_invalid_values():
    with pytest.raises(ValueError):
        TerminalQPConfig(max_iterations=0)
    with pytest.raises(ValueError):
        TerminalQPConfig(horizons_s=(2.0, 1.0))
    with pytest.raises(ValueError):
        ReachabilityConfig(horizon_s=0.0)
