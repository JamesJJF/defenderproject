from __future__ import annotations

import json

import numpy as np
import pytest

from prototypes.estimator_utils.observability_zoh import (
    constant_acceleration_matrices,
    constant_velocity_matrices,
    coordinated_turn_jacobian,
    observability_matrix,
    observability_report,
    van_loan_process_covariance,
    white_acceleration_covariance,
    white_jerk_covariance,
    zoh_discretize,
)
from prototypes.imm_estimator.estimator_3d import Full3DIMMEstimator, FullIMMConfig


def test_cv_ca_observable_but_independent_wind_state_is_not():
    cv_A, cv_C = constant_velocity_matrices(0.05)
    cv = observability_report(cv_A, cv_C)
    assert cv["rank"] == 2 and cv["nullity"] == 0 and cv["observable"] is True

    ca_A, ca_C = constant_acceleration_matrices(0.05)
    ca = observability_report(ca_A, ca_C)
    assert ca["rank"] == 3 and ca["nullity"] == 0 and ca["observable"] is True

    wind_A, wind_C = constant_velocity_matrices(0.05, wind_augmented=True)
    wind = observability_report(wind_A, wind_C)
    assert wind["rank"] == 2 and wind["nullity"] == 1 and wind["observable"] is False
    direction = np.array([0.0, -1.0, 1.0])
    assert observability_matrix(wind_A, wind_C) @ direction == pytest.approx(np.zeros(3))
    json.dumps(wind, allow_nan=False)


def test_ct_jacobian_is_observable_and_zero_turn_limit_matches_cv():
    A, C = coordinated_turn_jacobian([3.0, 4.0], 0.2, 0.05)
    report = observability_report(A, C)
    assert report["rank"] == 5 and report["observable"] is True
    zero_A, _ = coordinated_turn_jacobian([3.0, 4.0], 0.0, 0.05)
    assert zero_A[0, 2] == pytest.approx(0.05)
    assert zero_A[1, 3] == pytest.approx(0.05)
    assert zero_A[0, 4] == pytest.approx(-4.0 * 0.05**2 / 2.0)
    assert zero_A[1, 4] == pytest.approx(3.0 * 0.05**2 / 2.0)
    assert zero_A[2, 4] == pytest.approx(-4.0 * 0.05)
    assert zero_A[3, 4] == pytest.approx(3.0 * 0.05)


def _ct_propagate(state, dt):
    x, y, vx, vy, omega = state
    if abs(omega) < 1e-12:
        return np.array([x + vx * dt, y + vy * dt, vx, vy, omega])
    angle = omega * dt
    sine, cosine = np.sin(angle), np.cos(angle)
    return np.array([
        x + vx * sine / omega - vy * (1.0 - cosine) / omega,
        y + vx * (1.0 - cosine) / omega + vy * sine / omega,
        vx * cosine - vy * sine,
        vx * sine + vy * cosine,
        omega,
    ])


def test_ct_jacobian_matches_exact_propagation_first_order():
    state = np.array([10.0, -2.0, 3.0, 4.0, 0.2])
    A, _ = coordinated_turn_jacobian(state[2:4], state[4], 0.05)
    perturbation = np.array([1e-8, -2e-8, 3e-8, 2e-8, -1e-8])
    actual = _ct_propagate(state + perturbation, 0.05) - _ct_propagate(state, 0.05)
    assert actual == pytest.approx(A @ perturbation, abs=1e-10)


def test_zoh_cv_ca_transitions_and_input_responses_match_analytic():
    dt = 0.05
    cv_A = np.array([[0.0, 1.0], [0.0, 0.0]])
    F_cv, G_cv = zoh_discretize(cv_A, np.array([[0.0], [1.0]]), dt)
    assert F_cv == pytest.approx(constant_velocity_matrices(dt)[0])
    assert G_cv == pytest.approx(np.array([[0.5 * dt**2], [dt]]))

    ca_A = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    F_ca, G_ca = zoh_discretize(ca_A, np.array([[0.0], [0.0], [1.0]]), dt)
    assert F_ca == pytest.approx(constant_acceleration_matrices(dt)[0])
    assert G_ca == pytest.approx(np.array([[dt**3 / 6.0], [dt**2 / 2.0], [dt]]))


def test_van_loan_covariance_matches_analytic_white_noise_models():
    dt = 0.05
    cv_A = np.array([[0.0, 1.0], [0.0, 0.0]])
    cv = van_loan_process_covariance(cv_A, np.array([[0.0], [1.0]]), np.array([[1.0]]), dt)
    assert cv == pytest.approx(white_acceleration_covariance(dt), abs=1e-12)
    np.linalg.cholesky(cv)

    ca_A = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    ca = van_loan_process_covariance(ca_A, np.array([[0.0], [0.0], [1.0]]), np.array([[5.0]]), dt)
    assert ca == pytest.approx(white_jerk_covariance(dt, 5.0), abs=1e-12)
    np.linalg.cholesky(ca)


def test_current_experimental_cv_ca_transition_and_jerk_parity():
    dt = 0.05
    estimator = Full3DIMMEstimator()
    mean = np.zeros(10)
    for axis in range(3):
        cv_indices = [axis, axis + 3]
        cv_transition = estimator._transition_matrix(0, mean, dt)[np.ix_(cv_indices, cv_indices)]
        assert cv_transition == pytest.approx(constant_velocity_matrices(dt)[0])

        ca_indices = [axis, axis + 3, axis + 6]
        ca_transition = estimator._transition_matrix(1, mean, dt)[np.ix_(ca_indices, ca_indices)]
        assert ca_transition == pytest.approx(constant_acceleration_matrices(dt)[0])
        process = estimator._process_covariance(dt, 1)[np.ix_(ca_indices, ca_indices)]
        process -= np.diag([
            estimator.config.process_variance_position_m2 * dt * dt,
            estimator.config.process_variance_velocity_m2ps2 * dt * dt,
            0.0,
        ])
        assert process == pytest.approx(
            white_jerk_covariance(dt, estimator.config.process_noise_jerk), abs=1e-12
        )


def test_invalid_shapes_nonfinite_values_and_covariance_inputs_fail_closed():
    for function, args in (
        (observability_matrix, (np.zeros((2, 3)), np.eye(2))),
        (constant_velocity_matrices, (0.0,)),
        (constant_acceleration_matrices, (float("nan"),)),
        (coordinated_turn_jacobian, ([1.0], 0.1, 0.05)),
        (coordinated_turn_jacobian, ([1.0, 2.0], float("inf"), 0.05)),
        (zoh_discretize, (np.eye(2), np.zeros((3, 1)), 0.05)),
        (white_acceleration_covariance, (-0.1,)),
        (white_jerk_covariance, (0.05, 0.0)),
    ):
        with pytest.raises(ValueError):
            function(*args)
    with pytest.raises(ValueError):
        van_loan_process_covariance(
            np.eye(2), np.eye(2), np.diag([1.0, -1.0]), 0.05
        )
