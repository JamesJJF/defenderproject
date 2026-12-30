"""Standalone observability and exact-discretization diagnostics.

No controller, sensor driver, actuation, or production estimator imports. The
implementation uses NumPy/SciPy only and is intended for offline shadow review.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm


def _finite_array(values, name):
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values")
    return array


def _positive_dt(dt_s):
    try:
        dt_s = float(dt_s)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("dt_s must be finite and positive") from exc
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError("dt_s must be finite and positive")
    return dt_s


def _square(matrix, name):
    matrix = _finite_array(matrix, name)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty square matrix")
    return matrix


def observability_matrix(A, C):
    """Return [C; C A; ...; C A^(n-1)] with strict shape validation."""
    A = _square(A, "A")
    C = _finite_array(C, "C")
    n = A.shape[0]
    if C.ndim != 2 or C.shape[1] != n or C.shape[0] == 0:
        raise ValueError("C must have one or more rows and n columns")
    return np.concatenate([C @ np.linalg.matrix_power(A, index) for index in range(n)], axis=0)


def observability_report(A, C, *, tolerance=1e-10):
    """Report rank, nullity, conditioning, and numerical null-space directions."""
    A = _square(A, "A")
    C = _finite_array(C, "C")
    tolerance = _positive_dt(tolerance)
    matrix = observability_matrix(A, C)
    _, singular_values, right = np.linalg.svd(matrix)
    rank = int(np.sum(singular_values > tolerance))
    positive = singular_values[singular_values > tolerance]
    return {
        "schema": "aegis.estimator-observability.v1",
        "state_dimension": int(A.shape[0]),
        "rank": rank,
        "nullity": int(A.shape[0] - rank),
        "observable": rank == A.shape[0],
        "singular_values": singular_values.tolist(),
        "condition_number": (
            float(positive[0] / positive[-1]) if positive.size else None
        ),
        "unobservable_directions": [right[index].tolist() for index in range(rank, A.shape[0])],
    }


def constant_velocity_matrices(dt_s, *, wind_augmented=False):
    """One-axis position/velocity model with optional independent wind state."""
    dt_s = _positive_dt(dt_s)
    if wind_augmented:
        return (
            np.array([[1.0, dt_s, dt_s], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            np.array([[1.0, 0.0, 0.0]]),
        )
    return np.array([[1.0, dt_s], [0.0, 1.0]]), np.array([[1.0, 0.0]])


def constant_acceleration_matrices(dt_s):
    """One-axis constant-acceleration position/velocity/acceleration model."""
    dt_s = _positive_dt(dt_s)
    return (
        np.array([
            [1.0, dt_s, 0.5 * dt_s * dt_s],
            [0.0, 1.0, dt_s],
            [0.0, 0.0, 1.0],
        ]),
        np.array([[1.0, 0.0, 0.0]]),
    )


def coordinated_turn_jacobian(velocity_xy, turn_rate, dt_s):
    """Exact 2D CT position/velocity/turn-rate Jacobian with zero-turn limit."""
    dt_s = _positive_dt(dt_s)
    turn_rate = float(turn_rate)
    if not math.isfinite(turn_rate):
        raise ValueError("turn_rate must be finite")
    velocity = _finite_array(velocity_xy, "velocity_xy")
    if velocity.shape != (2,):
        raise ValueError("velocity_xy must contain two finite values")
    vx, vy = velocity
    matrix = np.eye(5)
    if abs(turn_rate) < 1e-8:
        matrix[0, 2] = dt_s
        matrix[1, 3] = dt_s
        matrix[0, 4] = -vy * dt_s * dt_s / 2.0
        matrix[1, 4] = vx * dt_s * dt_s / 2.0
        matrix[2, 4] = -vy * dt_s
        matrix[3, 4] = vx * dt_s
    else:
        angle = turn_rate * dt_s
        sine, cosine = math.sin(angle), math.cos(angle)
        sine_over = sine / turn_rate
        one_minus_cos_over = (1.0 - cosine) / turn_rate
        d_sine_over = (dt_s * cosine * turn_rate - sine) / (turn_rate * turn_rate)
        d_one_minus = (dt_s * sine * turn_rate - (1.0 - cosine)) / (turn_rate * turn_rate)
        matrix[0, 2] = sine_over
        matrix[0, 3] = -one_minus_cos_over
        matrix[1, 2] = one_minus_cos_over
        matrix[1, 3] = sine_over
        matrix[0, 4] = vx * d_sine_over - vy * d_one_minus
        matrix[1, 4] = vx * d_one_minus + vy * d_sine_over
        matrix[2, 2] = cosine
        matrix[2, 3] = -sine
        matrix[2, 4] = -vx * dt_s * sine - vy * dt_s * cosine
        matrix[3, 2] = sine
        matrix[3, 3] = cosine
        matrix[3, 4] = vx * dt_s * cosine - vy * dt_s * sine
    measurement = np.zeros((2, 5))
    measurement[0, 0] = 1.0
    measurement[1, 1] = 1.0
    return matrix, measurement


def zoh_discretize(A, B, dt_s):
    """Exact zero-order-hold state and input discretization via matrix exponential."""
    dt_s = _positive_dt(dt_s)
    A = _square(A, "A")
    B = _finite_array(B, "B")
    n = A.shape[0]
    if B.ndim != 2 or B.shape[0] != n:
        raise ValueError("B must have the same row count as A")
    controls = B.shape[1]
    augmented = np.zeros((n + controls, n + controls))
    augmented[:n, :n] = A
    augmented[:n, n:] = B
    exponential = expm(augmented * dt_s)
    return exponential[:n, :n], exponential[:n, n:]


def van_loan_process_covariance(A, G, Q_continuous, dt_s):
    """Exact continuous-white-noise process covariance using the Van Loan method."""
    dt_s = _positive_dt(dt_s)
    A = _square(A, "A")
    G = _finite_array(G, "G")
    Q_continuous = _finite_array(Q_continuous, "Q_continuous")
    n = A.shape[0]
    if G.ndim != 2 or G.shape[0] != n:
        raise ValueError("G must have the same row count as A")
    noise_dimension = G.shape[1]
    if Q_continuous.shape != (noise_dimension, noise_dimension):
        raise ValueError("Q_continuous must match the G noise dimension")
    Q_continuous = 0.5 * (Q_continuous + Q_continuous.T)
    eigenvalues = np.linalg.eigvalsh(Q_continuous)
    if float(np.min(eigenvalues)) < -1e-12:
        raise ValueError("Q_continuous must be positive semidefinite")
    noise = G @ Q_continuous @ G.T
    augmented = np.zeros((2 * n, 2 * n))
    augmented[:n, :n] = -A
    augmented[:n, n:] = noise
    augmented[n:, n:] = A.T
    exponential = expm(augmented * dt_s)
    transition = expm(A * dt_s)
    covariance = transition @ exponential[:n, n:]
    return 0.5 * (covariance + covariance.T)


def white_acceleration_covariance(dt_s, spectral_density=1.0):
    """Analytic position/velocity covariance for scalar white acceleration."""
    dt_s = _positive_dt(dt_s)
    spectral_density = _positive_dt(spectral_density)
    return spectral_density * np.array([
        [dt_s**3 / 3.0, dt_s**2 / 2.0],
        [dt_s**2 / 2.0, dt_s],
    ])


def white_jerk_covariance(dt_s, spectral_density=1.0):
    """Analytic position/velocity/acceleration covariance for scalar white jerk."""
    dt_s = _positive_dt(dt_s)
    spectral_density = _positive_dt(spectral_density)
    return spectral_density * np.array([
        [dt_s**5 / 20.0, dt_s**4 / 8.0, dt_s**3 / 6.0],
        [dt_s**4 / 8.0, dt_s**3 / 3.0, dt_s**2 / 2.0],
        [dt_s**3 / 6.0, dt_s**2 / 2.0, dt_s],
    ])
