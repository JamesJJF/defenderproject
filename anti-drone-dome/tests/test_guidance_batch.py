"""Scalar-equivalence checks for vectorized guidance and assignment."""

import numpy as np
import pytest

from guidance.intercept import PurePursuitGuidance
from swarm.assignment import _pair_cost, build_cost_matrix


def _interceptor(position, velocity, energy=0.9):
    return {
        "position": position,
        "velocity": velocity,
        "energy_remaining_fraction": energy,
    }


def _threat(position, velocity, acceleration, confidence=0.85, detected=True):
    return {
        "position_estimate": position,
        "velocity": velocity,
        "acceleration": acceleration,
        "track_confidence": confidence,
        "detected": detected,
    }


def test_batch_cost_matrix_matches_scalar_pairs_and_preserves_state():
    rng = np.random.default_rng(20261203)
    guidance = PurePursuitGuidance()
    interceptors = [
        _interceptor(
            tuple(rng.uniform(-250.0, 250.0, 3) + (0.0, 0.0, 120.0)),
            tuple(rng.uniform(-35.0, 35.0, 3)),
            energy=float(rng.uniform(0.0, 1.0)),
        )
        for _ in range(20)
    ]
    threats = [
        _threat(
            tuple(rng.uniform(-2000.0, 2000.0, 3) + (0.0, 0.0, 300.0)),
            tuple(rng.uniform(-55.0, 55.0, 3)),
            tuple(rng.uniform(-25.0, 25.0, 3)),
            confidence=float(rng.uniform(0.0, 1.0)),
            detected=bool(rng.random() > 0.1),
        )
        for _ in range(50)
    ]
    scalar = np.full((20, 50), np.inf)
    scalar_intercept = np.full((20, 50), np.inf)
    for i, interceptor in enumerate(interceptors):
        for j, threat in enumerate(threats):
            scalar[i, j] = _pair_cost(interceptor, threat, guidance)
            scalar_intercept[i, j] = guidance.time_to_intercept(interceptor, threat)

    before = guidance.last_diagnostics.copy()
    batched_intercept = guidance.time_to_intercept_many(interceptors, threats)
    np.testing.assert_allclose(
        batched_intercept, scalar_intercept, rtol=1e-8, atol=1e-8
    )
    batched = build_cost_matrix(interceptors, threats, guidance)
    np.testing.assert_allclose(batched, scalar, rtol=1e-8, atol=1e-8)
    assert guidance.last_diagnostics == before


def test_batch_covers_linear_roots_and_empty_shapes():
    guidance = PurePursuitGuidance()
    assert guidance.time_to_intercept_many([], []).shape == (0, 0)
    assert build_cost_matrix([], [], guidance).shape == (0, 0)
    threat = _threat((100.0, 0.0, 100.0), (65.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    interceptor = _interceptor((0.0, 0.0, 100.0), (0.0, 0.0, 0.0))
    assert guidance.time_to_intercept_many([interceptor], []).shape == (1, 0)
    assert guidance.time_to_intercept_many([], [threat]).shape == (0, 1)
    assert build_cost_matrix([interceptor], [], guidance).shape == (1, 0)
    assert build_cost_matrix([], [threat], guidance).shape == (0, 1)

    speed = guidance._design_speed_mps
    interceptor = _interceptor((0.0, 0.0, 100.0), (0.0, 0.0, 0.0))
    threat = _threat((100.0, 0.0, 100.0), (speed, 0.0, 0.0), (0.0, 0.0, 0.0))
    scalar = guidance.time_to_intercept(interceptor, threat)
    batched = guidance.time_to_intercept_many([interceptor], [threat])[0]
    assert batched == pytest.approx(scalar, rel=1e-10, abs=1e-10)
