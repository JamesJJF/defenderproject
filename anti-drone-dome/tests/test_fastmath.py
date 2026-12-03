import math

import numpy as np

from guidance._fastmath import clamp, cross3, dot3, norm3


def test_scalar_primitives_match_numpy_three_vector_operations():
    rng = np.random.default_rng(20261202)
    for _ in range(1000):
        a = rng.normal(size=3) * 100.0
        b = rng.normal(size=3) * 100.0
        assert math.isclose(dot3(a, b), float(np.dot(a, b)), rel_tol=1e-13, abs_tol=1e-10)
        np.testing.assert_allclose(cross3(a, b), np.cross(a, b), rtol=1e-13, atol=1e-10)
        assert math.isclose(norm3(a), float(np.linalg.norm(a)), rel_tol=1e-13, abs_tol=1e-10)


def test_clamp_matches_numpy_boundaries_and_non_finite_values():
    for value in (-100.0, -0.0, 0.0, 0.25, 1.0, 100.0, math.inf, -math.inf):
        assert clamp(value, 0.0, 1.0) == float(np.clip(value, 0.0, 1.0))
    assert math.isnan(clamp(math.nan, 0.0, 1.0))
