"""Exhaustive oracle tests for SciPy-free optimal radar assignment."""

from __future__ import annotations

import itertools
import numpy as np
import pytest

import sensors.radar as radar_mod
from sensors.radar import MultiTargetRadar, _linear_sum_assignment_fallback


def _brute_min_cost(cost):
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return 0.0
    best = float("inf")
    if n_rows <= n_cols:
        for cols in itertools.permutations(range(n_cols), n_rows):
            best = min(best, sum(cost[r, cols[r]] for r in range(n_rows)))
    else:
        for rows in itertools.permutations(range(n_rows), n_cols):
            best = min(best, sum(cost[rows[c], c] for c in range(n_cols)))
    return best


def test_fallback_solver_matches_brute_force_rectangular_and_ties():
    rng = np.random.default_rng(20270101)
    cases = 0
    for n_rows in range(1, 6):
        for n_cols in range(1, 7):
            for _ in range(8):
                cost = rng.integers(0, 20, size=(n_rows, n_cols)).astype(float)
                if cases % 3 == 0 and n_cols > 1:
                    cost[0, 0] = cost[0, 1]
                if cases % 5 == 0:
                    cost -= 5.0
                ri, ci = _linear_sum_assignment_fallback(cost)
                assert len(ri) == min(n_rows, n_cols)
                assert list(ri) == sorted(int(r) for r in ri)
                assert len(set(int(r) for r in ri)) == len(ri)
                assert len(set(int(c) for c in ci)) == len(ci)
                total = sum(float(cost[r, c]) for r, c in zip(ri, ci))
                assert total == pytest.approx(_brute_min_cost(cost), abs=1e-9), (cost, ri, ci, total)
                cases += 1


def test_fallback_rejects_nonfinite_or_ndim_like_scipy_contract():
    with pytest.raises(ValueError):
        _linear_sum_assignment_fallback([[1.0, float("nan")], [2.0, 3.0]])
    with pytest.raises(ValueError):
        _linear_sum_assignment_fallback([1.0, 2.0])
    r, c = _linear_sum_assignment_fallback(np.empty((0, 3)))
    assert len(r) == 0 and len(c) == 0


def test_radar_optimal_assignment_uses_exact_fallback_without_scipy(monkeypatch):
    monkeypatch.setattr(radar_mod, "linear_sum_assignment", _linear_sum_assignment_fallback)
    distances = np.array([[1.0, 2.0], [1.1, 100.0]])
    pairs = MultiTargetRadar._optimal_assignment(distances, ["track-a", "track-b"], 200.0)
    assert pairs == [(0, "track-b"), (1, "track-a")]
    nan_mat = np.full((2, 2), np.nan)
    assert MultiTargetRadar._optimal_assignment(nan_mat, ["a", "b"], 5.0) == []


def test_fallback_performance_smoke_large_rectangular_matrix():
    import time
    rng = np.random.default_rng(7)
    mat = rng.uniform(0.0, 100.0, size=(60, 80))
    t0 = time.perf_counter()
    for _ in range(50):
        _linear_sum_assignment_fallback(mat)
    elapsed_ms = (time.perf_counter() - t0) / 50 * 1000.0
    assert elapsed_ms < 100.0, f"60x80 assignment too slow: {elapsed_ms:.2f} ms"
