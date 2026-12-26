import itertools

import numpy as np
import pytest

from swarm.assignment import hungarian_assignment


def brute_force(cost):
    """Maximum-cardinality, then minimum-total-cost assignment oracle."""
    rows, cols = cost.shape
    best_count = -1
    best_cost = float("inf")
    for count in range(1, min(rows, cols) + 1):
        for selected_cols in itertools.combinations(range(cols), count):
            for selected_rows in itertools.permutations(range(rows), count):
                total = sum(cost[selected_rows[k], selected_cols[k]] for k in range(count))
                if np.isfinite(total) and (
                    count > best_count
                    or (count == best_count and total < best_cost)
                ):
                    best_count = count
                    best_cost = total
    return max(best_count, 0), best_cost if best_count >= 0 else 0.0


def test_hungarian_matches_exhaustive_rectangular_solver():
    rng = np.random.default_rng(20261202)
    for rows in range(1, 5):
        for cols in range(1, 5):
            for _ in range(30):
                cost = rng.integers(0, 30, size=(rows, cols)).astype(float)
                cost[rng.random((rows, cols)) < 0.2] = np.inf
                expected_count, expected_cost = brute_force(cost)
                result = hungarian_assignment(cost)
                assert len(result.pairs) == expected_count, (cost, result)
                assert all(
                    0 <= threat < cost.shape[1] and 0 <= interceptor < cost.shape[0]
                    for threat, interceptor in result.pairs.items()
                ), (cost, result)
                actual = sum(cost[interceptor, threat] for threat, interceptor in result.pairs.items())
                assert actual == pytest.approx(expected_cost), cost
                assert len(set(result.pairs.values())) == len(result.pairs)


def test_hungarian_all_infeasible_returns_empty_assignment():
    result = hungarian_assignment(np.full((3, 2), np.inf))
    assert result.pairs == {}
    assert result.leakers == [0, 1]
    assert result.reserves == [0, 1, 2]


def test_numpy_fallback_matches_exhaustive_rectangular_solver(monkeypatch):
    monkeypatch.setattr("swarm.assignment.linear_sum_assignment", None)
    rng = np.random.default_rng(20261226)
    for rows in range(1, 4):
        for cols in range(1, 4):
            for _ in range(10):
                cost = rng.integers(0, 30, size=(rows, cols)).astype(float)
                cost[rng.random((rows, cols)) < 0.2] = np.inf
                expected_count, expected_cost = brute_force(cost)
                result = hungarian_assignment(cost)
                assert len(result.pairs) == expected_count, (cost, result)
                actual = sum(
                    cost[interceptor, threat]
                    for threat, interceptor in result.pairs.items()
                )
                assert actual == pytest.approx(expected_cost), cost
                assert len(set(result.pairs.values())) == len(result.pairs)
