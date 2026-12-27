"""Exact-grid and controller regressions for standalone sparse A*."""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from guidance.sparse_astar import GridController, SparseGrid, find_path


def test_direct_path_is_exact_and_deterministic():
    grid = SparseGrid((4, 4))
    expected = ((0, 0), (0, 1), (1, 1), (2, 1))
    first = find_path(grid, (0, 0), (2, 1))
    second = find_path(grid, (0, 0), (2, 1))
    assert first == second
    assert first.path == expected
    assert first.cost == 3.0
    assert first.expanded == 3


def test_obstacle_detour_has_optimal_cost_and_no_blocked_cells():
    grid = SparseGrid((5, 5), frozenset({(0, 2), (1, 2), (2, 2), (3, 2)}))
    result = find_path(grid, (0, 0), (0, 4))
    assert result.path[0] == (0, 0)
    assert result.path[-1] == (0, 4)
    assert result.cost == 12.0
    assert len(result.path) == 13
    assert all(cell not in grid.blocked for cell in result.path)
    for first, second in zip(result.path, result.path[1:]):
        assert abs(first[0] - second[0]) + abs(first[1] - second[1]) == 1


def test_start_goal_and_no_path_behavior():
    grid = SparseGrid((3, 3), frozenset({(0, 1), (1, 1), (2, 1)}))
    assert find_path(grid, (0, 0), (0, 0)).cost == 0.0
    no_path = find_path(grid, (0, 0), (0, 2))
    assert no_path.path == ()
    assert math.isinf(no_path.cost)
    with pytest.raises(ValueError, match="unblocked"):
        find_path(grid, (0, 1), (0, 2))
    with pytest.raises(ValueError, match="outside"):
        find_path(grid, (-1, 0), (0, 2))


def test_diagonal_cost_and_corner_cutting_rule():
    open_grid = SparseGrid((2, 2))
    diagonal = find_path(open_grid, (0, 0), (1, 1), diagonal=True)
    assert diagonal.path == ((0, 0), (1, 1))
    assert diagonal.cost == pytest.approx(math.sqrt(2.0))

    blocked_grid = SparseGrid((2, 2), frozenset({(0, 1), (1, 0)}))
    assert find_path(blocked_grid, (0, 0), (1, 1), diagonal=True).path == ()


def test_sparse_grid_does_not_materialize_dense_cells():
    grid = SparseGrid((1_000_000, 1_000_000))
    result = find_path(grid, (0, 0), (0, 2))
    assert result.path == ((0, 0), (0, 1), (0, 2))
    assert result.expanded == 2


def test_invalid_grid_and_tolerance_are_rejected():
    with pytest.raises(ValueError, match="shape"):
        SparseGrid((0, 4))
    with pytest.raises(ValueError, match="integer"):
        SparseGrid((2, 2), frozenset({(0.5, 1)}))
    with pytest.raises(ValueError, match="waypoint_tolerance"):
        GridController(SparseGrid((2, 2)), waypoint_tolerance=0.0)


def test_controller_tracks_waypoints_and_finishes():
    controller = GridController(SparseGrid((2, 3)), waypoint_tolerance=0.1)
    controller.plan((0, 0), (0, 2))
    assert controller.command((0.0, 0.0)) == (0.0, 1.0)
    assert controller.command((0.0, 1.0)) == (0.0, 1.0)
    assert controller.command((0.0, 2.0)) == (0.0, 0.0)
    assert controller.finished


def test_controller_requires_a_plan_and_valid_position():
    controller = GridController(SparseGrid((2, 2)))
    with pytest.raises(RuntimeError, match="plan"):
        controller.command((0.0, 0.0))
    controller.plan((0, 0), (1, 1))
    with pytest.raises(ValueError, match="finite"):
        controller.command((math.nan, 0.0))
    blocked = GridController(SparseGrid((2, 2), frozenset({(0, 1), (1, 0)})))
    blocked.plan((0, 0), (1, 1))
    with pytest.raises(RuntimeError, match="no path"):
        blocked.command((0.0, 0.0))
