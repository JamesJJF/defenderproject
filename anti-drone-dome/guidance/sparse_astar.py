"""Standalone heap-based sparse A* and deterministic grid-path following.

Coordinates are integer ``(row, column)`` cells. Only visited cells are stored;
no dense grid or production guidance integration is created.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SparseGrid:
    shape: tuple[int, int]
    blocked: frozenset[tuple[int, int]] = frozenset()

    def __post_init__(self):
        if (
            len(self.shape) != 2
            or any(isinstance(size, bool) or not isinstance(size, int) or size <= 0 for size in self.shape)
        ):
            raise ValueError("grid shape must contain two positive integers")
        object.__setattr__(self, "shape", tuple(self.shape))
        blocked = frozenset(self.blocked)
        for cell in blocked:
            self._validate_cell(cell)
        object.__setattr__(self, "blocked", blocked)

    def _validate_cell(self, cell):
        if (
            not isinstance(cell, tuple)
            or len(cell) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in cell)
        ):
            raise ValueError("grid cells must be integer (row, column) tuples")
        row, column = cell
        if not 0 <= row < self.shape[0] or not 0 <= column < self.shape[1]:
            raise ValueError(f"grid cell {cell} is outside {self.shape}")

    def contains(self, cell):
        row, column = cell
        return 0 <= row < self.shape[0] and 0 <= column < self.shape[1]

    def neighbors(self, cell, *, diagonal=False):
        row, column = cell
        steps = ((0, 1), (1, 0), (0, -1), (-1, 0))
        if diagonal:
            steps += ((1, 1), (1, -1), (-1, -1), (-1, 1))
        for dy, dx in steps:
            neighbor = (row + dy, column + dx)
            if not self.contains(neighbor) or neighbor in self.blocked:
                continue
            if dy and dx:
                if (row + dy, column) in self.blocked or (row, column + dx) in self.blocked:
                    continue
            yield neighbor, math.sqrt(2.0) if dy and dx else 1.0


@dataclass(frozen=True)
class AStarResult:
    path: tuple[tuple[int, int], ...]
    cost: float
    expanded: int


def _heuristic(first, second, diagonal):
    dy = abs(first[0] - second[0])
    dx = abs(first[1] - second[1])
    if diagonal:
        return max(dy, dx) + (math.sqrt(2.0) - 1.0) * min(dy, dx)
    return float(dy + dx)


def find_path(grid, start, goal, *, diagonal=False) -> AStarResult:
    """Return a deterministic minimum-cost path, or an empty no-path result."""
    grid._validate_cell(start)
    grid._validate_cell(goal)
    if start in grid.blocked or goal in grid.blocked:
        raise ValueError("start and goal must be unblocked")
    if start == goal:
        return AStarResult((start,), 0.0, 0)

    start_heuristic = _heuristic(start, goal, diagonal)
    open_heap = [(start_heuristic, start_heuristic, 0.0, start)]
    best_cost = {start: 0.0}
    came_from = {}
    closed = set()
    expanded = 0
    while open_heap:
        _, _, current_cost, current = heapq.heappop(open_heap)
        if current in closed or current_cost != best_cost.get(current):
            continue
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return AStarResult(tuple(reversed(path)), current_cost, expanded)
        closed.add(current)
        expanded += 1
        for neighbor, step_cost in grid.neighbors(current, diagonal=diagonal):
            if neighbor in closed:
                continue
            candidate_cost = current_cost + step_cost
            if candidate_cost >= best_cost.get(neighbor, math.inf):
                continue
            best_cost[neighbor] = candidate_cost
            came_from[neighbor] = current
            heuristic = _heuristic(neighbor, goal, diagonal)
            heapq.heappush(
                open_heap,
                (candidate_cost + heuristic, heuristic, candidate_cost, neighbor),
            )
    return AStarResult((), math.inf, expanded)


class GridController:
    """Follow a planned grid path with normalized two-axis waypoint commands."""

    def __init__(self, grid, *, diagonal=False, waypoint_tolerance=0.25):
        if not math.isfinite(waypoint_tolerance) or waypoint_tolerance <= 0.0:
            raise ValueError("waypoint_tolerance must be finite and positive")
        self.grid = grid
        self.diagonal = bool(diagonal)
        self.waypoint_tolerance = float(waypoint_tolerance)
        self.result = None
        self._next_index = 0

    def plan(self, start, goal) -> AStarResult:
        self.result = find_path(self.grid, start, goal, diagonal=self.diagonal)
        self._next_index = 1 if self.result.path else 0
        return self.result

    @property
    def finished(self):
        return bool(self.result and self.result.path) and self._next_index >= len(self.result.path)

    def command(self, position):
        if self.result is None:
            raise RuntimeError("plan must be called before command")
        if not self.result.path:
            raise RuntimeError("no path is available")
        if len(position) != 2 or not all(math.isfinite(value) for value in position):
            raise ValueError("position must contain two finite coordinates")
        while self._next_index < len(self.result.path):
            waypoint = self.result.path[self._next_index]
            dy = waypoint[0] - float(position[0])
            dx = waypoint[1] - float(position[1])
            distance = math.hypot(dy, dx)
            if distance > self.waypoint_tolerance:
                return (dy / distance, dx / distance)
            self._next_index += 1
        return (0.0, 0.0)
