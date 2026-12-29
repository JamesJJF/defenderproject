"""Bounded space-time A* with dynamic swept-collision validation.

Offline adapter against guidance.sparse_astar. No mission, controller, transport,
offboard, arming, actuation, target-selection, or flight-authorization imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math

from guidance.sparse_astar import SparseGrid, find_path

SCHEMA = "aegis.spacetime-astar-ab.v1"
_EPS = 1e-9


def _cross(first, second):
    return first[0] * second[1] - first[1] * second[0]


def _subtract(first, second):
    return (first[0] - second[0], first[1] - second[1])


def _point_segment_distance(point, start, end):
    delta = _subtract(end, start)
    length2 = delta[0] * delta[0] + delta[1] * delta[1]
    if length2 <= _EPS:
        return math.dist(point, start)
    fraction = max(0.0, min(1.0, (
        (point[0] - start[0]) * delta[0] + (point[1] - start[1]) * delta[1]
    ) / length2))
    closest = (start[0] + fraction * delta[0], start[1] + fraction * delta[1])
    return math.dist(point, closest)


def _segments_intersect(a0, a1, b0, b1):
    def orientation(a, b, c):
        return _cross(_subtract(b, a), _subtract(c, a))
    def on_segment(a, b, c):
        return (
            min(a[0], c[0]) - _EPS <= b[0] <= max(a[0], c[0]) + _EPS
            and min(a[1], c[1]) - _EPS <= b[1] <= max(a[1], c[1]) + _EPS
        )
    o1, o2 = orientation(a0, a1, b0), orientation(a0, a1, b1)
    o3, o4 = orientation(b0, b1, a0), orientation(b0, b1, a1)
    if ((o1 > _EPS and o2 < -_EPS) or (o1 < -_EPS and o2 > _EPS)) and (
        (o3 > _EPS and o4 < -_EPS) or (o3 < -_EPS and o4 > _EPS)
    ):
        return True
    return (
        (abs(o1) <= _EPS and on_segment(a0, b0, a1))
        or (abs(o2) <= _EPS and on_segment(a0, b1, a1))
        or (abs(o3) <= _EPS and on_segment(b0, a0, b1))
        or (abs(o4) <= _EPS and on_segment(b0, a1, b1))
    )


def segment_distance(a0, a1, b0, b1):
    if _segments_intersect(a0, a1, b0, b1):
        return 0.0
    return min(
        _point_segment_distance(a0, b0, b1),
        _point_segment_distance(a1, b0, b1),
        _point_segment_distance(b0, a0, a1),
        _point_segment_distance(b1, a0, a1),
    )


@dataclass(frozen=True)
class DynamicObstacle:
    obstacle_id: int
    points: tuple[tuple[int, float, float], ...]

    def __post_init__(self):
        if not isinstance(self.obstacle_id, int) or isinstance(self.obstacle_id, bool) or self.obstacle_id < 0:
            raise ValueError("obstacle_id must be a non-negative integer")
        if not self.points:
            raise ValueError("dynamic obstacle requires at least one point")
        previous = -math.inf
        for time_ns, row, column in self.points:
            if not isinstance(time_ns, int) or isinstance(time_ns, bool) or time_ns < 0:
                raise ValueError("obstacle times must be non-negative integers")
            if time_ns < previous:
                raise ValueError("obstacle times must be ordered")
            if not all(math.isfinite(value) for value in (row, column)):
                raise ValueError("obstacle coordinates must be finite")
            previous = time_ns
        if len({time for time, _, _ in self.points}) != len(self.points):
            raise ValueError("obstacle times must be unique")

    def position(self, time_ns):
        if time_ns <= self.points[0][0]:
            return self.points[0][1], self.points[0][2]
        if time_ns >= self.points[-1][0]:
            return self.points[-1][1], self.points[-1][2]
        for (t0, r0, c0), (t1, r1, c1) in zip(self.points, self.points[1:]):
            if t0 <= time_ns <= t1:
                fraction = (time_ns - t0) / (t1 - t0)
                return r0 + fraction * (r1 - r0), c0 + fraction * (c1 - c0)
        raise RuntimeError("unreachable obstacle interpolation")


@dataclass(frozen=True)
class SpaceTimeGrid:
    shape: tuple[int, int]
    blocked: frozenset = frozenset()
    obstacles: tuple[DynamicObstacle, ...] = ()
    collision_radius: float = 0.25

    def __post_init__(self):
        if (
            len(self.shape) != 2
            or any(isinstance(size, bool) or not isinstance(size, int) or size <= 0 for size in self.shape)
        ):
            raise ValueError("grid shape must contain two positive integers")
        if not math.isfinite(self.collision_radius) or self.collision_radius <= 0.0:
            raise ValueError("collision_radius must be finite and positive")
        object.__setattr__(self, "blocked", frozenset(self.blocked))
        object.__setattr__(self, "obstacles", tuple(self.obstacles))
        for cell in self.blocked:
            self._validate_cell(cell)
        if len({obstacle.obstacle_id for obstacle in self.obstacles}) != len(self.obstacles):
            raise ValueError("obstacle IDs must be unique")

    def _validate_cell(self, cell):
        if (
            not isinstance(cell, tuple) or len(cell) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in cell)
        ):
            raise ValueError("grid cells must be integer (row, column) tuples")
        row, column = cell
        if not 0 <= row < self.shape[0] or not 0 <= column < self.shape[1]:
            raise ValueError(f"grid cell {cell} is outside {self.shape}")

    def clear(self, cell, time_ns):
        row, column = cell
        if not 0 <= row < self.shape[0] or not 0 <= column < self.shape[1] or cell in self.blocked:
            return False
        radius2 = (2.0 * self.collision_radius) ** 2
        for obstacle in self.obstacles:
            position = obstacle.position(time_ns)
            if (row - position[0]) ** 2 + (column - position[1]) ** 2 < radius2 - _EPS:
                return False
        return True

    def transition_clear(self, start, end, time_ns):
        if not self.clear(end, time_ns + 1) or not self.clear(end, time_ns + 2):
            return False
        for obstacle in self.obstacles:
            relative_start = _subtract(start, obstacle.position(time_ns))
            relative_end = _subtract(end, obstacle.position(time_ns + 1))
            distance = segment_distance(relative_start, relative_end, (0.0, 0.0), (0.0, 0.0))
            if distance < 2.0 * self.collision_radius - _EPS:
                return False
        return True


@dataclass(frozen=True)
class SpaceTimeResult:
    path: tuple
    cost: float | None
    expanded: int
    status: str


def _heuristic(cell, goal):
    return abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])


def find_space_time_path(grid, start, goal, *, max_expansions=10000, time_limit=100):
    if not isinstance(max_expansions, int) or isinstance(max_expansions, bool) or max_expansions <= 0:
        raise ValueError("max_expansions must be a positive integer")
    if not isinstance(time_limit, int) or isinstance(time_limit, bool) or time_limit <= 0:
        raise ValueError("time_limit must be a positive integer")
    grid._validate_cell(start)
    grid._validate_cell(goal)
    if start in grid.blocked or goal in grid.blocked:
        raise ValueError("start and goal must be unblocked")
    if not grid.clear(start, 0):
        raise ValueError("start is occupied by a dynamic obstacle")
    if start == goal:
        return SpaceTimeResult(((start[0], start[1], 0),), 0.0, 0, "FOUND")

    initial = (start[0], start[1], 0)
    heap = [(_heuristic(start, goal), _heuristic(start, goal), 0, start[0], start[1], 0)]
    best = {initial: 0}
    came_from = {}
    closed = set()
    expanded = 0
    while heap:
        _, _, cost, row, column, time_ns = heapq.heappop(heap)
        state = (row, column, time_ns)
        if state in closed or cost != best.get(state):
            continue
        if (row, column) == goal:
            path = [state]
            while state in came_from:
                state = came_from[state]
                path.append(state)
            return SpaceTimeResult(tuple(reversed(path)), float(time_ns), expanded, "FOUND")
        if expanded >= max_expansions:
            return SpaceTimeResult((), None, expanded, "EXPANSION_LIMIT")
        closed.add(state)
        expanded += 1
        if time_ns >= time_limit:
            continue
        for dy, dx in ((0, 0), (0, 1), (1, 0), (0, -1), (-1, 0)):
            end = (row + dy, column + dx)
            if not 0 <= end[0] < grid.shape[0] or not 0 <= end[1] < grid.shape[1]:
                continue
            if not grid.transition_clear((row, column), end, time_ns):
                continue
            next_state = (end[0], end[1], time_ns + 1)
            next_cost = time_ns + 1
            if next_state in closed or next_cost >= best.get(next_state, math.inf):
                continue
            best[next_state] = next_cost
            came_from[next_state] = state
            heuristic = _heuristic(end, goal)
            heapq.heappush(heap, (next_cost + heuristic, heuristic, next_cost, end[0], end[1], time_ns + 1))
    return SpaceTimeResult((), None, expanded, "NO_PATH")


def validate_dynamic_path(grid, path):
    collisions = []
    if not path:
        return collisions
    if not grid.clear(path[0][:2], path[0][2]):
        collisions.append({"time": path[0][2], "cell": path[0][:2], "reason": "initial occupancy"})
    for previous, current in zip(path, path[1:]):
        start, end = previous[:2], current[:2]
        time_ns = current[2] - 1
        if current[2] != previous[2] + 1:
            collisions.append({"time": current[2], "cell": end, "reason": "non-unit time transition"})
            continue
        if not grid.clear(end, time_ns + 1) or not grid.clear(end, time_ns + 2):
            collisions.append({"time": current[2], "cell": end, "reason": "future occupancy"})
            continue
        if not grid.transition_clear(start, end, time_ns):
            collisions.append({"time": current[2], "from": start, "to": end, "reason": "swept collision"})
    return collisions


def build_comparison(grid, start, goal, *, max_expansions=10000, time_limit=100):
    sparse_grid = SparseGrid(grid.shape, grid.blocked)
    baseline = find_path(sparse_grid, start, goal)
    candidate = find_space_time_path(grid, start, goal, max_expansions=max_expansions, time_limit=time_limit)
    baseline_states = tuple((row, column, index) for index, (row, column) in enumerate(baseline.path))
    baseline_collisions = validate_dynamic_path(grid, baseline_states)
    candidate_collisions = validate_dynamic_path(grid, candidate.path)
    return {
        "schema": SCHEMA,
        "start": start,
        "goal": goal,
        "baseline": {
            "path": baseline.path,
            "cost": baseline.cost if baseline.path else None,
            "expanded": baseline.expanded,
            "dynamic_collisions": baseline_collisions,
        },
        "candidate": {
            "path": candidate.path,
            "cost": candidate.cost,
            "expanded": candidate.expanded,
            "status": candidate.status,
            "dynamic_collisions": candidate_collisions,
        },
        "hardware_actuation_authorized": False,
        "production_integration": False,
        "interpretation": "Offline deterministic A/B; expansion counts are not wall-time or Orin results.",
    }


def run_campaign():
    reports = []
    reports.append(build_comparison(SpaceTimeGrid((4, 4)), (0, 0), (2, 1)))
    blocked = frozenset({(0, 2), (1, 2), (2, 2), (3, 2)})
    reports.append(build_comparison(SpaceTimeGrid((5, 5), blocked), (0, 0), (0, 4)))
    moving = DynamicObstacle(0, ((1, 0, 1), (2, 5, 5)))
    reports.append(build_comparison(SpaceTimeGrid((1, 3), obstacles=(moving,)), (0, 0), (0, 2)))
    crossing = DynamicObstacle(0, ((0, 0, 1), (3, 0, 1)))
    reports.append(build_comparison(SpaceTimeGrid((1, 3), obstacles=(crossing,)), (0, 0), (0, 2), time_limit=5))
    reports.append(build_comparison(SpaceTimeGrid((3, 3), obstacles=(moving,)), (0, 0), (0, 2)))
    reports.append(build_comparison(SpaceTimeGrid((2, 2)), (0, 0), (1, 1), max_expansions=1))
    return reports
