"""Space-time A*, dynamic collision, and bounded-search regressions."""

import json
from pathlib import Path

import pytest

from prototypes.spacetime_astar import (
    DynamicObstacle,
    SpaceTimeGrid,
    build_comparison,
    find_space_time_path,
    run_campaign,
    validate_dynamic_path,
)
from prototypes.spacetime_astar.model import segment_distance


def test_static_direct_and_detour_match_sparse_baseline():
    direct = build_comparison(SpaceTimeGrid((4, 4)), (0, 0), (2, 1))
    assert direct["baseline"]["cost"] == 3.0
    assert direct["candidate"]["cost"] == 3.0
    assert direct["candidate"]["dynamic_collisions"] == []
    blocked = frozenset({(0, 2), (1, 2), (2, 2), (3, 2)})
    detour = build_comparison(SpaceTimeGrid((5, 5), blocked), (0, 0), (0, 4))
    assert detour["baseline"]["cost"] == 12.0
    assert detour["candidate"]["cost"] == 12.0
    assert detour["candidate"]["dynamic_collisions"] == []


def test_wait_action_avoids_moving_obstacle_without_collision():
    moving = DynamicObstacle(0, ((1, 0, 1), (2, 5, 5)))
    report = build_comparison(SpaceTimeGrid((1, 3), obstacles=(moving,)), (0, 0), (0, 2))
    assert report["candidate"]["status"] == "FOUND"
    assert report["candidate"]["cost"] == 3.0
    assert report["candidate"]["path"] == ((0, 0, 0), (0, 0, 1), (0, 1, 2), (0, 2, 3))
    assert report["candidate"]["dynamic_collisions"] == []
    assert report["baseline"]["dynamic_collisions"]


def test_swept_crossing_is_detected_even_when_endpoints_are_clear():
    crossing = DynamicObstacle(0, ((0, 0, 1), (1, 0, 0)))
    grid = SpaceTimeGrid((1, 2), obstacles=(crossing,), collision_radius=0.1)
    assert not grid.transition_clear((0, 0), (0, 1), 0)
    assert segment_distance((0, 0), (0, 1), (0, 1), (0, 0)) == 0.0
    collisions = validate_dynamic_path(grid, ((0, 0, 0), (0, 1, 1)))
    assert collisions and collisions[0]["reason"] == "swept collision"


def test_persistent_dynamic_obstacle_returns_no_path_not_hang():
    crossing = DynamicObstacle(0, ((0, 0, 1), (3, 0, 1)))
    result = find_space_time_path(
        SpaceTimeGrid((1, 3), obstacles=(crossing,)), (0, 0), (0, 2), time_limit=5,
    )
    assert result.status == "NO_PATH"
    assert result.path == ()
    assert result.cost is None


def test_expansion_limit_is_explicit_and_bounded():
    result = find_space_time_path(SpaceTimeGrid((2, 2)), (0, 0), (1, 1), max_expansions=1)
    assert result.status == "EXPANSION_LIMIT"
    assert result.expanded == 1
    assert result.path == ()


def test_invalid_configuration_and_occupied_start_fail_closed():
    with pytest.raises(ValueError):
        SpaceTimeGrid((0, 2))
    with pytest.raises(ValueError):
        SpaceTimeGrid((2, 2), collision_radius=0.0)
    with pytest.raises(ValueError):
        DynamicObstacle(0, ((1, 0, 0), (1, 0, 0)))
    with pytest.raises(ValueError):
        find_space_time_path(SpaceTimeGrid((2, 2)), (0, 0), (1, 1), max_expansions=0)
    occupied = DynamicObstacle(0, ((0, 0, 0), (1, 0, 0)))
    with pytest.raises(ValueError, match="occupied"):
        find_space_time_path(SpaceTimeGrid((2, 2), obstacles=(occupied,)), (0, 0), (1, 1))


def test_campaign_is_deterministic_and_candidate_paths_are_collision_free():
    first = run_campaign()
    second = run_campaign()
    assert first == second
    assert len(first) == 6
    assert [report["candidate"]["status"] for report in first] == [
        "FOUND", "FOUND", "FOUND", "NO_PATH", "FOUND", "EXPANSION_LIMIT",
    ]
    for report in first:
        assert report["candidate"]["dynamic_collisions"] == []
        assert report["hardware_actuation_authorized"] is False
        json.dumps(report, allow_nan=False)


def test_prototype_has_no_mission_or_controller_imports():
    source = (
        Path(__file__).parents[1] / "prototypes" / "spacetime_astar" / "model.py"
    ).read_text(encoding="utf-8")
    forbidden = ("from ml.controllers", "from comms", "from integration", "from transport")
    assert not any(line.startswith(forbidden) for line in source.splitlines())
