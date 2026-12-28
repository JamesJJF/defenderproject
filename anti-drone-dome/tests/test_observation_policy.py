"""Regression tests for standalone observation budgeting."""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sensors.observation_policy import ObservationFrame, ObservationPolicy


def _frames(count=6, *, camera="eo", token_cost=1):
    return tuple(
        ObservationFrame(index, float(index), camera, token_cost)
        for index in range(count)
    )


def test_all_mode_is_deterministic_and_bypasses_budgets():
    frames = _frames(5, token_cost=4)
    policy = ObservationPolicy(mode="all", frame_budget=1, token_budget=1)
    first = policy.select(frames)
    second = policy.select(frames)
    assert first == second
    assert first.frames == frames
    assert first.tokens_used == 20


def test_uniform_sampling_covers_endpoints_within_frame_budget():
    selection = ObservationPolicy(frame_budget=3).select(_frames(7))
    assert tuple(frame.index for frame in selection.frames) == (0, 3, 6)
    assert selection.tokens_used == 3


def test_token_budget_skips_unaffordable_frames():
    frames = (
        ObservationFrame(0, 0.0, "eo", token_cost=4),
        ObservationFrame(1, 1.0, "eo", token_cost=2),
        ObservationFrame(2, 2.0, "eo", token_cost=3),
    )
    selection = ObservationPolicy(frame_budget=3, token_budget=6).select(frames)
    assert tuple(frame.index for frame in selection.frames) == (0, 1)
    assert selection.tokens_used == 6


def test_salience_uses_motion_and_camera_weights():
    frames = (
        ObservationFrame(0, 0.0, "wide", motion_score=0.5),
        ObservationFrame(1, 1.0, "zoom", motion_score=0.5),
        ObservationFrame(2, 2.0, "wide", motion_score=2.0),
    )
    policy = ObservationPolicy(
        frame_budget=1,
        sampling_strategy="salience",
        camera_weights={"wide": 1.0, "zoom": 2.0},
    )
    assert policy.select(frames).frames == (frames[1],)


def test_temporal_decay_rewards_freshness_and_decays_confidence():
    frames = (
        ObservationFrame(0, 0.0, "eo", motion_score=0.2),
        ObservationFrame(1, 1.0, "eo", motion_score=0.2),
        ObservationFrame(2, 2.0, "eo", motion_score=0.2),
    )
    policy = ObservationPolicy(
        frame_budget=2,
        temporal_decay_s=1.0,
        sampling_strategy="salience",
    )
    selection = policy.select(frames)
    assert tuple(frame.index for frame in selection.frames) == (0, 2)
    assert policy.confidence(frames[0], 0.0) == 1.0
    assert policy.confidence(frames[0], 1.0) == pytest.approx(math.exp(-1.0))


def test_hybrid_combines_freshness_anchors_and_salience():
    frames = tuple(
        ObservationFrame(index, float(index), "eo", motion_score=5.0 if index == 4 else 0.0)
        for index in range(9)
    )
    policy = ObservationPolicy(frame_budget=4, sampling_strategy="hybrid")
    first = policy.select(frames)
    second = policy.select(frames)
    assert first == second
    assert len(first.frames) == 4
    assert first.tokens_used == 4
    assert {0, 4, 8} <= {frame.index for frame in first.frames}


def test_selection_is_timestamp_ordered_even_when_indices_are_not():
    frames = (
        ObservationFrame(9, 0.0, "eo"),
        ObservationFrame(2, 1.0, "eo"),
        ObservationFrame(7, 2.0, "eo"),
    )
    selection = ObservationPolicy(frame_budget=2).select(frames)
    assert selection.frames == (frames[0], frames[2])


def test_empty_sequence_is_allowed():
    selection = ObservationPolicy().select(())
    assert selection.frames == ()
    assert selection.tokens_used == 0


def test_invalid_configuration_and_frames_fail_closed():
    with pytest.raises(ValueError, match="mode"):
        ObservationPolicy(mode="unknown")
    with pytest.raises(ValueError, match="sampling_strategy"):
        ObservationPolicy(sampling_strategy="random")
    with pytest.raises(ValueError, match="frame_budget"):
        ObservationPolicy(frame_budget=0)
    with pytest.raises(ValueError, match="token_budget"):
        ObservationPolicy(token_budget=0)
    with pytest.raises(ValueError, match="temporal_decay"):
        ObservationPolicy(temporal_decay_s=0.0)
    with pytest.raises(ValueError, match="camera_weights"):
        ObservationPolicy(camera_weights={})
    with pytest.raises(ValueError, match="frame index"):
        ObservationFrame(True, 0.0, "eo")
    with pytest.raises(ValueError, match="token_cost"):
        ObservationFrame(0, 0.0, "eo", token_cost=1.5)
    with pytest.raises(ValueError, match="quality"):
        ObservationFrame(0, 0.0, "eo", quality=2.0)
    with pytest.raises(ValueError, match="no weight"):
        ObservationPolicy().select(_frames(1, camera="infrared"))
    with pytest.raises(ValueError, match="no weight"):
        ObservationPolicy().confidence(ObservationFrame(0, 0.0, "infrared"), 0.0)


def test_duplicate_and_reversed_sequences_are_rejected():
    duplicated = (
        ObservationFrame(0, 0.0, "eo"),
        ObservationFrame(0, 1.0, "eo"),
    )
    with pytest.raises(ValueError, match="unique"):
        ObservationPolicy().select(duplicated)
    reversed_time = (
        ObservationFrame(0, 1.0, "eo"),
        ObservationFrame(1, 0.0, "eo"),
    )
    with pytest.raises(ValueError, match="non-decreasing"):
        ObservationPolicy().select(reversed_time)
