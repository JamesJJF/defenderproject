"""Regression tests for identical-recording observation-policy A/B replay."""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sensors.observation_policy import ObservationPolicy
from validation.observation_replay import (
    compare_policies,
    recording_from_dict,
    replay_apn,
    synthetic_recording,
)


def test_recording_round_trip_preserves_identity():
    recording = synthetic_recording(frame_count=12)
    restored = recording_from_dict(recording.to_dict())
    assert restored == recording
    assert restored.fingerprint() == recording.fingerprint()


def test_apn_baseline_is_deterministic_on_identical_recording():
    recording = synthetic_recording()
    first = replay_apn(recording)
    second = replay_apn(recording)
    for result in (first, second):
        assert result["outcome"] == "intercepted"
        assert result["duration_s"] == pytest.approx(1.5)
        assert result["minimum_separation_m"] == pytest.approx(0.9768702729826095)
        assert result["selected_frames"] == 45
        assert result["tokens_used"] == 45
        assert result["maximum_observation_age_s"] == 0.0
        assert result["mean_confidence"] == 1.0


def test_policy_variant_respects_budgets_and_retains_full_latency_samples():
    recording = synthetic_recording()
    policy = ObservationPolicy(
        frame_budget=10,
        token_budget=10,
        sampling_strategy="uniform",
    )
    result = replay_apn(recording, policy)
    assert result["outcome"] == "intercepted"
    assert result["selected_frames"] <= 10
    assert result["tokens_used"] <= 10
    assert result["maximum_observation_age_s"] > 0.0
    assert result["mean_confidence"] < 1.0
    assert len(result["iteration_latency"]["samples_ms"]) == result["iterations"]
    for name in ("iteration_latency", "guidance_latency"):
        timing = result[name]
        assert 0.0 <= timing["p50"] <= timing["p95"] <= timing["p99"] <= timing["max"]
        assert all(math.isfinite(value) and value >= 0.0 for value in timing["samples_ms"])


def test_comparison_uses_one_recording_fingerprint_for_all_variants():
    recording = synthetic_recording(frame_count=60)
    report = compare_policies(recording, {
        "baseline": None,
        "budgeted": ObservationPolicy(frame_budget=5, token_budget=5),
    })
    assert report["schema"] == "aegis.observation-policy-replay.v1"
    assert report["recording"]["sha256"] == recording.fingerprint()
    assert set(report["variants"]) == {"baseline", "budgeted"}
    assert "Counterfactual" in report["interpretation"]


def test_invalid_replay_inputs_fail_closed():
    with pytest.raises(ValueError, match="frame_count"):
        synthetic_recording(frame_count=1)
    with pytest.raises(ValueError, match="schema"):
        recording_from_dict({"schema": "wrong"})
    with pytest.raises(TypeError, match="recording"):
        replay_apn({})
    with pytest.raises(TypeError, match="policy"):
        replay_apn(synthetic_recording(frame_count=2), policy=object())
