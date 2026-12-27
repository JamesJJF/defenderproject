"""Regression tests for paired observation-policy acceptance campaigns."""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from validation.observation_campaign import (
    _acceptance,
    campaign_recordings,
    run_campaign,
)


def test_campaign_recordings_are_diverse_and_uniquely_identified():
    recordings = campaign_recordings(frame_count=20)
    assert len(recordings) == 6
    assert len({recording.recording_id for recording in recordings}) == 6
    assert len({recording.fingerprint() for recording in recordings}) == 6
    low_rate = next(recording for recording in recordings if recording.recording_id == "low-rate-approach")
    assert low_rate.frames[1].observation.timestamp_s == pytest.approx(1.0 / 15.0)
    dual = next(recording for recording in recordings if recording.recording_id == "dual-camera-maneuver")
    assert {frame.observation.camera_id for frame in dual.frames} == {"eo", "thermal"}


def test_campaign_preserves_pairing_latency_and_acceptance_evidence():
    recordings = campaign_recordings(frame_count=60)[:2]
    report = run_campaign(
        recordings,
        frame_budget=10,
        token_budget=60,
        maximum_duration_p95_delta_s=5.0,
    )
    assert report["schema"] == "aegis.observation-policy-campaign.v1"
    assert len(report["episodes"]) == 2
    assert {
        "recommended_variant",
        "duration_preferred_variant",
        "iteration_latency_preferred_variant",
    } <= set(report)
    if report["recommended_variant"] is not None:
        assert report["acceptance"][report["recommended_variant"]]["passed"]
    assert set(report["aggregate"]) == {
        "apn_every_frame", "uniform_budget", "salience_budget", "hybrid_budget"
    }
    for name, paired in report["paired"].items():
        assert paired["paired_recordings"] == 2
        assert paired["metric_deltas"]["duration_s"]["bootstrap_mean_95_ci"]
        assert report["acceptance"][name]["passed"] == all(
            gate["passed"] for gate in report["acceptance"][name]["gates"].values()
        )
    for episode in report["episodes"]:
        assert episode["recording"]["sha256"]
        for result in episode["variants"].values():
            assert len(result["iteration_latency"]["samples_ms"]) == result["iterations"]
    expected_samples = sum(
        result["iterations"]
        for episode in report["episodes"]
        for result in [episode["variants"]["hybrid_budget"]]
    )
    assert len(report["aggregate"]["hybrid_budget"]["iteration_latency"]["samples_ms"]) == expected_samples
    json.dumps(report, allow_nan=False)


def test_acceptance_gates_are_explicit_and_fail_closed():
    paired = {
        "mission_regressions": 0,
        "intercept_rate_delta": 0.0,
        "duration_p95_delta_s": 0.1,
        "observation_reduction": 0.5,
    }
    thresholds = {
        "maximum_duration_p95_delta_s": 0.25,
        "minimum_observation_reduction": 0.25,
    }
    assert _acceptance(paired, thresholds)["passed"]
    failed = dict(paired, observation_reduction=0.1)
    result = _acceptance(failed, thresholds)
    assert not result["passed"]
    assert not result["gates"]["observation_reduction_met"]["passed"]


def test_invalid_campaign_configuration_is_rejected():
    with pytest.raises(ValueError, match="at least one"):
        run_campaign(())
    recording = campaign_recordings(frame_count=5)[0]
    with pytest.raises(ValueError, match="unique"):
        run_campaign((recording, recording))
    with pytest.raises(ValueError, match="observation reduction"):
        run_campaign((recording,), minimum_observation_reduction=2.0)
