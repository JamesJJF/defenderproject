"""Paired multi-recording acceptance campaign for observation policies.

All variants see identical recordings. Acceptance compares mission outcome,
duration, and observation use; host timing is evidence, not an adoption gate.
"""

from __future__ import annotations

import math
import statistics

import numpy as np

from sensors.observation_policy import ObservationFrame, ObservationPolicy
from validation.observation_replay import (
    RecordedTargetFrame,
    ReplayRecording,
    replay_apn,
)

_SCHEMA = "aegis.observation-policy-campaign.v1"
_STRATEGIES = ("uniform", "salience", "hybrid")


def _recording(
    recording_id,
    position,
    velocity,
    *,
    acceleration=(0.0, 0.0, 0.0),
    lateral_amplitude=0.0,
    frequency=0.8,
    frame_count=180,
    dt_s=1.0 / 30.0,
    cameras=("eo",),
    interceptor_velocity=(5.0, 0.0, 0.0),
):
    frames = []
    for index in range(frame_count):
        now = index * dt_s
        lateral = lateral_amplitude * math.sin(frequency * now)
        lateral_velocity = lateral_amplitude * frequency * math.cos(frequency * now)
        lateral_acceleration = -lateral_amplitude * frequency * frequency * math.sin(frequency * now)
        current_position = tuple(
            position[axis] + velocity[axis] * now + 0.5 * acceleration[axis] * now * now
            for axis in range(3)
        )
        current_position = (
            current_position[0],
            current_position[1] + lateral,
            current_position[2],
        )
        current_velocity = (
            velocity[0] + acceleration[0] * now,
            velocity[1] + acceleration[1] * now + lateral_velocity,
            velocity[2] + acceleration[2] * now,
        )
        current_acceleration = (
            acceleration[0],
            acceleration[1] + lateral_acceleration,
            acceleration[2],
        )
        camera_id = cameras[index % len(cameras)]
        observation = ObservationFrame(
            index=index,
            timestamp_s=now,
            camera_id=camera_id,
            motion_score=float(np.linalg.norm(current_acceleration)),
            quality=1.0 if camera_id == "eo" else 0.9,
        )
        frames.append(RecordedTargetFrame(
            observation,
            current_position,
            current_velocity,
            current_acceleration,
        ))
    return ReplayRecording(
        recording_id,
        (0.0, 0.0, position[2]),
        interceptor_velocity,
        tuple(frames),
    )


def campaign_recordings(frame_count=180, dt_s=1.0 / 30.0):
    """Return six deterministic approach, maneuver, rate, and camera cases."""
    return (
        _recording(
            "straight-approach",
            (30.0, 8.0, 10.0),
            (-3.0, -0.5, 0.0),
            frame_count=frame_count,
            dt_s=dt_s,
        ),
        _recording(
            "sinusoidal-maneuver",
            (30.0, 8.0, 10.0),
            (-3.0, -0.5, 0.0),
            lateral_amplitude=1.5,
            frame_count=frame_count,
            dt_s=dt_s,
        ),
        _recording(
            "accelerating-crossing",
            (35.0, -12.0, 11.0),
            (-4.0, 1.5, 0.0),
            acceleration=(0.0, 0.45, 0.0),
            frame_count=frame_count,
            dt_s=dt_s,
        ),
        _recording(
            "fast-lateral-crossing",
            (20.0, -20.0, 9.0),
            (-1.0, 5.0, 0.0),
            lateral_amplitude=2.0,
            frequency=1.1,
            frame_count=frame_count,
            dt_s=dt_s,
            interceptor_velocity=(6.0, 0.0, 0.0),
        ),
        _recording(
            "low-rate-approach",
            (25.0, 5.0, 8.0),
            (-2.5, -0.3, 0.0),
            frame_count=frame_count,
            dt_s=1.0 / 15.0,
        ),
        _recording(
            "dual-camera-maneuver",
            (32.0, 10.0, 12.0),
            (-3.2, -0.7, 0.05),
            lateral_amplitude=1.0,
            frequency=0.6,
            frame_count=frame_count,
            dt_s=dt_s,
            cameras=("eo", "thermal"),
        ),
    )


def _percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def _distribution(values):
    return {
        "p50": _percentile(values, 0.50) if values else 0.0,
        "p95": _percentile(values, 0.95) if values else 0.0,
        "p99": _percentile(values, 0.99) if values else 0.0,
        "max": max(values, default=0.0),
        "samples_ms": values,
    }


def _aggregate(results):
    durations = [result["duration_s"] for result in results]
    separations = [result["minimum_separation_m"] for result in results]
    iteration_samples = [
        sample
        for result in results
        for sample in result["iteration_latency"]["samples_ms"]
    ]
    guidance_samples = [
        sample
        for result in results
        for sample in result["guidance_latency"]["samples_ms"]
    ]
    return {
        "episodes": len(results),
        "intercepted": sum(result["outcome"] == "intercepted" for result in results),
        "intercept_rate": statistics.fmean(result["outcome"] == "intercepted" for result in results),
        "outcomes": {
            name: sum(result["outcome"] == name for result in results)
            for name in ("intercepted", "breach", "timeout")
        },
        "mean_duration_s": statistics.fmean(durations),
        "duration_p95_s": _percentile(durations, 0.95),
        "mean_minimum_separation_m": statistics.fmean(separations),
        "minimum_separation_p95_m": _percentile(separations, 0.95),
        "total_selected_frames": sum(result["selected_frames"] for result in results),
        "total_tokens_used": sum(result["tokens_used"] for result in results),
        "maximum_observation_age_s": max(result["maximum_observation_age_s"] for result in results),
        "mean_confidence": statistics.fmean(result["mean_confidence"] for result in results),
        "policy_selection_ms_p95": _percentile(
            [result["policy_selection_ms"] for result in results], 0.95
        ),
        "iteration_latency": _distribution(iteration_samples),
        "guidance_latency": _distribution(guidance_samples),
    }


def _bootstrap_ci(values, seed, samples=2000):
    if not values:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=float)
    means = np.mean(rng.choice(array, size=(samples, len(array)), replace=True), axis=1)
    return [float(value) for value in np.percentile(means, [2.5, 97.5])]


def _paired(episodes, candidate, seed):
    rows = [episode["variants"] for episode in episodes]
    baseline = [row["apn_every_frame"] for row in rows]
    candidate_rows = [row[candidate] for row in rows]
    deltas = {}
    for metric in ("duration_s", "minimum_separation_m", "selected_frames", "tokens_used"):
        values = [
            candidate_result[metric] - baseline_result[metric]
            for baseline_result, candidate_result in zip(baseline, candidate_rows)
        ]
        deltas[metric] = {
            "mean_candidate_minus_baseline": statistics.fmean(values),
            "bootstrap_mean_95_ci": _bootstrap_ci(values, seed),
        }
    baseline_tokens = sum(result["tokens_used"] for result in baseline)
    candidate_tokens = sum(result["tokens_used"] for result in candidate_rows)
    return {
        "paired_recordings": len(rows),
        "mission_regressions": sum(
            (
                baseline_result["outcome"] == "intercepted"
                and candidate_result["outcome"] != "intercepted"
            )
            or (
                baseline_result["outcome"] != "breach"
                and candidate_result["outcome"] == "breach"
            )
            for baseline_result, candidate_result in zip(baseline, candidate_rows)
        ),
        "intercept_rate_delta": (
            statistics.fmean(result["outcome"] == "intercepted" for result in candidate_rows)
            - statistics.fmean(result["outcome"] == "intercepted" for result in baseline)
        ),
        "duration_p95_delta_s": (
            _percentile([result["duration_s"] for result in candidate_rows], 0.95)
            - _percentile([result["duration_s"] for result in baseline], 0.95)
        ),
        "observation_reduction": (
            1.0 - candidate_tokens / baseline_tokens if baseline_tokens else 0.0
        ),
        "metric_deltas": deltas,
    }


def _acceptance(paired, thresholds):
    gates = {
        "no_mission_regression": {
            "actual": paired["mission_regressions"],
            "threshold": 0,
            "passed": paired["mission_regressions"] == 0,
        },
        "intercept_rate_not_worse": {
            "actual": paired["intercept_rate_delta"],
            "threshold": 0.0,
            "passed": paired["intercept_rate_delta"] >= 0.0,
        },
        "duration_p95_within_budget": {
            "actual": paired["duration_p95_delta_s"],
            "threshold": thresholds["maximum_duration_p95_delta_s"],
            "passed": paired["duration_p95_delta_s"] <= thresholds["maximum_duration_p95_delta_s"],
        },
        "observation_reduction_met": {
            "actual": paired["observation_reduction"],
            "threshold": thresholds["minimum_observation_reduction"],
            "passed": paired["observation_reduction"] >= thresholds["minimum_observation_reduction"],
        },
    }
    return {"passed": all(gate["passed"] for gate in gates.values()), "gates": gates}


def run_campaign(
    recordings,
    *,
    frame_budget=30,
    token_budget=180,
    temporal_decay_s=0.25,
    maximum_duration_p95_delta_s=0.25,
    minimum_observation_reduction=0.25,
    seed=20261227,
):
    """Run every-frame, uniform, salience, and hybrid policies pairwise."""
    recordings = tuple(recordings)
    if not recordings:
        raise ValueError("campaign requires at least one recording")
    identifiers = [recording.recording_id for recording in recordings]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("recording identifiers must be unique")
    if maximum_duration_p95_delta_s < 0.0 or not math.isfinite(maximum_duration_p95_delta_s):
        raise ValueError("maximum duration delta must be finite and non-negative")
    if (
        not math.isfinite(minimum_observation_reduction)
        or not 0.0 <= minimum_observation_reduction <= 1.0
    ):
        raise ValueError("minimum observation reduction must be in [0, 1]")

    episodes = []
    for recording in recordings:
        variants = {"apn_every_frame": None}
        for strategy in _STRATEGIES:
            variants[f"{strategy}_budget"] = ObservationPolicy(
                frame_budget=frame_budget,
                token_budget=token_budget,
                temporal_decay_s=temporal_decay_s,
                sampling_strategy=strategy,
                camera_weights=recording.camera_weights,
            )
        episodes.append({
            "recording": {
                "recording_id": recording.recording_id,
                "sha256": recording.fingerprint(),
                "frames": len(recording.frames),
                "duration_s": recording.duration_s,
            },
            "variants": {
                name: replay_apn(recording, policy)
                for name, policy in variants.items()
            },
        })

    names = ("apn_every_frame",) + tuple(f"{strategy}_budget" for strategy in _STRATEGIES)
    aggregates = {
        name: _aggregate([episode["variants"][name] for episode in episodes])
        for name in names
    }
    paired = {
        name: _paired(episodes, name, seed + index)
        for index, name in enumerate(names[1:])
    }
    thresholds = {
        "maximum_duration_p95_delta_s": maximum_duration_p95_delta_s,
        "minimum_observation_reduction": minimum_observation_reduction,
    }
    acceptance = {
        name: _acceptance(result, thresholds)
        for name, result in paired.items()
    }
    passing = [name for name, result in acceptance.items() if result["passed"]]
    recommended = (
        max(
            passing,
            key=lambda name: (
                paired[name]["observation_reduction"],
                -paired[name]["duration_p95_delta_s"],
            ),
        )
        if passing
        else None
    )
    duration_preferred = (
        min(passing, key=lambda name: paired[name]["duration_p95_delta_s"])
        if passing
        else None
    )
    latency_preferred = (
        min(passing, key=lambda name: aggregates[name]["iteration_latency"]["p95"])
        if passing
        else None
    )
    return {
        "schema": _SCHEMA,
        "configuration": {
            "frame_budget": frame_budget,
            "token_budget": token_budget,
            "temporal_decay_s": temporal_decay_s,
            "bootstrap_seed": seed,
            "acceptance_thresholds": thresholds,
        },
        "episodes": episodes,
        "aggregate": aggregates,
        "paired": paired,
        "acceptance": acceptance,
        "recommended_variant": recommended,
        "duration_preferred_variant": duration_preferred,
        "iteration_latency_preferred_variant": latency_preferred,
        "interpretation": (
            "Paired counterfactual point-mass replays on identical synthetic target "
            "recordings. Recommendation selects the passing variant with greatest "
            "token reduction, then smallest p95 duration delta. Separate duration "
            "and iteration-latency leaders expose multi-objective trade-offs. Host "
            "latency is reported but not used as an acceptance gate. This is not "
            "flight evidence."
        ),
    }
