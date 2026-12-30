"""Bounded per-recovery measurement and post-reset acceptance trace audit.

Ground truth appears only under scoring-only fields and is never supplied to the
estimator or controller. The controller and environment dynamics are unchanged.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from prototypes.imm_estimator.estimator_3d import Full3DIMMEstimator, FullIMMConfig


@dataclass(frozen=True, slots=True)
class RecoveryTraceConfig:
    max_events: int = 64
    post_reset_measurements: int = 5

    def __post_init__(self):
        for name in ("max_events", "post_reset_measurements"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


class RecoveryTraceCollector:
    """Bounded event storage with an explicit post-reset observation window."""

    def __init__(self, config=RecoveryTraceConfig()):
        self.config = config
        self.events = []
        self.active = None
        self.observed_events = 0
        self.dropped_events = 0

    def start(self, event):
        self.observed_events += 1
        if self.active is not None:
            self._close("superseded_by_recovery")
        if len(self.events) >= self.config.max_events:
            self.dropped_events += 1
            return False
        event["post_reset_updates"] = []
        event["completion"] = "pending"
        self.events.append(event)
        self.active = event
        return True

    def record(self, update):
        if self.active is None:
            return False
        self.active["post_reset_updates"].append(update)
        if len(self.active["post_reset_updates"]) >= self.config.post_reset_measurements:
            self._close("post_reset_window_complete")
        return True

    def finish(self):
        if self.active is not None:
            self._close("episode_end")

    def _close(self, reason):
        self.active["completion"] = reason
        self.active = None


def finite_float(value, name):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def finite_vector(values, name):
    array = np.asarray(values, dtype=float)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain three finite values")
    return [float(value) for value in array]


def rms(values):
    values = list(values)
    return float(np.sqrt(np.mean(np.square(values)))) if values else None


def percentile(values, quantile):
    values = list(values)
    return float(np.percentile(values, quantile)) if values else None


def measurement_trace(env, timestamp_s, measurement):
    """Capture the selected channel and scoring-only noise/latency decomposition."""
    measurement = finite_vector(measurement, "measurement")
    history = list(env._sensor_history)
    if not history:
        raise ValueError("sensor history is empty")
    sensor_age_s = finite_float(env.sensor_age_s, "sensor_age_s")
    dt_s = finite_float(env.dt, "environment dt")
    if sensor_age_s < 0.0 or dt_s <= 0.0:
        raise ValueError("sensor age must be non-negative and environment dt positive")
    latency_steps = min(
        len(history) - 1, int(round(sensor_age_s / dt_s))
    )
    capture_truth = finite_vector(history[-(latency_steps + 1)], "capture truth")
    current_truth = finite_vector(env.intruder_position, "current truth")
    measurement_array = np.asarray(measurement)
    capture_array = np.asarray(capture_truth)
    current_array = np.asarray(current_truth)
    return {
        "measurement_m": measurement,
        "association": {
            "mode": "single_target_delayed_measurement",
            "candidate_count": 1,
            "selected_channel": "InterceptionEnv.sensed_intruder_position",
            "association_performed": False,
            "sensor_capture_time_s": finite_float(timestamp_s, "timestamp_s"),
            "sensor_age_s": sensor_age_s,
            "latency_steps": latency_steps,
            "track_confidence": finite_float(env.track_confidence, "track_confidence"),
        },
        "scoring_only": {
            "capture_truth_position_m": capture_truth,
            "current_truth_position_m": current_truth,
            "measurement_noise_error_m": finite_float(
                np.linalg.norm(measurement_array - capture_array), "measurement noise error"
            ),
            "latency_motion_error_m": finite_float(
                np.linalg.norm(capture_array - current_array), "latency motion error"
            ),
            "measurement_total_error_m": finite_float(
                np.linalg.norm(measurement_array - current_array), "measurement total error"
            ),
        },
    }


def prediction_snapshot(estimator, measurement, dt_s):
    """Return a non-mutating fused/model prediction and reset-gate diagnostics."""
    measurement = finite_vector(measurement, "measurement")
    dt_s = finite_float(dt_s, "update dt")
    if dt_s <= 0.0:
        raise ValueError("update dt must be positive")
    current_mean, _ = estimator._fuse(
        estimator._probabilities, estimator._means, estimator._covariances
    )
    prior, means, covariances = estimator._mixed_predictions(dt_s)
    fused_mean, fused_covariance = estimator._fuse(prior, means, covariances)
    measurement_array = np.asarray(measurement, dtype=float)
    return {
        "state_timestamp_s": finite_float(
            estimator.last_update_timestamp_s, "estimator state timestamp"
        ),
        "current_fused_position_m": finite_vector(current_mean[:3], "current fused position"),
        "fused_predicted_position_m": finite_vector(fused_mean[:3], "fused prediction"),
        "model_predicted_positions_m": {
            name: finite_vector(means[index, :3], f"{name} prediction")
            for index, name in enumerate(("cv", "ca", "ct"))
        },
        "fused_position_covariance_diag_m2": finite_vector(
            np.diag(fused_covariance)[:3], "position covariance diagonal"
        ),
        "reset_gate_distance_m": finite_float(
            np.linalg.norm(measurement_array - current_mean[:3]), "reset gate distance"
        ),
        "reset_gate_threshold_m": finite_float(
            estimator.config.recovery_max_position_step_m, "reset gate threshold"
        ),
    }


def update_outcome(before, after):
    if after["accepted_samples"] > before["accepted_samples"]:
        return "accepted"
    if after["rejected_samples"] > before["rejected_samples"]:
        return "rejected"
    if after["invalid_samples"] > before["invalid_samples"]:
        return "invalid"
    return "unchanged"


def counters(estimator):
    return {
        "accepted_samples": estimator.accepted_samples,
        "rejected_samples": estimator.rejected_samples,
        "invalid_samples": estimator.invalid_samples,
        "recovery_reinitializations": estimator.recovery_reinitializations,
        "recovery_position_gate_rejections": estimator.recovery_position_gate_rejections,
    }


def post_update_record(estimator, health, measurement, before, outcome=None):
    estimate = estimator.estimate()
    capture_truth = np.asarray(measurement["scoring_only"]["capture_truth_position_m"])
    record = {
        "measurement_m": measurement["measurement_m"],
        "association": measurement["association"],
        "outcome": outcome or update_outcome(before, health),
        "state_timestamp_s": finite_float(
            estimator.last_update_timestamp_s, "estimator state timestamp"
        ),
        "fresh": bool(health["fresh"]),
        "stale": bool(health["stale"]),
        "last_nis": finite_float(health["last_nis"], "last NIS"),
        "model_nis": finite_vector(health["model_nis"], "model NIS"),
        "last_error": health["last_error"],
        "estimated_position_m": finite_vector(estimate["position_m"], "estimated position"),
        "estimated_position_error_m": finite_float(
            np.linalg.norm(np.asarray(estimate["position_m"]) - capture_truth),
            "estimated position error",
        ),
        "accepted_samples": estimator.accepted_samples,
        "rejected_samples": estimator.rejected_samples,
        "invalid_samples": estimator.invalid_samples,
        "scoring_only": measurement["scoring_only"],
    }
    return record


def run_trace_episode(case, seed, *, trace_config=RecoveryTraceConfig(), ct_turn_noise=0.1, recovery_kinematics="zero", recovery_covariance="full"):
    from ml.environment import InterceptionEnv
    from scripts.early_selector_controller import EarlySelectorController

    env = InterceptionEnv(
        pattern=case.scenario.profile,
        intruder_type=case.scenario.intruder_type,
        domain_randomization=True,
        residual_apn=False,
        observation_version="v2",
        procedural_scenarios=False,
        curriculum_level=1.0,
        fixed_scenario=case.scenario,
    )
    controller = EarlySelectorController()
    observation, _ = env.reset(seed=seed)
    estimator_config = FullIMMConfig(
        measurement_variance_m2=float(env.environment["radar_noise_std_m"]) ** 2,
        recovery_mode="reset",
        recovery_kinematics_mode=recovery_kinematics,
        recovery_covariance_mode=recovery_covariance,
        residual_wind_estimation=False,
        wind_mps=(0.0, 0.0, 0.0),
        ct_turn_rate_spectral_noise=ct_turn_noise,
    )
    collector = RecoveryTraceCollector(trace_config)
    estimator = None
    last_measurement_timestamp = None
    if env._track_estimator._measurements:
        timestamp, position = env._track_estimator._measurements[-1]
        estimator = Full3DIMMEstimator(estimator_config, initial_position=position)
        estimator.update(position, env.dt, timestamp)
        last_measurement_timestamp = timestamp
    terminated = truncated = False
    while not (terminated or truncated):
        action = controller.predict(observation, env)
        observation, _reward, terminated, truncated, _info = env.step(action)
        if not env._track_estimator._measurements:
            continue
        timestamp, position = env._track_estimator._measurements[-1]
        if estimator is None:
            estimator = Full3DIMMEstimator(estimator_config, initial_position=position)
            estimator.update(position, env.dt, timestamp)
            last_measurement_timestamp = timestamp
            continue
        if timestamp <= last_measurement_timestamp:
            continue
        state_timestamp = estimator.last_update_timestamp_s
        update_dt = timestamp - (
            state_timestamp if state_timestamp is not None else last_measurement_timestamp
        )
        measurement = measurement_trace(env, timestamp, position)
        prediction = prediction_snapshot(estimator, position, update_dt)
        before = counters(estimator)
        health = estimator.update(position, update_dt, timestamp)
        after = counters(estimator)
        outcome = update_outcome(before, health)
        record = post_update_record(estimator, health, measurement, before, outcome)
        recovery_started = (
            after["recovery_reinitializations"] > before["recovery_reinitializations"]
            or after["recovery_position_gate_rejections"] > before["recovery_position_gate_rejections"]
        )
        if recovery_started:
            if after["recovery_position_gate_rejections"] > before["recovery_position_gate_rejections"]:
                decision = "position_gate_reject"
            elif health["last_error"] == "persistent NIS inconsistency; bounded recovery reinitialization":
                decision = "measurement_reset"
            else:
                decision = "bounded_covariance_inflation"
            prediction["pre_prediction_position_error_m"] = finite_float(
                np.linalg.norm(
                    np.asarray(prediction["fused_predicted_position_m"])
                    - np.asarray(measurement["scoring_only"]["capture_truth_position_m"])
                ),
                "pre-prediction position error",
            )
            collector.start({
                "scenario_id": case.case_id,
                "seed": int(seed),
                "event_index": collector.observed_events,
                "decision": decision,
                "update_dt_s": finite_float(update_dt, "update dt"),
                "pre_update": prediction,
                "update": record,
                "association": measurement["association"],
                "scoring_only": measurement["scoring_only"],
            })
        else:
            collector.record(record)
        last_measurement_timestamp = timestamp
    if estimator is None:
        raise RuntimeError(f"No valid measurements for {case.case_id} seed {seed}")
    collector.finish()
    return {
        "scenario_id": case.case_id,
        "seed": int(seed),
        "observed_recovery_events": collector.observed_events,
        "stored_recovery_events": len(collector.events),
        "dropped_recovery_events": collector.dropped_events,
        "events": collector.events,
        "final_counters": counters(estimator),
    }


def summarize_episodes(episodes):
    events = [event for episode in episodes for event in episode["events"]]
    post_updates = [update for event in events for update in event["post_reset_updates"]]
    outcomes = Counter(update["outcome"] for update in post_updates)
    total_updates = sum(outcomes.values())
    gate_distances = [event["pre_update"]["reset_gate_distance_m"] for event in events]
    return {
        "episodes": len(episodes),
        "observed_recovery_events": sum(item["observed_recovery_events"] for item in episodes),
        "stored_recovery_events": len(events),
        "dropped_recovery_events": sum(item["dropped_recovery_events"] for item in episodes),
        "recovery_decisions": dict(Counter(event["decision"] for event in events)),
        "association_modes": dict(Counter(event["association"]["mode"] for event in events)),
        "association_performed_events": sum(
            bool(event["association"]["association_performed"]) for event in events
        ),
        "gate_threshold_exceeded_events": sum(
            event["pre_update"]["reset_gate_distance_m"]
            > event["pre_update"]["reset_gate_threshold_m"]
            for event in events
        ),
        "reset_gate_distance_mean_m": statistics.fmean(gate_distances) if gate_distances else None,
        "reset_gate_distance_p95_m": percentile(gate_distances, 95),
        "reset_gate_distance_max_m": max(gate_distances) if gate_distances else None,
        "measurement_noise_error_rmse_m": rms(
            event["scoring_only"]["measurement_noise_error_m"] for event in events
        ),
        "latency_motion_error_rmse_m": rms(
            event["scoring_only"]["latency_motion_error_m"] for event in events
        ),
        "measurement_total_error_rmse_m": rms(
            event["scoring_only"]["measurement_total_error_m"] for event in events
        ),
        "pre_prediction_position_error_rmse_m": rms(
            event["pre_update"]["pre_prediction_position_error_m"] for event in events
        ),
        "post_update_position_error_rmse_m": rms(
            event["update"]["estimated_position_error_m"] for event in events
        ),
        "post_reset_update_outcomes": dict(outcomes),
        "post_reset_accepted_fraction": (
            outcomes["accepted"] / total_updates if total_updates else None
        ),
        "trace_completions": dict(Counter(event["completion"] for event in events)),
    }


def main():
    from ml.stress_scenarios import load_campaign

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-start", type=int, default=2000000)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--scenarios", default="baseline-direct")
    parser.add_argument("--ct-turn-noise", type=float, default=0.1)
    parser.add_argument("--recovery-kinematics", choices=("zero", "preserve_velocity", "preserve_all"), default="zero")
    parser.add_argument("--recovery-covariance", choices=("full", "position_only", "measurement_position"), default="full")
    parser.add_argument("--max-events", type=int, default=64)
    parser.add_argument("--post-reset-measurements", type=int, default=5)
    args = parser.parse_args()
    if args.repeats <= 0:
        raise ValueError("repeats must be positive")
    trace_config = RecoveryTraceConfig(args.max_events, args.post_reset_measurements)
    repo = Path(__file__).resolve().parents[2]
    campaign = load_campaign(str(repo / "scenario_data" / "regression_campaign_v1.json"))
    selected = {item.strip() for item in args.scenarios.split(",") if item.strip()}
    episodes = []
    for case_index, case in enumerate(campaign["cases"]):
        if case.case_id not in selected:
            continue
        for repeat in range(args.repeats):
            seed = args.seed_start + case_index * 10000 + repeat
            episodes.append(run_trace_episode(
                case, seed, trace_config=trace_config, ct_turn_noise=args.ct_turn_noise,
                recovery_kinematics=args.recovery_kinematics,
                recovery_covariance=args.recovery_covariance
            ))
            print(f"Traced {case.case_id} seed {seed}", flush=True)
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    report = {
        "schema": "aegis.recovery-measurement-trace.v1",
        "software_revision": revision,
        "seed_start": args.seed_start,
        "episodes_per_scenario": args.repeats,
        "ct_turn_rate_spectral_noise": args.ct_turn_noise,
        "recovery_kinematics_mode": args.recovery_kinematics,
        "recovery_covariance_mode": args.recovery_covariance,
        "trace_config": {
            "max_events": trace_config.max_events,
            "post_reset_measurements": trace_config.post_reset_measurements,
        },
        "summary": summarize_episodes(episodes),
        "episodes": episodes,
        "interpretation": (
            "Read-only recovery tracing on BLUE delayed/noisy measured-sensor replays. "
            "Ground truth is scoring-only and never enters the estimator or controller. "
            "The replay has one direct target channel and no multi-object association. "
            "This is not controller, mission, real-time, hardware, or flight acceptance."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
