"""Paired shadow A/B for full 3D IMM versus existing measurement estimators."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import time
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml.kalman_track_estimator import KalmanTrackEstimator
from ml.track_estimator import TimestampedTrackEstimator
from prototypes.imm_estimator.estimator_3d import Full3DIMMEstimator


def truth_at(model, timestamp):
    if model == "synthetic_cv_wind":
        position = np.array([100.0, -50.0, 20.0]) + np.array([5.0, -2.0, 0.5]) * timestamp + np.array([0.3, 0.2, -0.05]) * timestamp
        velocity = np.array([5.3, -1.8, 0.45])
        acceleration = np.zeros(3)
        omega = 0.0
    elif model == "synthetic_ca_popup":
        acceleration = np.array([0.4, -0.2, 0.8])
        position = np.array([2.0, 1.0, 0.0]) * timestamp + 0.5 * acceleration * timestamp * timestamp
        velocity = np.array([2.0, 1.0, 0.0]) + acceleration * timestamp
        omega = 0.0
    elif model == "synthetic_ct_wind":
        radius, omega = 20.0, 0.15
        angle = omega * timestamp
        wind = np.array([0.4, -0.1, 0.05])
        position = np.array([radius * math.cos(angle), radius * math.sin(angle), 15.0]) + wind * timestamp
        velocity = np.array([-radius * omega * math.sin(angle), radius * omega * math.cos(angle), 0.0]) + wind
        acceleration = np.array([-radius * omega * omega * math.cos(angle), -radius * omega * omega * math.sin(angle), 0.0])
    elif model == "synthetic_dropout_cv":
        position = np.array([3.0, -2.0, 0.4]) * timestamp
        velocity = np.array([3.0, -2.0, 0.4])
        acceleration = np.zeros(3)
        omega = 0.0
    else:
        raise ValueError(model)
    return position, np.concatenate((position, velocity, acceleration, [omega]))


def metrics(errors, timings, extra=None):
    position = np.asarray([item[0] for item in errors])
    velocity = np.asarray([item[1] for item in errors])
    acceleration = np.asarray([item[2] for item in errors])
    result = {
        "samples": len(errors),
        "position_rmse_m": float(np.sqrt(np.mean(position ** 2))),
        "velocity_rmse_mps": float(np.sqrt(np.mean(velocity ** 2))),
        "acceleration_rmse_mps2": float(np.sqrt(np.mean(acceleration ** 2))),
        "position_error_p95_m": float(np.percentile(position, 95)),
        "position_error_max_m": float(np.max(position)),
        "runtime_us_p50": float(np.percentile(timings, 50)),
        "runtime_us_p95": float(np.percentile(timings, 95)),
        "runtime_us_max": max(timings),
        "runtime_us_mean": statistics.fmean(timings),
    }
    if extra:
        result.update(extra)
    return result


def run_episode(model, seed, *, steps=240, dt=0.05, noise_std=0.3):
    rng = np.random.default_rng(seed)
    initial, _ = truth_at(model, 0.0)
    estimators = {
        "full_3d_imm": Full3DIMMEstimator(initial_position=initial),
        "kalman_ca": KalmanTrackEstimator(dt=dt, meas_std=noise_std),
        "polynomial": TimestampedTrackEstimator(),
    }
    errors = {name: [] for name in estimators}
    timings = {name: [] for name in estimators}
    rejected = {name: 0 for name in estimators}
    psd_failures = {name: 0 for name in estimators}
    nees = []
    last_timestamps = {name: None for name in estimators}
    for index in range(steps):
        timestamp = index * dt
        truth_position, truth_state = truth_at(model, timestamp)
        dropout = model == "synthetic_dropout_cv" and index % 10 in {5, 6, 7, 8}
        measurement = truth_position + rng.normal(0.0, noise_std, 3)
        for name, estimator in estimators.items():
            started = time.perf_counter_ns()
            previous_timestamp = last_timestamps[name]
            elapsed = dt if previous_timestamp is None else timestamp - previous_timestamp
            if name == "full_3d_imm" and estimator.last_update_timestamp_s is not None:
                elapsed = timestamp - estimator.last_update_timestamp_s
            if not dropout:
                if name == "full_3d_imm":
                    estimator.update(measurement, elapsed, timestamp)
                else:
                    estimator.update(measurement, timestamp)
                last_timestamps[name] = timestamp
            if name == "full_3d_imm" and dropout:
                state_timestamp = estimator.last_update_timestamp_s
                state = estimator.predict(timestamp - (
                    state_timestamp if state_timestamp is not None else last_timestamps[name]
                ))
            else:
                state = estimator.estimate() if name == "full_3d_imm" else estimator.state(timestamp)
            timings[name].append((time.perf_counter_ns() - started) / 1000.0)
            errors[name].append([
                float(np.linalg.norm(np.asarray(state["position_m"] if name == "full_3d_imm" else state["position_estimate"]) - truth_position)),
                float(np.linalg.norm(np.asarray(state["velocity_mps"] if name == "full_3d_imm" else state["velocity"]) - truth_state[3:6])),
                float(np.linalg.norm(np.asarray(state["acceleration_mps2"] if name == "full_3d_imm" else state["acceleration"]) - truth_state[6:9])),
            ])
            if name == "full_3d_imm":
                rejected[name] = estimator.rejected_samples + estimator.invalid_samples
                covariance = np.asarray(state["covariance"])
                if not np.allclose(covariance, covariance.T) or not np.all(np.linalg.eigvalsh(covariance) > 0.0):
                    psd_failures[name] += 1
                if not dropout:
                    nees.append(estimator.consistency(truth_state)["fused_nees"])
    result = {}
    for name in estimators:
        extra = {"rejected_or_invalid": rejected[name], "psd_failures": psd_failures[name]}
        if name == "full_3d_imm":
            finite_nees = [value for value in nees if value is not None and math.isfinite(value)]
            extra["nees_consistency_fraction"] = sum(value <= estimators[name].config.nees_limit for value in finite_nees) / len(finite_nees)
        result[name] = metrics(errors[name], timings[name], extra)
    return result


def build_report(episodes, source_revision):
    scenarios = sorted(episodes)
    estimator_names = ("full_3d_imm", "kalman_ca", "polynomial")
    accuracy_wins = []
    for scenario in scenarios:
        candidate = episodes[scenario]["full_3d_imm"]
        baseline_names = [name for name in estimator_names[1:] if name in episodes[scenario]]
        if baseline_names and all(
            candidate[metric] <= min(episodes[scenario][other][metric] for other in baseline_names)
            for metric in ("position_rmse_m", "velocity_rmse_mps")
        ):
            accuracy_wins.append(scenario)
    return {
        "schema": "aegis.full-3d-imm-shadow-ab.v1",
        "software_revision": source_revision,
        "episodes_per_scenario": 1,
        "steps_per_episode": 240,
        "scenarios": episodes,
        "accuracy_first_summary": {
            "position_and_velocity_rmse_no_worse_than_both_baselines": accuracy_wins,
            "scenario_count": len(accuracy_wins),
            "total_scenarios": len(scenarios),
            "production_coupling": False,
            "review_only_scenarios": accuracy_wins,
            "promotion_to_forecasting_only": bool(scenarios) and len(accuracy_wins) == len(scenarios),
        },
        "interpretation": "Synthetic paired recordings isolate estimator behavior and are not BLUE mission acceptance results. Runtime is host-only and not real-time evidence.",
    }


def aggregate_runs(runs):
    names = tuple(runs[0].keys())
    result = {}
    for name in names:
        selected = [run[name] for run in runs]
        aggregated = {
            "samples": sum(item["samples"] for item in selected),
            "position_rmse_m": float(np.sqrt(np.mean([item["position_rmse_m"] ** 2 for item in selected]))),
            "velocity_rmse_mps": float(np.sqrt(np.mean([item["velocity_rmse_mps"] ** 2 for item in selected]))),
            "acceleration_rmse_mps2": float(np.sqrt(np.mean([item["acceleration_rmse_mps2"] ** 2 for item in selected]))),
            "position_error_p95_m": statistics.fmean(item["position_error_p95_m"] for item in selected),
            "position_error_max_m": max(item["position_error_max_m"] for item in selected),
            "runtime_us_p50": statistics.fmean(item["runtime_us_p50"] for item in selected),
            "runtime_us_p95": statistics.fmean(item["runtime_us_p95"] for item in selected),
            "runtime_us_max": max(item["runtime_us_max"] for item in selected),
            "runtime_us_mean": statistics.fmean(item["runtime_us_mean"] for item in selected),
            "rejected_or_invalid": sum(item["rejected_or_invalid"] for item in selected),
            "rejection_metrics_instrumented": all(
                item.get("rejection_metrics_instrumented", name == "full_3d_imm") for item in selected
            ),
            "recovery_reinitializations": sum(item.get("recovery_reinitializations", 0) for item in selected),
            "recovery_position_gate_rejections": sum(item.get("recovery_position_gate_rejections", 0) for item in selected),
            "psd_failures": sum(item["psd_failures"] for item in selected),
        }
        if name == "full_3d_imm":
            if all("residual_wind_valid_samples" in item for item in selected):
                total_samples = sum(item["residual_wind_samples"] for item in selected)
                valid_samples = sum(item["residual_wind_valid_samples"] for item in selected)
                aggregated["residual_wind_estimation_enabled"] = all(
                    item["residual_wind_estimation_enabled"] for item in selected
                )
                aggregated["residual_wind_samples"] = total_samples
                aggregated["residual_wind_valid_samples"] = valid_samples
                aggregated["residual_wind_valid_fraction"] = (
                    valid_samples / total_samples if total_samples else 0.0
                )
                error_samples = sum(item["residual_wind_error_samples"] for item in selected)
                squared_error_sum = sum(
                    item["residual_wind_error_samples"] * item["residual_wind_error_rmse_mps"] ** 2
                    for item in selected
                    if item["residual_wind_error_rmse_mps"] is not None
                )
                aggregated["residual_wind_error_samples"] = error_samples
                aggregated["residual_wind_error_rmse_mps"] = (
                    float(np.sqrt(squared_error_sum / error_samples)) if error_samples else None
                )
            aggregated["nees_consistency_fraction"] = statistics.fmean(item["nees_consistency_fraction"] for item in selected)
            for block in ("position", "velocity", "acceleration", "turn_rate"):
                fraction_key = f"{block}_nees_consistency_fraction"
                p95_key = f"{block}_nees_p95"
                if all(fraction_key in item for item in selected):
                    aggregated[fraction_key] = statistics.fmean(item[fraction_key] for item in selected)
                if all(p95_key in item and item[p95_key] is not None for item in selected):
                    aggregated[p95_key] = statistics.fmean(item[p95_key] for item in selected)
            if all("covariance_condition_p95" in item and item["covariance_condition_p95"] is not None for item in selected):
                aggregated["covariance_condition_p95"] = statistics.fmean(item["covariance_condition_p95"] for item in selected)
        result[name] = aggregated
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", default="unversioned-worktree")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed-start", type=int, default=9000)
    args = parser.parse_args()
    if args.repeats <= 0:
        raise ValueError("repeats must be positive")
    episodes = {}
    for index, model in enumerate(("synthetic_cv_wind", "synthetic_ca_popup", "synthetic_ct_wind", "synthetic_dropout_cv")):
        runs = [run_episode(model, args.seed_start + index * 1000 + repeat) for repeat in range(args.repeats)]
        episodes[model] = aggregate_runs(runs)
    report = build_report(episodes, args.revision)
    report["episodes_per_scenario"] = args.repeats
    report["seed_start"] = args.seed_start
    report["aggregation"] = "RMSE pooled from per-episode MSE; p95 and timing percentiles are means of episode summaries; maxima are global."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
