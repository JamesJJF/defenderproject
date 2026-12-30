"""Full 3D IMM shadow A/B on BLUE measured-sensor replays.

Ground truth is used only for scoring and never supplied to the estimator.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml.environment import InterceptionEnv
from ml.stress_scenarios import load_campaign
from prototypes.imm_estimator.ab_benchmark_3d import aggregate_runs, build_report, metrics
from prototypes.imm_estimator.estimator_3d import Full3DIMMEstimator, FullIMMConfig
from scripts.early_selector_controller import EarlySelectorController


def recent_acceleration(velocities, dt, limit=20):
    if len(velocities) < 3:
        return np.zeros(3)
    recent = np.asarray(velocities[-20:])
    times = np.arange(len(recent), dtype=float) * dt
    centered = times - times.mean()
    denominator = float(np.sum(centered * centered))
    if denominator <= 1e-9:
        return np.zeros(3)
    acceleration = np.sum(centered[:, None] * (recent - recent.mean(axis=0)), axis=0) / denominator
    norm = float(np.linalg.norm(acceleration))
    if norm > limit:
        acceleration *= limit / norm
    return acceleration


def estimate_turn_rate(velocity, acceleration):
    speed_squared = float(np.dot(velocity, velocity))
    if speed_squared < 1e-9:
        return 0.0
    turn_rate = (velocity[0] * acceleration[1] - velocity[1] * acceleration[0]) / speed_squared
    return float(np.clip(turn_rate, -math.pi, math.pi))


def run_mission_episode(
    case,
    seed,
    *,
    recovery_mode="reset",
    recovery_kinematics="zero",
    recovery_covariance="full",
    innovation_floor=False,
    wind_mode="none",
    turn_noise=None,
    ct_turn_noise=None,
    recovery_rejections=None,
):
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
    if wind_mode not in {"none", "measured", "residual"}:
        raise ValueError("wind_mode must be none, measured, or residual")
    estimator_config = FullIMMConfig(
        measurement_variance_m2=float(env.environment["radar_noise_std_m"]) ** 2,
        recovery_mode=recovery_mode,
        recovery_kinematics_mode=recovery_kinematics,
        recovery_covariance_mode=recovery_covariance,
        innovation_variance_floor=innovation_floor,
        residual_wind_estimation=wind_mode == "residual",
        wind_mps=tuple(float(value) for value in env.wind) if wind_mode == "measured" else (0.0, 0.0, 0.0),
        turn_rate_spectral_noise=turn_noise,
        ct_turn_rate_spectral_noise=ct_turn_noise,
        nis_recovery_rejections=recovery_rejections if recovery_rejections is not None else 3,
    )
    estimator = None
    last_timestamp = None
    if env._track_estimator._measurements:
        timestamp, position = env._track_estimator._measurements[-1]
        estimator = Full3DIMMEstimator(estimator_config, initial_position=position)
        estimator.update(position, env.dt, timestamp)
        last_timestamp = timestamp
    errors = {"full_3d_imm": [], "kalman_ca": []}
    timings = {"full_3d_imm": [], "kalman_ca": []}
    nees = []
    residual_wind_valid = []
    residual_wind_errors = []
    velocity_history = [env.intruder_velocity.copy()]
    terminated = truncated = False
    while not (terminated or truncated):
        action = controller.predict(observation, env)
        observation, _reward, terminated, truncated, _info = env.step(action)
        velocity_history.append(env.intruder_velocity.copy())
        if not env._track_estimator._measurements:
            continue
        timestamp, position = env._track_estimator._measurements[-1]
        if estimator is None:
            estimator = Full3DIMMEstimator(estimator_config, initial_position=position)
            estimator.update(position, env.dt, timestamp)
            last_timestamp = timestamp
        elif timestamp > last_timestamp:
            started = time.perf_counter_ns()
            state_timestamp = estimator.last_update_timestamp_s
            update_dt = timestamp - (state_timestamp if state_timestamp is not None else last_timestamp)
            estimator.update(position, update_dt, timestamp)
            timings["full_3d_imm"].append((time.perf_counter_ns() - started) / 1000.0)
            last_timestamp = timestamp
        current_time = env.steps * env.dt
        residual_estimate = (
            estimator._residual_wind.estimate(current_time)
            if estimator.config.residual_wind_estimation else None
        )
        residual_wind_valid.append(bool(residual_estimate and residual_estimate["valid"]))
        if residual_estimate and residual_estimate["valid"]:
            # Scenario wind is scoring-only and is never passed to the estimator.
            residual_wind_errors.append(float(np.linalg.norm(
                np.asarray(residual_estimate["wind_mps"], dtype=float) - env.wind
            )))
        state_timestamp = estimator.last_update_timestamp_s
        age = current_time - (state_timestamp if state_timestamp is not None else last_timestamp)
        full_state = estimator.predict(age) if age > 1e-9 else estimator.estimate()
        started = time.perf_counter_ns()
        baseline_state = env._track_estimator.state(current_time)
        timings["kalman_ca"].append((time.perf_counter_ns() - started) / 1000.0)
        if env.steps % 5:
            continue
        truth_position = env.intruder_position.copy()
        truth_velocity = env.intruder_velocity.copy()
        truth_acceleration = recent_acceleration(velocity_history, env.dt)
        errors["full_3d_imm"].append([
            float(np.linalg.norm(np.asarray(full_state["position_m"]) - truth_position)),
            float(np.linalg.norm(np.asarray(full_state["velocity_mps"]) - truth_velocity)),
            float(np.linalg.norm(np.asarray(full_state["acceleration_mps2"]) - truth_acceleration)),
        ])
        errors["kalman_ca"].append([
            float(np.linalg.norm(np.asarray(baseline_state["position_estimate"]) - truth_position)),
            float(np.linalg.norm(np.asarray(baseline_state["velocity"]) - truth_velocity)),
            float(np.linalg.norm(np.asarray(baseline_state["acceleration"]) - truth_acceleration)),
        ])
        if env.steps % 20 == 0:
            turn_rate = estimate_turn_rate(truth_velocity, truth_acceleration)
            truth_state = np.concatenate((truth_position, truth_velocity, truth_acceleration, [turn_rate]))
            nees.append(estimator.consistency(truth_state))
    if estimator is None:
        raise RuntimeError(f"No valid measurements for {case.case_id} seed {seed}")
    result = {}
    for name in errors:
        extra = {
            "rejected_or_invalid": estimator.rejected_samples + estimator.invalid_samples if name == "full_3d_imm" else 0,
            "rejection_metrics_instrumented": name == "full_3d_imm",
            "recovery_reinitializations": estimator.recovery_reinitializations if name == "full_3d_imm" else 0,
            "psd_failures": 0,
        }
        if name == "full_3d_imm":
            residual_estimate = (
                estimator._residual_wind.estimate(env.steps * env.dt)
                if estimator.config.residual_wind_estimation else None
            )
            extra["recovery_position_gate_rejections"] = estimator.recovery_position_gate_rejections
            extra["residual_wind_estimation_enabled"] = estimator.config.residual_wind_estimation
            extra["residual_wind_estimate"] = residual_estimate
            extra["residual_wind_samples"] = len(residual_wind_valid)
            extra["residual_wind_valid_samples"] = sum(residual_wind_valid)
            extra["residual_wind_valid_fraction"] = (
                sum(residual_wind_valid) / len(residual_wind_valid) if residual_wind_valid else 0.0
            )
            extra["residual_wind_error_samples"] = len(residual_wind_errors)
            extra["residual_wind_error_rmse_mps"] = (
                float(np.sqrt(np.mean(np.square(residual_wind_errors))))
                if residual_wind_errors else None
            )
            finite_nees = [report["fused_nees"] for report in nees if report["fused_nees"] is not None and np.isfinite(report["fused_nees"])]
            extra["nees_consistency_fraction"] = sum(value <= estimator.config.nees_limit for value in finite_nees) / max(len(finite_nees), 1)
            for block in ("position", "velocity", "acceleration", "turn_rate"):
                values = [report["fused_block_nees"][block] for report in nees if report["fused_block_nees"][block] is not None and np.isfinite(report["fused_block_nees"][block])]
                extra[f"{block}_nees_consistency_fraction"] = sum(value <= estimator.config.nees_limit for value in values) / max(len(values), 1)
                extra[f"{block}_nees_p95"] = float(np.percentile(values, 95)) if values else None
            conditions = [report["covariance_diagnostics"]["condition_number"] for report in nees if report["covariance_diagnostics"]["condition_number"] is not None]
            extra["covariance_condition_p95"] = float(np.percentile(conditions, 95)) if conditions else None
            covariance = np.asarray(estimator.estimate()["covariance"])
            extra["psd_failures"] = int(not np.allclose(covariance, covariance.T) or not np.all(np.linalg.eigvalsh(covariance) > 0.0))
        result[name] = metrics(errors[name], timings[name], extra)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--scenarios", default="baseline-direct,degraded-track,agile-pop-up,spiral-noisy,crosswind-crossing")
    parser.add_argument("--recovery-mode", choices=("covariance_inflation", "reset"), default="reset")
    parser.add_argument("--recovery-kinematics", choices=("zero", "preserve_velocity", "preserve_all"), default="zero")
    parser.add_argument("--recovery-covariance", choices=("full", "position_only", "measurement_position"), default="full")
    parser.add_argument("--innovation-floor", action="store_true")
    parser.add_argument("--wind-mode", choices=("none", "measured", "residual"), default="none")
    parser.add_argument("--turn-noise", type=float, default=None)
    parser.add_argument("--ct-turn-noise", type=float, default=None)
    parser.add_argument("--recovery-rejections", type=int, default=None)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    campaign = load_campaign(str(repo / "scenario_data" / "regression_campaign_v1.json"))
    selected = {item.strip() for item in args.scenarios.split(",") if item.strip()}
    episodes = {}
    for case_index, case in enumerate(campaign["cases"]):
        if case.case_id not in selected:
            continue
        runs = [
            run_mission_episode(
                case,
                args.seed_start + case_index * 10000 + repeat,
                recovery_mode=args.recovery_mode,
                recovery_kinematics=args.recovery_kinematics,
                recovery_covariance=args.recovery_covariance,
                innovation_floor=args.innovation_floor,
                wind_mode=args.wind_mode,
                turn_noise=args.turn_noise,
                ct_turn_noise=args.ct_turn_noise,
                recovery_rejections=args.recovery_rejections,
            )
            for repeat in range(args.repeats)
        ]
        episodes[case.case_id] = aggregate_runs(runs)
        print(f"Completed {case.case_id}: {args.repeats}", flush=True)
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    report = build_report(episodes, revision)
    report["episodes_per_scenario"] = args.repeats
    report["seed_start"] = args.seed_start
    report["recovery_mode"] = args.recovery_mode
    report["recovery_kinematics_mode"] = args.recovery_kinematics
    report["recovery_covariance_mode"] = args.recovery_covariance
    report["innovation_variance_floor"] = args.innovation_floor
    report["wind_mode"] = args.wind_mode
    report["turn_rate_spectral_noise"] = args.turn_noise
    report["ct_turn_rate_spectral_noise"] = args.ct_turn_noise
    report["recovery_rejections"] = args.recovery_rejections
    report["aggregation"] = "RMSE pooled from per-episode MSE; p95 and timing percentiles are means of episode summaries; maxima are global."
    report["interpretation"] = "BLUE delayed/noisy measured-sensor replays; truth is scoring-only. Polynomial is not evaluated. This is shadow estimation evidence, not mission or real-time acceptance."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["accuracy_first_summary"], indent=2))


if __name__ == "__main__":
    main()
