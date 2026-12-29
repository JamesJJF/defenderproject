"""Paired offline A/B of the current CA tracker and shadow AMM/GPB estimator.

No mission, guidance, controller, transport, offboard, arming, or actuation path
is called. JSONL replay and deterministic synthetic recordings use identical
samples for both estimators. Host timing is evidence, not an Orin benchmark.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

from sensors.radar import KalmanTracker
from .estimator import IMMConfig, IMMConsistentEstimator

SAMPLE_SCHEMA = "aegis.shadow-track-sample.v1"
REPORT_SCHEMA = "aegis.imm-track-ab.v1"
_MODELS = ("cv", "ca", "ct")


def _truth(model, timestamp_s):
    t = float(timestamp_s)
    if model == "cv":
        return np.array([8.0 * t, -3.0 * t, 8.0, -3.0, 0.0, 0.0, 0.0])
    if model == "ca":
        return np.array([1.5 * t * t, -0.75 * t * t, 3.0 * t, -1.5 * t, 3.0, -1.5, 0.0])
    if model == "ct":
        omega = 0.35
        radius = 25.0
        return np.array([
            radius * math.sin(omega * t),
            radius * (1.0 - math.cos(omega * t)),
            radius * omega * math.cos(omega * t),
            radius * omega * math.sin(omega * t),
            -radius * omega * omega * math.sin(omega * t),
            radius * omega * omega * math.cos(omega * t),
            omega,
        ])
    raise ValueError(f"unknown synthetic model: {model}")


def generate_recording(model, seed, *, steps=240, dt=0.05, noise_std_m=1.0, impairments=True):
    """Create one reproducible clean or dropout/outlier-stressed recording."""
    if model not in _MODELS:
        raise ValueError(f"model must be one of {_MODELS}")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(steps, int) or steps < 2:
        raise ValueError("steps must be an integer of at least 2")
    if not math.isfinite(dt) or dt <= 0.0 or not math.isfinite(noise_std_m) or noise_std_m <= 0.0:
        raise ValueError("dt and noise_std_m must be finite and positive")
    rng = np.random.default_rng(seed)
    samples = []
    for index in range(steps):
        timestamp_s = index * dt
        truth = _truth(model, timestamp_s)
        measurement = truth[:2] + rng.normal(0.0, noise_std_m, 2)
        quality = "valid"
        if impairments and index > 0 and (index + seed) % 41 in (0, 1, 2):
            measurement = None
            quality = "dropout"
        elif impairments and index > 20 and (index + seed) % 53 == 0:
            measurement = measurement + np.array([30.0, -25.0])
            quality = "outlier"
        samples.append({
            "schema": SAMPLE_SCHEMA,
            "scenario_id": model,
            "seed": seed,
            "dt_s": float(dt),
            "timestamp_s": float(timestamp_s),
            "measurement_m": None if measurement is None else measurement.tolist(),
            "measurement_variance_m2": float(noise_std_m ** 2),
            "truth": truth.tolist(),
            "quality": quality,
            "recording_variant": "stress" if impairments else "clean",
        })
    return samples


def _validate_samples(samples):
    if len(samples) < 2:
        raise ValueError("recording requires at least two samples")
    scenario_id = samples[0].get("scenario_id")
    seed = samples[0].get("seed")
    dt = samples[0].get("dt_s")
    variance = samples[0].get("measurement_variance_m2", 1.0)
    if not scenario_id or not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("recording scenario_id and non-negative integer seed are required")
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("recording dt_s must be finite and positive")
    if not math.isfinite(variance) or variance <= 0.0:
        raise ValueError("measurement_variance_m2 must be finite and positive")
    previous_t = None
    for sample in samples:
        if sample.get("schema") != SAMPLE_SCHEMA:
            raise ValueError("unexpected track sample schema")
        if sample["scenario_id"] != scenario_id or sample["seed"] != seed or sample["dt_s"] != dt:
            raise ValueError("recording identity and dt_s must be constant")
        if sample.get("measurement_variance_m2", 1.0) != variance:
            raise ValueError("recording measurement variance must be constant")
        timestamp_s = sample.get("timestamp_s")
        truth = np.asarray(sample.get("truth"), dtype=float)
        measurement = sample.get("measurement_m")
        if not math.isfinite(timestamp_s) or timestamp_s < 0.0:
            raise ValueError("sample timestamp must be finite and non-negative")
        if previous_t is not None and not math.isclose(timestamp_s - previous_t, dt, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("recording timestamps must increase by dt_s")
        if truth.shape != (7,) or not np.all(np.isfinite(truth)):
            raise ValueError("sample truth must contain seven finite values")
        if measurement is not None:
            measurement = np.asarray(measurement, dtype=float)
            if measurement.shape != (2,) or not np.all(np.isfinite(measurement)):
                raise ValueError("sample measurement must be null or two finite values")
        previous_t = timestamp_s
    if samples[0]["measurement_m"] is None:
        raise ValueError("first measurement is required for paired initialization")
    return scenario_id, seed, float(dt)


def load_replay(path):
    samples = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    scenario_id, seed, _ = _validate_samples(samples)
    return scenario_id, seed, samples


def _timing(values):
    if not values:
        return {"p50": None, "p95": None, "p99": None, "max": None}
    return {
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "max": float(max(values)),
    }


def _metrics(series, timings, *, nees_limit=None):
    if not series:
        raise ValueError("no evaluated samples after warm-up")
    position = np.array([item["position_error_m"] for item in series])
    velocity = np.array([item["velocity_error_mps"] for item in series])
    nees = [item["nees"] for item in series if item["nees"] is not None]
    return {
        "evaluated_samples": len(series),
        "position_rmse_m": float(np.sqrt(np.mean(position ** 2))),
        "position_error_mean_m": float(np.mean(position)),
        "position_error_std_m": float(np.std(position)),
        "position_error_p95_m": float(np.percentile(position, 95)),
        "position_error_max_m": float(np.max(position)),
        "velocity_rmse_mps": float(np.sqrt(np.mean(velocity ** 2))),
        "velocity_error_mean_mps": float(np.mean(velocity)),
        "velocity_error_std_mps": float(np.std(velocity)),
        "velocity_error_p95_mps": float(np.percentile(velocity, 95)),
        "velocity_error_max_mps": float(np.max(velocity)),
        "nees_p50": float(np.percentile(nees, 50)) if nees else None,
        "nees_p95": float(np.percentile(nees, 95)) if nees else None,
        "nees_valid_samples": len(nees),
        "nees_coverage_fraction": (
            float(np.mean(np.asarray(nees) <= nees_limit))
            if nees and nees_limit is not None else None
        ),
        "fresh_fraction": float(np.mean([item["fresh"] for item in series])),
        "update_ms": _timing(timings),
    }


def _baseline_nees(tracker, truth):
    indices = [0, 1, 3, 4, 6, 7]
    state = tracker.x[indices]
    covariance = tracker.P[np.ix_(indices, indices)]
    residual = truth[[0, 1, 2, 3, 4, 5]] - state
    try:
        value = float(residual @ np.linalg.solve(covariance, residual))
    except np.linalg.LinAlgError:
        return None
    return value if math.isfinite(value) else None


def run_episode(scenario_id, seed, samples, *, stale_timeout_s=0.12):
    """Run both estimators on one identical recording and retain raw errors."""
    recorded_scenario, recorded_seed, _ = _validate_samples(samples)
    if scenario_id != recorded_scenario or seed != recorded_seed:
        raise ValueError("episode identity must match the recording")
    first = samples[0]
    initial = np.asarray(first["measurement_m"], dtype=float)
    noise_variance = float(samples[0].get("measurement_variance_m2", 1.0))
    if not math.isfinite(noise_variance) or noise_variance <= 0.0:
        raise ValueError("measurement_variance_m2 must be finite and positive")
    baseline = KalmanTracker(
        np.array([initial[0], initial[1], 0.0]),
        math.sqrt(noise_variance),
        dt=first["dt_s"],
    )
    candidate = IMMConsistentEstimator(
        IMMConfig(measurement_variance_m2=noise_variance, stale_timeout_s=stale_timeout_s),
        initial_position=initial,
    )
    series = {"baseline": [], "candidate": []}
    timings = {"baseline": [], "candidate": []}
    last_baseline_measurement_t = first["timestamp_s"]
    last_candidate_accepted_t = first["timestamp_s"]
    warmup = min(20, len(samples) - 1)
    for index, sample in enumerate(samples[1:], start=1):
        timestamp_s = sample["timestamp_s"]
        measurement = sample["measurement_m"]
        truth = np.asarray(sample["truth"], dtype=float)
        baseline_measurement = None if measurement is None else np.array([measurement[0], measurement[1], 0.0])
        started = time.perf_counter_ns()
        baseline.step(baseline_measurement)
        timings["baseline"].append((time.perf_counter_ns() - started) / 1e6)
        if measurement is not None:
            last_baseline_measurement_t = timestamp_s
            candidate_dt = timestamp_s - last_candidate_accepted_t
            started = time.perf_counter_ns()
            health = candidate.update(measurement, candidate_dt, timestamp_s)
            timings["candidate"].append((time.perf_counter_ns() - started) / 1e6)
            if health["last_error"] is None:
                last_candidate_accepted_t = timestamp_s
        estimate = candidate.estimate()
        health = candidate.health(timestamp_s)
        if index <= warmup:
            continue
        baseline_position = baseline.x[:2]
        baseline_velocity = baseline.x[3:5]
        candidate_position = np.asarray(estimate["position_m"])
        candidate_velocity = np.asarray(estimate["velocity_mps"])
        series["baseline"].append({
            "position_error_m": float(np.linalg.norm(truth[:2] - baseline_position)),
            "velocity_error_mps": float(np.linalg.norm(truth[2:4] - baseline_velocity)),
            "nees": _baseline_nees(baseline, truth),
            "fresh": timestamp_s - last_baseline_measurement_t <= stale_timeout_s,
        })
        candidate_nees = candidate.consistency(truth)["fused_nees"]
        series["candidate"].append({
            "position_error_m": float(np.linalg.norm(truth[:2] - candidate_position)),
            "velocity_error_mps": float(np.linalg.norm(truth[2:4] - candidate_velocity)),
            "nees": candidate_nees if candidate_nees is not None and math.isfinite(candidate_nees) else None,
            "fresh": health["fresh"],
        })
    final_health = candidate.health(samples[-1]["timestamp_s"])
    return {
        "scenario_id": scenario_id,
        "seed": seed,
        "series": series,
        "timings": timings,
        "candidate_accepted": final_health["accepted_samples"],
        "candidate_rejected": final_health["rejected_samples"],
        "candidate_invalid": final_health["invalid_samples"],
        "candidate_model_transitions": candidate.model_transitions,
        "candidate_dominant_model": candidate.estimate()["dominant_model"],
    }


def _ratio(candidate, baseline):
    return float(candidate / baseline) if baseline > 0.0 else None


def build_report(episodes, *, source_revision="unversioned-host-run"):
    """Aggregate per-scenario and per-episode quality without mission claims."""
    if not episodes:
        raise ValueError("at least one paired episode is required")
    results = [run_episode(scenario, seed, samples) for scenario, seed, samples in episodes]
    scenario_reports = {}
    episode_reports = []
    for result in results:
        scenario = result["scenario_id"]
        scenario_reports.setdefault(scenario, []).append(result)
    scenarios = {}
    for scenario, items in scenario_reports.items():
        baseline_series = [sample for item in items for sample in item["series"]["baseline"]]
        candidate_series = [sample for item in items for sample in item["series"]["candidate"]]
        baseline_timing = [value for item in items for value in item["timings"]["baseline"]]
        candidate_timing = [value for item in items for value in item["timings"]["candidate"]]
        nees_limit = IMMConfig().nees_limit
        baseline = _metrics(baseline_series, baseline_timing)
        candidate = _metrics(candidate_series, candidate_timing, nees_limit=nees_limit)
        consistency_pass = candidate["nees_p95"] is not None and candidate["nees_p95"] <= nees_limit
        scenarios[scenario] = {
            "episodes": len(items),
            "baseline": baseline,
            "candidate": candidate,
            "candidate_over_baseline": {
                "position_rmse_ratio": _ratio(candidate["position_rmse_m"], baseline["position_rmse_m"]),
                "velocity_rmse_ratio": _ratio(candidate["velocity_rmse_mps"], baseline["velocity_rmse_mps"]),
                "position_rmse_delta_m": candidate["position_rmse_m"] - baseline["position_rmse_m"],
                "velocity_rmse_delta_mps": candidate["velocity_rmse_mps"] - baseline["velocity_rmse_mps"],
            },
            "candidate_accepted": sum(item["candidate_accepted"] for item in items),
            "candidate_rejected": sum(item["candidate_rejected"] for item in items),
            "candidate_invalid": sum(item["candidate_invalid"] for item in items),
            "candidate_consistency": {
                "nees_limit": nees_limit,
                "nees_p95_within_limit": consistency_pass,
                "controller_review_allowed": False,
                "reason": (
                    "Track-quality metrics only; mission evidence is absent."
                    if consistency_pass else
                    "Candidate NEES p95 exceeds the configured consistency limit."
                ),
            },
        }
    for result in results:
        episode_reports.append({
            "scenario_id": result["scenario_id"],
            "seed": result["seed"],
            "baseline": _metrics(result["series"]["baseline"], result["timings"]["baseline"]),
            "candidate": _metrics(
                result["series"]["candidate"], result["timings"]["candidate"],
                nees_limit=IMMConfig().nees_limit,
            ),
            "candidate_accepted": result["candidate_accepted"],
            "candidate_rejected": result["candidate_rejected"],
            "candidate_invalid": result["candidate_invalid"],
            "candidate_model_transitions": result["candidate_model_transitions"],
            "candidate_dominant_model": result["candidate_dominant_model"],
        })
    variants = {
        samples[0].get("recording_variant", "unspecified")
        for _, _, samples in episodes
    }
    return {
        "schema": REPORT_SCHEMA,
        "source_revision": source_revision,
        "mode": "offline-shadow-paired-recording",
        "evaluation_configuration": {
            "dt_s": sorted({samples[0]["dt_s"] for _, _, samples in episodes}),
            "seeds": sorted({seed for _, seed, _ in episodes}),
            "steps_per_episode": sorted({len(samples) for _, _, samples in episodes}),
        },
        "recording_variant": variants.pop() if len(variants) == 1 else "mixed",
        "scenarios": scenarios,
        "episodes": episode_reports,
        "controller_changes_authorized": False,
        "production_integration": False,
        "hardware_actuation_authorized": False,
        "interpretation": (
            "Positive RMSE ratios above 1 favor the baseline; below 1 favor the shadow candidate. "
            "Baseline NEES uses six position/velocity/acceleration states; candidate NEES also includes "
            "turn rate, so their absolute NEES values are not directly interchangeable. Candidate timing "
            "covers measurement updates only; baseline timing covers every predict/update step. No mission "
            "outcome, controller adoption, Orin, HITL, real-time, or flight conclusion is implied."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="JSONL of aegis.shadow-track-sample.v1 records")
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--clean", action="store_true", help="Disable synthetic dropouts and outliers")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-revision", default="unversioned-host-run")
    args = parser.parse_args()
    if args.replay:
        episodes = [load_replay(args.replay)]
    else:
        if not 1 <= args.seeds <= 10000 or not 2 <= args.steps <= 100000:
            parser.error("--seeds must be in 1..10000 and --steps in 2..100000")
        if args.seed_start < 0 or not math.isfinite(args.dt) or args.dt <= 0.0:
            parser.error("--seed-start must be non-negative and --dt must be positive")
        episodes = [
            (
                model,
                args.seed_start + seed,
                generate_recording(
                    model, args.seed_start + seed, steps=args.steps, dt=args.dt,
                    impairments=not args.clean,
                ),
            )
            for model in _MODELS
            for seed in range(args.seeds)
        ]
    report = build_report(episodes, source_revision=args.source_revision)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    for scenario, result in report["scenarios"].items():
        print(
            f"{scenario}: position RMSE baseline={result['baseline']['position_rmse_m']:.4f} m "
            f"candidate={result['candidate']['position_rmse_m']:.4f} m; "
            f"rejected={result['candidate_rejected']} invalid={result['candidate_invalid']}"
        )


if __name__ == "__main__":
    main()
