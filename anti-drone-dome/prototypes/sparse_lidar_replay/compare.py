"""Paired, block-bootstrapped comparison of recorded replay campaigns."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .recorded import CAMPAIGN_SCHEMA

METRICS = {
    "average_jaccard": ("sparse", "higher"),
    "average_pts_within_thresh": ("sparse", "higher"),
    "occlusion_accuracy": ("sparse", "higher"),
    "position_rmse_px": ("sparse", "lower"),
    "position_p95_px": ("sparse", "lower"),
    "position_rmse_m": ("lidar", "lower"),
    "position_p95_m": ("lidar", "lower"),
    "final_position_error_m": ("lidar", "lower"),
    "runtime_ms_p50": ("any", "lower"),
}


def _reports_by_id(campaign: dict, kind: str, *, holdout_only: bool) -> dict[str, dict]:
    if campaign.get("schema") != CAMPAIGN_SCHEMA:
        raise ValueError("unexpected campaign schema")
    reports = campaign.get("reports", [])
    selected = {}
    for report in reports:
        dataset = report["dataset"]
        if kind != "any" and dataset["kind"] != kind:
            continue
        if holdout_only and dataset["role"] != "holdout":
            continue
        identifier = dataset["id"]
        if identifier in selected:
            raise ValueError(f"duplicate dataset ID in campaign: {identifier}")
        selected[identifier] = report
    return selected


def _paired_reports(
    baseline: dict,
    candidate: dict,
    kind: str,
    *,
    holdout_only: bool,
) -> list[tuple[dict, dict]]:
    old = _reports_by_id(baseline, kind, holdout_only=holdout_only)
    new = _reports_by_id(candidate, kind, holdout_only=holdout_only)
    if not old or set(old) != set(new):
        raise ValueError("baseline and candidate must contain identical nonempty dataset IDs")
    pairs = []
    for identifier in sorted(old):
        old_dataset = old[identifier]["dataset"]
        new_dataset = new[identifier]["dataset"]
        for field in ("sha256", "split", "role", "scenario", "block", "kind"):
            if old_dataset[field] != new_dataset[field]:
                raise ValueError(f"paired dataset {identifier} has mismatched {field}")
        pairs.append((old[identifier], new[identifier]))
    return pairs


def _metric_delta(
    pairs: list[tuple[dict, dict]],
    metric: str,
    direction: str,
    *,
    bootstrap_samples: int,
) -> dict:
    old_values = []
    new_values = []
    blocks = []
    for old, new in pairs:
        old_value = old["metrics"].get(metric)
        new_value = new["metrics"].get(metric)
        if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in (old_value, new_value)):
            raise ValueError(f"missing/nonfinite paired metric {metric}")
        old_values.append(float(old_value))
        new_values.append(float(new_value))
        blocks.append(old["dataset"]["block"])
    old_array = np.asarray(old_values)
    new_array = np.asarray(new_values)
    deltas = new_array - old_array
    unique_blocks = sorted(set(blocks))
    indices_by_block = [np.flatnonzero(np.asarray(blocks) == block) for block in unique_blocks]
    seed = int.from_bytes(hashlib.sha256(metric.encode("utf-8")).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(bootstrap_samples):
        selected_blocks = rng.integers(0, len(indices_by_block), size=len(indices_by_block))
        selected_indices = np.concatenate([indices_by_block[index] for index in selected_blocks])
        estimates.append(float(np.mean(deltas[selected_indices])))
    lower, upper = np.percentile(estimates, [2.5, 97.5])
    observed = float(np.mean(deltas))
    evaluable = len(unique_blocks) >= 2
    beneficial = observed > 0.0 if direction == "higher" else observed < 0.0
    ci_beneficial = evaluable and (lower > 0.0 if direction == "higher" else upper < 0.0)
    old_mean = float(np.mean(old_array))
    return {
        "video_count": len(pairs),
        "independent_block_count": len(unique_blocks),
        "statistically_evaluable": evaluable,
        "direction": direction,
        "baseline_mean": old_mean,
        "candidate_mean": float(np.mean(new_array)),
        "paired_delta": observed,
        "relative_delta_percent": float(observed / abs(old_mean) * 100.0) if old_mean != 0.0 else None,
        "ci95_lower": float(lower),
        "ci95_upper": float(upper),
        "observed_benefit": bool(beneficial),
        "ci_entirely_beneficial": bool(ci_beneficial),
        "bootstrap_samples": bootstrap_samples,
    }


def compare_campaigns(
    baseline: dict,
    candidate: dict,
    *,
    metrics: tuple[str, ...] | None = None,
    holdout_only: bool = False,
    bootstrap_samples: int = 5000,
) -> dict:
    if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, int) or bootstrap_samples < 100:
        raise ValueError("bootstrap_samples must be an integer of at least 100")
    if metrics is None:
        def available(metric: str) -> bool:
            kind = METRICS[metric][0]
            for campaign in (baseline, candidate):
                reports = [
                    report for report in campaign.get("reports", [])
                    if kind == "any" or report["dataset"]["kind"] == kind
                ]
                if not reports or any(metric not in report["metrics"] for report in reports):
                    return False
            return True

        metrics = tuple(metric for metric in METRICS if available(metric))
        if not metrics:
            raise ValueError("no shared metrics are available for paired comparison")
    comparisons = {}
    for metric in metrics:
        if metric not in METRICS:
            raise ValueError(f"unsupported comparison metric: {metric}")
        kind, direction = METRICS[metric]
        pairs = _paired_reports(baseline, candidate, kind, holdout_only=holdout_only)
        comparisons[metric] = _metric_delta(
            pairs, metric, direction, bootstrap_samples=bootstrap_samples
        )
    dry_run = "DRY_RUN_SYNTHETIC" in {baseline.get("status"), candidate.get("status")}
    return {
        "schema": "aegis.recorded-paired-comparison.v1",
        "disposition": "DRY_RUN_ONLY" if dry_run else "PAIRED_COMPARISON_COMPLETE",
        "holdout_only": holdout_only,
        "comparisons": comparisons,
        "acceptance": "NOT_AUTOMATICALLY_PASSED_REVIEW_REQUIRED_EFFECT_AND_COVERAGE_GATES",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--holdout-only", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--metrics", nargs="+")
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    result = compare_campaigns(
        baseline,
        candidate,
        metrics=tuple(args.metrics),
        holdout_only=args.holdout_only,
        bootstrap_samples=args.bootstrap_samples,
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
