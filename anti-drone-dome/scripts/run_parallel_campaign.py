"""Parallel runner for the named synthetic C-UAS stress campaign.

Uses the exact same InterceptionEnv, run_episode function, and seed formula as
run_regression_campaign.py, but executes independent episodes concurrently and
builds a fresh controller per episode so no state leaks between engagements.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ml.controllers import APNController
from ml.stress_scenarios import load_campaign
from scripts.benchmark_controllers import run_episode, summarize
from scripts.early_selector_controller import EarlySelectorController
from validation.failure_analysis import analyze_campaign


def _run_one(task: tuple) -> dict:
    case_dict, seed, terminal_law, controller_name = task
    from ml.scenario_curriculum import EngagementScenario

    scenario = EngagementScenario(**case_dict["scenario"])
    case_tags = case_dict["tags"]
    case_label = case_dict["label"]
    case_id = case_dict["id"]
    profile = case_dict["profile"]
    intruder_type = case_dict["intruder_type"]
    if controller_name == "apn":
        controller = APNController(terminal_law=terminal_law)
    elif controller_name == "early":
        controller = EarlySelectorController()
    else:
        raise ValueError(f"unsupported controller: {controller_name}")
    episode = run_episode(
        controller,
        pattern=profile,
        intruder_type=intruder_type,
        seed=seed,
        observation_version="v2",
        fixed_scenario=scenario,
    )
    episode["case_label"] = case_label
    episode["case_tags"] = list(case_tags)
    episode["scenario_id"] = case_id
    return episode


def run_parallel_campaign(
    campaign_path: str,
    *,
    repeats: int = 100,
    seed: int = 1000,
    terminal_law: str = "pd",
    controller: str = "apn",
    workers: int | None = None,
) -> dict:
    campaign = load_campaign(campaign_path)
    tasks = []
    for case_index, case in enumerate(campaign["cases"]):
        case_payload = {
            "id": case.case_id,
            "label": case.label,
            "tags": list(case.tags),
            "profile": case.scenario.profile,
            "intruder_type": case.scenario.intruder_type,
            "scenario": {
                "scenario_id": case.scenario.scenario_id,
                "intruder_type": case.scenario.intruder_type,
                "profile": case.scenario.profile,
                "waypoints": case.scenario.waypoints,
                "interceptor_start": case.scenario.interceptor_start,
                "wind_mps": case.scenario.wind_mps,
                "sensor_latency_s": case.scenario.sensor_latency_s,
                "sensor_dropout_probability": case.scenario.sensor_dropout_probability,
                "radar_noise_std_m": case.scenario.radar_noise_std_m,
                "evasion_mps": case.scenario.evasion_mps,
                "difficulty": case.scenario.difficulty,
            },
        }
        for repeat in range(repeats):
            ep_seed = seed + case_index * 10000 + repeat
            tasks.append((case_payload, ep_seed, terminal_law, controller))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        episodes = list(pool.map(_run_one, tasks, chunksize=4))

    analysis = analyze_campaign(episodes, campaign["cases"])
    return {
        "schema": "aegis.regression-report.v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "campaign_id": campaign["campaign_id"],
        "campaign_schema": campaign["schema"],
        "controller": controller.upper(),
        "terminal_law": terminal_law,
        "seed_start": seed,
        "repeats_per_case": repeats,
        "total_episodes": len(episodes),
        "overall_summary": summarize(controller.upper(), episodes),
        "analysis": analysis,
        "episodes": episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", default="scenario_data/regression_campaign_v1.json")
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--terminal-law", default="pd", choices=("pd", "zem", "auto"))
    parser.add_argument("--controller", default="apn", choices=("apn", "early"))
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    report = run_parallel_campaign(
        args.campaign,
        repeats=args.repeats,
        seed=args.seed,
        terminal_law=args.terminal_law,
        controller=args.controller,
        workers=args.workers,
    )
    out_file = args.output if args.output.endswith(".json") else args.output + ".json"
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)

    summary = report["overall_summary"]
    print(f"TOTAL: {summary['intercepts']}/{summary['episodes']} ({summary['intercept_rate']:.2%})")
    for row in sorted(report["analysis"]["scenario_results"], key=lambda r: r["scenario_id"]):
        print(
            f"{row['scenario_id']:22s} {row['outcomes'].get('intercepted', 0):3d}/{row['episodes']} "
            f"p95={row['duration_p95_s']:.2f}s E95={row['energy_p95']:.2f} "
            f"sat={row['mean_action_saturation_fraction']:.3f} pass={row['passed']}"
        )


if __name__ == "__main__":
    main()
