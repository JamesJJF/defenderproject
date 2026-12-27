"""Run the paired observation-policy acceptance campaign."""

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from validation.observation_campaign import campaign_recordings, run_campaign


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=180)
    parser.add_argument("--frame-budget", type=int, default=30)
    parser.add_argument("--token-budget", type=int, default=180)
    parser.add_argument("--temporal-decay-s", type=float, default=0.25)
    parser.add_argument("--maximum-duration-p95-delta-s", type=float, default=0.25)
    parser.add_argument("--minimum-observation-reduction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_campaign(
        campaign_recordings(args.frames),
        frame_budget=args.frame_budget,
        token_budget=args.token_budget,
        temporal_decay_s=args.temporal_decay_s,
        maximum_duration_p95_delta_s=args.maximum_duration_p95_delta_s,
        minimum_observation_reduction=args.minimum_observation_reduction,
        seed=args.seed,
    )
    report["host"] = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
