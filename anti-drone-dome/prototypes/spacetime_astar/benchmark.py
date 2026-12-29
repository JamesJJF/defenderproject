"""Run space-time versus sparse A* offline comparisons."""

import argparse
import json
from pathlib import Path

from .model import run_campaign


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = run_campaign()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "schema": "aegis.spacetime-astar-campaign.v1",
        "cases": reports,
        "hardware_actuation_authorized": False,
        "production_integration": False,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for index, report in enumerate(reports, start=1):
        print(
            f"case-{index}: baseline_cost={report['baseline']['cost']} "
            f"candidate_cost={report['candidate']['cost']} status={report['candidate']['status']} "
            f"baseline_collisions={len(report['baseline']['dynamic_collisions'])} "
            f"candidate_collisions={len(report['candidate']['dynamic_collisions'])}"
        )


if __name__ == "__main__":
    main()
