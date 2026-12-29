"""Run the deterministic deferred-queue A/B acceptance matrix."""

import argparse
import json
from pathlib import Path

from .model import run_campaign


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case")
    args = parser.parse_args()
    reports = run_campaign()
    if args.case:
        reports = [report for report in reports if report["case"] == args.case]
        if not reports:
            parser.error(f"unknown case: {args.case}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "schema": "aegis.deferred-queue-campaign.v1",
        "cases": reports,
        "hardware_actuation_authorized": False,
        "rtos_integration": False,
        "production_integration": False,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for report in reports:
        counts = report["deferred"]["counts"]
        print(
            f"{report['case']}: completed={counts['completed']} "
            f"overflow={counts['rejected_overflow'] + counts['dropped_overflow_oldest']} "
            f"stale={counts['dropped_stale']} close={counts['dropped_on_close']} "
            f"timeout={counts['close_timeout']} queue_p95={report['deferred']['end_to_end_ns']['p95']} ns"
        )


if __name__ == "__main__":
    main()
