"""Compare every-frame APN with budgeted policies on identical recordings."""

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sensors.observation_policy import ObservationPolicy
from validation.observation_replay import (
    compare_policies,
    recording_from_dict,
    synthetic_recording,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path)
    parser.add_argument("--frames", type=int, default=180)
    parser.add_argument("--frame-budget", type=int, default=30)
    parser.add_argument("--token-budget", type=int, default=180)
    parser.add_argument("--temporal-decay-s", type=float, default=0.25)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    recording = (
        recording_from_dict(json.loads(args.recording.read_text(encoding="utf-8")))
        if args.recording
        else synthetic_recording(args.frames)
    )
    variants = {
        "apn_every_frame": None,
        "uniform_budget": ObservationPolicy(
            frame_budget=args.frame_budget,
            token_budget=args.token_budget,
            temporal_decay_s=args.temporal_decay_s,
            sampling_strategy="uniform",
            camera_weights=recording.camera_weights,
        ),
        "salience_budget": ObservationPolicy(
            frame_budget=args.frame_budget,
            token_budget=args.token_budget,
            temporal_decay_s=args.temporal_decay_s,
            sampling_strategy="salience",
            camera_weights=recording.camera_weights,
        ),
    }
    report = compare_policies(recording, variants)
    report["configuration"] = {
        "frame_budget": args.frame_budget,
        "token_budget": args.token_budget,
        "temporal_decay_s": args.temporal_decay_s,
    }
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
