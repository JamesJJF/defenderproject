"""Run the deterministic raw/confidence-masked stereo-depth A/B benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np

from .matcher import StereoConfig, run_ab


def synthetic_pair(*, disparity=4, height=48, width=80, seed=20261228):
    """Create a rectified shifted texture with a flat ambiguous patch."""
    if disparity <= 0 or width <= disparity + 4:
        raise ValueError("synthetic disparity must be positive and fit the image")
    rng = np.random.default_rng(seed)
    left = rng.normal(100.0, 25.0, size=(height, width)).astype(np.float32)
    right = np.roll(left, -disparity, axis=1).copy()
    left[:12, :12] = 0.0
    right[:12, :12] = 0.0
    truth = np.full((height, width), disparity, dtype=np.int32)
    truth[:, :disparity + 1] = 0  # Exclude shifted overlap and matching-window border.
    return left, right, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    left, right, truth = synthetic_pair()
    report = run_ab(left, right, truth, StereoConfig(max_disparity_px=16))
    report["fixture"] = {
        "name": "shifted-texture-with-flat-patch-v1",
        "disparity_px": 4,
        "seed": 20261228,
        "shape": list(left.shape),
        "rectified": True,
        "synchronized": True,
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
