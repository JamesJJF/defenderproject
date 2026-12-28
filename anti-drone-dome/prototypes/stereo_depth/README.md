# Confidence-masked stereo-depth A/B prototype

Standalone NumPy-only evaluation of rectified stereo geometry. No production camera, calibration, guidance, mission-commit, hardware, or actuation code is imported or changed.

## Method

- Block-SAD matching with deterministic tie handling.
- Integral-image window sums and valid-pixel counts, with exact reference parity tests.
- Forward/backward left-right consistency validation.
- Best/second-best uniqueness confidence and local texture confidence.
- Full matching-window overlap and finite depth-range checks.
- Raw versus confidence-masked disparity, depth, coverage, outlier, RMSE, p95, and runtime metrics on identical inputs.

The benchmark uses a deterministic synthetic rectified pair with known disparity and a flat ambiguous patch. It is not camera, Orin, HITL, real-time, or flight evidence. Coverage and correctness must be reviewed together; rejecting uncertain depth is the intended behavior, not a failure.

## Run

From `anti-drone-dome/`:

```bash
python -m prototypes.stereo_depth.benchmark
python -m prototypes.stereo_depth.benchmark --output /tmp/stereo-depth-ab.json
python -m pytest -q -W error tests/test_stereo_depth.py
```

Inputs must be same-shaped finite grayscale images from a synchronized, rectified stereo pair. `StereoConfig` supplies focal length in pixels, baseline in metres, disparity/window limits, confidence thresholds, and accepted depth range. It rejects unsynchronized or unrectified input declarations.

## Limitations

- No camera-driver integration, calibration inference, color image handling, subpixel fitting, temporal filtering, GPU acceleration, or production planner integration.
- Repetitive texture, occlusion, photometric changes, and poor calibration can still produce false matches. Real datasets require separate review.
- RViz2 can visualize these diagnostics but is not required by this prototype.
- No LoopMap code, weights, or outputs are used. Its FAIR Noncommercial Research License is incompatible with this project's intended domain.
