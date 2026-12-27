# Burst denoising prototype

## Scope

`sensors.burst` is a standalone reference implementation for offline evaluation on
linear image arrays. It does not alter the camera capture, detection, tracking, or
control paths. The prototype accepts 1–32 finite grayscale or RGB frames and
returns a `float32` image in the selected reference frame's coordinates.

The implementation:

1. selects the sharpest of the first three frames with trimmed gradient energy,
   preferring the earliest frame when scores are within five percent;
2. estimates integer `(dy, dx)` translations using cached, vectorized
   Hann-windowed FFT phase correlation, then selects among the four strongest
   peaks and zero shift by mean absolute overlap residual;
3. excludes wrapped pixels with valid-overlap masks and reports their mean
   per-frame overlap as `valid_fraction`; and
4. merges frames with Cauchy weights derived from a valid-overlap MAD residual
   scale to reduce noise and suppress localized temporal outliers.

## Regression and A/B evidence

Run the regression suite with warnings treated as errors:

```powershell
python -m pytest -q -W error tests/test_burst.py
```

The nine tests cover identical-frame preservation, clean and noisy integer
translation, reference selection, localized ghost rejection, noise reduction,
channels-first and channels-last RGB, wraparound exclusion, and invalid inputs.

Run the deterministic synthetic benchmark:

```powershell
python scripts/benchmark_burst_denoise.py --output ../analysis/burst-denoise-benchmark.json
```

The `aegis.burst-denoise-benchmark.v1` report compares a single noisy frame, an
unaligned naive mean, and robust merging on identical stationary, translated, and
translated-plus-ghost bursts. It records MSE and p50/p95/p99 operation timings.
Robust-output MSE is evaluated against the clean scene in the selected reference
frame's coordinates.

Acceptance for this prototype requires all nine regressions to pass and the
benchmark to retain its seed, input shifts, estimated shifts, reference index,
and method-level quality/timing results. The report also records host platform,
Python, and NumPy versions for provenance. A plain mean can outperform robust
merging for stationary Gaussian noise; the prototype's intended value is
alignment and outlier suppression, not superiority in every noise model.

## Limitations and next evidence gate

- Global integer translation only: no rotation, scale, subpixel motion, non-rigid
  motion, exposure compensation, or camera-response calibration.
- Synthetic linear arrays are not recorded camera bursts or a complete ISP.
- Timings are host-only. No real-time, Orin, airborne, or flight-performance claim
  is made.
- Ambiguous or weak-texture motion can fall back to zero shift. Large rotations,
  occlusions, and independently moving objects require a different model.
- Production adoption requires recorded-burst image quality and downstream
  detection A/B tests, followed by target-hardware profiling and an explicit
  latency/memory budget. No production interface is changed by this prototype.
