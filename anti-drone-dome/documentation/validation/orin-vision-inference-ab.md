# Orin vision-inference A/B with parity and latency gates

## Status and boundary

This is an offline acceptance plan, not an Orin measurement. No model, VM,
camera, actuator, or flight workload has been run. The current production
inference path remains unchanged. No Stable Diffusion UNet, model weights, or
custom CUDA implementation is imported.

The reference optimization review showed a small Phase 5 advantage over its
best compiled alternative on an RTX 4050, not an Orin result:
<https://github.com/01AbhiSingh/Stable-diffusion-from-scratch/tree/1bda6a9362ec8a224f795fbb703005f9ef5a33ac/CUDA_DDPM_Phase5>.

## 1. Experimental variants

Evaluate in this order and stop when a variant offers no additional measurable
benefit:

1. **Baseline:** current locked model and eager inference path.
2. **NHWC:** channels-last input with one-time layout and weight conversion.
3. **Constants:** precomputed normalization, resizing, biases, coefficients, and
   other input-invariant tables.
4. **Graph:** stable-shape TensorRT/`torch.compile` or CUDA graph capture.
5. **Optional fused operation:** one profiled preprocessing or normalization
   kernel only if the remaining trace proves a bottleneck that the framework
   cannot remove. No general custom-UNet route.

Record cold start separately from steady state. Do not compare graph capture
against eager cold start and call the result a speedup. Shape changes and graph
re-capture are separate cases.

## 2. Required inputs and evidence

- Exact model artifact hash, class labels, operator set, dtype, input shape,
  framework and dependency versions, Orin SM87 identity, power mode and clocks.
- Identical recordings, seeds, calibration, detector configuration, batch size,
  and input decode path for every variant.
- p50/p95/p99/max for acquisition, preprocessing, inference, postprocessing,
  fusion, end-to-end latency, output age, memory, CPU/GPU utilization,
  temperature, power, and throttle state.
- Output class IDs, boxes, confidence, detection metrics, track continuity,
  dropped/superseded/stale frames, and cold-start/capture/rebuild time.
- Exact Git commit and dirty state. No performance comparison against a different
  model, input, calibration, or batch size is allowed.

Run one warm-up of 20 steps, then 200 steps per trial and 30 trials per variant,
sequentially. Also test cold start, minimum/maximum supported shape, batch 1 and
the production batch, and shape-changing input. No RTX result is an Orin result.

## 3. Exact parity gates

| ID | Check | Pass/fail threshold |
|---|---|---|
| V-01 | Artifact and input provenance | Exact model/config/input hashes and class-label identity; any mismatch blocks comparison. |
| V-02 | FP32 output parity | Elementwise `abs(error) <= 1e-5 + 1e-5 * abs(reference)` for every output. |
| V-03 | BF16 output parity | Elementwise `abs(error) <= 2e-4 + (2^-7) * abs(reference)`; all values finite. |
| V-04 | Detection parity | Class IDs exact; box-center error ≤ 0.1 px; confidence absolute error ≤ 1e-3; no missed/new detections beyond the declared numeric tolerance. |
| V-05 | Quality parity | No mAP decrease and no track-loss/ID-switch increase > 5% on paired recordings. |
| V-06 | Boundary and fault handling | Minimum/maximum shape, empty image, malformed input, and graph rebuild produce no NaN/Inf, crash, stale result, or unreported fallback. |

If an output representation cannot support elementwise comparison, compare its
decoded boxes/classes using V-04/V-05 and document why V-02/V-03 are not directly
applicable. Do not hide an output difference behind a looser visual review.

## 4. Exact latency gates

| ID | Check | Pass/fail threshold |
|---|---|---|
| T-01 | End-to-end latency | Candidate p99 is below the selected real-time budget and below baseline by at least the larger of 5% or measured run-to-run drift. |
| T-02 | Tail stability | No candidate p95/p99/max regression > 5% at any pipeline stage; every stage timestamp is present. |
| T-03 | Cold start and shape changes | Capture and rebuild times are reported; no unreported stall. Acceptance requires a declared startup budget before execution. |
| T-04 | End-to-end freshness | Output timestamp age stays within the selected budget; zero unreported drops, duplicated outputs, or stale frames presented as fresh. |
| T-05 | Sustained operation | 60 min with no reset/critical thermal event; memory growth < 2%/h; last/first median latency ratio ≤ 1.25. |

A candidate that fails parity, freshness, or quality is rejected regardless of
speed. Kernel-only gains do not establish end-to-end improvement. The incumbent
path remains the default until every relevant gate passes on Orin with the
combined LIO/sensor workload.

## 5. Runner contract and evidence schema

The baseline command already exists:

```bash
python3 scripts/benchmark_detection_model.py > "$OUT/baseline-detection.txt"
```

An offline A/B runner **does not exist yet** and must not be represented as
implemented. A future runner must expose `--variant`, `--input`, `--output`,
`--steps`, and `--trials`, and must produce `aegis.vision-inference-ab.v1` with:

`schema`, `source_revision`, `model`, `input`, `variant`, `configuration`,
`timing_samples`, `output_samples`, `quality`, `cold_start`, `drops`, `thermal_power`,
`parity_gates`, `latency_gates`, `overall_result`, and
`hardware_actuation_authorized: false`.

The report must include raw samples and explicit `NOT_RUN` for missing variants;
`PASS` is prohibited when a required field or fault case is missing.
