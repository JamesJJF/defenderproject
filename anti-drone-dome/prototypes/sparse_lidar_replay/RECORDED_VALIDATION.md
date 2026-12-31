# Recorded-dataset independent validation package

**Status:** `AWAITING_DATASET`. No suitable recorded TAP-Vid, camera, rosbag,
MCAP, DB3, or LiDAR trajectory dataset was present when this package was prepared.
The included dry run is synthetic and is not recorded-dataset evidence.

## 1. Scope and integrity boundary

This package validates safe NPZ datasets, runs the standalone sparse tracker and
LiDAR trajectory scorer, and compares frozen baseline/candidate campaigns with
block-bootstrapped paired confidence intervals. It does not execute CoWTracker2,
import external tracker code/weights/outputs, read pickle, change the controller,
or connect to production, Orin, PX4, HITL, or flight systems.

Ground truth appears only in `truth_positions`, `occluded`, optional
`truth_moving`, and `reference_positions_m`; the tracker receives only `frames`
and query coordinates. Dataset license approval must be explicit and independently
reviewed for the intended use. A schema-valid file is not automatically license-
or acceptance-approved.

## 2. Safe NPZ contracts

Loaders use `np.load(..., allow_pickle=False)` and read every entry, so hidden
object arrays are rejected. All numeric arrays must be real and finite.

### Sparse clip: `aegis.sparse-recorded-replay.v1`

| Key | Required shape/type | Meaning |
|---|---|---|
| `frames` | `[T,256,256]`, real numeric | Grayscale frames; no object arrays |
| `queries` | `[Q,3]`, finite numeric | `(query_frame, x, y)` in pixels |
| `truth_positions` | `[T,Q,2]`, finite numeric | Scoring-only target positions |
| `occluded` | `[T,Q]`, Boolean | Scoring-only occlusion flags |
| `truth_moving` | Optional `[T,Q]`, Boolean | Scoring-only relative-motion labels |
| `video_id` | Optional Unicode scalar | Non-object identifier |

`T >= 2`, `Q >= 1`, query frames are integers in `[0,T-2]`, and every query
subclip satisfies `T-query_frame <= 125`. Longer inputs are rejected, never
silently truncated. The queried-first protocol excludes each query frame and all
pre-query frames from TAP-style metrics. Position RMSE visibility fractions still
show pre-query frames separately, so reviewers can distinguish protocol exclusion
from a tracking failure.

For RGB sources, freeze and hash the converter before evaluation. Resize using a
documented filter to 256×256, then apply one documented grayscale conversion and
record its `conversion_id`. Do not change scaling or conversion between baseline
and candidate.

### LiDAR trajectory: `aegis.lidar-recorded-replay.v1`

| Key | Required shape/type | Meaning |
|---|---|---|
| `timestamps_s` | `[N]`, finite, strictly increasing | Exact sample clock; `N >= 2` |
| `estimated_positions_m` | `[N,3]`, finite | Candidate/baseline trajectory |
| `reference_positions_m` | `[N,3]`, finite | Scoring-only aligned reference |
| `replay_id` | Optional Unicode scalar | Non-object identifier |

Samples are exact-index aligned. No interpolation, time reassignment, rotation
APE, deskew, mapping, or calibration claim is inferred. External LIO adapters
must produce this safe contract and preserve their own source/config hashes.

## 3. Manifest and provenance

Copy `recorded_manifest.example.json` and add one entry per NPZ. Every entry
requires:

- Unique `id`; `kind` = `sparse` or `lidar`; relative `path`; exact SHA-256.
- Nonempty `license_id`, `source_url`, `conversion_id`, `split`, `scenario`, and `block`.
- `role` = `calibration`, `validation`, or `holdout`.
- `license_review.status = approved`, a named `reviewer`, and
  `military_use_allowed = true` after independent review.

The validator rejects missing files, hash mismatches, FAIR/external-tracker
artifact references, unsafe arrays, and incomplete provenance. Dataset files are
not committed to the repository.

## 4. Exact commands

Run from `anti-drone-dome/` with the project Python environment.

### Synthetic dry run

```bash
python -m prototypes.sparse_lidar_replay.recorded dry-run \
  --output-dir /tmp/sparse-lidar-dry-run --repetitions 3
```

Expected disposition: `DRY_RUN_COMPLETE`. This validates the workflow only.

### Validate a recorded manifest

```bash
python -m prototypes.sparse_lidar_replay.recorded validate \
  --manifest /absolute/path/to/manifest.json
```

An empty manifest returns `AWAITING_DATASET`; any invalid entry fails closed.

### Run baseline and candidate campaigns

Use identical NPZ files and the same manifest for both arms. The scalar and
vectorized backends share the same tracker contract and scoring code; only the
bounded NCC candidate evaluation differs. Record the exact source revision and
dependency environment outside the dataset hash.

```bash
python -m prototypes.sparse_lidar_replay.recorded run \
  --manifest /absolute/path/to/manifest.json \
  --output /absolute/path/to/baseline-campaign.json --repetitions 7 \
  --matching-backend scalar

python -m prototypes.sparse_lidar_replay.recorded run \
  --manifest /absolute/path/to/manifest.json \
  --output /absolute/path/to/candidate-campaign.json --repetitions 7 \
  --matching-backend vectorized
```

The runner checks deterministic positions, visibility, and LiDAR metrics across
repetitions and reports per-video p50/p95/max host timing plus per-video macro
averages. Host timing is not Orin or real-time evidence.

### Paired comparison

```bash
python -m prototypes.sparse_lidar_replay.compare \
  --baseline /absolute/path/to/baseline-campaign.json \
  --candidate /absolute/path/to/candidate-campaign.json \
  --output /absolute/path/to/paired-comparison.json \
  --holdout-only --bootstrap-samples 5000
```

Dataset IDs, input hashes, splits, roles, scenarios, and blocks must match. The
comparison resamples independent `block` values with replacement. One block is
reported as not statistically evaluable. Missing metrics or empty pairings fail.
Use `--metrics average_jaccard occlusion_accuracy runtime_ms_p50` for a focused
comparison; otherwise shared available metrics are selected automatically.

### Regression tests

```bash
python -m pytest -q -W error \
  tests/test_sparse_lidar_replay.py tests/test_sparse_lidar_recorded.py
```

## 5. Acceptance protocol

Follow `acceptance_matrix.json`: 30 paired screening runs per scenario, then 73
paired fresh-seed holdout runs per scenario. Calibration, validation, and holdout
must be disjoint. No acceptance seed may be used for tuning.

A result is not accepted merely because replay completes. Reviewers must apply
the frozen accuracy, coverage, latency, memory, fault-detection, and effect-size
gates. AJ/OA/position accuracy use 256×256 queried-first evaluation and per-video
macro averaging. A claimed improvement requires the paired 95% CI to lie entirely
on the beneficial side and enough independent blocks for inference. Higher-tier
accuracy regressions cannot be waived for lower-tier runtime gains.

## 6. Independent reviewer checklist

- [ ] Source/dependency revisions and baseline/candidate identities are frozen.
- [ ] Every NPZ hash and manifest entry validates; no pickle/object arrays exist.
- [ ] Dataset and dependency licenses are independently approved for intended use.
- [ ] RGB/resize/grayscale and LiDAR adapter conversions are frozen and hashed.
- [ ] Query frames, occlusion, coordinate scaling, and exact-index alignment are correct.
- [ ] No ground truth reaches tracking; no restricted external artifacts are used.
- [ ] Screening/validation/holdout blocks are disjoint and no holdout seed tuned.
- [ ] Repetitions are deterministic; every rejected/incomplete clip is accounted.
- [ ] Per-video macro metrics and block-bootstrap scripts are rerun independently.
- [ ] p50/p95/p99/max latency, memory, load, thermal/power state are captured where applicable.
- [ ] Dry-run and host evidence are not relabeled as recorded, Orin, HITL, or flight evidence.
- [ ] Perception, validation, embedded, and independent V&V reviewers sign the disposition.
