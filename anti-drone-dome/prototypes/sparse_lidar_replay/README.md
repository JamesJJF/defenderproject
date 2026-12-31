# License-safe sparse-tracking and LiDAR replay prototype

Standalone NumPy-only offline evidence. No production camera, calibration,
estimator, guidance, mission-commit, hardware, or actuation module is imported or
changed. Ground truth is accepted only by scoring functions.

## Provenance and license boundary

The implementation uses conventional normalized-cross-correlation template
matching, deterministic support grids, forward/backward consistency, median
support displacement, and timestamp-aligned absolute position error. It was
written independently for this prototype and contains no external tracker source,
model weights, or generated outputs.

In particular, no CoWTracker2 code, weights, outputs, or other FAIR Noncommercial
Research License artifacts are used. That license is incompatible with this
project's intended domain. The separate `lidar_slam` project is a reference for
replay evidence patterns only; no `lidar_slam` source is vendored or linked here.
Dependency and dataset licenses still require review before a recorded campaign.

## Implemented scope

- Bounded 125-frame maximum windows, 32 queries, and eight support points/query by default.
- Finite grayscale input validation and complete-reference-template checks.
- Vectorized bounded normalized-correlation search with deterministic ties and sub-pixel parabolic refinement.
- TAP-Vid-style AJ, position accuracy at 1/2/4/8/16 px, and occlusion accuracy, with explicit queried-first evaluation masks.
- Constant-velocity search prediction and explicit visibility/confidence outputs.
- Forward/backward rejection for inconsistent or ambiguous matches.
- Relative 2D query motion inferred against valid local support points. This is **not** a 3D motion or camera-pose estimate.
- Exact-index LiDAR position APE, p95/max/final error, timing-gap, and excess-jump metrics.
- Machine-checked synthetic gates with missing/nonfinite metrics failing closed.

The LiDAR module scores an existing trajectory; it does not implement LiDAR
odometry, deskewing, loop closure, mapping, rotation APE, or calibration. Those
capabilities require a separately reviewed replay adapter and dataset evidence.

## Run

From `anti-drone-dome/`:

```bash
python -m prototypes.sparse_lidar_replay.benchmark
python -m prototypes.sparse_lidar_replay.benchmark --output /tmp/sparse-lidar-replay.json
python -m pytest -q -W error tests/test_sparse_lidar_replay.py
```

`SYNTHETIC_PASS` means only that the deterministic smoke fixtures met the gates
below. `recorded_campaign` remains `NOT_RUN`, and Orin/HITL/flight qualification
remains `NOT_ESTABLISHED`.

## Acceptance matrix

The machine-readable source of truth is `acceptance_matrix.json`.

### Common entry gates

1. Freeze source, dependencies, configuration, dataset hashes, scenarios, and disjoint calibration/validation/holdout splits.
2. Record frames, units, extrinsics, synchronization, calibration status, and all drops/rejections.
3. Run baseline and candidate on identical inputs; truth remains scoring-only.
4. Freeze work, memory, and runtime caps before execution.
5. Require 100% finite-output/drop accounting. Missing evidence is `HOLD`; a hard-gate failure is `FAIL`.
6. Assign perception, validation, embedded, and independent V&V reviewers before recorded acceptance.

### Current synthetic exit gates

| Workload | Metric | Gate |
|---|---|---:|
| Sparse | Query visible fraction | ≥ 0.95 |
| Sparse | Position RMSE | ≤ 0.75 px |
| Sparse | Position p95 | ≤ 1.0 px |
| Sparse | Relative-motion accuracy | ≥ 0.95 |
| Sparse | Average Jaccard (AJ) | ≥ 0.95 |
| Sparse | Average position accuracy | ≥ 0.95 |
| Sparse | Occlusion accuracy (OA) | ≥ 0.95 |
| Sparse | Nonfinite outputs | 0 |
| LiDAR | Position RMSE | ≤ 0.05 m |
| LiDAR | Position p95 | ≤ 0.10 m |
| LiDAR | Gap fraction | 0 |
| LiDAR | Excess-jump fraction | 0 |
| LiDAR | Exact-index aligned fraction | 1.0 |
| LiDAR | Nonfinite outputs | 0 |

### Measured runtime improvement

Two preserved scalar/vectorized pairs show **25.99×** and **8.98×** p50 host speedups, with identical visibility, position RMSE/p95/max, relative-motion metrics, point counts, and nonfinite counts. Host timing varied between pairs, so the evidence supports a substantial improvement over our scalar implementation, not a fixed speedup factor or an Orin/real-time claim.

### External comparison boundary

The synthetic fixture reports AJ, position accuracy, and OA of 1.0. This does **not** establish superiority over CoWTracker2 or any other tracker. No external tracker was executed and no external tracker outputs were used. A valid future comparison requires the same recorded dataset, 256×256 scaling, queried-first protocol, visibility rules, per-video macro averaging, and independently permitted baseline evidence.

### Recorded sparse-tracking campaign

Use 30 paired screening runs and 73 fresh-seed paired holdout runs for each of:
static/static, moving-camera/static, static/moving, moving-camera/moving,
occlusion/reappearance, low-texture/repetition, and dropout/NaN/Inf/boundary.
Acceptance requires trackable-query coverage ≥95%, occluded-query false-visible
fraction ≤1%, motion balanced accuracy ≥90%, position RMSE improvement ≥10% over
baseline with the paired 95% CI entirely below zero, p95 latency ≤1.25× baseline,
deadline misses ≤1%, and zero nonfinite outputs or cap exceedances. Target p99,
maximum latency, and peak RSS must fit the frozen budget.

### Recorded LiDAR campaign

Use the same screening/holdout protocol across nominal, timestamp gaps/reordering,
pose jumps, geometric degeneracy, motion distortion/deskew, frame/extrinsic/clock
faults, and dropout/NaN/Inf/boundary scenarios. Acceptance requires APE RMSE
improvement ≥5% over baseline with paired 95% CI entirely below zero, no p95 or
final-error regression, injected gap/jump recall ≥99%, false alarms ≤1%, complete
sample accounting, processing RTF p95 ≤1.0, deadline misses ≤1%, and peak RSS
≤8192 MiB on the 16 GiB target profile. Record clocks, power, thermal state, and
concurrent load. Map, deskew, rotation, and calibration quality are separate gates.

### Promotion boundary

Accuracy and track validity come first, followed by reaction-time evidence,
downstream shadow replay, Orin measurements, and independent HITL/flight evidence.
No synthetic or host result authorizes production coupling, changes the controller,
or establishes qualification/certification.

## Recorded-dataset package

See `RECORDED_VALIDATION.md` for the safe NPZ contracts, manifest validation,
exact baseline/candidate commands, block-bootstrap comparison, and independent
reviewer checklist. Recorded status is currently `AWAITING_DATASET`; the included
dry run is synthetic workflow evidence only.
