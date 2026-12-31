# Read-only Orin preflight and shadow-estimator A/B

## Scope

Use this procedure for the first Orin bench session. It captures native evidence
and compares track estimators offline. It does not change power modes, clocks,
DDS configuration, device settings, controllers, or mission state. No `sudo`,
VM, arming, offboard command, actuation, HITL result, or flight authorization is
part of this procedure.

`CAPTURED` means that files were written. It does not mean `ENV-PASS`, real-time
capability, hardware acceptance, or flight readiness.

## 1. Native read-only capture

On the Orin, with props removed and actuation disabled:

```bash
cd /path/to/defenderproject/anti-drone-dome
export RUN_ID="orin-sm87-$(date -u +%Y%m%dT%H%M%SZ)"
export OUT="$HOME/$RUN_ID"
python3 scripts/orin_readonly_preflight.py \
  --output "$OUT" \
  --repo-root "$PWD"
```

The utility uses fixed argument arrays with `shell=False` and an 8 s timeout. It
captures Git identity and dirty state, kernel identity without the hostname,
JetPack/L4T/CUDA/TensorRT evidence, GPU identity when the native tool exists,
power mode, clock state, chrony state, timer resolution, and allowlisted native
clock/thermal files. It does not collect environment variables, network
addresses, device serial numbers, or arbitrary files.

Every command has raw stdout/stderr, exit state, duration, and SHA-256 hashes.
Missing tools and permission errors appear in
`unavailable_or_failed_commands`; they are never converted into a pass.

Review and verify the package:

```bash
python3 -m json.tool "$OUT/manifest.json" > /dev/null
(
  cd "$OUT"
  sha256sum -c SHA256SUMS
)
python3 - "$OUT/manifest.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
print("status:", m["status"])
print("unavailable or failed:", m["unavailable_or_failed_commands"])
print("configuration changes:", m["configuration_changes"])
print("actuation authorized:", m["hardware_actuation_authorized"])
PY
```

Before any timed workload, manually verify the target contract: Orin NX 16 GB /
SM87, JetPack 7.2.x, L4T R39.2, CUDA 13.2.x, TensorRT 10.16.2, recorded power mode,
and timer resolution `<= 0.01 ms`. A missing or mismatched item is
`ENV-MISMATCH` or `UNVERIFIED`, not evidence of a different supported target.

## 2. Optional read-only LiDAR/TF inspection

Run only against the existing quiescent ROS 2 graph. This adds subscribers; it
does not start publishers, change QoS, or broadcast frames. Use the actual LiDAR
frame name and a new output directory:

```bash
python3 scripts/orin_readonly_preflight.py \
  --output "${OUT}-tf" \
  --repo-root "$PWD" \
  --ros2-tf \
  --base-frame base_link \
  --lidar-frame lidar
```

Apply these rules:

- A rigidly mounted LiDAR extrinsic transform belongs on `/tf_static` with
  reliable, transient-local delivery so late subscribers receive it.
- Changing transforms such as `odom -> base_link` belong on `/tf` at the rate
  required by the estimator, not at an arbitrary maximum rate.
- Do not republish a fixed sensor transform periodically on `/tf`. That adds
  traffic and can cause time-specific lookups to fail through stale data or
  extrapolation limits; a frame does not simply "expire" in every lookup mode.
- A moving mount or deliberate recalibration is not a fixed extrinsic. Version
  and review that change rather than hiding it in a periodic broadcaster.
- Ensure there is one authority for each transform and no duplicate static and
  dynamic publisher for the same parent/child relationship.

The `tf-dynamic-rate` and `tf-lidar-monitor` probes are intentionally bounded by
the capture timeout. Their records have `expected_timeout: true`; inspect the
partial raw output for measured rate and delay. An empty or incorrect result is
still unverified. The `/tf_static` echo requires transient-local durability.
ROS 2 references: [static transforms](https://docs.ros.org/en/rolling/Tutorials/Intermediate/Tf2/Writing-A-Tf2-Static-Broadcaster-Py.html)
and [QoS durability](https://docs.ros.org/en/rolling/Concepts/About-Quality-of-Service-Settings.html).

## 3. Shadow-estimator A/B before controller work

The offline adapter compares the existing CA `KalmanTracker` with the validated
CV/CA/CT AMM/GPB candidate on identical samples. It does not import or modify a
mission controller. Run clean and stressed campaigns sequentially:

```bash
python3 -m prototypes.imm_estimator.ab_benchmark \
  --clean --seeds 30 --steps 240 \
  --source-revision "$(git rev-parse HEAD)" \
  --output "$OUT/imm-track-clean.json"

python3 -m prototypes.imm_estimator.ab_benchmark \
  --seeds 30 --steps 240 \
  --source-revision "$(git rev-parse HEAD)" \
  --output "$OUT/imm-track-stress.json"
```

The clean control retains measurement noise but removes dropouts and outliers.
The stressed control uses the same underlying noise sequence with deterministic
three-sample dropouts and injected position outliers. Each campaign covers CV,
CA, and CT motion with 30 seeds and 240 samples per seed.

### Native recording replay

Replay a real recording without invoking a controller:

```bash
python3 -m prototypes.imm_estimator.ab_benchmark \
  --replay /path/to/track-recording.jsonl \
  --source-revision "$(git rev-parse HEAD)" \
  --output "$OUT/imm-track-replay.json"
```

Each JSONL record is `aegis.shadow-track-sample.v1` with:

| Field | Contract |
|---|---|
| `scenario_id`, `seed` | Constant recording identity |
| `dt_s`, `timestamp_s` | Positive fixed step and non-negative timestamps increasing by exactly that step |
| `measurement_m` | Two finite XY values or `null` for a dropout; the first sample must be present |
| `measurement_variance_m2` | Optional positive variance; defaults to `1.0` |
| `truth` | Seven finite values: `x,y,vx,vy,ax,ay,turn_rate`, used only for offline error evaluation |
| `quality` | Descriptive validity label; it does not override the measured value |
| `recording_variant` | `clean`, `stress`, or another provenance label |

Truth is never supplied to either estimator. It is used only after prediction to
calculate errors and NEES. Preserve the source recording and its hashes with the
report; synthetic ground truth is not physical-sensor evidence.

### Metrics and decision limits

- Position/velocity RMSE, mean, standard deviation, p95, and maximum errors,
  paired sample for sample after warm-up.
- NEES p50/p95 and coverage with the candidate's configured limit and an explicit
  consistency result. Baseline NEES has six states; candidate NEES has seven, so
  their raw values are not interchangeable. CT acceleration and its covariance
  use the derived `omega * [-vy, vx]` mapping; singular nullspace residuals are
  `null`, not silently regularized.
- Freshness, accepted/rejected/invalid samples, model transitions, and dominant
  model.
- p50/p95/p99/max host update time. Baseline timing includes every predict/update
  step; candidate timing covers measurement updates only. These are not
  like-for-like Orin latency measurements.

For held-out generalization, use a different seed range and recording rate while
retaining the exact report configuration:

```bash
python3 -m prototypes.imm_estimator.ab_benchmark \
  --clean --seed-start 5000 --seeds 30 --steps 240 --dt 0.025 \
  --source-revision "$(git rev-parse HEAD)" \
  --output "$OUT/imm-track-held-out-25ms.json"
```

`candidate_consistency.controller_review_allowed` is always `false` in this
prototype. A NEES p95 above the configured limit is a consistency blocker even
when RMSE improves. A clean-data RMSE regression, unexpected valid-sample
rejection, stale-state fabrication, or missing raw evidence also blocks
adoption. Only after satisfactory native track-quality evidence should a
separate, paired mission-outcome review be considered; no controller change is
part of this procedure.
