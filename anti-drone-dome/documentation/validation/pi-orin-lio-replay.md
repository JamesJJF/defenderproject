# Raspberry Pi 5 versus Orin CPU-LIO replay acceptance

## Status and boundary

This is a proposed acceptance matrix, not a measurement report. No Pi, Orin,
LiDAR, VM, autopilot, or flight workload has been run. No hardware purchase or
production migration is justified yet. The flight controller retains all
stabilization, arming, failsafes, and motor-control responsibilities.

Start with DLIO's MIT-licensed ROS 2 branch and pin its exact commit. FAST-LIO
remains useful as CPU algorithm evidence but is GPL-2.0 and is not coupled into
this production-intent procedure. DLIO documentation:
<https://github.com/vectr-ucla/direct_lidar_inertial_odometry>.

## 1. Decision rules

| Workload | Candidate to evaluate first | Reason |
|---|---|---|
| CPU-only LIO with tight cost/mass/power limits | Pi 5 + active cooling | Lower-complexity companion if it meets the full gates |
| LIO plus TensorRT vision/VLM or several camera streams | Orin | Avoid a second computer and its time-sync/network failure modes |
| Measured Orin vision saturation | Pi 5 for LIO + Orin for vision/fusion | Partition only after proving a real bottleneck and acceptable added latency |
| No measured bottleneck | Current single companion | Do not add a board for architectural variety |

A flight video demonstrates feasibility for one setup, not BLUE latency, drift,
or reliability. Clock rate alone is not a benchmark.

## 2. Common evidence requirements

Use the **same LiDAR/IMU bag, per-point timestamps, calibration, DLIO commit,
dependency lock, replay rate, and configuration** on both boards. Retain:

- board model, SoC, RAM, OS image, cooling, power mode, clocks, and throttling;
- Git commit and dirty state, DLIO commit, package hashes, configuration hash,
  bag hash, and ROS 2 node graph;
- LiDAR/IMU extrinsics, IMU intrinsics, per-point timestamp schema, and clock
  domains;
- raw p50/p95/p99/max samples for every stage, not only mean FPS;
- actual odometry output rate and age, drift/ATE/RPE, dropped scans, queue
  depth, per-core CPU, memory/map growth, temperature, throttle state, and power;
- all rejected, stale, malformed, reordered, duplicated, and missing items.

Use `dtm`-only ground truth when comparing trajectories. GEDI or a model's own
input layers are not independent holdouts. Static LiDAR extrinsics belong on
`/tf_static` with reliable transient-local durability; changing
`odom -> base_link` belongs on `/tf` with no duplicate authority.

## 3. First read-only bench procedure

The following replays data only. It does not initialize a sensor, change clocks,
or send commands. `DLIO_COMMIT` must be the reviewed commit used by both boards;
it is deliberately not guessed here.

```bash
cd /path/to/defenderproject/anti-drone-dome
export DLIO_COMMIT="PINNED_REVIEWED_COMMIT"
export BAG="/path/to/recording.bag"
export CONFIG="/path/to/dlio.yaml"
export RUN_ID="lio-$(date -u +%Y%m%dT%H%M%SZ)"
export OUT="$HOME/$RUN_ID"
mkdir -p "$OUT"

git rev-parse HEAD | tee "$OUT/project-commit.txt"
git status --short | tee "$OUT/project-dirty-tree.txt"
printf '%s\n' "$DLIO_COMMIT" | tee "$OUT/dlio-commit.txt"
sha256sum "$BAG" "$CONFIG" | tee "$OUT/input-sha256.txt"
python3 scripts/orin_readonly_preflight.py --output "$OUT/preflight" --repo-root "$PWD"

# Pi 5 native read-only evidence (run only on Pi):
vcgencmd measure_temp | tee "$OUT/pi-temperature.txt"
vcgencmd measure_clock arm | tee "$OUT/pi-clock.txt"
vcgencmd get_throttled | tee "$OUT/pi-throttle.txt"

# Native replay, one board at a time; do not run timing variants in parallel.
ros2 launch direct_lidar_inertial_odometry dlio.launch.py \
  rviz:=false pointcloud_topic:=/robot/lidar imu_topic:=/robot/imu
ros2 bag play "$BAG" --rate 1.0 | tee "$OUT/replay.txt"
ros2 topic echo --once --qos-reliability reliable \
  --qos-durability transient_local /tf_static | tee "$OUT/tf-static.txt"
```

Use `pidstat` or the platform equivalent for process CPU, memory, threads, and
per-core activity. On Orin, capture `tegrastats` for the complete replay and stop
it afterward. Any start/stop lifecycle belongs to the operator; do not leave a
viewer or recorder running.

Run one warm-up replay, then 10 measured replays per board and workload:
LIO-only, then LIO plus the intended combined vision workload. Final adoption
requires 30 measured replays per configuration. Keep the replay at native rate
for latency evaluation; accelerated replay is a separate throughput experiment.

## 4. Exact acceptance matrix

These are proposed initial gates, not existing results. Any stricter value in the
versioned BLUE profile takes precedence.

| ID | Exact test | Pass/fail threshold |
|---|---|---|
| L-01 | Compare bag/config/DLIO commit/dependency hashes and TF graph. | Exact identity; no duplicate frame authority; static extrinsics use transient-local `/tf_static`. |
| L-02 | Inspect every input point and IMU sample. | 100% finite values and required per-point timestamps; zero unreported missing/reordered/duplicate items. |
| L-03 | Replay at native rate in LIO-only mode. | p99 full-pipeline latency < scan period; max < 2× period; zero unreported drops. |
| L-04 | Compare time-aligned odometry outputs. | Identical sequence/timestamps; no NaN/Inf or divergence; no unreviewed numerical difference. Starting tolerance: position error ≤ 5% after alignment. |
| L-05 | Measure ATE/RPE and odometry age/freshness. | No accuracy regression > 5% versus the incumbent board; p99 output age ≤ selected scan period. |
| L-06 | Run LIO plus intended combined workload. | Same L-03/L-04/L-05 gates; no thermal shutdown or unreported QoS/TF failure. |
| L-07 | Inject IMU gap, LiDAR delay, duplicate, reorder, and DDS loss without actuation. | Every event counted; no fabricated freshness; no stale output presented as current; deterministic recovery. |
| L-08 | Sustain selected workload for 60 min. | No reset or critical thermal event; memory growth < 2%/h; last/first median latency ratio ≤ 1.25; no unbounded map/queue growth. |

At 10 Hz the scan period is 100 ms; at 20 Hz it is 50 ms. Publisher frequency is
not evidence of fresh odometry. Report the actual output rate and timestamp age.

## 5. Required `aegis.lio-replay-ab.v1` evidence

Each report contains `schema`, `source_revision`, `board`, `workload`, `inputs`,
`configuration`, `latency_samples`, `odometry_samples`, `accuracy`, `drops`,
`thermal_power`, `fault_injection`, `gates`, `overall_result`, and
`hardware_actuation_authorized: false`. A missing field or failed gate is
`BLOCKED`, not a preference for either board. Pi and Orin results must remain in
separate reports with a paired comparison artifact; never relabel one board's
measurement as the other's.
