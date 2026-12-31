# Orin SM87 HITL acceptance runbook

## Status and safety boundary

This is a manual acceptance procedure, not a measurement report. No command in
this document has been run by the project on BLUE hardware. Do not start a VM,
change a power mode, enable actuation, arm a vehicle, or infer flight readiness
from this runbook.

Target configuration:

| Item | Required target state | Current evidence |
|---|---|---|
| Compute | Orin NX 16 GB, compute capability 8.7 / SM87 | Target only |
| JetPack | 7.2.x | Target only |
| L4T | R39.2 | Target only |
| CUDA | 13.2.x | Target only |
| TensorRT | 10.16.2 | Target only |
| PX4 firmware and messages | v1.18.0 and matching `px4_msgs` tag | Target only |
| Firmware SBOM | SPDX 2.3 artifact and SHA-256 | **Unmeasured** |
| MAVLink signing | Spec-compliant key provisioning and disarmed key changes | **Unmeasured** |
| EKF2 fusion contract | `EKF2_SENS_EN` and `ESTIMATOR_SENSOR_FUSION_STATUS` masks | **Unmeasured** |
| Hardware bench | `px4bench` with explicit firmware hash and named timeout failures | **Unmeasured** |
| Autopilot | ARKV6X, PX4 v1.18, ARK Jetson PAB carrier | Target only |
| Power mode | Fixed and recorded before locking clocks | **Unmeasured** |
| CPU/GPU/EMC clocks | Stored, fixed during each run, restored afterward | **Unmeasured** |
| Power, thermal, endurance | 60 min nominal and loaded capture | **Unmeasured** |
| Actuation | Disabled; props removed; no arm/offboard/setpoint commands | Required |

The versioned contract is `hardware_profiles/blue_rev3.json`. It is read-only,
marks physical and compute values as design placeholders, and requires the site,
calibration, and evidence-package gates below before any execution is considered.
The PX4 topic, QoS, localhost-discovery, message-version, and freshness contract is
`hardware_profiles/blue_rev3_transport.json`. Validate it before capture and replace
every pending measurement only with observed evidence:

```bash
python -c "from validation.px4_transport import load_transport_manifest; load_transport_manifest('hardware_profiles/blue_rev3_transport.json')"
```

Use a production-intent power mode selected by the responsible operator. Do not
switch to MAXN merely to obtain a better number. NVIDIA states that
`jetson_clocks` fixes static maximum CPU/GPU/EMC frequencies within the selected
`nvpmodel` limits and that changing the power mode after running it requires a
reboot. The procedure therefore records the mode first and always restores the
saved clock state. [NVIDIA R39.2 power and clock guide](https://docs.nvidia.com/jetson/archives/r39.2/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html)

## 1. Evidence rules

Every run must retain:

- exact Git commit and dirty-tree state;
- power mode and `jetson_clocks --show` output before, during, and after the run;
- JetPack/L4T/CUDA/TensorRT versions and SM87 identity;
- monotonic host timestamps and the sensor/PTP clock domain;
- raw p50/p95/p99/max latency samples, not only medians or averages;
- accepted, completed, superseded, stale, malformed, missing, CRC-failed, and
  truncated frame/byte counters;
- memory, thread count, temperature, clocks, throttle state, and power rails;
- configuration hash, seeds, repetition count, and all acceptance decisions.

Validate the completed package with `python -m validation.acceptance_evidence "$OUT"`.
The validator checks every required file and schema, calibration state, ordered
latency percentiles, raw-log presence, threshold outcomes, and blocking defects.
It never authorizes actuation; invalid structure or a non-PASS outcome must not be
reported as acceptance.

A failed threshold remains `FAIL`; do not remove it as an outlier without a
documented defect and rerun. Host values are never presented as Orin values, and
SITL values are never presented as HITL or flight values.

## 2. Read-only preflight

Use the separate [read-only Orin preflight and shadow-estimator procedure](orin-readonly-preflight.md)
for the first bench session. Its capture utility uses no `sudo`, shell commands,
clock locks, power-mode changes, device initialization, or actuation. It writes
only the selected evidence directory and records missing tools or permissions as
`UNAVAILABLE`, never as an environment pass.

Require SM87, JetPack 7.2.x, L4T R39.2, CUDA 13.2.x, and TensorRT 10.16.2 in the
captured output. If any item differs, stop and record `ENV-MISMATCH`; do not
silently retitle the evidence. The timer-resolution result must be `<= 0.01 ms`.
Preserve `chronyc` output and PTP status; only same-clock measurements may
populate end-to-end latency.

## 3. Idle power and thermal baseline

Start a one-minute read-only capture. Do not leave `tegrastats` running after the
run.

```bash
tegrastats --interval 1000 --logfile "$OUT/tegra-idle.log" &
TEGRA_PID=$!
sleep 60
kill "$TEGRA_PID"
wait "$TEGRA_PID" || true
sudo /usr/bin/jetson_clocks --show | tee "$OUT/clocks-idle.txt"
```

Record the selected power mode, temperature, clocks, RAM, and power rails. The
60 W/40 W/other labels in package documentation are not application power
measurements.

## 4. Optional clock lock with guaranteed restore

Perform this section only after the operator explicitly approves a fixed power
mode and clock lock. Do not change `nvpmodel` after this point; if it must change,
reboot and restart the evidence run.

```bash
sudo /usr/bin/jetson_clocks --store "$OUT/before-clocks.txt"
cleanup () {
  sudo /usr/bin/jetson_clocks --restore "$OUT/before-clocks.txt"
  if [ -n "${TEGRA_PID:-}" ]; then
    kill "$TEGRA_PID" 2>/dev/null || true
    wait "$TEGRA_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
sudo /usr/bin/jetson_clocks
sudo /usr/bin/jetson_clocks --show | tee "$OUT/clocks-locked.txt"
```

The `EXIT` trap restores the previous settings on success, failure, or Ctrl+C.
If restoration fails, record `CLOCK-RESTORE-FAIL` and restore manually before any
other workload.

## 5. Build and correctness suite

Use a project-local environment; no system Python replacement is required.

```bash
python3 -m venv .venv-orin
. .venv-orin/bin/activate
python -m pip install -e '.[dev,docs]'
python -m pytest -q -W error | tee "$OUT/pytest.txt"
python -m compileall -q . | tee "$OUT/compileall.txt"
python -m pip check | tee "$OUT/pip-check.txt"
python -m mkdocs build --strict -d "$OUT/mkdocs-site" | tee "$OUT/mkdocs.txt"
python -m pip wheel . --no-deps --wheel-dir "$OUT/wheel" | tee "$OUT/wheel.txt"
```

Acceptance requires **444 tests to pass** at baseline `43b911b8`; otherwise use the count recorded for the exact commit under test. Also require zero warning-as-error failures, no
broken requirements, a strict documentation build, and a successful isolated
wheel build. Recount if a later commit changes the suite.

## 6. Timed sensor and policy benchmarks

Start `tegrastats` for the complete benchmark window and preserve every JSON
artifact. Run these sequentially; do not run timing benchmarks in parallel.

```bash
tegrastats --interval 1000 --logfile "$OUT/tegra-benchmarks.log" &
TEGRA_PID=$!

python scripts/benchmark_detection_model.py > "$OUT/detection.txt"
python scripts/benchmark_axis_kalman.py > "$OUT/kalman.txt"
python scripts/benchmark_multirate_sensing.py \
  --targets 64 --steps 240 --repetitions 7 --dwell 1 4 12 \
  --output "$OUT/multirate.json"
python scripts/benchmark_measurement_queue.py \
  --targets 64 --steps 240 --repetitions 7 --max-queue-age-ms 50 \
  --output "$OUT/measurement-queue.json"
python scripts/benchmark_burst_denoise.py \
  --repetitions 20 --output "$OUT/burst-denoise.json"
python scripts/run_observation_policy_campaign.py \
  --output "$OUT/observation-campaign.json"

kill "$TEGRA_PID"
wait "$TEGRA_PID" || true
unset TEGRA_PID
sudo /usr/bin/jetson_clocks --show | tee "$OUT/clocks-after-benchmarks.txt"
```

Required initial gates:

| Gate | Pass threshold |
|---|---|
| Numerical parity | Every existing benchmark assertion passes; no changed result without review |
| Full scan | p99 `<= 20 ms` at the selected physical rate |
| Paced queue wait | p99 `<= 1 ms`; 240/240 completions; zero unreported drops |
| Queue accounting | Every superseded, stale, late, malformed, missing, CRC-failed, and truncated item is reported |
| Full-scan interval | No 240 Hz claim unless the full path, not only a component, meets `4.167 ms` |
| Policy quality | No mission regression, no intercept-rate decrease, and no new breach |

The observation campaign's token-focused and duration leaders may differ.
Iteration-latency leadership alone is not an adoption decision.

## 7. End-to-end timestamp test

Timestamp 100 obstacle presentations from exposure through actuator
acknowledgement with a read-only instrumentation path. Do not generate actuator
output to create the acknowledgement; use the existing disabled-command echo or
bench instrument.

Required fields per sample: exposure clock/domain, sensor sequence, acquisition,
queue entry, processing start/end, fusion start/end, decision, disabled-command
acknowledgement, and every dropped stage.

Acceptance:

- end-to-end p99 `< 200 ms`;
- no sample `>= 250 ms`;
- PTP offset p99 `<= 5 ms`;
- no sample with missing clock-domain provenance;
- no stale command older than `100 ms` reaches the disabled output gate.

## 8. Sustained 60-minute run

Repeat the selected nominal workload for 60 minutes with `tegrastats` and the
measurement queue active. Capture first-hour and last-hour raw latency samples,
RAM, threads, temperatures, power, clocks, and throttle state.

| Gate | Pass threshold |
|---|---|
| Availability | No reset, missed heartbeat, worker death, or critical thermal event |
| Power | Nominal `<= 27 W`; transient `<= 61.5 W` |
| Sustained latency | Last/first median latency ratio `<= 1.25` |
| Memory | Growth `< 2%/h`; no monotonic queue growth |
| Threads | Count remains within the declared budget |
| Evidence | p50/p95/p99/max, all counters, and complete clock/thermal data present |

Stop for brownout, reset, uncontrolled temperature rise, or an unreported drop.
Record the stop reason and preserve the partial run as failed evidence.

## 9. Mission-quality acceptance

Run at least 30 paired A/B scenarios per selected rate with identical recordings
and seeds. Keep the synchronous path as the control. Measure NIS/NEES, GOSPA,
track loss, minimum separation, outcome, and stale-command age.

Do not permit dropping overload behavior until the paired evidence shows no
unapproved accuracy, track-continuity, or mission-outcome regression. Apply the
applicable two-sided 95% chi-square interval for NIS/NEES and investigate any
GOSPA or track-loss regression greater than 5%.

## 10. Restore and package

```bash
# The EXIT trap normally performs this step; run it manually if needed:
if [ -f "$OUT/before-clocks.txt" ]; then
  sudo /usr/bin/jetson_clocks --restore "$OUT/before-clocks.txt"
fi
sudo /usr/bin/jetson_clocks --show | tee "$OUT/clocks-restored.txt"
pgrep -a tegrastats || true

find "$OUT" -type f ! -name SHA256SUMS -exec sha256sum {} + > "$OUT/SHA256SUMS"
tar -C "$HOME" -czf "$HOME/$RUN_ID.tar.gz" "$RUN_ID"
```

Review privacy before sharing. Raw captures, precise locations, timestamps,
calibration data, and operator identifiers require the same handling as mission
logs. The evidence package is complete only after every gate has an observed
value, threshold, and disposition.

## 11. PX4 v1.18-specific fields and gates

Pin `v1.18.0` and the matching `px4_msgs` tag. Do not apply requirements from
PX4 `main` implicitly. Every item below remains **pending** until measured on
the exact target. `PLANNED` or `CAPTURED` is not a pass.

| Gate | Required observed evidence | Disposition |
|---|---|---|
| MAVLink signing | Spec-compliant signing state, key-provisioning state, disarmed proof before key changes, unsigned allowlist, traffic-receiver exceptions, and no encryption claim | **REQUIRED / PENDING** |
| Firmware SBOM | SPDX 2.3 SBOM artifact and SHA-256 linked to the exact firmware and board | **REQUIRED / PENDING** |
| EKF2 fusion | `EKF2_SENS_EN` mask, intended/active masks from `ESTIMATOR_SENSOR_FUSION_STATUS`, per-receiver `SENS_GPS0_DELAY` and `SENS_GPS1_DELAY`, auxiliary source IDs, and `PPS_CAP_GPS_ID` | **REQUIRED / PENDING** |
| Runtime fusion changes | Separate operator-approved test case; no implicit source toggling during ordinary replay | **REQUIRED / PENDING** |
| Invalid setpoints | Invalid attitude quaternions and non-finite thrust dropped and not counted as a valid Offboard signal; NaN-thrust motor-stop/failsafe behavior | **REQUIRED / PENDING** |
| UDP continuity | Send-timeout evidence and new-source-port rediscovery after 3 s; no indefinite sender block | **REQUIRED / PENDING** |
| Command schema | `MAV_CMD_REQUEST_MESSAGE` instead of deprecated request commands; unused command parameters rejected | **REQUIRED / PENDING** |
| px4bench | Explicit firmware Git hash, boot/communication/storage/parameter/serial evidence, named timeout failures, and no unexpected SKIP | **REQUIRED / PENDING** |
| HITL modules | `pwm_out_sim` present and sensor calibration disabled in HITL | **REQUIRED / PENDING** |
| Board identity | Exact ARKV6X revision; ARKV6X-32X is not silently assumed to be identical | **REQUIRED / PENDING** |

`SKIP` in px4bench is missing coverage, not a pass. Any arming-enabled SIH
mission requires a separate operator authorization with output rails
disconnected. This runbook does not authorize it.

For any future `main`-based compatibility plan, use `MISSION_ITEM_INT` and
review the removal of jMAVSim. Those main-only changes are not imposed on the
v1.18 stable target.

Validate the versioned transport manifest before capture:

```bash
python -c "from validation.px4_transport import load_transport_manifest; result = load_transport_manifest('hardware_profiles/blue_rev3_transport.json'); print(result)"
```

The expected summary has `v18_pending_sections=6` and
`v18_measured_sections=0`. `offboard_commands_enabled=false` and
`hardware_actuation_authorized=false` must remain set. A measured section is
accepted only with its required artifact, masks, fault observations, or PASS
report. Measured signing requires `key_provisioning_status=provisioned` and a
named artifact with its exact SHA-256; measured HITL likewise requires a named
artifact and exact SHA-256. Measured continuity requires at least one nonblank
entry in `observed_faults`, and the reviewer must verify coverage of every
required fault case. A pending or failed section produces **HITL-BLOCKED**, not
acceptance.

## Acceptance decision

A run is **HITL-PASS** only when every required gate passes, clocks are restored,
no actuation occurred, and the evidence package is complete. Any missing,
mismatched, failed, or unverifiable item produces **HITL-BLOCKED**, not a
performance claim. Physical flight remains a separate safety, range, calibration,
and authorization decision.
