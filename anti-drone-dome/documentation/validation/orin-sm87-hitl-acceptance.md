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
| TensorRT | 11.4.1 | Target only |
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

Run on the Orin console with props removed and actuation disabled. Replace the
repository path only if your checkout differs.

```bash
cd /path/to/defenderproject/anti-drone-dome
export RUN_ID="orin-sm87-$(date -u +%Y%m%dT%H%M%SZ)"
export OUT="$HOME/$RUN_ID"
mkdir -p "$OUT"

git rev-parse HEAD | tee "$OUT/commit.txt"
git status --short | tee "$OUT/dirty-tree.txt"
uname -a | tee "$OUT/uname.txt"
cat /etc/nv_tegra_release | tee "$OUT/l4t-release.txt"
nvcc --version | tee "$OUT/cuda-version.txt"
dpkg -l | grep -E 'tensorrt|libnvinfer|cuda' > "$OUT/package-versions.txt"
sudo /usr/sbin/nvpmodel -q --verbose | tee "$OUT/nvpmodel-before.txt"
sudo /usr/bin/jetson_clocks --show | tee "$OUT/clocks-before.txt"
chronyc tracking | tee "$OUT/chrony-tracking.txt"
chronyc sources -v | tee "$OUT/chrony-sources.txt"
```

Require SM87, JetPack 7.2.x, L4T R39.2, CUDA 13.2.x, and TensorRT 11.4.1 in the
captured output. If any item differs, stop and record `ENV-MISMATCH`; do not
silently retitle the evidence.

Measure the host timer resolution before latency tests:

```bash
python3 - <<'PY' | tee "$OUT/timer-resolution.txt"
import time
samples = []
previous = time.perf_counter_ns()
for _ in range(10000):
    current = time.perf_counter_ns()
    if current > previous:
        samples.append(current - previous)
    previous = current
print(f"minimum nonzero timer increment: {min(samples) / 1e6:.6f} ms")
PY
```

The resolution must be `<= 0.01 ms`. Preserve `chronyc` output and PTP status;
only same-clock measurements may populate end-to-end latency.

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

## Acceptance decision

A run is **HITL-PASS** only when every required gate passes, clocks are restored,
no actuation occurred, and the evidence package is complete. Any missing,
mismatched, failed, or unverifiable item produces **HITL-BLOCKED**, not a
performance claim. Physical flight remains a separate safety, range, calibration,
and authorization decision.
