# Orin and PX4 evidence track for the accuracy/forecast stack

## Scope and hard boundary

Use this runbook for independent read-only evidence collection on an Orin target.
It does not change power modes, clocks, kernels, DDS configuration, device
settings, mission controllers, or flight-authorization state. No VM, `sudo`,
privileged mount, arming, offboard command, actuation, HITL result, or flight
claim is part of this runbook.

`CAPTURED` means files were written. It does not mean `ENV-PASS`, real-time
capability, HITL acceptance, physical-sensor validity, or flight readiness.

## 1. Acceptance order

Evaluate candidates lexicographically:

1. **Accuracy and validity:** track/forecast errors, NIS/NEES, false-feasible
   rates, terminal miss, and verified interception confidence.
2. **Reaction time:** fresh-capture-to-command and maneuver-to-correction
   latency, p50/p95/p99/max, deadline misses, and fallback activation delay.
3. **Time to intercept:** verified contact time, p95 duration, and timeouts.
4. **Speed profile:** commanded, achieved, and closing speed with acceleration
   and saturation limits. Do not maximize speed independently.
5. **Energy used:** per-seed and p95 normalized SIL energy; later, separately
   identified electrical energy. Never trade a higher-tier regression for a
   lower-tier improvement.

Host and Orin timing are different evidence tiers. Normalized SIL energy is not
measured electrical energy.

## 2. Read-only native preflight

On the Orin, with propellers removed and actuation disabled:

```bash
cd /path/to/defenderproject/anti-drone-dome
export RUN_ID="orin-full3d-$(date -u +%Y%m%dT%H%M%SZ)"
export OUT="$HOME/$RUN_ID"
python3 scripts/orin_readonly_preflight.py \
  --output "$OUT" \
  --repo-root "$PWD"
```

Verify the package and every unavailable item:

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

Review the exact target contract before timing anything: board and compute
capability, JetPack/L4T, CUDA, TensorRT, power mode, clocks, thermal state,
chrony, timer resolution, and dirty source tree. A mismatch is `ENV-MISMATCH`
or `UNVERIFIED`, not a supported-target pass.

## 3. Host or Orin regression and shadow replay

Run from `anti-drone-dome` using the repository's configured test environment:

```bash
python3 -m pytest -q \
  tests/test_full_3d_imm.py \
  tests/test_maneuver_wind_forecast.py \
  tests/test_adaptive_conformal.py \
  tests/test_reachability_terminal_qp.py \
  tests/test_orin_readonly_preflight.py

python3 -m prototypes.imm_estimator.ab_benchmark_3d \
  --output "$OUT/full-3d-imm-synthetic.json" \
  --revision "$(git rev-parse HEAD)" \
  --repeats 8 \
  --seed-start 20000

python3 -m prototypes.imm_estimator.mission_shadow_ab_3d \
  --output "$OUT/full-3d-imm-mission.json" \
  --seed-start 2000000 \
  --repeats 4
```

The first campaign uses synthetic CV/CA/CT/dropout recordings. The second uses
BLUE delayed/noisy measured-sensor replays; truth remains scoring-only. A
controller is executed only to produce the unchanged baseline trajectory. No
candidate command is applied to the plant.

Required review fields include position/velocity/acceleration RMSE, NEES,
PSD failures, NIS rejection, recovery reinitialization, freshness, and runtime.
A synthetic improvement is not sufficient for production adoption. Baseline
and crosswind regressions must remain visible in the report.

## 4. Reaction-time evidence

For each stage, record capture timestamp, queue entry, estimator start/end,
forecast start/end, guidance start/end, serialization end, transport receipt,
and command application time where available. Report distributions and maxima
under representative CPU, memory, network, and thermal load.

The current host full-IMM update cost is hundreds of microseconds per update,
with multi-millisecond outliers. The terminal QP matrix has a host mean around
one millisecond per solve, but no Orin result exists. Neither value is a
real-time guarantee. `deadline_ms` in the QP is a fallback threshold, not a way
to interrupt the BLAS/BVLS work already running. A hard real-time claim requires
bounded target execution and independently measured recovery behavior.

## 5. PX4 transport and HITL separation

Before any HITL run, validate the read-only transport manifest:

```bash
python3 -m pytest -q tests/test_px4_transport.py tests/test_sitl_bridge.py
python3 -m json.tool /path/to/px4-transport-manifest.json > /dev/null
```

The manifest validator requires a dedicated localhost-only link, PX4-compatible
QoS, explicit pending/measured status, freshness, queue/drop counters, and
`offboard_commands_enabled=false`. Do not silently promote placeholder message
definitions to measured status.

PX4 HITL uses normal firmware on real flight-controller hardware, but simulated
data enters differently from SITL and some normal sensor/commander behavior is
bypassed. Therefore HITL evidence must name which interfaces were physical and
which were simulated. It does not close physical camera, radar, acoustic,
positioning, actuator, calibration, site, or flight acceptance.

Required fault matrix when a bench is authorized separately:

- boot-time versus Unix-epoch timestamp rejection;
- delayed, duplicated, reordered, malformed, non-finite, and stale samples;
- queue overflow, dropped link, sequence gaps, and recording errors;
- recovery with finite samples and no false fresh state;
- p50/p95/p99/max end-to-end latency and watchdog/fallback behavior.

No fault-injection run is authorized by this document. Each requires its own
operator-approved bench configuration and restoration record.

## 6. PX4 v1.18 evidence contract

Pin `v1.18.0` and matching `px4_msgs`; do not apply `main` changes implicitly.
The transport manifest now carries pending-by-default evidence blocks for:

- spec-compliant MAVLink signing, disarmed key changes, unsigned allowlists,
  traffic-receiver exceptions, and no encryption claim;
- SPDX 2.3 firmware SBOM and SHA-256;
- `EKF2_SENS_EN`, `ESTIMATOR_SENSOR_FUSION_STATUS` masks, per-receiver GPS
  delays, auxiliary source IDs, and `PPS_CAP_GPS_ID`;
- invalid attitude/non-finite-thrust rejection, invalid-setpoint Offboard
  suppression, NaN-thrust motor-stop behavior, UDP send timeout, and new-port
  rediscovery after 3 s;
- `MAV_CMD_REQUEST_MESSAGE`, rejection of unused command parameters, and the
  `pwm_out_sim` HITL module;
- `px4bench` with explicit firmware hash and named timeout failures. Unexpected
  `SKIP` is missing coverage, not a pass.

Validate with:

```bash
python -c "from validation.px4_transport import load_transport_manifest; result = load_transport_manifest('hardware_profiles/blue_rev3_transport.json'); print(result)"
```

The pending summary has `v18_pending_sections=6` and
`v18_measured_sections=0`. A measured section requires its artifact, masks,
fault observations, or PASS report. Any pending, failed, or unverifiable item
produces **HITL-BLOCKED**, not acceptance. A future `main` compatibility plan
must use `MISSION_ITEM_INT` and account for jMAVSim removal; those requirements
are not imposed on the stable v1.18 target.

## 7. Evidence disposition

Current dispositions from the stacked prototype:

- Full 3D IMM: experimental; synthetic and BLUE A/B evidence exists, but
  baseline-direct/crosswind regressions and NEES limitations block adoption.
- Adaptive conformal: experimental validation-layer improvement; not all
  scenario groups pass, and long-run coverage is not per-engagement validity.
- Two-phase reachability: rejected as a gate due to high false-feasible rates.
- Shadow terminal QP: numerical formulation and fallback regressions pass;
  terminal speed failures remain and no mission outcome is inferred.
- Physical Orin/PX4: no physical result until the commands above produce native
  evidence and are independently reviewed.
