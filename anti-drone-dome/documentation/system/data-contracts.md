# Data contracts and coordinate frames

All versioned interfaces use JSON-compatible values and explicit schema names.

## Coordinate conventions

- Mission state: local East-North-Up (ENU)
- Position: metres
- Velocity: metres per second
- Acceleration: metres per second squared
- Time: seconds

Flight-log validation can ingest ENU or NED and converts before alignment.

## Schemas

| Schema | Producer | Purpose |
|---|---|---|
| `aegis.tactical.v1` | Tactical UDP publisher | Compact live state for external clients |
| `aegis.mission.v1` | Mission recorder | Run identity, environment, result, artifacts |
| `aegis.telemetry-sample.v1` | Mission recorder | Normalized mission snapshots |
| `aegis.mission-event.v1` | Mission recorder | Ordered mission lifecycle events |
| `aegis.hardware-profile.v1` | Hardware profile loader | Vehicle, protocol, safety, and gates |
| `aegis.regression-campaign.v1` | Scenario catalog | Named deterministic stress cases |
| `aegis.regression-report.v1` | Campaign runner | Episode evidence and gate decisions |
| `aegis.elevation-grid.v1` | Elevation downloader | Local-ENU terrain samples and provenance |
| `aegis.companion-perception.v1` | Onboard companion | Timestamped camera detections without actuation |
| `aegis.vision-model.v1` | Vision manifest tools | Exact detector identity, artifact hash, and inference configuration |
| `aegis.vision-replay-report.v1` | Vision replay | Source/output hashes and host replay performance |
| `aegis.airframe-profiles.v1` | Airframe catalog | Physical, aerodynamic, propulsion, energy, visual, and evidence parameters |
| `aegis.airframe-calibration.v1` | Calibration tool | Bounded candidate recommendations from aligned logs |
| `aegis.multirate-sensing-benchmark.v1` | Multi-rate sensor benchmark | Physical dwell scan counts, full-path timings, and speedups |
| `aegis.measurement-timing.v1` | Measurement queue completion | Stage, sequence, capture clock, queue wait, processing, and same-clock latency |
| `aegis.measurement-queue-stats.v1` | Measurement queue | Accepted, completed, superseded, stale, close-drop, sequence/depth, age-budget, error, and timing counters |
| `aegis.measurement-queue-benchmark.v1` | Queue A/B benchmark | Synchronous, paced, and burst timing plus exact work/drop counts |
| `aegis.burst-denoise-benchmark.v1` | Burst denoising A/B benchmark | Synthetic-burst MSE, alignment metadata, and host timing distributions |
| `aegis.observation-recording.v1` | Offline observation replay | Initial interceptor state and timestamped target/camera observations |
| `aegis.observation-policy-replay.v1` | Observation-policy A/B replay | Recording identity, counterfactual outcomes, budgets, confidence, and raw latency distributions |
| `aegis.observation-policy-campaign.v1` | Paired observation-policy campaign | Multi-recording aggregates, paired deltas, acceptance gates, and variant recommendations |
| `aegis.capture-dwell.v1` | Scheduled capture framing | Sequence, scheduled/actual capture times, clock domain, lateness, samples, and dwell duration |
| `aegis.transport-integrity-stats.v1` | Streaming transport parser | CRC, resynchronization, late/missing/dropped/truncated frame and byte counters |
| `aegis.geodetic-conversion-benchmark.v1` | Geodetic conversion benchmark | Exact parity and host conversion timing distributions |
| `aegis.recording-writer-stats.v1` | Bounded asynchronous recording writer | Submitted/written records, queue capacity/depth, full/error drops, completion, and worker state |
| `aegis.acceptance-manifest.v1` | BLUE acceptance evidence package | Run/test identity, software and board versions, operator, clocks, and configuration hashes |
| `aegis.acceptance-environment.v1` | BLUE acceptance evidence package | Power mode, supply, ambient, cooling, network, and RF environment |
| `aegis.acceptance-calibration.v1` | BLUE acceptance evidence package | Required sensor/geodetic/time calibration identifiers, dates, and measured/pending state |
| `aegis.acceptance-metrics.v1` | BLUE acceptance evidence package | Sample count, ordered latency distribution, errors, drops, overruns, watchdogs, resets, and timeouts |
| `aegis.acceptance-result.v1` | BLUE acceptance evidence package | PASS/FAIL/BLOCKED/NOT_RUN status, thresholds, blockers, and rationale |
| `aegis.acceptance-defects.v1` | BLUE acceptance evidence package | Every anomaly with severity and blocking state |
| `aegis.acceptance-evidence-validation.v1` | Offline evidence validator | Structural validity, consistent outcome, artifact counts, and no-actuation boundary |
| `aegis.px4-transport-manifest.v1` | PX4 companion transport profile | Message-definition lock, localhost DDS isolation, per-topic rates, QoS, freshness budgets, and pending/measured metrics |
| `aegis.px4-transport-validation.v1` | PX4 transport manifest validator | Topic counts, pending/measured evidence state, and offboard/actuation-disabled boundary |
| `aegis.stereo-depth-ab.v1` | Standalone stereo-depth prototype | Raw/confidence-masked coverage, disparity/depth errors, invalid samples, and host-only timing |
| `aegis.gate-policy-ab.v1` | Standalone gate-policy A/B | Age-only versus full gate decisions, hold/reset reasons, and no-actuation boundary |
| `aegis.camera-replay-ab.v1` | Standalone camera replay prototype | Bounded delay/dropout trace, consecutive delivered IDs, source capture times, arrival-reset versus capture-time freshness, and consistency checksum |
| `aegis.camera-replay-validation.v1` | Standalone camera replay verifier | Deterministic trace/summary/checksum consistency, explicit proof limits, and no-actuation boundary |
| `aegis.selector-objective-evaluation.v1` | Standalone early-crosswind selector | Independent interception, duration, energy, and saturation gates with no weighted-score hiding |
| `aegis.imm-estimate.v1` | Standalone CV/CA/CT estimator | Bounded state, covariance, model probabilities, and no-actuation boundary |
| `aegis.imm-health.v1` | Standalone CV/CA/CT estimator | Freshness, NIS/error, and acceptance/rejection counters |
| `aegis.imm-consistency.v1` | Standalone CV/CA/CT estimator | Per-model and fused NEES, derived-CT acceleration covariance, consistency limit, and null for undefined singular-nullspace residuals |
| `aegis.imm-estimator-benchmark.v1` | Standalone estimator benchmark | Deterministic model outputs and host update-time distributions |
| `aegis.shadow-track-sample.v1` | Offline shadow-estimator replay | Recording identity, fixed timestep, nullable XY measurement, variance, offline truth, and impairment provenance |
| `aegis.imm-track-ab.v1` | Paired shadow-estimator benchmark | Baseline/candidate RMSE, NEES, freshness, rejection counters, consistency gate, raw timing, and no-controller-change boundary |
| `aegis.orin-readonly-preflight.v1` | Read-only Orin evidence capture | Fixed command records, native files, hashes, unavailable tools, expected TF timeouts, and no-system-change boundary |
| `aegis.deferred-queue-ab.v1` | Standalone deferred-queue A/B | Configuration, baseline/deferred latency distributions, capacity/depth, and exact completed/overflow/stale/close/timeout outcomes |
| `aegis.deferred-queue-campaign.v1` | Deferred-queue acceptance matrix | Named logical-time cases, conservation, scaling results, and no-RTOS/no-production boundary |
| `aegis.spacetime-astar-ab.v1` | Offline space-time versus sparse A* | Both paths/costs/expansions, synchronized dynamic collisions, bounded status, and no-actuation boundary |
| `aegis.spacetime-astar-campaign.v1` | Space-time A* acceptance matrix | Static parity, waiting/detour, no-path, and expansion-limit cases |
| `aegis.lio-replay-ab.v1` | Proposed Pi/Orin LIO replay evidence | Board/workload/input identity, latency/accuracy/freshness, drops, thermal/power, fault injection, and gate results |
| `aegis.vision-inference-ab.v1` | Proposed Orin vision A/B evidence | Model/input/variant identity, output parity, raw timing, cold start, quality, drops, thermal/power, and gate results |
| `aegis.dem-terrain-evidence.v1` | Offline DEM and zarrscape evidence | Source/evidence status, aligned ground/obstacle/slope deltas, false/missed obstacles, zarr validation, and no-controller boundary |
| `aegis.swarm-mission.v1` | Standalone swarm mission planner | Per-drone role/law/strategy, energy, handoffs, deconfliction, communication holds, bounded reacquisition/recovery, and no-actuation boundary |
| `aegis.sparse-lidar-replay-evidence.v1` | Standalone sparse/LiDAR synthetic replay | Tracking/LiDAR accuracy, bounded runtime, acceptance gates, and no-recorded/hardware boundary |
| `aegis.sparse-lidar-replay-acceptance.v1` | Sparse/LiDAR acceptance protocol | Provenance, synthetic gates, recorded campaign requirements, and promotion order |
| `aegis.recorded-validation-manifest.v1` | Safe recorded NPZ manifest | Dataset hashes, license review, conversion identity, split/role/scenario/block, and safe array contracts |
| `aegis.sparse-recorded-replay.v1` | Recorded sparse-clip replay | Queried-first metrics, query groups, deterministic repetitions, and host timing |
| `aegis.lidar-recorded-replay.v1` | Recorded LiDAR trajectory replay | Exact-index position APE, timing gaps, excess jumps, and host timing |
| `aegis.recorded-campaign.v1` | Recorded replay campaign | Per-dataset reports, per-video macro averages, dry-run/recorded status, and pending acceptance |
| `aegis.recorded-paired-comparison.v1` | Paired recorded campaign comparison | Input identity, block-bootstrap deltas/CI, statistical evaluability, and review-required acceptance |

## Tactical UDP

```json
{
  "schema": "aegis.tactical.v1",
  "sequence": 42,
  "mission_time_s": 8.2,
  "timestamp_clock": "simulation-relative",
  "status": "ENGAGING",
  "site": "Southern Ontario training site",
  "guidance": "apn",
  "coordinate_frame": {
    "type": "local-tangent-plane",
    "axes": "ENU",
    "position_unit": "m",
    "velocity_unit": "m/s",
    "orientation": "xyzw"
  },
  "georeference": {
    "origin": {
      "latitude": 43.0,
      "longitude": -79.0,
      "altitude_m": 0.0
    },
    "status": "placeholder"
  },
  "terrain": {
    "source": "Copernicus DEM GLO-90",
    "collision_authoritative": true
  },
  "tracks": {
    "intruder": {
      "id": "TRK-001",
      "role": "intruder",
      "asset_id": "intruder/shahed136",
      "type": "shahed136",
      "position_enu_m": [210.0, 430.0, 120.0],
      "velocity_enu_mps": [-21.0, -38.0, 0.0],
      "orientation_xyzw": [0.0, 0.0, 0.88, 0.47]
    },
    "interceptor": null
  }
}
```

UDP is intentionally lightweight and unordered. Consumers must reject malformed
packets, monitor sequence gaps, and treat stale state as unavailable rather
than extrapolating indefinitely.

Publishers include a unique `mission_id` (up to 64 characters) in each tactical
packet. A new, previously unseen mission ID starts a fresh sequence epoch;
returning to an older ID or omitting the ID after an identified epoch is rejected.
Legacy recordings without mission IDs remain valid but are accepted only with
strictly increasing sequence and mission time—time-only restarts are not accepted.

The canonical schema is
[`aegis.tactical.v1.schema.json`](../schemas/aegis.tactical.v1.schema.json).
The current geodetic coordinates are explicitly marked as placeholders and must
not be interpreted as an approved operating site.

## Evidence integrity

Completed mission manifests include SHA-256 hashes and byte sizes for telemetry,
events, and attached artifacts. Raw camera arrays are excluded from JSONL;
video belongs in a separately encoded artifact.

## Mission navigation, corroboration, and HITL interfaces added for HITL preparation

The following versioned schemas are emitted by the mission-adaptive navigation,
corroboration, timing, and HITL readiness modules. None of them relax human-on-the-loop
commit or allow promotion of `design-placeholder` parameters to `measured` without
physical measurements:

- `aegis.corroboration-record.v1` — authenticated per-sensor evidence record (`EvidenceRecord`); HMAC-SHA-256 `auth_tag` over **domain-separated canonical binary bytes** (`b"AEGIS.CORROBORATION.RECORD.v1\x00"` + fixed 364-byte little-endian `struct` header + canonical sorted/deduplicated upstream ID tail; raw 32-byte HMAC trailer on wire via `to_wire`/`from_wire`, bounded to ≤1,436 bytes single-MTU frames with verify-before-parse). Fields: `independence_group`, `upstream_sources` lineage (≤16 non-empty IDs, ≤64 UTF-8 bytes each), strict integer `(session_epoch uint32, sequence uint64)` anti-replay fields with lexicographic per-source monotonicity (epoch rollback rejected), and `evidence_status`. Earlier JSON-canonical HMAC tags are not interchangeable with canonical binary tags; records must be signed with the matching `EvidenceRecord.sign` implementation.
- `aegis.corrob-hotpath-benchmark.v1` — before/after host CPU and retained-memory benchmark of the bounded corroboration hot path (with explicit desktop-Python scope labels and heterogeneous vs homogeneous covariance regimes).
- `aegis.corroborated-estimate.v1` — covariance-intersection fused estimate from corroborated independent groups; never promotes `evidence.status` above its constituents.
- `aegis.corroboration-config.v1` — quorum, freshness, transport-delay, NIS gate, and authentication policy for `sensors/corroboration.py`, plus bounded resource limits `max_upstream_sources` (1–16, default 16), `max_id_bytes` (8–64, default 64), and `max_tracked_sources` (default 4096). `CorroborationGate` enforces non-poisoning `conflicting_evidence` rejection (accepted group representatives and sequence anti-replay state unchanged; `insufficient_groups` still caches first group quorum-warming state), rejects non-finite `now_s`, bounds LRU source-table eviction to never evict active sources silently, and exposes per-reason drop counters via `gate.stats`.
- `aegis.integrity-gate.v1` — RAIM-style global chi-square NIS integrity gate result with latch/recovery state and horizontal/vertical protection levels (`sensors/integrity.py`).
- `aegis.time-sync.v1` — GNSS-LiDAR clock offset/skew discipline state (`LOCKED`/`HOLDOVER`/`UNLOCKED`) and point-cloud deskewing metadata (`sensors/time_sync.py`).
- `aegis.sensor-calibration.v1` — accelerometer scale/misalignment/bias, gyro bias/Allan deviation, LiDAR clock-offset, and pinhole camera calibration outputs (`sensors/calibration_suite.py`); `automatic_profile_mutation` is always `false`.
- `aegis.mission-config.v1` / `aegis.mission-tuning.v1` — feature-driven mission/threat/prior configuration and bounded tuning knobs (`navigation/mission_config.py`); selection never branches on `scenario_id`.
- `aegis.mission-timing-profile.v1` — proposed laboratory timing/skew/round-trip thresholds for the eight catalog scenarios (`threshold_status: proposed_lab_thresholds_not_flight_certified`).
- `aegis.mavlink-probe.v1` — non-arming or SITL-gated PX4 MAVLink probe output (`scripts/run_hitl_probe.py`); serial mode fails closed with `serial_backend_unavailable` when pyserial is absent.
- `aegis.link-loopback-bench.v1` — software UDP loopback plus finite-buffer token-bucket serialization benchmark with explicit non-physical scope labels (`scripts/run_link_loopback_bench.py`).
- `aegis.hitl-interconnect.v1` — BLUE Rev 3 / GNSS / Livox LiDAR HITL wiring, time-sync mode priority, and corroboration dissemination specification (`validation/hitl_interconnect.py`).
- `aegis.hitl-readiness.v1` — fail-closed readiness assessment (`sitl_ready`, `hitl_bench_props_off_ready`, `flight_ready`, per-scenario `blocking_reasons` in catalog report order). `hardware_actuation_authorized` is always `false`, and simulation/SITL/loopback provenance can never satisfy physical calibration, time-sync, or link-RTT gates (`validation/hitl_readiness.py`).
