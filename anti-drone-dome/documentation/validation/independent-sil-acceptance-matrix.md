# Independent-SIL adapter and acceptance matrix

**Status:** dry-run planning and artifact validation only; not production, HITL, or flight evidence

## Scope and hard boundary

`prototypes/independent_sil/gate_race_adapter.py` prepares an independent
`gate-race-sim` evidence plan and validates result artifacts. It does not execute
the simulator, example client, verifier, controller, production runtime, actuator,
Orin, PX4, HITL, or flight action. It does not import those systems or add their
dependencies to the project runtime.

No gate-race installation, clone, simulator run, client run, or external replay
verification has been performed. `uv` is available on the review host, but
`gate-race` is not installed.

## Dry-run plan

From `anti-drone-dome/`:

```bash
python -m prototypes.independent_sil.gate_race_adapter plan \
  --simulator-root /path/to/gate-race-sim \
  --output-root /path/to/independent-sil-evidence \
  --track easy --races 10 --team blue-shadow \
  --source-revision 382515d328dd8f50ed9d2529bcd7b7f036fa7691
```

This writes `independent_sil_plan.json` containing simulator/client/verify
commands, simulator identity hashes, result path, acceptance matrix, and
`execution.enabled=false`. It does not start any process.

## Acceptance matrix

| ID | Requirement and objective evidence | Current disposition | Approver |
|---|---|---|---|
| ENV-001 | Exact simulator commit, `uv.lock`, dependency and result identity; PX4 v1.18 SPDX 2.3 SBOM and spec-compliant signing evidence | PLANNED | Configuration manager |
| PLANT-001 | Independent RotorPy plant, four tracks and ten races per track with raw commands/outcomes | PLANNED | Simulation/V&V lead |
| SENSOR-001 | Bias, noise, NaN/wild samples, image delay and perception dropout logs and counters | PLANNED | Perception lead |
| TRACK-001 | Position/velocity RMSE and fused/block NEES on fresh independent streams | **BLOCKED** | GNC/estimation lead |
| CONT-001 | Recovery traces, reset jumps, post-reset acceptance and trace agreement | **BLOCKED** | Validation lead |
| REPLAY-001 | External `gate-race verify`, command checksums and immutable artifact hashes | PLANNED | Independent V&V |
| TRANSPORT-001 | Pending-frame caps/expiry, malformed/loss/duplicate/stale accounting | **BLOCKED** | Avionics lead |
| TIMING-001 | Host-only p50/p95/p99/max stage and end-to-end timing under recorded load | PLANNED | Embedded lead |
| HITL-001 | Signed P2 SIL and P3 Orin evidence followed by hash-gated `px4bench`, physical transport fault matrix, and physical test authorization | **BLOCKED** | System owner and independent V&V |

`PLANNED` means the evidence requirement and capture method are defined, not
measured. `BLOCKED` means an existing requirement is unsatisfied. No evidence
level is promoted by this document.

PX4 v1.18-specific evidence also includes `EKF2_SENS_EN` and
`ESTIMATOR_SENSOR_FUSION_STATUS` masks, per-receiver GPS delays and source IDs,
invalid-setpoint suppression, NaN-thrust motor-stop behavior, UDP send timeout,
new-source-port rediscovery after 3 s, `MAV_CMD_REQUEST_MESSAGE`, and rejection
of unused command parameters. `pwm_out_sim` is required for HITL. `px4bench`
requires an explicit firmware hash and named timeout failures; unexpected SKIP
is missing coverage. These requirements remain pending and do not change the
controller or independent-SIL dry-run boundary.

## Artifact structure and checksum verification

After an independently authorized simulator run produces a result artifact:

```bash
python -m prototypes.independent_sil.gate_race_adapter verify-structure \
  /path/to/independent-sil-evidence/blue-shadow-easy.json
```

The adapter checks the 20 MB limit, strict JSON fields, track/team/seeds, race
outcomes, finite values, monotonic commands, thrust/rate bounds, and per-race
command SHA-256 values. It returns `structure_valid=true` and
`command_sha256_valid=true` only when those checks pass. It always retains
`external_replay_verification_required=true`,
`gate_race_replay_verified=false`, and `hitl_or_flight_verified=false`.

Independent replay verification remains a separate later action:

```bash
cd /path/to/gate-race-sim
uv run gate-race verify /path/to/independent-sil-evidence/blue-shadow-easy.json
```

The second command is shown for completeness and was **not run**. Its success
would show only that recorded commands reproduce stated outcomes on that track
and seed. It would not prove camera-based control, real-time network execution,
an unmodified simulator, Orin/PX4 compatibility, HITL acceptance, or flight
readiness.

## Required independent-SIL measurements

Before `TRACK-001` and `CONT-001` can pass, fresh independent streams must be
replayed through the shadow estimator and evaluated for position/velocity RMSE,
fused and block NEES, recovery count, reset jumps, post-reset acceptance, trace
agreement, invalid updates, and PSD failures. Hotspot and tuning seeds must be
disjoint. UDP adaptation must add pending-frame expiry and hard capacity limits
before transport continuity can pass.

P2 SIL and P3 Orin gates remain mandatory before PX4 HITL. No controller change,
production integration, actuation, HITL entry, or flight authorization follows
from this adapter.
