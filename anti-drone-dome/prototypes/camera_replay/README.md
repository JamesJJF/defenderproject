# Standalone camera-delay/dropout and replay-verification A/B

Offline synthetic metadata prototype only. It uses no production camera, transport, guidance, mission, offboard, arming, actuation, target-selection, or flight-authorization code.

## A/B behavior

The deterministic scenario schedules 32 captures at 120 physics steps/s, one capture every four steps. Ordinary delivery latency is eight steps; two captures have 24-step delays. Two captures are forced dropouts. The pending queue is bounded to three entries and reports backpressure drops.

Delivered `frame_id` values remain consecutive even when captures are omitted. `capture_step` always preserves the original source time. Therefore timestamp gaps, not frame-ID holes alone, expose omitted captures.

Two policies evaluate identical delivered frames:

- **Arrival reset:** accepts every delivery as fresh, including delayed frames older than the 12-step budget.
- **Capture time:** accepts only frames whose `delivery_step - capture_step` is within the budget.

Default deterministic results:

| Metric | Arrival reset | Capture time |
|---|---:|---:|
| Delivered frames | 29 | 29 |
| Accepted frames | 29 | 27 |
| Stale accepted frames | 2 | 0 |
| Rejected stale frames | 0 | 2 |
| Accepted capture-age maximum | 24 steps | 8 steps |

The trace contains three dropped captures: two forced dropouts and one bounded-backpressure drop. Maximum pending depth is three and four delivered-capture timestamp gaps are reported.

## Replay verification

`build_recording()` emits `aegis.camera-replay-ab.v1`, including the complete configuration, delivered/dropped traces, A/B summary, proof limits, and SHA-256 consistency checksum.

`verify_replay()` reconstructs the synthetic trace from the configuration and verifies:

1. exact frame and drop sequences;
2. exact A/B summary;
3. canonical JSON SHA-256 consistency.

The checksum detects accidental edits and simple tampering; it is not a signature or authenticity control. Recomputed checksums do not bypass trace/summary replay comparison. Verification does not prove camera use, sensor provenance, online computation, physical timing, hardware/HITL performance, real-time behavior, or flight outcomes.

## Run

From `anti-drone-dome/`:

```bash
python -m pytest -q -W error tests/test_camera_replay.py
python -m prototypes.camera_replay.benchmark --output /tmp/camera-replay.json
```

The benchmark prints the recording and an `aegis.camera-replay-validation.v1` result. It returns nonzero if deterministic verification fails. No hardware timing or deployment claim is produced.
