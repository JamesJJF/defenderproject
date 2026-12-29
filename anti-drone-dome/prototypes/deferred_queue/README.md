# Deferred-queue latency and overflow A/B

Standalone deterministic logical-time prototype. No RTOS, threads, production sensor, guidance, transport, mission, offboard, arming, or actuation imports.

## Run

```bash
python -m pytest -q tests/test_deferred_queue.py
python -m prototypes.deferred_queue.benchmark --output /tmp/deferred-queue-ab.json
```

`aegis.deferred-queue-ab.v1` records configuration, synchronous baseline, deferred metrics, and every event outcome. `aegis.deferred-queue-campaign.v1` groups the nine cases. Metrics include p50/p95/p99/max queue wait, service time, end-to-end latency, maximum pending depth, and exact completed/overflow/stale/close/timeout counts. Logical nanoseconds are not host wall time or an RTOS/real-time claim.

See the [acceptance matrix](../../documentation/validation/deferred-queue-ab.md).
