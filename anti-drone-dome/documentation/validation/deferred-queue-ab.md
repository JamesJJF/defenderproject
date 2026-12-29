# Deferred-queue latency and overflow A/B matrix

## Boundary

This is a deterministic logical-time prototype with no RTOS, threads, production
sensor, guidance, transport, mission, offboard, arming, or actuation imports.
Logical nanoseconds are not wall-clock measurements, Orin results, real-time
guarantees, or flight evidence. Every input event has exactly one explicit outcome.

## Entry and exit conditions

- `reject_new`: when pending depth reaches capacity, reject the new event with
  `rejected_overflow`; never overwrite an older event.
- `drop_oldest`: when pending depth reaches capacity, remove the oldest event with
  `dropped_overflow_oldest`, then append the new event. This favors recency, not a
  higher completion count.
- `max_queue_age_ns`: when an item is about to start, reject it if age is strictly
  greater than the budget with `dropped_stale`. Age equal to the budget is allowed.
- `close_deadline_ns`: an active item finishing at or before the deadline may
  complete. Otherwise it becomes `close_timeout`; pending and future items become
  `dropped_on_close` with no fabricated completion.
- Conservation is mandatory: `submitted == completed + rejected_overflow +
  dropped_overflow_oldest + dropped_stale + dropped_on_close + close_timeout`.
  Close-timeout count is also reported independently; it is not a completed event.

## Reference cases and results

| Case | Exact input and limit | Expected acceptance result | Observed |
|---|---|---|---|
| Paced underload | 4 producers × 8 events; 10 µs spacing; 1 µs service; capacity 8 | All complete; zero overflow/stale/timeout | 32 complete; no loss; p95 end-to-end 4 µs |
| Burst reject new | 20 simultaneous events; 2 µs service; capacity 4 | Oldest four retained; 16 explicit overflow rejections | 4 complete; 16 rejected; p95 end-to-end 7.7 µs |
| Burst drop oldest | Same as above with `drop_oldest` | Newest four retained; 16 explicit oldest drops | 4 complete; 16 oldest dropped; p95 end-to-end 7.7 µs |
| Stale on dequeue | 10 simultaneous events; 10 µs service; capacity 8; age limit 5 µs | One completes; two overflow; seven stale | Matches; p95 end-to-end 10 µs |
| Close deadline | 20 simultaneous events; 10 µs service; close at 5 µs | One active timeout; seven pending close-drops; 12 overflow | Matches; no completed event |
| Scale 1 producer | 20 events; 1 µs spacing; 2 µs service; capacity 16 | All complete; no loss | 20 complete; p95 end-to-end 20.05 µs |
| Scale 4 producers | 4 × 20 events; same limits | Capacity-bounded loss, fully counted | 26 complete; 54 overflow; p95 end-to-end 33 µs |
| Scale 16 producers | 16 × 20 events; same limits | Capacity-bounded loss, fully counted | 26 complete; 294 overflow; p95 end-to-end 33 µs |
| Scale 64 producers | 64 × 20 events; same limits | Capacity-bounded loss, fully counted | 26 complete; 1,254 overflow; p95 end-to-end 33 µs |

The baseline processes every event synchronously in arrival order. Deferred
results are not described as speedups. A dropped item is not counted as work
completed, and no dropped item may become a completed result later.

## Regressions

The nine focused tests cover reject-new, drop-oldest, stale expiry, active close
timeout, pending/future close accounting, underload, inclusive age/deadline
boundaries, scaling conservation, duplicate IDs, invalid configuration, and
production-import isolation. Reports serialize with `allow_nan=False`.

Run from `anti-drone-dome/`:

```bash
python -m pytest -q tests/test_deferred_queue.py
python -m prototypes.deferred_queue.benchmark --output /tmp/deferred-queue-ab.json
```

No performance or acceptance claim follows from this logical model. Any native
application still requires measured per-peripheral deadlines, queue-capacity
proof, interrupt and worker timing distributions, overflow/failure injection,
and target-specific validation.
