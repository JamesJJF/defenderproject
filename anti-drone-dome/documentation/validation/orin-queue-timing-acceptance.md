# Orin queue, timing, and acceptance-test plan

**Implementation baseline:** `perf/orin-measurement-queue`
**Target:** ARK Jetson PAB carrier + Orin NX 16 GB + ARKV6X, PX4 v1.18
**Status:** host implementation and proposed acceptance gates. No Orin, board, or flight result is claimed.

For the versioned SM87 manual procedure, see the
[Orin SM87 HITL acceptance runbook](orin-sm87-hitl-acceptance.md).

## 1. Required architecture

Use one producer and one worker per processing stage. Each stage has one pending
slot and one active item; no unbounded queues are permitted.

- A new submission replaces only a pending item, never the active item.
- `submit()` never waits for the consumer. Payloads are retained by reference,
  not deep-copied, and producers must treat them as immutable.
- Capture time and clock domain are mandatory. Sequence numbers strictly
  increase; duplicates and out-of-order submissions are rejected.
- Capture age and queue-residence age are measured and limited independently.
- `poll()` exposes the latest completed result and its stage, capture time,
  queue wait, processing time, and same-clock end-to-end latency.
- `on_complete` observes every processed item, including results later replaced
  before the consumer polls them.
- Worker errors increment an error counter and preserve the error text; they do
  not silently terminate later processing.
- `close(timeout_s)` rejects new work, counts abandoned pending work, and joins
  the worker with a deadline. The active item is allowed to finish within that
  deadline.
- The existing synchronous `MultiTargetRadar` path and production defaults stay
  unchanged. `QueuedMultiTargetRadar` is an opt-in shadow path.

### Starting queue budgets — proposed, not yet hardware-verified

| Stage | Typical update | Maximum queue age | Maximum capture age | Overload action |
|---|---:|---:|---:|---|
| EO camera acquisition | 20 Hz | 50 ms | 75 ms | Drop stale, keep latest |
| Radar acquisition | 20–60 Hz | 25 ms | 50 ms | Drop stale, keep latest |
| Track fusion input | 20–60 Hz | 10 ms | 50 ms | Drop stale, keep latest |
| Guidance setpoint | 20 Hz | 20 ms | 100 ms | Never apply stale command |
| Evidence recording | Best effort | No loss claimed | No loss claimed | Count gaps and mark recording incomplete |

These are initial engineering limits for A/B testing, not mission certification
or proof that lower update rates are acceptable. Every reduction in update rate
requires a tracking-quality comparison against the current synchronous path.

## 2. Timing and evidence contracts

### `aegis.measurement-timing.v1`

Record for every completed stage:

- `sequence`, `stage`, `capture_time_s`, `capture_clock`
- `queue_wait_ms`, `processing_ms`, `end_to_end_ms`

`end_to_end_ms` is populated only when capture and completion use the same
monotonic clock. It is `null` for `simulation-relative` and other clock domains;
never subtract wall time from sensor time to manufacture a latency value.

### `aegis.measurement-queue-stats.v1`

Record at the end of every run and whenever a defect occurs:

- `submitted`, `accepted`, `completed`, `completion_rate`
- `dropped_superseded`, `dropped_stale_capture`, `dropped_stale_queue`
- `dropped_on_close`, `results_superseded`, `stale_rate`
- `errors`, `last_error`, `last_sequence`, `queue_depth`
- `max_queue_age_s`, `max_capture_age_s`, `pending`, `active`, `closed`, `worker_alive`
- `max_queue_wait_ms`, `max_processing_ms`

Also preserve p50/p95/p99/max for queue wait, processing, end-to-end latency,
frame period, physical scan count, output count, drops, memory, threads, power,
and temperature. Mean-only reports do not pass.

## 3. Host A/B evidence from this implementation

64 targets, 240 frames, seven repetitions, 50 ms maximum queue age.

| Path | Result |
|---|---|
| Synchronous | 0.677 s median total; frame p50/p95/p99 = 1.647 / 5.343 / 5.957 ms |
| Paced queue | 240/240 completed; zero superseded, stale, close, or result drops |
| Paced queue wait | p50/p95/p99 = 0.020 / 0.128 / 0.180 ms; max = 0.226 ms |
| Paced processing | p50/p95/p99 = 1.637 / 5.034 / 5.514 ms; max = 24.941 ms |
| Burst queue | 1/240 completed, 239 superseded, zero unreported drops |

The burst case is an overload demonstration, **not a 99.6% performance win**.
Paced queue timing measures overhead and correctness; it does not establish an
Orin speedup. Host results must not be transferred to the target board.

## 4. Queue and timing acceptance matrix

Every test records the exact commit, dirty-tree flag, configuration hash, clock
domain, repetition count, raw timing output, and all counters. A failed
threshold is recorded as `FAIL`, never removed as an outlier without a defect.

| ID | Exact test | Pass/fail threshold |
|---|---|---|
| Q-01 | Submit 10,000 frames with an artificially slow consumer. | Pending depth never exceeds 1; producer has no unbounded wait; every replacement is counted. |
| Q-02 | Pace 10,000 frames and compare with synchronous output. | 100% complete; zero stale, superseded, close, and result drops; identical capture times and tracks within declared numeric tolerance. |
| Q-03 | Submit captures older than the capture-age budget and captures from an incompatible clock domain. | 100% rejected before processing; zero fabricated end-to-end values. |
| Q-04 | Hold work beyond `max_queue_age_s`. | Every stale queued item is discarded before processing and counted; no stale result reaches fusion or guidance. |
| Q-05 | Inject one worker exception followed by a valid frame. | Error count/text retained; later valid frame completes; process does not silently succeed or die. |
| Q-06 | Block the worker, close with pending work, then release it. Repeat 100 times. | Close returns within its deadline; pending drop is counted; worker exits after release; no hang or leaked thread. |
| Q-07 | Check payload identity and run a 60 min memory/thread inventory. | No frame deep copy; no monotonic leak; memory growth <2%/h; thread count remains within declared budget. |
| Q-08 | Run `dwell_steps=2` across two held frames and the next physical scan. | Held frames coast with original capture time and nonzero age; zero duplicate updates; next physical scan is fresh. |
| Q-09 | Submit a burst beyond worker capacity. | Exact superseded/stale counts; newest eligible sequence is retained; no unbounded memory growth. |
| Q-10 | Run the nominal queue for 60 min under idle and nominal loads. | No missed heartbeats, worker death, monotonic queue growth, or unreported drop; memory growth <2%/h. |
| T-01 | Mix `monotonic`, `simulation-relative`, `recording-relative`, and PTP inputs. | Clock domain is preserved; cross-domain end-to-end latency is `null`; monotonic values use the high-resolution counter. |
| T-02 | Measure PTP offset and host timer resolution on Orin. | PTP offset p99 ≤5 ms; queue/processing timer resolution ≤0.01 ms; results include the measured resolution. |
| T-03 | Replay missing, duplicated, reordered, and delayed packets. | No sequence reuse; gaps are counted; stale state is unavailable; recording is marked incomplete. |
| T-04 | Timestamp 100 obstacle presentations from sensor exposure through actuator acknowledgement. | End-to-end p99 <200 ms and no sample >250 ms; every segment timestamp is present. |
| T-05 | Generate evidence for all queue stages and outcomes. | p50/p95/p99/max, drops, errors, and sample counts are present for every stage; no mean-only metrics. |
| T-06 | Replay the same recording synchronously and through the paced queue. | Identical capture times and track outputs within 1e-9; no architecture-dependent result without a reviewed explanation. |

## 5. Orin acceptance matrix

Run on the physical Orin with the approved power mode and cooling configuration.
Props remain off and actuation remains disabled.

| ID | Exact test and instrumentation | Pass/fail threshold |
|---|---|---|
| OR-01 | Replay the 64-target recording for 15 min at 240, 60, and 20 Hz physical scans. Measure full `scan_many`, queue wait, and processing. | Full scan p99 ≤20 ms at the selected rate; queue-wait p99 ≤1 ms; zero numerical parity failures; every drop is reported. |
| OR-02 | Run the selected paced queue against synchronous output on identical recordings and seeds. | Capture times and track outputs match within declared tolerance; no architecture-dependent association or mission-result change. |
| OR-03 | Run the nominal combined workload for 60 min. Log power, thermal, clocks, throttling, memory, queues, and latency. | No reset or critical thermal event; nominal power ≤27 W and transient ≤61.5 W; last/first median latency ratio ≤1.25; memory growth <2%/h. |
| OR-04 | Compare mission quality for 240, 60, and 20 Hz with identical recordings/seeds. | NIS/NEES within the applicable two-sided 95% chi-square interval; no GOSPA or track-loss regression >5% without approval; no stale command >100 ms. |
| OR-05 | Suppress and restore heartbeat 20 times with setpoints active. | Fallback starts ≤1 s after last valid state; no stale command is applied or replayed; 20/20 clean recoveries. |
| OR-06 | Inject UDP loss, duplication, reordering, worker exceptions, recording failure, and disk-full conditions. | No sequence reuse; gaps are counted; recordings are marked incomplete; no silent data loss or process success after failure. |
| OR-07 | Run 30 paired A/B mission scenarios per selected rate. Report Wilson 95% intervals and p50/p95/p99/max. | No statistically significant unapproved accuracy, track-continuity, or mission-outcome regression; all rejected frames are accounted for. |
| OR-08 | Audit evidence packages and rerun the manifest validator. | Commit/config/calibration/clock/thermal/queue data complete; every threshold and observed value is present; all defects have dispositions. |

## 6. Rollout

1. Keep synchronous behavior as the production default and validate the queue in
   shadow mode with complete, unmodified outputs.
2. Enable paced queue operation only after Q-01 through T-06 pass on host and
   OR-01 through OR-03 pass on Orin.
3. Permit dropping overload behavior only after OR-04 and OR-07 establish that
   accuracy, track continuity, and mission outcomes remain within approved bounds.
4. Re-run the complete matrix after any change to worker count, payload copy
   semantics, queue age, capture age, clock source, dwell, or model.
5. Do not claim flight readiness from queue timing alone. The existing BLUE Rev 3
   bench, HITL, calibration, thermal, and controlled-flight gates still apply.
