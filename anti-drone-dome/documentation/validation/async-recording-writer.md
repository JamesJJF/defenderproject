# Bounded asynchronous recording writer

## Purpose

`integration.tactical_stream.BoundedRecordingWriter` moves recording writes and
flushes off the UDP publisher's response path without changing packet contents,
network-sequence consumption, mission IDs, or geodetic conversion behavior.

The writer uses one worker and a bounded pending queue. One record may be active
while another is pending. Submission never waits for the writer; when the
configured capacity is exhausted, it returns `False` and increments
`dropped_on_full` rather than hiding recording loss.

## Failure and completion semantics

- Accepted records are written and flushed in submission order.
- Short writes and stream exceptions are converted into visible errors.
- A failed active record and all remaining pending records increment
  `dropped_on_error`.
- Subsequent submission raises the stored error. `close()` drains accepted work,
  closes the stream, and raises any stored error or a close timeout.
- `aegis.recording-writer-stats.v1` reports submitted/written records, full/error
  drops, queue depth/capacity, last error, worker state, and completion.
- `complete` means the worker exited without error and every accepted record was
  processed. Full-queue and error drops remain visible in the report.

`TacticalUdpPublisher.close()` closes the socket before closing the writer, so a
writer failure cannot leave the socket open. Existing behavior that consumes a
network sequence after datagram submission, including a later recording failure,
is unchanged.

## Response-time and fault-injection tests

```powershell
python -m pytest -q -W error tests/test_async_recording_writer.py tests/test_tactical_sequence.py
```

The eight tests cover nonblocking submission, active-plus-pending overflow,
ordered drain-on-close, write errors, short writes, close timeout and later
successful drain, unique mission IDs, network-sequence preservation after a
recording failure, and a controlled synchronous-flush versus asynchronous
response-time comparison.

The controlled comparison requires asynchronous publishing to take less than half
the synchronous-flush time. This is a host-specific software result, not a disk,
network, Orin, or flight-latency guarantee. Physical acceptance requires measuring
real storage throughput, queue depth, write amplification, error propagation, and
recording completeness under load.
