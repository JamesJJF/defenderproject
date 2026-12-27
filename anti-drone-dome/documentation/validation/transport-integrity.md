# Scheduled-dwell transport integrity prototype

## Scope

`sensors.transport_integrity` is a standalone codec and recording context for
offline driver evaluation. It does not change the synchronous radar, camera,
measurement-queue, guidance, hardware, or mission-commit paths.

## Scheduled metadata and framing

Each frame carries a non-negative sequence, scheduled and actual capture times,
an explicit clock domain, sample count, sample rate, and bounded binary payload.
`aegis.capture-dwell.v1` reports derived lateness and dwell duration without
subtracting timestamps from different clock domains.

Frames use a fixed magic/header, CRC-32, and payload-length bound. The incremental
parser accepts arbitrary packet boundaries, rejects duplicate or out-of-order
sequences, resynchronizes after garbage or damaged frames, and accounts for a
truncated final frame on close.

`aegis.transport-integrity-stats.v1` retains received bytes, accepted and dropped
frames/bytes, CRC errors, malformed frames, late frames, sequence gaps,
resynchronization events, truncation, and buffered bytes. Optional lateness
rejection is explicit. A CRC-valid late frame still advances sequence tracking so
missing frames are not hidden.

## Cleanup on error

`CaptureSession` closes its stream on every exit. If the context exits with an
exception—including an injected write failure—it also removes the partial raw
recording by default. Successful sessions retain the complete file. This behavior
prevents an error path from silently retaining privacy-sensitive partial captures
or leaving a stream open.

Run the fault-injection regressions:

```powershell
python -m pytest -q -W error tests/test_transport_integrity.py
```

The eleven tests cover metadata round trips, every possible split point, CRC
damage, garbage and oversized frames, duplicate sequences, late rejection,
sequence gaps, truncation, successful retention, exception cleanup, write-failure
and short-write cleanup, and invalid inputs.

## Acceptance boundary

These are software fault-injection results, not physical serial-link, timing-jitter,
Orin, HITL, or flight evidence. Driver adoption requires loopback and physical-link
fault injection, measured clock-domain provenance, sustained throughput, latency
and drop distributions, and confirmation that cleanup behavior matches the raw-data
retention policy.
