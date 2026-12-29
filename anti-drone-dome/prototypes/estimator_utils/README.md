# Standalone estimator utilities

Offline, additive utilities for guarded covariance updates and bounded zero-velocity detection. No controller, mission, transport, offboard, arming, actuation, or production integration is included.

- `GuardedEkfUpdater`: validates shape/finite values, checks innovation covariance with Cholesky, applies an NIS gate, computes a Joseph-form covariance update, and rejects non-PSD results without mutating inputs.
- `SlidingZUPT`: requires monotonic timestamps and a minimum fresh evidence window, applies separate entry/exit variance thresholds, and clears evidence on invalid samples.

All results are utility-level evidence only. No estimator adoption, real-time, sensor, hardware, or flight claim is made.
