# Adaptive guidance and optional AI

The default interceptor controller is deterministic adaptive augmented
proportional navigation (APN) with a relative-position PD terminal blend. It
recalculates navigation gain, command speed, longitudinal response, and terminal
blending from the current:

- relative position and signed closing speed;
- line-of-sight angular rate;
- estimated target acceleration;
- track confidence;
- target speed and remaining interceptor energy.

## Track estimation and guidance boundary (updated)

In the synthetic Gym environment (`ml/environment.py`), guidance consumes a
`SingerTrackEstimator` (`ml/singer_track_estimator.py`) driven **only** by radar
position returns and their exact capture timestamps — never intruder truth
velocity or acceleration:

- The filter uses a correlated-acceleration (Singer, decay rate `beta = 4.0 s^-1`)
  motion model with variable elapsed time `dt` between accepted captures, so
  sensor dropouts advance the filter clock by the true gap rather than a fixed
  `dt` per received frame.
- `controller_state()` passes the timestamp-projected current-time position
  estimate to guidance instead of the raw delayed `sensed_intruder_position`
  (kept available separately in simulator attributes).
- `track["detected"]` retains its original meaning (`track_confidence > 0`).
  During a sensor dropout, `track["coasting"]` becomes `True` for up to 2.0 s of
  track age and guidance continues on the bounded coast projection rather than
  dropping to zero command. Acceleration feed-forward and command speed are
  scaled by effective track confidence (`0.35` while coasting).
- The default `terminal_law="pd"` guidance path applies an inner own-acceleration
  loop (`own_acc_gain = 1.0`) using own velocity change per step
  (`interceptor["acceleration"]`), followed by a direction-preserving fit into the
  `[90, 90, 60] m/s^2` actuator box so componentwise action clipping does not skew
  command direction. Legacy `terminal_law` values (`"zem"`, `"auto"`) and
  `track_estimator_mode="legacy"` remain selectable for A/B comparison.

`scripts/run_parallel_campaign.py` runs the exact same `InterceptionEnv` and
`run_episode` episode function as `run_regression_campaign.py` with a fresh
controller per episode and `ProcessPoolExecutor` parallelism (`--workers`).

Those decisions are sent to Unreal as display telemetry. Unreal never computes
or sends flight commands.

## Learned policy boundary

`--ml-model PATH` can load a compatible Stable-Baselines3 PPO policy. By
default, its output is only a residual on top of adaptive APN:

- model output must be finite and is clipped to its trained action range;
- residual authority scales from 5% to 25% with track confidence;
- the combined command is capped to the configured acceleration envelope;
- invalid model output becomes zero residual;
- the adaptive velocity and yaw setpoints remain active.

Absolute ML actions remain an explicit research option
(`--ml-absolute-actions`) and are not used by the packaged demo.

This is still a software-in-loop training environment. The interceptor profile
is marked `design-placeholder` until measured mass, thrust, inertia, battery,
and flight-test data replace the representative values.

## Motion validation

After a recorded mission:

```powershell
python scripts\validate_unreal_motion_recording.py missions\renderer\unreal-demo.jsonl
```

The check fails unless both authoritative tracks move through at least 95% of
their engagement intervals.
