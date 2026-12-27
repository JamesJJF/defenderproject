# Observation-policy and sparse A* prototypes

## Scope

These standalone modules are offline reference implementations. They do not alter
camera capture, guidance selection, mission commit, hardware interfaces, or the
authoritative simulation path. No learned shadow planner is included.

## Observation policy

`sensors.observation_policy` provides:

- `all` mode for unrestricted replay and `budgeted` mode for constrained replay;
- independent positive frame and token budgets;
- uniform endpoint-covering or deterministic salience sampling;
- non-negative motion scores and per-camera quality weights;
- exponential temporal-confidence decay; and
- validation of timestamps, frame identity, camera configuration, token costs,
  quality, and all policy parameters.

`sensors.observation_policy.ObservationPolicy` only selects recorded observations.
It does not issue camera commands.

## Identical-recording APN A/B harness

`validation.observation_replay` stores an initial interceptor state and an ordered
sequence of target/camera observations using `aegis.observation-recording.v1`.
Every variant replays the same recording object and SHA-256 fingerprint. Reports
use `aegis.observation-policy-replay.v1` and retain selected-frame/token counts,
confidence, observation age, counterfactual outcome, raw guidance and iteration
latency samples, p50/p95/p99/max, and one-time policy-selection latency.

Run the default comparison:

```powershell
python scripts/benchmark_observation_policy.py --output ../analysis/observation-policy-benchmark.json
```

The deterministic default recording produced the following host result:

| Variant | Outcome | Duration | Observations used | Minimum separation | Iteration p50 |
|---|---|---:|---:|---:|---:|
| Every-frame APN | Intercepted | 1.500 s | 45 | 0.977 m | 0.113 ms |
| Uniform budget | Intercepted | 1.467 s | 8 | 0.903 m | 0.112 ms |
| Salience budget | Intercepted | 3.033 s | 1 | 0.760 m | 0.018 ms |

The salience variant is slower in this case and its lower iteration p50 reflects
waiting with no fresh observation, not superior guidance. This is one synthetic
recording, not evidence that a policy improves general mission performance.
Outcomes are counterfactual point-mass replays with an exogenous target path, not
recorded mission outcomes or flight evidence.

## Heap-based sparse A*

`guidance.sparse_astar` stores only blocked and visited cells. It supports exact
integer grid coordinates, deterministic four-neighbor search, optional
octile-cost diagonal search, and no-corner-cutting. Results include the path,
exact cost, and expanded-node count. Empty paths with infinite cost represent no
route; invalid or blocked endpoints fail closed.

`GridController` is a separate normalized waypoint-command prototype. It advances
within a configured tolerance, returns zero at completion, and rejects commands
without a valid plan. It is not connected to `PurePursuitGuidance` or vehicle
actuation.

## Regression and acceptance evidence

```powershell
python -m pytest -q -W error tests/test_observation_policy.py tests/test_observation_replay.py tests/test_sparse_astar.py
```

The 21 focused tests cover configuration and input validation, deterministic
budget selection, temporal decay, camera weighting, recording identity, APN
outcome repeatability, raw latency distributions, exact A* paths and costs,
obstacles, no-path behavior, diagonal corner cutting, sparse expansion on a large
logical grid, and controller completion/failure paths.

Production consideration requires a broader paired recording campaign, paired
statistical analysis, realistic camera/token cost models, target-hardware timing,
and explicit mission-quality acceptance thresholds. No real-time, hardware, or
flight-performance claim is made.
