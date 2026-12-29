# Space-time A* versus sparse A* acceptance matrix

## Boundary

This is an offline deterministic A/B prototype. The existing sparse A* is reused
unchanged as the baseline. No mission, controller, transport, offboard, arming,
actuation, target-selection, or flight-authorization path is added. Expansion
counts are not wall-clock, Orin, HITL, real-time, or flight evidence.

## Candidate contract

- States are `(row, column, time)` and only visited states are stored.
- Moves are cardinal steps plus waiting. Diagonal corner cutting is not allowed.
- Manhattan heuristic and deterministic heap ordering are used.
- `max_expansions` bounds work; `time_limit` bounds the horizon.
- Dynamic obstacles are linearly interpolated in time.
- Collision tests use relative agent-minus-obstacle motion over the same interval,
  not a time-agnostic geometric segment comparison.
- Arrival and departure occupancy is checked in addition to swept collision.
- `NO_PATH` and `EXPANSION_LIMIT` are explicit; neither returns a fabricated path.

## Reference cases

| Case | Baseline result | Space-time result | Interpretation |
|---|---|---|---|
| Direct 4 × 4 grid | Cost 3 | Cost 3, `FOUND` | Exact static parity |
| Static blocked detour | Cost 12 | Cost 12, `FOUND` | Exact detour parity |
| Moving obstacle in a 1 × 3 corridor | Cost 2; 2 dynamic collisions | Cost 3; `FOUND`; zero collisions | Waiting avoids the obstacle |
| Persistent obstacle in a 1 × 3 corridor | Cost 2; 2 dynamic collisions | `NO_PATH`; zero collisions | No fabricated path through an occupied corridor |
| Moving obstacle in a 3 × 3 grid | Cost 2; 2 dynamic collisions | Cost 3; `FOUND`; zero collisions | Safe wait/detour without unnecessary delay |
| Expansion budget of 1 on a 2 × 2 grid | Cost 2 | `EXPANSION_LIMIT` | Search stops explicitly at the declared bound |

## Focused regressions

Eight tests cover exact direct/detour parity, waiting, synchronized crossing
collisions, persistent dynamic obstacles, expansion limits, invalid
configuration, occupied starts, deterministic campaigns, and controller-import
isolation. Reports serialize with `allow_nan=False`.

Run from `anti-drone-dome/`:

```bash
python -m pytest -q tests/test_spacetime_astar.py
python -m prototypes.spacetime_astar.benchmark --output /tmp/spacetime-astar-ab.json
```

No production adoption follows from these synthetic cases. Native use requires
vehicle geometry, time synchronization, moving-obstacle provenance, deadline and
expansion-budget evidence, and paired mission evaluation.
