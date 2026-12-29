# Space-time A* versus sparse A*

Standalone offline A/B adapter. The existing `guidance.sparse_astar` baseline is reused unchanged; no mission, controller, transport, offboard, arming, actuation, target-selection, or flight-authorization imports are added.

## Run

```bash
python -m pytest -q tests/test_spacetime_astar.py
python -m prototypes.spacetime_astar.benchmark --output /tmp/spacetime-astar-ab.json
```

The candidate stores `(row, column, time)` states and supports cardinal moves plus waiting. Search is bounded by `max_expansions` and `time_limit`; outcomes are `FOUND`, `NO_PATH`, or `EXPANSION_LIMIT`.

Dynamic collision checks use relative agent-minus-obstacle motion over each interval, preserving time synchronization. Endpoint checks alone do not count as collision avoidance. The implementation uses deterministic Manhattan heuristics and tie-breaking, sparse state storage, and `heapq`.

`aegis.spacetime-astar-ab.v1` records both paths, costs, expansion counts, dynamic collisions, and no-actuation boundary. `aegis.spacetime-astar-campaign.v1` groups the six cases. Expansion counts are not wall-clock or Orin measurements.

See the [acceptance matrix](../../documentation/validation/spacetime-astar-ab.md).
