# Standalone swarm mission planner

Decision-support simulation for two to four drones. No autonomous target selection, mission commit, offboard command, arming, actuation, or flight authorization occurs.

## Per-drone configuration

`DroneConfig` supports:

- `primary` or `reserve` role;
- `pd`, `zem`, or `early` guidance law;
- `pursuit` or `corner` strategy;
- initial position/velocity, maximum speed/acceleration, energy budget, and handoff cooldown.

`recommended_swarm()` assigns complementary laws from threat confidence, crosswind, and evasion. Priors influence controller behavior, not target selection.

`aegis.swarm-mission.v1` reports each drone's state plus total energy, handoffs, deconfliction clamps, communication holds, closest pair distance, collision events, and aborts. Continuous swept collision checks are included. Communication holds pause movement and valid measurements recover pursuit.

## Run and test

From `anti-drone-dome/`:

```bash
python -m pytest -q -W error tests/test_swarm_planner.py
python - <<'PY'
from prototypes.swarm_planner import SwarmPlanner, recommended_swarm, threat_from_profile
threat = threat_from_profile('crosswind-crossing')
print(SwarmPlanner(recommended_swarm(threat), threat).run())
PY
```

The interactive frontend equivalent is `prototypes/operator-waypoint-editor/src/swarm.js`. All results are synthetic decision-support evidence only.
