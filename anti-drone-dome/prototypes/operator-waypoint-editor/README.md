# Operator waypoint editor and swarm mission planner

A small, frontend-only prototype for editing and previewing an ENU waypoint and goal yaw. It exercises validation, fresh-state commit/cancel behavior, SVG path rendering, and keyboard/map interaction without connecting to the autonomy stack.

## Scope and safety boundary

- Python/APN remains authoritative; this prototype is presentational only.
- “Commit” updates local page state only. It sends no command and persists nothing.
- No backend, telemetry connection, target selection, actuation, arming, or flight authorization.
- The mission-state age control is a simulation control, not a live freshness monitor.

## Swarm mission planner

The lower panel adds two-to-four-drone configuration and animated pursuit/corner simulation:

- Select baseline, crosswind, degraded, or agile threat priors and apply deterministic role/law recommendations.
- Configure each drone's primary/reserve role, PD/ZEM/EARLY law, pursuit/corner strategy, and starting position.
- Add or remove drones, inject a three-step communication hold, and inspect total energy, handoffs, deconfliction clamps, reacquisition events/recovery, closest pair distance, collisions, and aborts.
- Enable bounded reacquisition to search around the last valid track with per-drone phase offsets, recover on valid measurement, and fail closed on timeout.
- Collision holds and invalid configurations stop the simulation; communication holds pause motion before valid recovery.

The Python-authoritative equivalent is `prototypes/swarm_planner/planner.py`. Both implementations are decision-support prototypes only: priors influence controller behavior, not target selection. No mission commit, actuation, arming, or flight authorization occurs.

## Run

Requires Python 3 and a current browser.

```bash
npm run dev -- --host 127.0.0.1 --port 7100
```

Open `http://127.0.0.1:7100/`. The server forwards host and port arguments and serves only local files. Stop it with Ctrl+C when finished.

## Test

Requires Node.js with built-in `node:test` support. No dependency installation is needed.

```bash
npm test
node --check src/model.js
node --check src/main.js
```

The model tests cover coordinate limits, commit gating, stale/invalid state, projection, path generation, and yaw. Markup tests guard the DOM targets required by the renderer, interactive map geometry, controls, viewport metadata, and offline-only dependencies.

## Interaction checks

- Click the map, or focus it and use arrow keys, to reposition the waypoint.
- Edit numeric ENU/yaw fields and inspect the readouts and SVG path.
- Commit with fresh `TRACKING` state to update the local committed goal.
- Enable stale state and verify commit fails closed.
- Cancel to restore the committed goal, or the default when no commit exists.
- Reset to restore all default controls and display settings.
- Quiet mode disables interface transitions; the prototype also respects reduced-motion preferences.
