# Early geometry/confidence crosswind selector

Standalone offline selector and multi-objective A/B prototype. The selector imports no production sensor, guidance, transport, mission, offboard, arming, actuation, target-selection, or flight-authorization code. Only the offline adapter in `scripts/early_selector_controller.py` connects its decisions to the existing PD and ZEM implementations.

## Selection behavior

Early ZEM requires all of:

- range ≤100 m;
- LOS rate ≥2°/s;
- closing speed ≥5 m/s;
- confidence ≥0.65;
- target maneuver ≤2 m/s²;
- no range reopening beyond 160 m.

ZEM then latches to avoid controller oscillation. It exits to PD on low confidence, excessive maneuver, low closing speed, reopened range, invalid input, or track loss. Non-finite inputs fail to PD.

`aegis.selector-objective-evaluation.v1` reports interception, duration, energy, and saturation independently. No weighted score can hide a failed objective.

## Paired campaign evidence

Run from `anti-drone-dome/`:

```bash
python scripts/run_regression_campaign.py \
  --repeats 30 --seed 1000 --terminal-law early \
  --output /tmp/early
```

The campaign adds `--terminal-law early` to the existing offline runner without modifying the production guidance laws.

### Crosswind result on identical seeds

| Law | Raw interception | Duration p95 | Energy p95 | Complete gate |
|---|---:|---:|---:|---|
| PD | 16.7% | 120.0 s | 34.992 | FAIL |
| ZEM | 100% | 46.60 s | 14.968 | FAIL |
| AUTO | 100% | 42.52 s | 14.521 | FAIL |
| **EARLY** | **100%** | **35.55 s** | **10.912** | **FAIL** |

EARLY preserves 100% interception and improves duration and energy versus AUTO and ZEM, but still exceeds the 35 s and 8.0 limits. It is not an acceptance pass.

### Other scenario results

EARLY also returns 100% for baseline-direct and terrain-mask-low, but those remain subject to the Wilson confidence gate. All other scenario classes remain below their complete gates; no universal controller winner or 100% pass is claimed.

A threshold check using a 160 m maximum range did not change the reference trigger. Raising the LOS threshold to 8°/s worsened that reference run, so the simpler 100 m / 2° configuration was retained rather than overfit.

## Regression coverage

`tests/test_crosswind_selector.py` covers early entry, low LOS/closing, confidence and maneuver rejection, latching, reopen exit, confidence-drop exit, invalid input, configuration validation, independent multi-objective gates, offline adapter behavior, and absence of production imports in the standalone selector.

```bash
python -m pytest -q -W error tests/test_crosswind_selector.py
```

Results are synthetic host/SIL evidence only. They are not physical SITL, HITL, Orin, real-time, target-assignment, swarm, or flight evidence.
