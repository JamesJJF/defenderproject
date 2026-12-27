# Paired observation-policy acceptance campaign

## Purpose

`validation.observation_campaign` compares every-frame APN with uniform,
salience, and hybrid observation policies on identical recordings. It retains all
per-episode raw latency samples, adds aggregate distributions and paired deltas,
and applies explicit mission-quality and observation-budget gates.

The campaign covers six deterministic synthetic classes: straight approach,
sinusoidal maneuver, accelerating crossing, fast lateral crossing, low-rate
approach, and dual-camera maneuver. Every variant receives the same recording
object and SHA-256 identity per episode.

## Hybrid strategy and salience correction

Hybrid reserves half the frame budget for uniform freshness anchors and fills the
remaining slots by salience. This is intended to avoid both purely reactive
sampling and long gaps from motion-only selection.

The campaign work also corrected offline salience novelty to use absolute
temporal distance. Signed distance could assign negative novelty to frames
earlier than a selected high-motion frame, suppressing otherwise useful history.

## Acceptance gates

Each budgeted variant is evaluated against every-frame APN on the same episodes:

- no mission regression, including loss of a baseline intercept or a new breach;
- intercept-rate delta of at least zero;
- p95 duration delta no greater than **0.25 s**; and
- token-observation reduction of at least **25%**.

Host latency is retained but is not an acceptance gate. The token-focused
recommendation chooses the passing variant with the greatest observation
reduction. Separate duration and iteration-latency leaders expose
multi-objective trade-offs rather than declaring one universal winner.

Run the campaign:

```powershell
python scripts/run_observation_policy_campaign.py --output ../analysis/observation-policy-campaign.json
```

## Default six-recording result

| Variant | Intercept rate | p95 duration | Tokens used | Observation reduction | Acceptance |
|---|---:|---:|---:|---:|---|
| Every-frame APN | 100% | 1.567 s | 249 | — | Baseline |
| Uniform | 100% | 1.500 s | 43 | 82.7% | Pass |
| Salience | 100% | 3.033 s | 98 | 60.6% | **Fail: duration** |
| Hybrid | 100% | **1.433 s** | 47 | 81.1% | Pass |

- **Token-focused recommendation:** uniform, with 82.7% fewer observations and a
  p95 duration 0.067 s below baseline.
- **Duration leader:** hybrid, with a p95 duration 0.133 s below baseline and
  81.1% fewer observations.
- **Salience:** preserved interception but increased mean duration by 0.589 s
  and failed the p95 duration gate.

Hybrid therefore has evidence for further evaluation when duration is the
priority; uniform leads when observation/token reduction is the priority. This
is not justification to change the authoritative policy automatically.

## Regression evidence and limitations

```powershell
python -m pytest -q -W error tests/test_observation_policy.py tests/test_observation_replay.py tests/test_observation_campaign.py
```

The campaign tests verify recording diversity and identity, paired episode
alignment, full latency-sample retention, JSON finiteness, and explicit
acceptance-gate behavior.

These are six synthetic counterfactual point-mass recordings, not real mission
logs or flight evidence. Six episodes are insufficient for broad statistical or
hardware claims. Production consideration requires real paired recordings,
camera-specific token costs, more seeds and scenario classes, target-hardware
profiling, and independent mission-quality review.
