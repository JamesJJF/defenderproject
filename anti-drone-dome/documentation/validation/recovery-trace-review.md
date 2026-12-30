# Recovery trace and hybrid quality update

**Status:** experimental shadow evidence; not production or flight qualified
**Base under review:** PR #57 at `9b4f39e944658542fb3fe81940acaacd5523dda6`

## Quality-review findings and corrections

Post-review analysis found that replay drivers advanced their external last
measurement timestamp after every measurement, including NIS-rejected updates,
while the IMM correctly retained the earlier state timestamp. A subsequent
update could therefore propagate for only one sensor interval instead of the
full elapsed state time, and coasting could start from the wrong age. This
defect affected the original PR #57 campaign comparisons.

The update now derives `dt` and coast age from the actual estimator state
timestamp. `Full3DIMMEstimator` exposes that timestamp read-only and rejects a
subsequent `dt` that does not match elapsed state time. Rejected measurements
remain non-mutating, and the next valid update uses the full elapsed interval.

Additional corrections are scoped to the experimental utilities:

- Reset-position gating now measures distance from the fused position rather
  than from only the CV model's position.
- Residual updates reject invalid value types and inconsistent `dt`/timestamp
  intervals without raising an unhandled exception or retaining stale history.
- Repeated same-timestamp residual estimates reuse cached median/MAD results;
  a newer timestamp still recomputes them.
- Identical wind/covariance updates avoid redundant configuration replacement.
- The hybrid shadow arm applies residual correction only when fresh and valid,
  with immediate zero-wind fallback otherwise. There is no controller coupling,
  scenario selection, dwell, cooldown, or threshold relaxation.

## Recovery trace method

`recovery_trace_audit.py` records the selected measurement, prediction, model
NIS, reset decision, and up to five subsequent measurement outcomes per event.
Storage is limited to 64 events per episode, and another recovery explicitly
closes the preceding window. Non-finite values fail closed and JSON
serialization rejects NaN/Inf.

The replay provides one delayed, noisy target channel. It has no multi-object
association stage, so the trace records `association_performed=false` rather
than inventing candidates. Capture-time truth and current truth appear only in
scoring-only fields. They are never supplied to the estimator or controller.
Prediction snapshots are non-mutating and the controller is unchanged.

## Baseline-direct trace results

Four paired episodes, seed start `2000000`, stable reset, zero wind, and CT-only
turn-rate diffusion `0.1` produced only **two** recovery events, both on seed
`2000001`. Seeds `2000000`, `2000002`, and `2000003` required no recovery. The
pre-fix no-wind campaign had **14** recovery events on the same four episodes.

| Measurement | Result |
|---|---:|
| Recovery decisions | 2 measurement resets |
| Events with association performed | 0 |
| Events exceeding 100 m reset gate | 0 |
| Reset-gate distance mean / maximum | 6.6135 m / 6.6397 m |
| Capture-time measurement-noise RMSE | 0.8646 m |
| Latency-motion RMSE | 1.8725 m |
| Total measurement-error RMSE | 1.4713 m |
| Pre-reset prediction-position RMSE | 5.1327 m |
| Post-reset position RMSE | 0.8646 m |
| Post-reset outcomes | 7 accepted, 2 rejected |
| Post-reset accepted fraction | 0.7778 |

The first reset occurred at capture time 0.50 s. Two accepted and two rejected
updates followed, then a second reset occurred at 0.75 s. Five subsequent
updates were accepted. The second reset's capture-time measurement error was
only 0.2998 m while its pre-reset prediction error was 6.3214 m. This localizes
the remaining event to estimator prediction/model consistency rather than a
multi-object association error or an implausible measurement jump.

The timestamp correction is therefore the dominant recovery fix in this block.
It does not prove covariance consistency, generalization to all scenarios, or
hardware performance.

## Corrected no-wind and hybrid comparison

The corrected campaigns retain the same four episodes per scenario, seed start
`2000000`, reset recovery, and CT-only diffusion `0.1`. Values below are
position RMSE / velocity RMSE, followed by recovery events.

| Scenario | Corrected no-wind | Hybrid residual/fallback | Assessment |
|---|---:|---:|---|
| Baseline-direct | 0.8668 m / 5.3234 m/s; 2 | **0.8624 m** / 7.1525 m/s; 0 | Tiny position gain and fewer recoveries; velocity regression |
| Crosswind-crossing | **2.0124 m / 16.2319 m/s**; 8 | 2.7321 m / 18.8131 m/s; 0 | Hybrid accuracy regression |
| Degraded-track | **4.1040 m / 6.9612 m/s**; 0 | 5.7875 m / 9.5277 m/s; 0 | Hybrid accuracy regression |
| Agile-pop-up | **5.0929 m / 16.0707 m/s**; 9 | 6.5095 m / 20.3853 m/s; 0 | Hybrid accuracy regression |
| Spiral-noisy | **5.1788 m / 12.7540 m/s**; 0 | 6.4145 m / 15.0642 m/s; 0 | Hybrid accuracy regression |

Corrected no-wind wins the benchmark's position-and-velocity comparison against
the CA comparator in **5/5 scenarios**. Its baseline-direct recoveries fall from
14 to 2 and crosswind recoveries from 58 to 8; agile-pop-up recoveries increase
from 7 to 9, and spiral-noisy position RMSE is effectively unchanged (less than
0.0001 m difference). The benchmark's `promotion_to_forecasting_only=true` is a
shadow-only signal, not production adoption: fused-NEES fractions remain zero
in four scenarios and 0.0504 in degraded-track, while baseline-direct
position-NEES p95 remains 185.2852.

The hybrid passes only **2/5** accuracy-first comparisons. Its mean host update
time is **1.61–2.28 times** the corrected no-wind arm. Residual-wind error RMSE
remains **5.2461–27.1374 m/s**, with valid fractions of only 0.0476 on
degraded-track and 0.0961 on spiral-noisy. Freshness-triggered zero-wind
fallback works functionally, but the residual correction still does not
generalize as physical wind or point estimation.

Oracle wind remains an isolation reference, never an estimator input candidate.
Its velocity RMSE is lower than corrected no-wind in all five scenarios, but it
does not solve fused consistency and cannot be deployed as independently
estimated wind.

The trace count exactly matches the corrected campaign's two baseline-direct
recoveries. Both arms have zero PSD failures.

## Fresh scenario/seed-blocked holdout

A new seed block starting at `5000000` was checked against stored experiment
metadata and found unused. Four fresh seeds per scenario were evaluated with the
same corrected no-wind estimator, CT-only diffusion `0.1`, reset recovery, trace
limits, controller, and thresholds. No source change was made for this holdout.

| Scenario | No-wind position / velocity RMSE | CA position / velocity RMSE | Accuracy gate | Recoveries | Fused-NEES fraction |
|---|---:|---:|---|---:|---:|
| Baseline-direct | 0.9338 m / 6.7144 m/s | **0.8784 m / 4.7205 m/s** | Fail | 5 | 0.0000 |
| Crosswind-crossing | **2.8462 m / 18.5043 m/s** | 4.6110 m / 23.6920 m/s | Pass | 26 | 0.0000 |
| Degraded-track | **4.2330 m / 7.2191 m/s** | 5.4393 m / 10.5311 m/s | Pass | 0 | 0.0297 |
| Agile-pop-up | **5.3781 m / 16.4808 m/s** | 8.2103 m / 23.3534 m/s | Pass | 8 | 0.0000 |
| Spiral-noisy | **5.1958 m / 12.7839 m/s** | 6.1465 m / 14.8106 m/s | Pass | 0 | 0.0000 |

The earlier 5/5 accuracy-first result therefore does not generalize to this
holdout: accuracy-first promotion is **false at 4/5**. Baseline-direct position
RMSE and velocity RMSE also regress relative to the original corrected block.

The trace campaign independently observed the same recovery count in every
scenario: 5 baseline-direct, 26 crosswind, 8 agile-pop-up, and zero on
degraded-track and spiral-noisy. All 39 events were ordinary measurement resets;
none involved association, a reset-gate rejection, a dropped trace, an invalid
update, or a PSD failure. The maximum reset-gate distance was 21.1095 m.

Crosswind seed `5020002` accounts for 16 of the 26 crosswind recoveries and is
the largest recovery hotspot. Baseline seed `5000000` has 3 of 5 baseline
recoveries. Agile-pop-up recoveries are distributed 3/2/1/2 across its four
seeds. Aggregate capture-time noise RMSE is 2.7892 m, latency-motion RMSE is
4.3114 m, and pre-reset prediction RMSE is 10.2675 m. Post-reset outcomes are
162 accepted and 26 rejected (0.8617 accepted fraction); 34 traces complete
their five-update windows and five are superseded by another recovery.

The trace/association, zero-invalid-update, and zero-PSD gates pass in every
scenario. Fused and all-block NEES gates fail in every scenario, so the combined
experimental gate remains **false**. These results reinforce prediction/model
consistency—not association or catastrophic reset measurements—as the next
research target. They do not justify controller changes or operational adoption.

Reproduction commands from `anti-drone-dome/`:

```bash
python prototypes/imm_estimator/mission_shadow_ab_3d.py \
  --output holdout5000000_no_wind.json --seed-start 5000000 \
  --repeats 4 --recovery-mode reset --ct-turn-noise 0.1
python prototypes/imm_estimator/recovery_trace_audit.py \
  --output holdout5000000_recovery_traces.json --seed-start 5000000 \
  --repeats 4 --scenarios baseline-direct,degraded-track,agile-pop-up,spiral-noisy,crosswind-crossing \
  --ct-turn-noise 0.1 --max-events 64 --post-reset-measurements 5
```

## Quality and disposition

The focused suite passes **52 tests**, covering post-rejection clock recovery,
invalid `dt`, fused-position reset gating, cache behavior and invalidation,
bounded trace storage, scoring-only noise/latency decomposition, non-mutating
prediction snapshots, NaN/Inf rejection, and null rather than zero-error empty
results.

The complete suite passes **682 tests with 2 skipped**. An earlier full-suite
run hit the existing 50 ms shadow-QP host deadline once; the zero-state case
then passed in 0.551 ms, all 10 focused QP tests passed, and the complete rerun
passed without changing the deadline or fallback. Strict documentation and the
rebuilt wheel/isolated import smoke are recorded in the update evidence bundle.

Retain corrected zero-wind propagation as the stronger general shadow candidate
and keep residual estimation disabled by default. Do not adopt the hybrid for
production or forecasting based on fewer recoveries alone. The next consistency
experiment should address the remaining baseline-direct position covariance and
the localized seed `2000001` prediction failure without scenario-ID tuning or
changing the controller. Any further candidate needs a new scenario/seed-blocked
holdout before operational consideration.

No physical Orin, PX4/HITL, real-time, sensor, actuator, calibration,
approved-site, mission, or flight acceptance is asserted.
