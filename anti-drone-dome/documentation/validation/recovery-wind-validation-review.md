# Recovery and residual-wind validation review

**Status:** experimental follow-up; not production or flight qualified
**Base:** `38a2c05d322a915485476343d2389e48eb472f43`

> **Quality-update note:** post-review testing found that replay drivers advanced
> their external measurement clock after rejected updates while the IMM state
> remained at its earlier timestamp. The campaign below is retained as the
> original pre-fix evidence, not as the corrected baseline. See
> `recovery-trace-review.md` for the timestamp-contract fix, bounded recovery
> traces, and the corrected hybrid A/B measurements.

## Scope and controls

This follow-up investigates baseline-direct position recovery and tests whether an
independently estimated residual term can reproduce the useful parts of oracle
wind propagation. It uses paired BLUE measured-sensor shadow replays, four
episodes per scenario, seed start `2000000`, stable reset recovery, and CT-only
turn-rate spectral noise `0.1`. No controller, production estimator, scenario
selection, or actuation path is changed.

The three arms are no-wind control, oracle measured-wind isolation, and
accepted-residual-only estimation. Scenario wind is supplied only to the oracle
arm and to scoring. It is never supplied to the residual estimator. Invalid
residual estimates contribute no wind-error samples and are never converted to
zero error. The oracle arm reproduced every non-timing metric from the previous
`measured_wind_ct_only_turn_candidate.json` replay exactly.

## Baseline-direct recovery finding

Recovery is necessary, but the ordinary reset target still causes position
inconsistency. The earlier paired diagnostic measured **1.96999 m** position
RMSE, position-NEES p95 **281.335**, and **11** recovery events with stable
reset. Disabling recovery increased position RMSE to **349.078 m** and
position-NEES p95 to **2,935,682**. This rules out recovery ablation.

The new reset-position gate rejects only implausible measurement jumps greater
than 100 m, preserves the previous valid mean, applies bounded covariance
inflation, and permits a later valid measurement to recover. A separate counter
reports gate rejections. No gate rejection occurred in any campaign arm, so this
guard addresses catastrophic outliers; it does not explain or solve the normal
baseline-direct recovery errors. Persistent-NIS recovery now also clears old
residual history so a reinitialized track cannot inherit stale residual drift.

## Paired point-estimate results

Values are position RMSE / velocity RMSE. Lower is better.

| Scenario | No-wind control | Oracle wind | Residual candidate | Assessment |
|---|---:|---:|---:|---|
| Baseline-direct | 1.2972 m / 15.5447 m/s | 1.6652 m / 17.7412 m/s | **1.1777 m / 9.3651 m/s** | Improved versus no-wind IMM; still worse than the CA comparator |
| Crosswind-crossing | 3.8095 m / 21.7683 m/s | **2.7872 m / 14.9490 m/s** | 3.0122 m / 19.2869 m/s | Improved versus no-wind IMM; oracle remains better |
| Degraded-track | **4.1261 m / 7.0067 m/s** | 4.0823 m / 5.5469 m/s | 5.7047 m / 9.3406 m/s | Residual regression |
| Agile-pop-up | **5.3809 m / 16.6754 m/s** | 5.4060 m / 15.2257 m/s | 6.4372 m / 20.6972 m/s | Residual regression |
| Spiral-noisy | 5.1788 m / 12.7792 m/s | 5.2965 m / 9.9600 m/s | 6.3220 m / 14.8053 m/s | Residual regression |

The residual candidate wins both position and velocity RMSE against the CA
comparator in only **2/5 scenarios** (agile-pop-up and crosswind-crossing).
`promotion_to_forecasting_only` remains **false**.

## Consistency, recovery, and independent wind scoring

| Scenario | Fused-NEES fraction | Position-NEES p95 | Recovery events | Valid residual fraction | Wind-error RMSE |
|---|---:|---:|---:|---:|---:|
| Baseline-direct | 0.0313 | 74.4076 | 3 | 0.9251 | 6.4331 m/s |
| Crosswind-crossing | 0.0509 | 87.5849 | 4 | 0.9688 | 16.5552 m/s |
| Degraded-track | 0.1830 | 21.7389 | 0 | 0.0471 | 24.9190 m/s |
| Agile-pop-up | 0.0815 | 45.6745 | 0 | 0.5804 | 19.3265 m/s |
| Spiral-noisy | 0.1143 | 22.7645 | 0 | 0.0875 | 27.0737 m/s |

Fused-NEES fractions improved relative to the no-wind IMM in all five scenarios,
and baseline-direct recoveries fell from 14 to 3 while crosswind recoveries fell
from 58 to 4. These are useful diagnostic improvements. They are not consistency
acceptance: every fused-NEES fraction remains below 0.184, and three scenarios
regress in point accuracy. Residual covariance also changes the NEES scale, so a
better fraction is not evidence of a better physical wind estimate.

The large independently scored wind errors and low valid fractions on
degraded-track and spiral-noisy show that the median position innovation divided
by `dt` is a **model-discrepancy correction**, not an identified physical wind.
Target velocity, acceleration, measurement error, and wind are not uniquely
separated by this residual alone. The term must not be relabeled as measured
wind or used as flight evidence.

## Implementation and quality review

- Added bounded-history median/MAD residual estimation with freshness,
  strictly increasing update timestamps, non-finite-input rejection, magnitude
  bounds, and finite non-negative covariance.
- Added accepted-sample-only IMM integration, stale-wind clearing,
  recovery-history isolation, reset-position gating, and health telemetry.
- Added explicit valid-sample counts and pooled wind-error RMSE. Missing or
  invalid estimates remain missing, never zero-error.
- Corrected comparator evidence so the CA tracker no longer inherits the IMM's
  rejection count; it is explicitly marked uninstrumented for that metric.
- **40 focused tests pass**, including nonzero residual learning, NaN/Inf and
  shape failures, bounded history, high-MAD rejection, timestamp rounding,
  stale/expiry behavior, reset recovery, history clearing, covariance
  propagation, PSD preservation, and invalid-estimate aggregation.
- The complete project suite passes: **670 passed, 2 skipped**. Strict
  documentation builds successfully.
- Isolated wheel import initially caught the omitted forecasting package. The
  package declaration and initializer were added; the rebuilt wheel installs
  and imports successfully with residual estimation and the innovation floor
  disabled and reset recovery retained.
- Whole-tree static analysis reports no Python syntax errors, JavaScript syntax
  errors, unsafe-call findings, or scenario-specific scope violations. Timing
  calls and other review points remain host-only diagnostics.
- Residual-mode mean update time increased by approximately **2.4–54.4%**
  across the five scenarios. These are host measurements, not Orin or real-time
  evidence.

Full project tests, strict documentation, the corrected wheel build/import
smoke, and the final source audit are recorded in the accompanying evidence
bundle.

## Disposition and remaining work

Retain stable reset as the default experimental recovery. Keep
`residual_wind_estimation=false`, zero wind, and
`innovation_variance_floor=false` as defaults. The residual estimator remains an
optional negative and diagnostic evidence path; it is not adopted as a wind
estimator or promoted to forecasting. The CT-only override also remains
optional rather than a new default.

The next baseline-direct investigation should inspect per-recovery measurement,
association, and post-reset acceptance traces. It should not disable recovery,
widen covariance until NEES appears healthy, or tune against scenario IDs.
Physical wind validation requires an independently observable wind/airspeed
measurement model; position residuals alone are insufficient. No physical Orin,
PX4/HITL, real-time, sensor, actuator, calibration, approved-site, mission, or
flight acceptance is asserted.
