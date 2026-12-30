# Model-error attribution experiment and quality review

**Status:** experimental follow-up; not production or flight qualified
**Base:** `ea5ca09d5f1f1a5b67c64f4d639fbc1fb81104c4`

## Experiment

The matrix isolates reset ablation, measured-wind propagation, and CT process
noise on identical seeds. Measured wind is an oracle-isolation arm, not a
production wind estimator. No scenario-specific tuning or controller change is
permitted. The stable reset recovery remains the default, with zero wind and no
CT-specific noise override.

Recovery ablation is catastrophic for baseline-direct and agile-pop-up and is
not a candidate. Measured wind improves crosswind velocity. A fixed 0.1
turn-rate diffusion improves turn-rate blocks but regresses baseline-direct, so
a CT-only override was tested separately instead of applying it to every motion
model.

## CT-only candidate versus stable reset on fresh seeds

| Scenario | Block | Stable reset | CT-only candidate | Assessment |
|---|---|---:|---:|---|
| Baseline-direct | Position RMSE | 1.2816 m | 1.6652 m | Regression remains; no adoption |
| Crosswind | Position RMSE | 5.1112 m | 2.7872 m | Improved |
| Crosswind | Velocity RMSE | 25.5030 m/s | 14.9490 m/s | Improved |
| Crosswind | Velocity NEES fraction | 0.2026 | 0.7914 | Improved |
| Crosswind | Turn-rate NEES fraction | 0.9224 | 0.9479 | Improved |
| Agile pop-up | Turn-rate NEES fraction | 0.3608 | 0.8162 | Improved |
| Agile pop-up | Position RMSE | 5.7461 m | 5.4060 m | Improved |
| Degraded track | Turn-rate NEES fraction | 0.6905 | 0.9914 | Improved |
| Degraded track | Velocity RMSE | 6.8460 m/s | 5.5469 m/s | Improved |
| Spiral noisy | Turn-rate NEES fraction | 0.2929 | 0.9636 | Improved |
| Spiral noisy | Velocity RMSE | 12.4079 m/s | 9.9600 m/s | Improved |
| Spiral noisy | Position RMSE | 5.0632 m | 5.2965 m | Slight regression |

The candidate wins position and velocity RMSE in **4/5 scenarios** against the
CA Kalman baseline. Fused NEES remains inconsistent and baseline-direct remains
a regression, so `promotion_to_forecasting_only` remains **false**. The CT-only
parameter is optional experimental evidence, not a new default.

## Quality verification

- Focused estimator suite: **19 passed**, including wind propagation, CT-only
  process noise, full mixing, PSD, freshness, recovery, and block diagnostics.
- Full project suite, strict documentation, wheel build/import smoke, and
  whole-tree source audit are required before pushing.
- No physical Orin, PX4/HITL, real-time, sensor, actuator, calibration, site, or
  flight result is asserted.

## Remaining work

A production wind estimate must be independently validated rather than read
from the scenario. Baseline-direct position error and fused covariance
consistency remain blockers. Any future candidate must preserve the CT-only
improvements without regressing baseline-direct, avoid repeated recovery, keep
covariance PSD and bounded, and pass fresh scenario/seed-blocked evaluation
before it can influence a controller.
