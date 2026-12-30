# Covariance-consistency remediation and quality review

**Status:** experimental follow-up; not production or flight qualified
**Base:** `69f5401c857827603dcadbd593d268de5cc35024`

## Diagnostic findings

Block-level diagnostics separate position, velocity, acceleration, and turn-rate
inconsistency. Baseline-direct has very high position NEES while the other
blocks are mostly consistent. Crosswind additionally has velocity and turn-rate
errors; agile-pop-up and spiral-noisy also have turn-rate inconsistency. The
covariance condition number is high in several scenarios. Turn-rate scoring now
uses measured velocity and acceleration rather than a hard-coded zero.

The default recovery remains the stable bounded reset. Alternative recovery
methods were evaluated and are not accepted for adoption.

## Candidate dispositions

| Candidate | Measured result | Disposition |
|---|---|---|
| Stable bounded reset | Position and velocity RMSE wins in 3/5 scenarios; all 17 focused tests pass; no PSD failures | Preserve as the default experimental recovery; covariance consistency still blocks adoption |
| Covariance inflation | Some metrics improve, but baseline position RMSE worsens and NEES remains inconsistent | Reject for adoption |
| Accepted-innovation variance floor | Widespread rejection, coast divergence, catastrophic position errors, and two PSD failures | Reject and keep disabled by default |

Covariance inflation and the innovation-floor diagnostic remain in the code as
explicit negative-evidence options so their behavior can be independently
reproduced. They are not production recommendations. The default is
`recovery_mode="reset"` and `innovation_variance_floor=false`.

## Quality evidence

- Focused estimator suite: **17 passed** covering full mixing, CT propagation,
  NaN/Inf, PSD, stale/duplicate timestamps, bounded recovery, covariance caps,
  innovation-floor exclusion, and block diagnostics.
- Fresh-seed stability replay: **3/5 RMSE wins**, promotion remains **false**.
- Full project suite, strict documentation, wheel build/import smoke, and
  whole-tree source audit are required before this branch is pushed.

## Remaining work

Covariance consistency must be addressed through model and measurement error
attribution, not by widening covariance until NEES appears healthy. In
particular, baseline-direct position errors, crosswind velocity errors, and
agile/spiral turn-rate errors require separate analysis. Any future candidate
must preserve pointwise accuracy, avoid repeated recovery, keep covariance PSD
and bounded, and pass fresh scenario/seed-blocked evaluation before it can be
considered for controller use. No physical Orin, PX4/HITL, real-time, sensor,
actuator, calibration, site, or flight result is asserted.
