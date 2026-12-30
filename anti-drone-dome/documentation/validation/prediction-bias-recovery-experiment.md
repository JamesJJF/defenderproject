# Fresh-seed common-mode prediction-bias experiment

**Status:** completed pre-registered experimental shadow evaluation; not production or flight qualified

## Hypothesis and controls

The recovery implementation resets position and all target kinematics to zero.
This can create a shared CV/CA/CT prediction bias while target motion is
reacquired. The experiment tests whether retaining measured estimator kinematics
reduces that bias and repeated recovery without using ground truth as an
estimator input.

The seed block is `6000000`, checked against stored experiment metadata and found
unused. Four seeds per scenario are evaluated once. Hotspot seeds `5000000` and
`5020002` and all earlier experiment seeds are excluded from tuning and from this
evaluation. No result-dependent parameter adjustment is permitted on this block.

All arms use the same controller, delayed/noisy measured-sensor replays,
measurement variance, stable reset recovery, zero wind, disabled residual wind,
disabled innovation floor, CT-only turn-rate diffusion `0.1`, NIS/NEES limits,
trace cap of 64 events per episode, and five post-reset outcomes per event.
Controller logic and thresholds are unchanged.

## Pre-registered arms

| Arm | Recovery behavior |
|---|---|
| `zero` | Current default: reset position and all kinematics; restore default model probabilities |
| `preserve_velocity` | Reset position; preserve each model's velocity and model probabilities; zero acceleration and turn rate |
| `preserve_all` | Reset position; preserve each model's velocity, acceleration, turn rate, and model probabilities |

All arms retain the same covariance reset and reset-position gate. The two new
modes are opt-in; `zero` remains the default. No physical wind or target truth is
provided to any estimator.

## Pre-registered evaluation

Primary diagnostics are recovery count, fused and per-model prediction-position
RMSE/bias, post-reset rejection, and reset jumps. Secondary measurements are
position/velocity RMSE against the CA comparator, fused and block NEES fractions,
PSD failures, invalid updates, trace/campaign agreement, and host update time.

A candidate is considered for further shadow review only if it satisfies all of
the following on this fresh block:

- position and velocity RMSE pass the CA comparison in all five scenarios;
- no position or velocity RMSE regression versus `zero` in any scenario;
- trace and campaign recovery counts agree, with no dropped traces, invalid
  updates, association events, or PSD failures;
- fused NEES fraction is 1.0 in every scenario, using the unchanged NEES limit.

Block NEES, measurement noise, latency motion, and post-reset continuity remain
visible even when the primary diagnostics improve. Accuracy-only promotion is
not combined acceptance. A failed candidate remains disabled and is not retuned
on these seeds. No Orin, PX4/HITL, real-time, mission, hardware, or flight claim
is supported by this experiment.

## Independent observability and ZOH parity checks

`prototypes/estimator_utils/observability_zoh.py` provides standalone
observability-rank, exact-CT-Jacobian, ZOH, and Van Loan diagnostics using the
existing NumPy/SciPy dependencies. It has no controller, sensor-driver,
actuation, or production-estimator import.

Focused checks confirm full numerical observability for one-axis CV (rank 2/2),
CA (rank 3/3), and the tested local 2D CT model (rank 5/5). The position-only
CV-plus-independent-wind model has rank 2/3 and one unobservable direction:
target velocity and wind appear only as their sum. This independently confirms
that position residuals cannot identify a separate physical wind state.

Exact ZOH transition checks match the current experimental CV/CA transition
matrices. Van Loan covariance checks match the analytic white-acceleration and
white-jerk covariances, including the current experimental CA process-noise
block. The CT Jacobian also matches exact propagation to first order. No CV/CA
discretization defect was found, so the measured common-mode bias cannot be
attributed to those matrices. These checks do not fix recovery or covariance
continuity and do not identify wind.

## Results

Both preservation arms pass the CA position-and-velocity comparison in **5/5
scenarios**, compared with 4/5 for `zero`. This does not satisfy the other gates.
Values are position RMSE / velocity RMSE, followed by recovery count.

| Scenario | `zero` | `preserve_velocity` | `preserve_all` | Assessment |
|---|---:|---:|---:|---|
| Baseline-direct | 0.7501 m / 4.9040 m/s; 3 | **0.7291 m / 4.6039 m/s**; 3 | **0.7259 m / 4.5512 m/s**; 3 | Both improve RMSE; recoveries unchanged |
| Crosswind-crossing | **1.9322 m / 16.5021 m/s**; 9 | 2.3976 m / 20.5848 m/s; 15 | 2.3918 m / 20.5302 m/s; 15 | Accuracy and recovery regressions |
| Degraded-track | 4.3644 m / 7.1631 m/s; 0 | Identical | Identical | No recovery events or behavior change |
| Agile-pop-up | 5.3129 m / **16.4258 m/s**; 10 | **5.2320 m** / 16.5322 m/s; 10 | **5.2382 m** / 16.5373 m/s; 10 | Position improves; velocity regresses |
| Spiral-noisy | 5.3979 m / 12.9395 m/s; 0 | Identical | Identical | No recovery events or behavior change |

The fused prediction-position RMSE is identical across arms for baseline-direct
at 3.6888 m. Crosswind degrades from 8.6436 m to 11.9493 m for
`preserve_velocity` and 11.9022 m for `preserve_all`. Agile-pop-up improves from
12.8631 m to 12.6237 m and 12.6169 m respectively.

Aggregate outcomes are more decisive:

| Metric | `zero` | `preserve_velocity` | `preserve_all` |
|---|---:|---:|---:|
| Total recoveries | **22** | 28 | 28 |
| Fused prediction RMSE | **10.3744 m** | 11.6131 m | 11.5845 m |
| Post-reset accepted / rejected | **103 / 0** | 104 / 21 | 104 / 21 |
| Superseded recovery windows | **0** | 8 | 8 |
| Maximum reset jump | 13.0963 m | 13.1398 m | 13.1523 m |

The preservation behavior is therefore consistent with improved motion tracking
in some cases but stale-kinematics carryover in others; it does not establish a
general recovery improvement. `preserve_all` offers no meaningful general
advantage over `preserve_velocity`.

Both new arms fail the pre-registered non-regression gate because of crosswind
position/velocity and agile-pop-up velocity regressions. Fused and all-block NEES
gates fail in every arm. Trace/campaign agreement, zero invalid updates, zero
PSD failures, zero dropped traces, and zero association events pass in every
arm. **Combined shadow-review gate is false for all three arms.**

## Disposition

Retain `zero` as the default recovery policy and keep both preservation modes
as opt-in negative evidence only. Do not promote either candidate to production,
forecasting, HITL, or flight use. No further recovery variant is tuned on the
`6000000` block. The next analysis must use a new seed block and address why
preserved kinematics are beneficial in baseline but inconsistent in crosswind,
without changing the controller or relaxing covariance requirements.
