# Covariance-reset path experiment

**Status:** completed pre-registered experimental shadow evaluation; not production or flight qualified

## Hypothesis and fixed controls

The current reset clears all target kinematics and replaces every model
covariance with a large diagonal matrix. This experiment tests whether a more
structured covariance reset improves NEES and post-reset continuity without
changing the zero-kinematics mean reset or the controller.

The seed block is `7000000`, checked against stored experiment metadata and found
unused. Four seeds per scenario are evaluated once. Earlier hotspot and recovery
experiment seeds are excluded from tuning and evaluation. No result-dependent
parameter adjustment is permitted.

All arms use zero-kinematics recovery, default model-probability reset, identical
measurement variance, zero wind, disabled residual wind and innovation floor,
CT-only diffusion `0.1`, the same NIS/NEES limits, the same controller, and the
same bounded trace configuration.

| Arm | Covariance after position reset |
|---|---|
| `full` | Current default: `recovery_variance` for every state except turn-rate variance `0.1` |
| `position_only` | Reset only position covariance to `recovery_variance`; preserve each model's non-position covariance block and zero position/non-position cross-covariance |
| `measurement_position` | Set position covariance to the measured sensor variance; retain full-reset values for all other states |

`full` remains the default. All new policies are opt-in experimental candidates.

## Pre-registered gates

Primary measurements are fused and block NEES, position/velocity RMSE, recovery
count, reset jumps, and post-reset acceptance. Trace/campaign counts must agree,
with no dropped traces, invalid updates, association events, or PSD failures.

A candidate proceeds to further shadow review only if it passes the CA
position/velocity comparison in all five scenarios, has no position or velocity
RMSE regression versus `full` in any scenario, has a fused NEES fraction of 1.0
in every scenario, and passes all structural trace gates. Block NEES and
continuity remain visible. Accuracy-only promotion is not combined acceptance.
A failed candidate remains disabled and is not retuned on this block.

## Results

Values are position RMSE / velocity RMSE, followed by recovery count.

| Scenario | `full` | `position_only` | `measurement_position` |
|---|---:|---:|---:|
| Baseline-direct | 0.6866 m / 6.0257 m/s; 3 | 4.4534 m / 42.0980 m/s; 101 | **0.6707 m / 5.3810 m/s**; 3 |
| Crosswind-crossing | 2.2837 m / 16.9222 m/s; 12 | 6.6111 m / 32.2244 m/s; 154 | **2.2336 m / 16.9238 m/s**; 11 |
| Degraded-track | 4.2219 m / 7.1543 m/s; 0 | Identical | Identical |
| Agile-pop-up | 5.1330 m / 16.1904 m/s; 8 | 8.4204 m / 23.0074 m/s; 89 | **5.1089 m / 16.0864 m/s**; 7 |
| Spiral-noisy | 5.1618 m / 12.7013 m/s; 0 | Identical | Identical |

`full` and `measurement_position` pass accuracy-first in 4/5 scenarios;
`position_only` passes only 3/5. Aggregate outcomes are:

| Metric | `full` | `position_only` | `measurement_position` |
|---|---:|---:|---:|
| Total recoveries | **23** | 344 | **21** |
| Fused prediction RMSE | 9.3985 m | 11.1723 m | **9.3539 m** |
| Post-reset rejected fraction | **0.0187** | 0.3429 | 0.0300 |
| Superseded recovery windows | 1 | 177 | **0** |
| Maximum reset jump | 15.6127 m | 20.6283 m | **13.7739 m** |
| Dropped trace events | **0** | 22 | **0** |

`position_only` fails accuracy, non-regression, structural trace, and all
covariance gates. Preserving non-position covariance while zeroing the mean is
inconsistent with stable recovery and is not adopted.

`measurement_position` improves several point estimates, total recoveries,
prediction RMSE, reset jumps, and superseded windows. It nevertheless fails the
strict non-regression gate because crosswind velocity RMSE increases from
16.922164 to 16.923843 m/s (0.001679 m/s). Fused and all-block NEES gates also
fail. It is therefore not promoted despite the improvements.

All three arms retain zero-kinematics recovery and unchanged controller logic.
**Combined shadow-review gate is false for every arm.** `full` remains the
default and no further covariance variant is tuned on the `7000000` block.
Future analysis must use new seeds and address why reduced position variance is
beneficial in some scenarios but not others, without relaxing the NEES or
non-regression requirements.
