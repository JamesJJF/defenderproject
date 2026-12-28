# Standalone gate-policy A/B test matrix

Offline decision prototype only. No production sensor, guidance, mission-commit, offboard, arming, actuation, target-selection, or flight-authorization path is used. Thresholds are starting values for A/B testing, not universal safety limits.

## States

- `ALLOW`: expansion is permitted by the policy.
- `REJECT_NEW`: reject new bypass expansion but do not latch a hold.
- `HOLD`: inhibit further expansion and require an operator-authorized healthy reset. The prototype does not issue a loiter or actuation command.

The age-only baseline evaluates timestamps, age, and heartbeat timeout. The full policy additionally evaluates uncertainty geometry, NIS/NEES consistency, and CUSUM alarms.

## Exact entry conditions

| Condition | `REJECT_NEW` | `HOLD` |
|---|---|---|
| Timestamp, numeric field, boolean, or counter invalid | — | Immediate, including NaN, ±Inf, negative values, and invalid CUSUM metadata |
| Data age | `age_s > 0.5` | `age_s > 1.0` |
| Heartbeat age | — | `heartbeat_age_s > 1.0` |
| Uncertainty geometry | — | `U99 + V_uncertain * T_response >= R_safe` |
| NIS or NEES exceeds its limit | One inconsistent window | Two consecutive inconsistent windows |
| CUSUM alarm | Any alarm without independent disagreement | `cusum_consecutive >= 2` **and** `independent_disagreement=true` |

The default NIS/NEES limit is `11.34486673014409` (99% chi-square reference for three degrees of freedom). Limits are configuration inputs, not calibration evidence.

## Exact exit conditions

- `REJECT_NEW` returns to `ALLOW` only after **three consecutive clean evaluations** with no reject or hold condition.
- `HOLD` never exits automatically, including when later samples are healthy.
- Reset requires `operator_authorized=true` **and** a fresh sample with no reject or hold condition. Unauthorized or unhealthy reset attempts remain in `HOLD`.

Boundary comparisons are strict for time: exactly `0.5 s` and `1.0 s` remain below their respective thresholds. Uncertainty blocks at exact equality.

## Regression matrix

| Case | Expected result | Regression |
|---|---|---|
| Fresh sample | `ALLOW` | `test_fresh_sample_allows_expansion` |
| Age exactly 0.5 / 1.0 | `ALLOW` / `REJECT_NEW` | `test_age_thresholds_are_strict_and_ordered` |
| Age just above 0.5 / 1.0 | `REJECT_NEW` / `HOLD` | `test_age_thresholds_are_strict_and_ordered` |
| Heartbeat >1.0 s | `HOLD` | `test_heartbeat_timeout_holds` |
| NaN timestamp | `HOLD` | `test_invalid_timestamp_immediately_holds` |
| `U99 + V*T` just below safe radius | `ALLOW` | `test_uncertainty_boundary_uses_u99_speed_response_product` |
| `U99 + V*T` at safe radius | `HOLD` | `test_uncertainty_boundary_uses_u99_speed_response_product` |
| One NIS violation | `REJECT_NEW`, clear after three clean windows | `test_nis_reject_clears_after_exactly_three_clean_windows` |
| Two NEES violations | `HOLD` and remain latched | `test_nees_inconsistency_becomes_hold_on_second_window` |
| CUSUM alarm without independent disagreement | `REJECT_NEW` | `test_cusum_requires_independent_disagreement_for_spoof_hold` |
| Repeated CUSUM plus disagreement | `HOLD` | `test_cusum_requires_independent_disagreement_for_spoof_hold` |
| Unauthorized or unhealthy reset | `HOLD` | `test_hold_requires_operator_reset_with_healthy_sample` |
| Authorized healthy reset | `ALLOW` | `test_hold_requires_operator_reset_with_healthy_sample` |
| Invalid CUSUM metadata | `HOLD` | `test_invalid_cusum_metadata_fails_closed` |
| Age-only baseline versus full uncertainty gate | Baseline allows; full policy holds | `test_ab_full_policy_rejects_uncertainty_that_age_only_ignores` |
| Production imports | None | `test_prototype_has_no_production_imports` |

## Run

From `anti-drone-dome/`:

```bash
python -m pytest -q -W error tests/test_gate_policy.py
python -c "from prototypes.gate_policy import evaluate_ab, GateSample; import json; print(json.dumps(evaluate_ab(GateSample(age_s=0.75)), indent=2))"
```

Required acceptance evidence for any real deployment remains separate: measured clock offsets, uncertainty calibration, CUSUM baseline/false-alarm rates, end-to-end response timing, boundary geometry, fault injection, and operator recovery tests.
