# Standalone CV/CA/CT estimator with consistency and recovery

Offline two-dimensional estimator prototype. No production sensor, guidance, mission, offboard, arming, actuation, target-selection, or flight-authorization imports.

## Model and numerical behavior

- Shared seven-state vector: `x, y, vx, vy, ax, ay, turn_rate`.
- Constant velocity (CV), constant acceleration (CA), and first-order coordinated-turn (CT) models.
- Independent model state propagation with Markov/IMM probability transitions. This is an **AMM/GPB variant, not a conventional full IMM state mixer**; independent states avoid cross-model acceleration and turn-rate contamination.
- Position NIS gating accepts a sample only when at least one model is consistent; all-model outliers are rejected.
- Optional per-model and fused NEES consistency reports.
- Joseph-form covariance correction and covariance symmetrization.
- Bounded acceleration and model-transition counters.
- Copy-on-write rejection: invalid or outlier samples cannot mutate known-good state, covariance, probabilities, or freshness timestamp.
- Stale health reporting and next-valid-sample recovery.

No UKF or production hot-path claim is made. The prototype uses NumPy operations and allocates small working matrices; it has not been optimized for zero dynamic allocation.

## Contracts

- `aegis.imm-estimate.v1`: bounded position, velocity, acceleration, covariance, model probabilities, dominant model, and confidence.
- `aegis.imm-health.v1`: freshness, age, last NIS/error, and acceptance/rejection counters.
- `aegis.imm-consistency.v1`: per-model/fused NEES and consistency limit.
- `aegis.imm-estimator-benchmark.v1`: deterministic model outputs and host update-time distributions.

## Run

From `anti-drone-dome/`:

```bash
python -m pytest -q -W error tests/test_imm_estimator.py
python -m prototypes.imm_estimator.benchmark --output /tmp/imm-benchmark.json
```

Regression coverage includes CV/CA/CT dominance and parity, model transition, NaN/Inf on measurements, all-model NIS outliers, known-good state preservation, stale handling, next-valid recovery, backward timestamps, NEES, acceleration bounds, and production-import isolation.

Results are synthetic host evidence only—not Orin, physical sensor, HITL, real-time, target-assignment, or flight evidence.

## Paired shadow A/B and native replay

`ab_benchmark.py` compares the existing CA tracker with this candidate on identical samples. It is an offline adapter only; `estimator.py` and all mission controllers remain unchanged.

```bash
python -m prototypes.imm_estimator.ab_benchmark \
  --clean --seeds 30 --steps 240 --output /tmp/imm-clean.json
python -m prototypes.imm_estimator.ab_benchmark \
  --seeds 30 --steps 240 --output /tmp/imm-stress.json
python -m prototypes.imm_estimator.ab_benchmark \
  --replay /path/to/track-recording.jsonl --output /tmp/imm-replay.json
```

The `aegis.shadow-track-sample.v1` replay format and `aegis.imm-track-ab.v1` report are documented in the system data contracts. Reports include position/velocity RMSE and p95 errors, NEES, freshness, rejection/invalid counters, model transitions, and raw host timing distributions. Clean and stressed campaigns must be reviewed separately: outlier rejection is not proof of universal estimator superiority.

The candidate's NEES p95 has an explicit configured-limit check. Any consistency failure or clean-data RMSE regression blocks adoption; `controller_review_allowed` remains `false` in this prototype. See the [read-only Orin preflight and shadow-estimator procedure](../../documentation/validation/orin-readonly-preflight.md) for exact bench commands and replay fields.

Regression coverage for the A/B adapter includes deterministic pairing, clean/stress parity on valid samples, dropout freshness, outlier rejection, replay validation, finite JSON, and controller-import isolation.
