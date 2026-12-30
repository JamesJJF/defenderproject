# Recovery hotspot decomposition, continuity, and HITL readiness

**Status:** FLIGHT-NOT-READY; HITL-ENTRY-BLOCKED
**Code under review:** `11324d26e00b4ebb828912f9e9e7ca297a423366`
**Holdout:** seed block `5000000`, corrected no-wind shadow estimator

This is a scoring-only trace review. No controller, estimator, threshold, physical
device, PX4, Orin, actuator, or flight configuration was changed. Ground truth is
used only to score recorded predictions and never enters estimation or control.

## 1. Hotspot model decomposition

| Measurement | Baseline `5000000` | Crosswind `5020002` |
|---|---:|---:|
| Recovery events | 3 | 16 |
| Fused prediction-position RMSE | 5.4928 m | 10.6323 m |
| CV / CA / CT prediction RMSE | 5.5209 / **5.4494** / 5.5158 m | 10.6493 / **10.6160** / 10.6342 m |
| CA best position/NIS events | 3/3 | 15/16 |
| Fused axis bias mean | [3.2891, 3.9625, 1.0650] m | [-8.6067, 1.5894, 2.0279] m |
| Capture-time sensor-noise RMSE | 0.4287 m | 2.0977 m |
| Latency-motion RMSE | 2.0225 m | 5.7904 m |
| Total measurement-error RMSE | 1.9457 m | 5.5736 m |
| Maximum reset jump | 8.4567 m | 21.1095 m |
| Post-reset rejected fraction | 0.2857 | 0.2973 |
| Events with post-reset rejection | 2/3 | 12/16 |
| Superseded recovery windows | 1 | 4 |

CA is the lowest-error and lowest-NIS model on nearly every event, but the fused
RMSE improvement from CA alone would be only about **0.8%** for baseline and
**0.15%** for crosswind. CV/CA/CT share the same large directional prediction
bias. Selecting CA cannot address the common-mode failure.

Baseline events occur at 0.50, 0.80, and 1.05 s. Fused prediction error grows
from 3.8072 to 5.0212 to 7.1278 m. Sensor noise is comparatively small, so the
reset burst is not explained by bad association or noisy measurements alone.

Crosswind has 14 events between 0.80 and 5.20 s, then later events at 23.50 and
24.90 s. Early reset intervals are 0.20–0.60 s. Only four events have completely
accepted post-reset windows. This is repeated recovery, not continuous track
convergence.

## 2. Continuity verification

| Gate | Baseline `5000000` | Crosswind `5020002` |
|---|---|---|
| Strictly increasing capture timestamps and positive update `dt` | PASS | PASS |
| Zero invalid updates, scenario PSD failures, or association events | PASS | PASS |
| Trace count matches campaign | PASS | PASS |
| Recovery continuity: no post-reset rejection or superseded window | **FAIL** | **FAIL** |
| Fused and all-block covariance continuity | **FAIL** | **FAIL** |
| Position-NEES p95 | 209.3236 | 226.1666 |
| Physical transport continuity | NOT RUN | NOT RUN |
| Overall continuity verdict | **FAIL** | **FAIL** |

Structural timestamp and numerical checks pass. They do not make recovery or
covariance continuous. No physical sequence-gap, link-loss, stale-command,
watchdog, or actuator-continuity result exists.

## 3. Flight and HITL readiness verdict

The governing production/flight matrix requires P2 SIL acceptance before Orin
PIL and P3 native processor evidence before PX4 HITL. Current status is:

| Phase | Verified disposition |
|---|---|
| P0 — Configuration control | **BLOCKED:** experimental draft review remains open |
| P1 — Software verification | **HOST-PASS:** 682 passed, 2 skipped at the code revision; strict docs, wheel/import smoke, and CI pass |
| P2 — SIL statistical acceptance | **BLOCKED:** fresh accuracy 4/5, fused/block NEES gates fail, complete mission acceptance 0/8 |
| P3 — Orin processor-in-loop | **NOT RUN / ENTRY BLOCKED:** no native accuracy, timing, thermal, memory, or load evidence |
| P4 — PX4 HITL and physical transport | **NOT RUN / ENTRY BLOCKED:** no physical PX4 compatibility or fault-matrix evidence |
| P5 — Sensor/actuator/calibration bench | **NOT RUN / INCOMPLETE** |
| P6 — Controlled flight | **NOT RUN / NOT AUTHORIZED** |
| P7 — Qualification/certification | **NOT RUN:** only responsible independent authorities can decide |

**The candidate is not flight-ready and is not eligible to enter HITL acceptance
under the current gates.** Host CI, monotonic timestamps, and zero PSD failures
cannot substitute for failed accuracy/covariance gates or missing physical
evidence.

## 4. Required evidence before HITL entry

1. **CFG-001:** exact clean release commit, SBOM, requirement/evidence IDs, and
   independent configuration review.
2. **ALG-002:** fresh-seed accuracy and fused/block covariance consistency with
   no baseline/crosswind recovery explosion.
3. **MIS-001:** all eight complete mission gates on fresh paired seeds.
4. **P2 completion:** required SIL statistical acceptance before target timing.
5. **HW-001/P3:** read-only Orin identity followed by native accuracy, timing,
   resource, thermal, fallback, and recovery measurements under load.
6. **PX4-001/P4:** exact firmware/message/QoS manifest, then an authorized
   physical transport fault matrix with complete recording and restoration.
7. **CAL-002:** measured clock synchronization, capture/receipt timestamps,
   frame consistency, and stale/out-of-order behavior.
8. **OPS-001/OPS-002:** human-on-the-loop, operator, site, airspace, emergency,
   and restoration approvals as applicable.

The later physical HITL matrix must include boot-time timestamps, delayed,
duplicate, reordered, malformed, non-finite, and stale samples, queue overflow,
link loss, sequence gaps, recording errors, finite recovery, and watchdog timing.
Those tests are **not run** and are not authorized by this review.

## 5. Engineering disposition

The next estimator experiment should target common-mode prediction bias and
covariance inconsistency on fresh scenario/seed blocks. It should not switch to
CA-only, tune against scenario IDs, disable recovery, widen covariance to make
NEES appear healthy, or change the controller. Crosswind seed `5020002` and
baseline seed `5000000` are diagnostic hotspots, not tuning datasets.

The read-only replay and trace commands in `recovery-trace-review.md` reproduce
the underlying evidence. The evidence bundle also preserves
`decompose_recovery_hotspots.py` and `assess_hotspot_hitl_readiness.py`; from the
task workspace they can be rerun with:

```bash
python analysis/accuracy-stack/decompose_recovery_hotspots.py
python analysis/accuracy-stack/assess_hotspot_hitl_readiness.py
```

No Orin, PX4, HITL, sensor, actuator, calibration, approved-site, or flight test
was performed. This review supports continued engineering and independent V&V,
not production or flight release.
