# Single / dual / triple / quad-square camera replay acceptance matrix

**Status:** proposed acceptance gates; **not a qualification result**
**Acceptance order:** accuracy → reaction time → time to intercept → speed → energy
**Machine-readable contract:** `camera_replay_acceptance_matrix.json`

## 1. Campaign protocol and common entry gates

Screen each candidate with **30 paired runs per scenario**, then run the frozen candidate with **73 paired fresh-seed runs per scenario** across all eight scenarios: baseline-direct, crosswind-crossing, degraded-track, agile-pop-up, remote-launch, spiral-noisy, terrain-mask-low, and compound-edge. Calibration, validation, and final holdout seeds must be disjoint. Scenario IDs and acceptance seeds cannot be used for tuning, and existing mission thresholds cannot be relaxed.

Before replay begins, every configuration must satisfy these entry gates:

- Exact source revision, dependencies, dataset hash, scenario definitions, and seed blocks are frozen.
- Intrinsics, extrinsics, rectification, synchronization, and calibration artifacts are versioned. Their status is `design-placeholder` for SIL-only review or `measured` for production evidence.
- Ground truth is isolated to scoring and cannot enter perception, tracking, guidance, or acceptance inputs.
- Timestamps are finite and monotonic, coordinate frames and units are versioned, and every drop/error is explicit.
- A complete baseline replay exists with per-frame detections, tracks, covariance, freshness, association IDs, timing, energy, and failure records.
- Perception, validation, embedded, GNC, and independent V&V reviewers are assigned before the final campaign.
- Complete episode fraction, finite-output fraction, and explicit drop-accounting fraction are all **100%**. Residual coverage is at least **95%**, and action saturation is at most **0.30**.

A `PASS` requires every gate in order. Missing evidence or confidence intervals that straddle the required effect produce `HOLD`. Any hard-gate failure, truth leakage, incomplete run, or higher-tier regression used to justify a lower-tier gain produces `FAIL`. Camera replay acceptance is only one component of production evidence; it is not flight readiness, qualification, or certification.

## 2. Configuration matrix

| Configuration | Current status | Exact entry gates | Exact exit gates |
|---|---|---|---|
| **Single** | Host implementation exists; formal acceptance **not run** | Calibrated intrinsics, extrinsics, distortion model, capture clock, and camera-to-body transform. Monocular range limitations and any depth evidence are explicit; no stereo or physical-ranging claim is inferred. | **Accuracy:** position/velocity RMSE and GOSPA no worse than the frozen single-camera baseline; residual coverage ≥95%; no false fresh tracks or truth leakage. **Reaction:** p95 capture-to-track latency no worse than baseline, deadline misses ≤1%, host/Orin separated. **TTI:** every scenario duration gate passes with no paired regression. **Speed:** vehicle limits preserved and saturation ≤0.30. **Energy:** every scenario energy gate passes and candidate p95 is no worse than baseline. |
| **Dual / stereo** | Standalone stereo prototype only; formal acceptance **not run** | Measured dual-camera intrinsics, extrinsics, baseline, rectification, and synchronization for production. Rectified pairs, disparity/depth truth, confidence masks, and representative day/IR recordings are present. | **Accuracy:** valid depth fraction ≥95%; depth p95 error ≤ `max(0.05 × range_m, measured depth calibration p95)`; track position RMSE improves ≥10% over single with paired 95% CI entirely below zero; residual coverage ≥95%. **Reaction:** p95 end-to-end latency ≤ `1.25 × single`, misses ≤1%, max fits source deadline. **TTI:** p95 no worse than single and all duration gates pass. **Speed:** saturation ≤0.30. **Energy:** p95 ≤ `1.05 × single`, all energy gates pass, and compute power is reported separately. |
| **Triple** | Not implemented and not run | Measured triple-camera calibration, synchronization, extrinsic geometry, overlap map, and cross-camera association contract. Dual acceptance is complete and the incremental triple benefit is attributable. | **Accuracy:** track position RMSE improves ≥5% over dual with paired 95% CI entirely below zero; residual coverage ≥95%; duplicate-association frames ≤0.1%. **Reaction:** p95 ≤ `1.20 × dual`, misses ≤1%, max fits source deadline. **TTI:** p95 no worse than dual and all duration gates pass. **Speed:** saturation ≤0.30. **Energy:** p95 ≤ `1.05 × dual`, all energy gates pass, and compute power is measured separately. |
| **Quad square** | Not implemented and not run | Measured four-camera square geometry, per-camera intrinsics/extrinsics, synchronization, calibration targets, and 360° overlap map. Triple acceptance is complete and the square association/fusion contract is documented. | **Accuracy:** ≥95% of azimuth sectors meet validated coverage; track position RMSE improves ≥5% over triple with paired 95% CI entirely below zero; residual coverage ≥95%; duplicate-association frames ≤0.1%. **Reaction:** p95 ≤ `1.20 × triple`, misses ≤1%, max fits source deadline. **TTI:** p95 no worse than triple and all duration gates pass. **Speed:** saturation ≤0.30. **Energy:** p95 ≤ `1.05 × triple`, all energy gates pass, and compute power is measured separately. |

## 3. Evidence required for every exit review

Each candidate must produce the same versioned artifact set: exact source and configuration hashes, seed blocks, complete per-frame records, association and freshness diagnostics, accuracy and coverage summaries, paired confidence intervals, p50/p95/p99/max latency, verified contact time, speed and saturation profiles, normalized SIL energy, and every rejected episode with a reason. Any claimed improvement requires its confidence interval to lie entirely on the beneficial side of zero. A higher-tier failure cannot be waived because a later metric improves.

The current noisy tracker replay supports the test methodology only: optimized velocity MSE is approximately **28.6% lower**, position error is similar, missed objects, false tracks, duplicate assignments, and ID switches are unchanged, and mean host replay cost rises from **161.5 to 402.8 µs**. This is not camera acceptance evidence and does not satisfy any configuration gate. [noisy_tracker_comparison](kimi-cite://text?path=C%3A%2FUsers%2FJames%20Fraley%2FOneDrive%2FDocuments%2Fkimi%2Ftasks%2F2026-12-25%2F13-55-25-0a4b47fb%2Fanalysis%2Faccuracy-stack%2Fnoisy_tracker_comparison.json&text=Host%20timing%20is%20not%20Orin%20or%20real-time%20evidence "citation")

The fresh-seed full-IMM campaign likewise remains experimental: it wins position and velocity RMSE in **3/5 scenarios**, but baseline-direct and crosswind regress and NEES consistency remains poor. No camera configuration should use that estimator as an accepted production input until the covariance and scenario blockers are closed. [full_3d_imm_covariance_holdout](kimi-cite://text?path=C%3A%2FUsers%2FJames%20Fraley%2FOneDrive%2FDocuments%2Fkimi%2Ftasks%2F2026-12-25%2F13-55-25-0a4b47fb%2Fanalysis%2Faccuracy-stack%2Ffull_3d_imm_covariance_holdout.json&text=%22promotion_to_forecasting_only%22%3A%20false "citation")

## 4. Responsible approvals

The **perception lead** owns calibration and model accuracy; the **validation lead** owns protocol, seed isolation, and statistical evidence; the **embedded lead** owns target timing and resource evidence; the **GNC lead** owns mission, speed, and energy behavior; and an **independent V&V reviewer** signs the replay result. Production or flight acceptance additionally requires the program manager, range safety officer, and applicable certification/airworthiness authority. No camera replay result can substitute for those approvals.
