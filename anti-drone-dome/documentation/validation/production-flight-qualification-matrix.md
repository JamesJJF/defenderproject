# BLUE production and flight-qualification matrix

**Status:** formal readiness plan; **not production approval, flight authorization, qualification, or certification**
**Baseline:** `d1222c4f3023682e6c3acd59ea411826bdf53981` plus the experimental accuracy/forecast stack
**Acceptance order:** accuracy → reaction time → time to intercept → speed → energy
**Merge disposition:** no production merge is supported by current evidence

## 1. Governing rules and evidence levels

The qualification process must be requirements-led, independently reviewed, and traceable to raw evidence. A test is never promoted from one evidence level to another merely because it passed in an easier environment. `HOST-PASS` means only that a software or simulation check passed. `SIL-PASS` applies only to the tested synthetic scenario and seed set. `PIL-PASS` requires measured target-processor behavior. `HITL-PASS` requires real flight-controller firmware and physical transport. `BENCH-PASS` requires measured sensors, actuators, calibration, power, and environmental conditions. `FLIGHT-PASS` requires an authorized controlled flight and complete logs. `QUALIFIED` or `CERTIFIED` requires the responsible independent authority’s written determination.

Every requirement uses the same exit logic: accuracy and validity are assessed before reaction time, verified time to intercept, speed, and energy. A lower-tier improvement cannot compensate for a higher-tier regression. Thresholds cannot be relaxed to manufacture a pass. Ground truth is scoring-only, scenario/seed blocks are disjoint, rejected variants remain documented, and every required raw artifact is immutable and hash-linked to its exact source and configuration.

## 2. Phase entry and exit gates

| Phase | Entry requirements | Exit requirements | Current disposition |
|---|---|---|---|
| **P0 — Configuration control** | Candidate source, requirements, and review owners identified | Exact clean commit; dependency/SBOM lock; reproducible build; source review; generated HTML/build output excluded; no contaminated replay imports; requirement/evidence IDs assigned | **BLOCKED:** prototype remains uncommitted and experimental |
| **P1 — Software verification** | P0 complete; locked test environment; independent test plan | Full unit/integration suite passes; Python/JavaScript syntax checks pass; strict docs and wheel import smoke pass; no unsafe calls or scope violations; defects have owners and dispositions | **HOST-PASS only:** 644 tests + 2 skips, strict docs, wheel and import smoke, 42 JS files checked |
| **P2 — SIL statistical acceptance** | P1 complete; frozen scenario/seed blocks; raw baseline and candidate replays | Every required scenario passes all mission gates with fresh paired holdouts; estimator/covariance consistency, forecast agreement, conformal coverage, terminal speed, duration, energy, and reaction requirements pass with no rejected variant reintroduction | **BLOCKED:** 0/8 complete mission gates; only scoped baseline-direct passes |
| **P3 — Orin processor-in-loop** | P2 complete; exact Orin/BSP/CUDA/TensorRT identity; read-only preflight reviewed; deadline contract approved | Native accuracy replay passes; p50/p95/p99/max stage and end-to-end timing fit approved deadlines under compute, memory, network, and thermal load; fallback and recovery are measured; no hidden overruns | **NOT RUN:** only host timing exists |
| **P4 — PX4 HITL and transport** | P3 complete; authorized bench; exact firmware/messages/QoS; restoration procedure | Real firmware and physical transport pass boot-time, delayed, duplicate, reordered, malformed, non-finite, stale, overflow, link-loss, sequence-gap, and recovery tests; complete recording and watchdog evidence | **NOT RUN:** host transport contracts only; no physical PX4 compatibility result |
| **P5 — Sensor, actuator, and calibration bench** | P4 complete; calibrated instruments; sensor configurations and environmental matrix approved | Required camera/IMU/barometer/altimeter/DEM/geodetic/time-sync evidence is measured; sensor and actuator models validated; electrical energy, thermal, vibration, EMC, and environmental behavior accepted | **NOT RUN / INCOMPLETE:** calibration and physical measurements are absent |
| **P6 — Controlled flight acceptance** | P5 complete; approved site and airspace; range safety and emergency procedures; operator and human-on-the-loop commit; airworthy vehicle | Incremental envelope expansion passes without unreviewed anomaly; accuracy, reaction, interception geometry, speed, and energy gates pass; complete flight logs and defect review | **NOT RUN:** no authorized flight evidence |
| **P7 — Qualification and certification** | P1–P6 evidence complete; independent V&V and safety case approved; defects closed | Responsible authority issues written production/flight qualification and any applicable certification; production configuration and continuing airworthiness controls are established | **NOT RUN:** no self-certification is possible |

## 3. Requirements, objective evidence, approvers, and remaining tests

| ID | Requirement and objective evidence | Responsible approver(s) | Remaining test/evidence | Current status |
|---|---|---|---|---|
| CFG-001 | Exact source, dependency, scenario, dataset, and seed identity with clean configuration | Software lead, configuration manager | Clean reviewed commit; SBOM; generated artifacts excluded; replay import checks | **BLOCKED** |
| SW-001 | Complete software regression suite and package integrity | Software lead, independent V&V | Preserve 644 + 2 skips, strict docs, wheel/import smoke, and CI on exact release commit | **HOST-PASS** |
| SW-002 | Whole-tree static and scope quality | Software lead, independent reviewer | Resolve/triage 215 review points by measured risk; keep unsafe/scope errors at zero | **HOST-PASS with open review work** |
| ALG-001 | Tracker accuracy and association integrity | Perception lead, validation lead | Noisy multi-object, transport, dropout, and target replay; target reaction-time acceptance | **HOLD:** velocity MSE improves ~28.6%; host cost rises ~2.49× |
| ALG-002 | Full-IMM pointwise and covariance consistency | GNC/estimation lead, independent V&V | All scenarios must meet RMSE and NEES requirements; no baseline-direct/crosswind regression or recovery explosion | **BLOCKED:** 3/5 RMSE wins; NEES poor |
| ALG-003 | Forecast agreement and common-mode validity | GNC lead, validation lead | Reduce 0.57% false-feasible and 26.03% disagreement without increasing false-infeasible outcomes; fresh-seed proof | **BLOCKED** |
| ALG-004 | Conformal coverage and interval usefulness | Validation lead, independent statistician | All scenario/horizon groups meet 95% with useful widths and no false-feasible increase | **BLOCKED:** adaptive 6/8 groups, mean 95.12% |
| ALG-005 | Reachability model validity | GNC lead, independent V&V | Replace rejected two-phase model; validate capture labels and uncertainty on fresh futures | **BLOCKED:** 470/910 false-feasible; no gate allowed |
| ALG-006 | Terminal controller accuracy, speed, and fallback | GNC lead, embedded lead | Explain/reduce 140 terminal-speed fallbacks; complete paired closed-loop shadow mission only after forecast acceptance | **BLOCKED** |
| MIS-001 | Complete eight-scenario mission acceptance | GNC lead, mission validation lead | All eight scenarios pass interception confidence, duration, energy, and action gates on fresh paired seeds | **BLOCKED:** 0/8 |
| MIS-002 | Baseline-direct statistical gate | Mission validation lead | Retain 73/73 evidence and validate subsequent candidates on fresh seeds because Wilson margin is ~0.000008 | **SIL-PASS, scoped only** |
| PERF-001 | Reaction-time and fallback-latency contract | Embedded lead, GNC lead | Approve deadline; measure capture-to-command and maneuver-to-correction p50/p95/p99/max on Orin and PX4 | **BLOCKED:** host-only timing |
| PERF-002 | Time-to-intercept limits | Mission validation lead | All scenario duration limits pass on final holdout | **BLOCKED:** only crosswind passes currently |
| PERF-003 | Speed and saturation envelope | GNC lead, flight-controls lead | Preserve all action-saturation gates and measured vehicle envelope on target/flight | **SIL-PASS only** |
| PERF-004 | Energy limits and evidence pedigree | GNC lead, power/validation leads | All scenario energy limits pass; separately identify normalized SIL energy and measured electrical power | **BLOCKED:** only baseline-direct passes |
| CAM-001 | Single-camera replay acceptance | Perception lead, validation lead | Execute exact single-camera entry/exit matrix | **NOT RUN** |
| CAM-002 | Dual/stereo replay acceptance | Perception lead, validation lead | Measured dual calibration and depth evidence; ≥10% RMSE improvement with CI below zero; timing/energy gates | **NOT RUN:** standalone prototype only |
| CAM-003 | Triple-camera replay acceptance | Perception lead, validation lead | Implement and calibrate triple configuration; ≥5% improvement over dual; duplicate and timing gates | **NOT IMPLEMENTED / NOT RUN** |
| CAM-004 | Quad-square replay acceptance | Perception lead, validation lead | Implement and calibrate square; ≥95% azimuth coverage and ≥5% improvement over triple | **NOT IMPLEMENTED / NOT RUN** |
| HW-001 | Orin identity, preflight, and native provenance | Embedded lead, configuration manager | Run read-only Orin preflight; verify exact board/BSP/CUDA/TensorRT/power/clock/thermal/chrony records | **NOT RUN** |
| HW-002 | Orin deterministic execution and resource behavior | Embedded lead, independent timing reviewer | Native p50/p95/p99/max timing under load, thermals, memory pressure, deadline and recovery tests | **NOT RUN** |
| PX4-001 | Transport schema, timestamps, QoS, queues, and recording integrity | Avionics lead, independent V&V | Preserve host contracts; validate exact PX4 v1.18 messages, spec-compliant signing, SPDX 2.3 SBOM, fusion masks, and localhost-only topology | **HOST-PASS only** |
| PX4-002 | Physical PX4/HITL and fault recovery | Avionics lead, range safety, independent V&V | Authorized hash-gated `px4bench`, physical HITL with full fault matrix and restoration evidence; unexpected SKIP is not a pass | **NOT RUN** |
| CAL-001 | Sensor and actuator calibration | Calibration lead, perception and flight-controls leads | Measured camera, IMU, barometer, altimeter, DEM, geodetic, actuator, and power calibration | **INCOMPLETE** |
| CAL-002 | Time synchronization and frame consistency | Calibration lead, embedded lead | Measured chrony/time sync, capture/receipt timestamps, frame transforms, stale/out-of-order tests | **INCOMPLETE** |
| OPS-001 | Human-on-the-loop commit and authorized target set | Program manager, operator, range safety | Approved operating procedure, target authorization, no autonomous target selection, logs and training | **HOLD:** design constraint exists; operational approval absent |
| OPS-002 | Approved site, airspace, and emergency procedures | Range safety officer, program manager | Site/airspace authorization, geofence, emergency stop, RC override, communications and recovery plan | **NOT RUN** |
| FLT-001 | Controlled flight acceptance | Flight-test lead, range safety, independent V&V | Incremental authorized flights with complete logs and anomaly closure | **NOT RUN** |
| CERT-001 | Production and flight qualification | Program manager, system owner, independent V&V, certification authority | Complete requirements, safety case, defects, evidence, and written approvals | **NOT RUN** |
| CERT-002 | Applicable regulatory/airworthiness certification | Accountable organization and external authority | Authority-specific compliance review and written certification; no agent-issued claim | **NOT RUN** |

## 4. Approver roles and independence

| Role | Accountability |
|---|---|
| **Program manager** | Owns release decision, resources, schedule, formal approvals, and prohibition on premature production claims |
| **System owner / chief engineer** | Owns requirements, architecture, technical margins, safety case, and configuration acceptance |
| **Software lead** | Owns source quality, build, dependencies, regression suite, and code-level defect correction |
| **Perception / estimation lead** | Owns sensors, tracking, covariance, calibration, camera configurations, and prediction models |
| **GNC lead** | Owns guidance, reachability, terminal controller, interception geometry, speed, and mission energy |
| **Embedded / avionics lead** | Owns Orin, PX4, timing, transport, queues, watchdogs, and target resource evidence |
| **Validation lead / statistician** | Owns scenario/seed isolation, experiment design, confidence intervals, coverage, and raw result integrity |
| **Calibration lead** | Owns measured sensor, actuator, time-sync, frame, power, and environmental calibration |
| **Range safety officer / flight-test lead** | Owns site, airspace, emergency procedures, flight authorization, and controlled test conduct |
| **Operator** | Maintains human-on-the-loop commit and authorized target set; no autonomous weapon release |
| **Independent V&V reviewer** | Challenges requirements, evidence, independence of evaluation, negative results, and residual risk |
| **Certification / airworthiness authority** | Sole authority for any formal qualification or certification determination |

A person may hold multiple roles only if the program’s independence rules permit it. The validation lead and independent V&V reviewer must be able to reject a candidate without program-management override. Every approval must identify the exact requirement, evidence revision, approver, date, and unresolved limitations.

## 5. Current blockers in measured priority order

1. **Covariance and forecast validity:** full IMM has 3/5 RMSE wins but poor NEES; agreement has 0.57% false-feasible and 26.03% disagreement; conformal passes only 6/8 groups.
2. **Complete mission acceptance:** 0/8 complete scenario gates; only baseline-direct passes its scoped 73-seed extension with an extremely small Wilson margin.
3. **Terminal behavior:** two-phase reachability is rejected for 470/910 false-feasible outcomes; terminal QP retains 140 speed fallbacks and has no closed-loop mission result.
4. **Reaction time and energy:** full IMM and optimized tracker cost more host time; most scenario duration and energy limits remain open.
5. **Camera evidence:** single acceptance is not run, dual is only a prototype, and triple/quad are not implemented.
6. **Physical readiness:** Orin, PX4/HITL, calibration, approved site, sensor, actuator, electrical power, environmental, and flight evidence are absent.
7. **Formal approval:** independent V&V, safety case, range approval, and external certification have not been completed.

The current package is suitable for continued engineering and independent review, not for production or flight release. The next valid action is to close the covariance and forecast-validity blockers, then execute the SIL acceptance gates before any Orin, HITL, or flight campaign.

The latest measured recovery-hotspot and continuity addendum is
`recovery-hotspot-hitl-review.md`. It confirms **FLIGHT-NOT-READY** and
**HITL-ENTRY-BLOCKED** on the fresh `5000000` seed block; it does not alter any
requirement or approval in this matrix.
