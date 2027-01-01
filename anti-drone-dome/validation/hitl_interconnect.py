"""HITL interconnection and real-time corroboration sharing specification.

Schema: aegis.hitl-interconnect.v1

Grounded in:
- hardware_profiles/blue_rev3.json (BLUE Rev 3, PX4 v1.18 ARKV6X, Orin NX 16 GB PAB,
  InnoMaker U20CAM, ARKV6X IMU/baro, mode=hardware_readonly, actuation disabled)
- hardware_profiles/blue_rev3_transport.json (uXRCE-DDS localhost-only dedicated
  link, PPS_CAP_GPS_ID, SENS_GPS0_DELAY, ESTIMATOR_SENSOR_FUSION_STATUS, signing)
- Livox Mid-360 and Ouster official time-sync documentation, MAVLink TIMESYNC spec.
"""

from __future__ import annotations

from navigation.mission_config import SCENARIO_REPORT_ORDER, scenario_timing_profile

HITL_INTERCONNECT_SCHEMA = "aegis.hitl-interconnect.v1"

REFERENCES = [
    {"title": "MAVLink TIMESYNC service specification (tc1/ts1 int64 nanoseconds, RTT and offset formulas)", "url": "https://mavlink.io/en/services/timesync.html"},
    {"title": "Livox device time synchronization manual (PPS period 900-1100 ms, GPRMC timing, PTP priority over GPS, single sync mode)", "url": "https://github.com/Livox-SDK/Livox-SDK/wiki/livox-device-time-synchronization-manual"},
    {"title": "Livox Mid-360 specifications and time sync (IEEE 1588v2 UDP/IPv4 not v2.1, PTP priority)", "url": "https://livox-wiki-en.readthedocs.io/en/latest/tutorials/new_product/mid360/mid360.html"},
    {"title": "Livox common time sync tutorial (PPS+GPRMC 9600 baud, GPRMC <=900 ms after PPS, nmea_leap_seconds)", "url": "https://livox-wiki-en.readthedocs.io/en/latest/tutorials/new_product/common/time_sync.html"},
    {"title": "Ouster sensor time synchronization (IEEE 1588 PTP vs PPS+NMEA precision classes)", "url": "https://docs.ouster.com/sensor-docs/firmware/time-synchronization"},
    {"title": "MAVSDK time synchronization guide (PX4 time-since-boot vs epoch, >1e15 us heuristic, SYSTEM_TIME fields)", "url": "https://mavsdk.mavlink.io/main/en/cpp/guide/time_sync.html"},
    {"title": "Julier & Uhlmann covariance intersection (unknown cross-correlations, never naive addition)", "url": "https://dsp-book.narod.ru/HMDF/2379ch12.pdf"},
    {"title": "Mahmoudi/Kia et al. covariance intersection unknown correlations (simplex weights)", "url": "https://solmaz.eng.uci.edu/Papers/L_CSS_Mahboubeh.pdf"},
    {"title": "RAIM survey 2025 (global chi-square + local FDE, protection levels, multi-fault limits)", "url": "https://www.frontiersin.org/journals/physics/articles/10.3389/fphy.2025.1567301/full"},
    {"title": "LIO-SAM tight LiDAR-inertial odometry (IMU >=200 Hz requirement reference)", "url": "https://github.com/TixiaoShan/LIO-SAM"},
    {"title": "GNSS-denied DEM heightmap matching and particle filter terrain navigation", "url": "https://arxiv.org/html/2510.01348v1"},
    {"title": "Hemann CMU DEM-correlation ESKF terrain-aided navigation", "url": "https://www.cs.cmu.edu/~kaess/pub/Hemann16thesis_ms.pdf"},
]


def build_hitl_interconnect_spec() -> dict:
    per_scen = {sid: scenario_timing_profile(sid) for sid in SCENARIO_REPORT_ORDER}
    return {
        "schema": HITL_INTERCONNECT_SCHEMA,
        "title": "BLUE Rev 3 + GNSS/LiDAR HITL interconnections, corroboration sharing, and timing optimization",
        "evidence": {
            "status": "design-placeholder",
            "note": "Interconnection map, proposed lab timing budgets, and parameter recommendations are engineering specifications, not hardware measurements or flight certifications. Measured values from SITL and software loopback are labelled separately in campaign artifacts.",
        },
        "safety_invariants": {
            "blue_rev3_mode": "hardware_readonly",
            "actuation_enabled": False,
            "physical_execution_allowed": False,
            "offboard_commands_enabled": False,
            "hardware_actuation_authorized": False,
            "human_on_the_loop_commit_required": True,
            "autonomous_weapon_release": False,
            "props_removed_ack_required_before_powered_bench": True,
            "key_change_requires_disarm": True,
            "setup_signing_never_forwarded": True,
            "separate_reviewed_flight_profile_required_for_any_offboard_flight": True,
        },
        "physical_interfaces": [
            {
                "link_id": "px4_arkv6x_to_orin_dds",
                "endpoints": ["ARKV6X PX4 v1.18", "ARK Jetson PAB (Orin NX 16 GB)"],
                "transport": "Dedicated point-to-point Ethernet 100BASE-TX/1000BASE-T, static private IPs, no shared Wi-Fi bridging",
                "protocols": ["uXRCE-DDS (Micro-XRCE-DDS Agent on Jetson localhost endpoint configured per transport manifest)", "ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST / dedicated interface only", "MAVLink over UDP fallback"],
                "params_px4_v18": ["UXRCE_DDS_CFG on dedicated Ethernet interface", "uxrce_dds_ptcfg=localhost per transport manifest", "ESTIMATOR_SENSOR_FUSION_STATUS monitored"],
                "expected_topics": ["SensorCombined (IMU >=200 Hz target)", "EstimatorLocalPosition", "EstimatorGlobalPosition", "EstimatorSensorBias", "TimesyncStatus"],
                "status": "design-placeholder_target_px4_v18",
            },
            {
                "link_id": "mavlink_offboard_udp",
                "endpoints": ["ARKV6X PX4 v1.18 MAVLink instance", "Companion offboard host"],
                "transport": "UDP on dedicated link (blue_rev3.json endpoint udpin:0.0.0.0:14560; offboard setpoints currently disabled)",
                "rates_hz": {"HEARTBEAT": 1, "HIGHRES_IMU": 100, "LOCAL_POSITION_NED": 50, "ATTITUDE": 50, "SYSTEM_TIME": 10, "TIMESYNC": 10},
                "timesync_wire_rule": "TIMESYNC tc1 and ts1 are int64 NANOSECONDS: request tc1=0, ts1=t1_local_ns; reply mirrors ts1 and sets tc1; RTT=t4_local_ns - ts1; offset_local_minus_peer=(ts1 + RTT/2) - tc1. Filter outliers before discipline.",
                "accuracy_caveat": "MAVLink TIMESYNC over UDP achieves ms-level offset accuracy under loopback/low jitter; microsecond cross-sensor sync requires IEEE 1588 PTP with PHC hardware timestamping or GNSS PPS capture.",
            },
            {
                "link_id": "gnss_to_px4_uart_pps",
                "endpoints": ["GNSS receiver (u-blox class with PPS output)", "ARKV6X GPS1 UART + PPS capture pin"],
                "transport": "3.3 V TTL UART (UBX + NMEA, 115200 baud recommended for multi-GNSS 10 Hz) + dedicated PPS wire to MCU capture input",
                "electrical_safety": "NEVER connect RS-232 (+/-12 V) directly to ARKV6X or Livox UART pins; verify 3.3 V TTL logic level and common ground. Keep PPS lead short and away from motor/ESC PWM wiring.",
                "params_px4_v18": ["PPS_CAP_GPS_ID set to matching GNSS receiver instance", "SENS_GPS0_DELAY per-receiver delay compensation (replaces legacy EKF2_GPS_DELAY)", "EKF2_SENS_EN fusion source enablement per transport manifest (operator-controlled)"],
            },
            {
                "link_id": "lidar_time_sync_primary_ptp",
                "endpoints": ["PTP grandmaster (GNSS-disciplined NIC PHC on Orin NX via linuxptp ptp4l, or standalone GNSS grandmaster)", "Livox Mid-360 (Ethernet RJ45 / aviation connector breakout)"],
                "transport": "100BASE-TX Ethernet UDP/IPv4 IEEE 1588v2 (Mid-360 supports IEEE 1588v2, NOT 1588v2.1)",
                "rules": [
                    "SINGLE grandmaster only: Livox firmware prioritizes PTP over GPS/PPS once PTP sync arrives; never run two competing grandmasters and never mix PTPv2 and gPTP domains on the same sensor.",
                    "Use ptp4l + phc2sys on Jetson with hardware PHC timestamping; verify PTP offset <200 us before enabling timestamp_type=1 in Livox config.",
                    "Set nmea_leap_seconds consistent with reference timescale (0 for Unix/UTC-relative timestamps; 18/19 only for raw TAI seconds per Livox SDK convention).",
                ],
                "status": "proposed_primary_for_hitl_bench",
            },
            {
                "link_id": "lidar_time_sync_fallback_pps_gprmc",
                "endpoints": ["GNSS receiver PPS + GPRMC NMEA output", "Livox Mid-360 sync port (PPS + UART RX)"],
                "transport": "PPS pulse (period 900-1100 ms, pulse width >=1 ms, rising edge UTC second) + GPRMC at 9600 baud arriving ~70 ms after PPS and always within 900 ms",
                "rules": [
                    "timestamp_type=3 (GPS/PPS) in Livox config ONLY when PTP is disconnected/disabled (PTP would override).",
                    "Verify 3.3 V TTL levels on Livox sync UART; use a level shifter for 5 V sources and never feed RS-232 voltage levels.",
                    "PPS+GPRMC gives ms-level absolute alignment (sufficient for ~1-5 ms budgets, marginal for 0.5 ms agile-pop-up lab budget); use PTP for <=0.5 ms cross-sensor skew budgets.",
                ],
                "status": "proposed_fallback_ms_class",
            },
            {
                "link_id": "existing_blue_rev3_sensors",
                "endpoints": ["InnoMaker U20CAM", "ARKV6X IMU + barometer", "Altimeter + DEM registration"],
                "transport": "USB-UVC (camera), MAVLink/DDS (IMU/baro), reviewed-evidence registration for altimeter/DEM",
                "calibration_required": True,
                "lidar_profile_note": "blue_rev3.json does NOT list a LiDAR sensor today; adding Livox LiDAR to the physical profile requires a separately reviewed profile version with its own evidence.status and calibration hash.",
            },
        ],
        "corroboration_best_techniques": [
            {"technique": "Independence-group quorum with disjoint upstream lineage", "implementation": "sensors/corroboration.py EvidenceRecord.independence_group + upstream_sources", "why": "Derived estimates sharing the same IMU/camera upstream cannot masquerade as independent sensors; overlapping upstream_sources are suppressed from quorum credit and insufficient_groups fails closed."},
            {"technique": "HMAC-SHA-256 authenticity + strictly increasing (session_epoch, sequence) anti-replay", "implementation": "EvidenceRecord.sign(key), hmac.compare_digest verify, fail-closed sequence state", "why": "Spoofed/replayed sensor frames rejected before fusion; rejected records never advance sequence counters; complements MAVLink v2 message signing (blue_rev3_transport.json)."},
            {"technique": "Mahalanobis NIS chi-square consistency gating + RAIM-style FDE latch/recovery", "implementation": "sensors/corroboration.py nis_gate=11.3449 (df=3, p=0.99); sensors/integrity.py IntegrityGate", "why": "Outlier/biased measurements cannot corrupt consensus. Innovation reference covariance is bounded (16-36 m^2 in nav twin) so repeated rejects cannot inflate S until a slow GNSS spoof ramp becomes accepted (measured defect fixed in this work)."},
            {"technique": "Covariance Intersection (CI) fusion for unknown cross-correlations", "implementation": "covariance_intersect (golden-section omega), ci_group_weights (simplex weights K>=3)", "why": "Avoids double-counting shared priors/noise that causes filter overconfidence; CI stays consistent without cross-covariance knowledge."},
            {"technique": "Evidence-status non-promotion", "implementation": "Corroborator output evidence.status = design-placeholder if any constituent is design-placeholder", "why": "Prevents placeholder parameters from silently becoming measured truth in downstream contracts."},
            {"technique": "Query-time freshness expiry and cross-sensor skew deskewing", "implementation": "corroborate(now_s) query-time expiry; GnssLidarTimeSync deskew_points_to_reference + rotation_z", "why": "Cached stale tracks/maps cannot satisfy quorum after max_age_s; point clouds are motion-compensated to common reference time to meet scenario skew budgets."},
            {"technique": "Latest-value dissemination coalescing by data class", "implementation": "dissemination_decision(data_class, ...) -> send_now | coalesce | suppress | invalid", "why": "Prevents bulk map/video/track bursts from delaying safety-critical navigation packets; measured loopback benchmark reduced simulated-link probe loss 9.0%->0.0% and median RTT 229 ms->0.7 ms."},
            {"technique": "Prioritized QoS and bounded queues on transport", "implementation": "Priority order safety_critical > track_state > map_delta > video; drop-oldest on bulk queues, never block IMU/LiDAR threads on video I/O", "why": "Bounds worst-case round-trip latency under load (head-of-line blocking is the dominant avoidable RTT failure)."},
            {"technique": "Human-on-the-loop engagement authorization", "implementation": "Ground C2 commit -> authorized engagement token; corroboration never self-authorizes target selection/release", "why": "Project hard constraint (AGENTS.md): no autonomous weapon release or target selection."},
        ],
        "gnss_denied_and_navigation_improvements": {
            "stack_summary": {
                "estimator": "9-state (per-axis [p, v, b_accel]) inertial filter (navigation/inertial_filter.py) with exact variable-dt F and bias random-walk process noise",
                "lidar_velocity_aiding": "LIO scan velocity updates with clock-offset motion compensation (v_at_eff evaluated at deskewed LiDAR timestamp)",
                "terrain_aided_navigation": "DEM relative heightmap correlation (9-point local pattern, contrast check + NIS gate, sigma_tan 6-25 m) when GNSS denied/degraded/spoof-suspect",
                "altitude_aiding": "Barometer 20 Hz + nadir AGL LiDAR consistency-gated updates over prior DEM + floor/slope feedforward",
                "gnss_spoof_protection": "IntegrityGate chi-square NIS with bounded innovation covariance + latch/recovery hysteresis; spoof_suspect mode raises corroboration and navigation caution",
            },
            "singers_intercept_tracking": {
                "estimator": "SingerTrackEstimator (ml/singer_track_estimator.py) exact variable-dt Singer correlated acceleration model, beta=4, process_noise base 1800 scaled by threat agility prior (agility_noise_scale=1.0 selected on training seeds)",
                "coast_on_dropout": "Track coast allowed up to max_coast_s=2.0 s with reduced coast_confidence=0.35 rather than freezing stale position or dropping immediately",
                "guidance": "Adaptive APN/PD with own-acceleration compensation (own_acc_gain=1.0), terminal closing gain and speed bounds; mission/threat priors select parameters via build_mission_config (never scenario_id labels).",
            },
        },
        "round_trip_budget_model": {
            "status": "proposed_lab_budget_not_flight_certified",
            "budget_stages_s": {
                "sensor_capture_and_packetization": 0.0025,
                "link_queue_and_serialization_coalesced": 0.0020,
                "corroboration_and_fusion_compute_orin_target": 0.0020,
                "guidance_and_control_compute": 0.0010,
                "autopilot_actuator_response_share": 0.0025,
            },
            "note": "Stage budgets are proposed targets for a 10 ms agile-pop-up class budget and must be measured on Orin NX under load. Desktop Python HMAC sign ~84 us / verify ~63 us and SITL TIMESYNC loopback p95 ~0.6 ms are host measurements only, not Orin NX measurements.",
        },
        "per_scenario_timing_profiles": per_scen,
        "validation_sequence_next_steps": [
            "1. Props-off bench: verify 3.3 V TTL levels, common ground, PPS capture on ARKV6X, and Livox Ethernet link; record props_removed_ack.",
            "2. Run linuxptp ptp4l/phc2sys (or PPS+GPRMC fallback) and verify Livox timestamp_type, PTP priority state, and cross-sensor skew <= scenario budget with physical oscilloscope/PTP logs.",
            "3. Capture physical GNSS UBX/NMEA + PPS calibration, ARKV6X IMU Allan variance and accel/gyro scale-misalignment calibration, barometer bias, U20CAM pinhole intrinsics/extrinsics, and altimeter/DEM registration error. Compute SHA-256 calibration hashes.",
            "4. Measure physical link RTT p50/p95/p99 and packet loss with corroboration HMAC + coalescing ON vs OFF on dedicated Ethernet and telemetry radio (non-loopback).",
            "5. Execute props-off HITL closed-loop bench replay per documentation/validation/orin-sm87-hitl-acceptance.md runbook (manifest.json, environment.json, calibration.json, raw/, metrics.json, result.json, defects.json) including PX4 v1.18 signing and ESTIMATOR_SENSOR_FUSION_STATUS checks, and measure Orin NX power/thermal under sustained load.",
            "6. Only after all measured gates pass and a separate reviewed flight-approved profile is created (leaving blue_rev3.json hardware_readonly untouched), propose human-supervised range testing.",
        ],
        "references": REFERENCES,
    }


def render_hitl_markdown(spec: dict) -> str:
    lines = [
        "# HITL Interconnections, Real-Time Corroboration & Timing Plan",
        "",
        f"Schema: `{spec['schema']}` — **evidence.status: `{spec['evidence']['status']}`** (proposed engineering specification; not hardware measurements or certification).",
        "",
        "## Non-negotiable safety state today",
        "",
        "- `blue_rev3.json` stays `hardware_readonly` with `actuation_enabled=false`, `offboard_commands_enabled=false`, `physical_execution_allowed=false`.",
        "- `hardware_actuation_authorized` is **always `False`** from readiness tooling; human-on-the-loop commit is required for any engagement.",
        "- Physical GNSS/LiDAR/PPS hardware is **not connected** to this machine (no active serial peripherals; COM3/COM4 are stale PnP records).",
        "",
        "## Physical interfaces and wiring map",
        "",
        "| Link ID | Endpoints | Transport / wiring | Key rules |",
        "|---|---|---|---|",
    ]
    for it in spec["physical_interfaces"]:
        rules = it.get("rules", [it.get("accuracy_caveat", it.get("electrical_safety", it.get("lidar_profile_note", "")))])
        if isinstance(rules, str):
            rules = [rules]
        lines.append(f"| `{it['link_id']}` | {' ↔ '.join(it['endpoints'])} | {it['transport']} | {' '.join(rules)} |")

    lines += [
        "",
        "## Corroboration best techniques for real-time sharing",
        "",
        "| Technique | Implementation | Why it matters |",
        "|---|---|---|",
    ]
    for t in spec["corroboration_best_techniques"]:
        lines.append(f"| {t['technique']} | `{t['implementation']}` | {t['why']} |")

    lines += [
        "",
        "## Per-scenario proposed lab timing budgets (order requested)",
        "",
        "| Scenario | Min groups | Max evidence age (s) | Max RTT (ms) | Max cross-sensor skew (ms) | Terrain floor (m) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for sid, p in spec["per_scenario_timing_profiles"].items():
        lines.append(f"| `{sid}` | {p['min_corroboration_groups']} | {p['max_evidence_age_s']:.3f} | {p['max_round_trip_s']*1000:.1f} | {p['max_cross_sensor_skew_s']*1000:.2f} | {p['terrain_clearance_floor_m']:.0f} |")

    lines += ["", "## Round-trip budget stages (proposed, unmeasured on Orin NX)", ""]
    for k, v in spec["round_trip_budget_model"]["budget_stages_s"].items():
        lines.append(f"- `{k}`: {v*1000:.2f} ms")
    lines += ["", spec["round_trip_budget_model"]["note"], "", "## Next steps to close HITL readiness", ""]
    for s in spec["validation_sequence_next_steps"]:
        lines.append(f"{s}")
    lines += ["", "## References", ""]
    for r in spec["references"]:
        lines.append(f"- [{r['title']}]({r['url']})")
    lines.append("")
    return "\n".join(lines)
