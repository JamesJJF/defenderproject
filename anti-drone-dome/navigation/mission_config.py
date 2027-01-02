"""Mission, threat, and prior-condition adaptive configuration engine.

All selection rules consume physical mission/prior features only (threat speed or
maneuver envelope from threat intelligence library, weather wind prior, sensor
noise/dropout/latency specs, terrain/DEM availability, GNSS integrity status, and
link round-trip prior). They never read scenario_id or random seed labels.

All physical parameter blocks carry evidence.status = design-placeholder (SIL
validation on placeholder airframe parameters). HITL timing/corrob budgets for the
eight named catalog scenarios are separately ported from pnt-integrity
mission_hilt.rs as *proposed laboratory thresholds*, not flight-certified limits.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math


MISSION_CONFIG_SCHEMA = "aegis.mission-config.v1"
MISSION_TUNING_SCHEMA = "aegis.mission-tuning.v1"
TIMING_PROFILE_SCHEMA = "aegis.mission-timing-profile.v1"

MISSIONS = {"intercept", "terrain_follow", "obstacle_evade", "gnss_denied"}
GNSS_STATES = {"nominal", "degraded", "denied", "spoof_suspect"}


def _clamp(v: float, lo: float, hi: float) -> float:
    return min(max(float(v), lo), hi)


@dataclass(frozen=True)
class MissionContext:
    mission: str
    threat_class: str                 # "shahed136" | "fpv_attack" | "consumer_quad" | "unknown"
    threat_max_speed_mps: float       # threat intelligence envelope speed (not live velocity)
    evasion_capability_mps: float     # prior expected lateral maneuver amplitude
    wind_speed_mps: float             # weather forecast prior wind magnitude
    crosswind_speed_mps: float = 0.0  # prior cross-track wind component estimate
    terrain_ruggedness: float = 0.2   # prior terrain slope/roughness index [0, 1]
    radar_noise_std_m: float = 1.0
    dropout_prob: float = 0.05
    sensor_latency_s: float = 0.1
    gnss_health: str = "nominal"      # nominal | degraded | denied | spoof_suspect
    dem_available: bool = True
    time_sync_source: str = "pps_gprmc"
    link_rtt_p95_s: float = 0.02      # preflight measured link RTT prior (s)
    min_round_trip_budget_s: float = 0.03

    def validate(self) -> None:
        if self.mission not in MISSIONS:
            raise ValueError(f"unsupported mission {self.mission}")
        if self.gnss_health not in GNSS_STATES:
            raise ValueError(f"unsupported gnss_health {self.gnss_health}")
        nums = (self.threat_max_speed_mps, self.evasion_capability_mps, self.wind_speed_mps,
                self.radar_noise_std_m, self.dropout_prob, self.sensor_latency_s, self.link_rtt_p95_s)
        if any(not math.isfinite(v) or v < 0.0 for v in nums):
            raise ValueError("mission context numeric priors must be finite and non-negative")
        if not (0.0 <= self.dropout_prob <= 1.0):
            raise ValueError("dropout_prob must be in [0, 1]")


@dataclass(frozen=True)
class MissionTuning:
    """Bounded knobs of the feature-to-parameter mapping (tuned on training seeds only)."""
    base_process_noise: float = 1800.0
    agility_noise_scale: float = 0.0       # process_noise multiplier slope vs evasion prior
    base_beta: float = 4.0
    beta_agility_gain: float = 0.0         # beta slope vs evasion prior
    base_n_prime: float = 4.0
    nprime_wind_gain: float = 0.0          # n_prime slope vs wind speed (per m/s)
    nprime_agility_gain: float = 0.0       # n_prime slope vs evasion norm
    own_acc_gain: float = 1.0
    terminal_closing_gain: float = 0.65
    terminal_min_closing_base: float = 0.35
    terminal_min_closing_agility: float = 0.0   # extra min closing per (evasion_mps / 16)
    terminal_max_closing: float = 28.0
    coast_confidence: float = 0.35
    max_coast_s: float = 2.0
    terminal_law: str = "pd"             # opt-in "lead_pursuit"; incumbent PD remains default
    lead_cap_s: float = 4.0              # bounded velocity lead horizon (seconds)
    schema: str = MISSION_TUNING_SCHEMA


@dataclass(frozen=True)
class MissionConfig:
    name: str
    mission: str
    interceptor: dict
    estimator: dict
    navigation: dict
    corroboration: dict
    timing: dict
    rationale: tuple[str, ...]
    evidence: dict = field(default_factory=lambda: {
        "status": "design-placeholder",
        "source": "Feature-based mission/threat/prior rules on placeholder airframe physics",
    })
    schema: str = MISSION_CONFIG_SCHEMA

    def to_dict(self) -> dict:
        return asdict(self)


# Proposed laboratory timing/corroboration profiles for the eight named catalog scenarios.
# Values ported from pnt-integrity mission_hilt.rs (prior session work, commit 63497240).
# Sensor masks map to independence groups; these are lab acceptance targets, NOT flight-certified limits.
SCENARIO_TIMING_PROFILES: dict[str, dict] = {
    "compound-edge": {
        "min_corroboration_groups": 3, "max_evidence_age_s": 0.100, "max_round_trip_s": 0.030,
        "max_cross_sensor_skew_s": 0.002, "terrain_clearance_floor_m": 20.0,
        "required_groups": ("lidar", "imu", "camera", "terrain_map"),
    },
    "spiral-noisy": {
        "min_corroboration_groups": 3, "max_evidence_age_s": 0.075, "max_round_trip_s": 0.020,
        "max_cross_sensor_skew_s": 0.001, "terrain_clearance_floor_m": 20.0,
        "required_groups": ("lidar", "imu", "camera", "radar"),
    },
    "agile-pop-up": {
        "min_corroboration_groups": 3, "max_evidence_age_s": 0.050, "max_round_trip_s": 0.010,
        "max_cross_sensor_skew_s": 0.0005, "terrain_clearance_floor_m": 20.0,
        "required_groups": ("lidar", "imu", "camera", "radar"),
    },
    "remote-launch": {
        "min_corroboration_groups": 2, "max_evidence_age_s": 0.500, "max_round_trip_s": 0.150,
        "max_cross_sensor_skew_s": 0.010, "terrain_clearance_floor_m": 25.0,
        "required_groups": ("remote_link", "gnss", "imu", "camera"),
    },
    "degraded-track": {
        "min_corroboration_groups": 3, "max_evidence_age_s": 0.050, "max_round_trip_s": 0.020,
        "max_cross_sensor_skew_s": 0.001, "terrain_clearance_floor_m": 20.0,
        "required_groups": ("lidar", "imu", "camera", "radar"),
    },
    "crosswind-crossing": {
        "min_corroboration_groups": 3, "max_evidence_age_s": 0.100, "max_round_trip_s": 0.030,
        "max_cross_sensor_skew_s": 0.002, "terrain_clearance_floor_m": 20.0,
        "required_groups": ("wind_estimator", "lidar", "imu", "camera"),
    },
    "terrain-mask-low": {
        "min_corroboration_groups": 3, "max_evidence_age_s": 0.050, "max_round_trip_s": 0.015,
        "max_cross_sensor_skew_s": 0.0005, "terrain_clearance_floor_m": 30.0,
        "required_groups": ("lidar", "imu", "camera", "terrain_map", "radar"),
    },
    "baseline-direct": {
        "min_corroboration_groups": 2, "max_evidence_age_s": 0.250, "max_round_trip_s": 0.050,
        "max_cross_sensor_skew_s": 0.005, "terrain_clearance_floor_m": 15.0,
        "required_groups": ("gnss", "imu", "camera"),
    },
}

# User-requested output/report order:
SCENARIO_REPORT_ORDER = [
    "compound-edge", "spiral-noisy", "agile-pop-up", "remote-launch",
    "degraded-track", "crosswind-crossing", "terrain-mask-low", "baseline-direct",
]


def scenario_timing_profile(scenario_id: str) -> dict:
    if scenario_id not in SCENARIO_TIMING_PROFILES:
        raise ValueError(f"unknown catalog scenario {scenario_id}")
    out = dict(SCENARIO_TIMING_PROFILES[scenario_id])
    out["schema"] = TIMING_PROFILE_SCHEMA
    out["evidence_status"] = "design-placeholder"
    out["threshold_status"] = "proposed_lab_thresholds_not_flight_certified"
    return out


def build_mission_config(ctx: MissionContext, tuning: MissionTuning | None = None) -> MissionConfig:
    ctx.validate()
    t = tuning or MissionTuning()
    rationale: list[str] = []

    # Physical prior features (never scenario labels).
    evasion_norm = _clamp(ctx.evasion_capability_mps / 16.0, 0.0, 1.5)

    if t.terminal_law not in ("pd", "lead_pursuit"):
        raise ValueError("terminal_law must be 'pd' or 'lead_pursuit'")
    if not math.isfinite(t.lead_cap_s) or not (0.05 <= t.lead_cap_s <= 12.0):
        raise ValueError("lead_cap_s must be finite and in [0.05, 12.0] seconds")

    process_noise = _clamp(
        t.base_process_noise * (1.0 + t.agility_noise_scale * evasion_norm),
        200.0, 6000.0,
    )
    beta = _clamp(t.base_beta + t.beta_agility_gain * evasion_norm, 2.0, 7.0)
    n_prime = _clamp(
        t.base_n_prime + t.nprime_wind_gain * ctx.wind_speed_mps + t.nprime_agility_gain * evasion_norm,
        2.5, 6.0,
    )
    # Link RTT degrades achievable inner-loop responsiveness: reduce own-acc feedback if RTT exceeds budget.
    rtt_ratio = _clamp(ctx.link_rtt_p95_s / max(ctx.min_round_trip_budget_s, 1e-3), 0.2, 4.0)
    own_acc = _clamp(t.own_acc_gain / max(1.0, 0.6 * rtt_ratio), 0.4, 1.4)
    if rtt_ratio > 1.2:
        rationale.append(f"link RTT prior {ctx.link_rtt_p95_s*1000:.1f} ms exceeds budget -> attenuate inner-loop gain to {own_acc:.2f}")

    vc_min = _clamp(
        t.terminal_min_closing_base + t.terminal_min_closing_agility * evasion_norm,
        0.2, 30.0,
    )
    vc_max = max(vc_min + 1.0, t.terminal_max_closing)
    coast_conf = _clamp(t.coast_confidence, 0.1, 0.95)
    max_coast = _clamp(t.max_coast_s, 0.2, 5.0)

    interceptor = {
        "n_prime": n_prime,
        "own_acc_gain": own_acc,
        "terminal_law": t.terminal_law,
        "lead_cap_s": t.lead_cap_s,
        "terminal_closing_gain": t.terminal_closing_gain,
        "terminal_min_closing": vc_min,
        "terminal_max_closing": vc_max,
    }
    estimator = {
        "beta": beta,
        "process_noise": process_noise,
        "max_acceleration_mps2": 80.0,
        "max_coast_s": max_coast,
        "coast_confidence": coast_conf,
    }
    rationale.append(
        f"prior evasion norm={evasion_norm:.2f}, wind={ctx.wind_speed_mps:.1f} m/s -> "
        f"q_s={process_noise:.0f}, beta={beta:.2f}, N_prime={n_prime:.2f}, vc_min={vc_min:.1f} m/s"
    )

    # Navigation / terrain following / obstacle evasion parameters.
    slope_speed_penalty = _clamp(1.0 - 0.6 * ctx.terrain_ruggedness - 0.01 * ctx.wind_speed_mps, 0.35, 1.0)
    terrain_agl_floor = max(15.0, 20.0 + 20.0 * ctx.terrain_ruggedness)
    terrain_agl_target = max(terrain_agl_floor + 5.0, 35.0 if ctx.terrain_ruggedness < 0.5 else 45.0)
    lookahead_s = _clamp(1.6 + 0.4 * ctx.terrain_ruggedness + (0.4 if ctx.gnss_health == "denied" else 0.0), 1.2, 3.0)
    navigation = {
        "terrain_agl_target_m": terrain_agl_target,
        "terrain_agl_floor_m": terrain_agl_floor,
        "terrain_speed_scale": slope_speed_penalty,
        "lookahead_s": lookahead_s,
        "evade_clearance_m": max(12.0, terrain_agl_floor * 0.6),
        "evade_commit_s": 1.2,
        "lio_scan_std_m": 0.35 + 0.1 * ctx.radar_noise_std_m,
        "baro_std_m": 0.8,
        "tan_update_interval_s": 1.0 if ctx.dem_available else 1e9,
        "max_nav_pos_std_m": 18.0 if ctx.gnss_health == "denied" else 10.0,
    }

    # Corroboration policy driven by sensor quality, threat and GNSS health.
    gnss_stressed = ctx.gnss_health in ("degraded", "denied", "spoof_suspect")
    min_groups = 3 if (gnss_stressed or ctx.dropout_prob >= 0.15 or ctx.radar_noise_std_m >= 4.0) else 2
    if ctx.mission in ("gnss_denied", "obstacle_evade"):
        min_groups = max(min_groups, 3 if ctx.gnss_health in ("spoof_suspect", "denied") else 2)
    nis_prob = 0.99
    corroboration = {
        "min_groups": min_groups,
        "max_age_s": max(0.08, min(0.5, ctx.sensor_latency_s + 0.1)),
        "nis_gate_probability": nis_prob,
        "hmac_required": True,
        "lineage_disjoint_required": True,
        "gnss_allowed_in_primary_fix": ctx.gnss_health not in ("denied", "spoof_suspect"),
        "gnss_requires_integrity_gate": True,
    }

    # Timing source preference from prior research: PTP hardware > PPS+GPRMC > PTP software > NTP;
    # never mix PTP and PPS clocks blindly on Livox (PTP takes priority).
    if ctx.time_sync_source == "ptp_hardware":
        pref = ("ptp", "pps_gprmc")
    elif ctx.time_sync_source == "pps_gprmc":
        pref = ("pps_gprmc", "ptp")
    else:
        pref = ("ptp", "pps_gprmc") if ctx.gnss_health != "denied" else ("ptp", "ptp_software_holdover")
    timing = {
        "preferred_sync_order": pref,
        "max_gps_lidar_skew_s": 0.001 if ctx.mission in ("intercept", "obstacle_evade") else 0.002,
        "holdover_max_s": 5.0 if ctx.time_sync_source == "pps_gprmc" else 2.0,
        "clock_domain": "gnss_utc" if ctx.gnss_health not in ("denied", "spoof_suspect") else "ptp_tai",
        "timesync_heartbeat_hz": 10.0,
    }
    rationale.append(f"gnss_health={ctx.gnss_health} -> min_corrob_groups={min_groups}, gnss_primary_allowed={corroboration['gnss_allowed_in_primary_fix']}")
    rationale.append(f"terrain ruggedness={ctx.terrain_ruggedness:.2f} -> agl_floor={terrain_agl_floor:.1f} m, speed_scale={slope_speed_penalty:.2f}")

    name = f"{ctx.mission}:{ctx.threat_class}:{ctx.gnss_health}"
    return MissionConfig(
        name=name, mission=ctx.mission,
        interceptor=interceptor, estimator=estimator, navigation=navigation,
        corroboration=corroboration, timing=timing,
        rationale=tuple(rationale),
    )
