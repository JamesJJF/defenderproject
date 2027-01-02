"""Feature-driven mission-adaptive intercept controller (no scenario-id branching)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from guidance.intercept import PurePursuitGuidance
from guidance.setpoint import ned_to_enu
from navigation.mission_config import MissionConfig, MissionContext, build_mission_config
from scenarios import INTRUDER_TYPES


def context_from_scenario_priors(scenario, mission: str = "intercept", gnss_health: str = "nominal") -> MissionContext:
    """Build mission context from mission-briefing priors on scenario and threat library.

    Reads only briefing-level fields: weather wind vector, expected sensor noise,
    dropout probability and latency model parameters, expected evasion envelope,
    and public threat-class maximum speed from INTRUDER_TYPES. Never reads seed,
    scenario_id, or live target position/velocity.
    """
    intruder = INTRUDER_TYPES.get(scenario.intruder_type, {})
    threat_speed = float(intruder.get("max_speed", 25.0))
    wind_vec = np.asarray(scenario.wind_mps, dtype=float)
    wind_speed = float(np.linalg.norm(wind_vec[:2]))
    crosswind_est = abs(float(wind_vec[0])) * 0.7
    terrain_rough = _roughness_from_profile(scenario.profile)
    return MissionContext(
        mission=mission,
        threat_class=str(scenario.intruder_type),
        threat_max_speed_mps=threat_speed,
        evasion_capability_mps=float(scenario.evasion_mps),
        wind_speed_mps=wind_speed,
        crosswind_speed_mps=crosswind_est,
        terrain_ruggedness=terrain_rough,
        radar_noise_std_m=float(scenario.radar_noise_std_m),
        dropout_prob=float(scenario.sensor_dropout_probability),
        sensor_latency_s=float(scenario.sensor_latency_s),
        gnss_health=gnss_health,
        dem_available=True,
        time_sync_source="pps_gprmc",
        link_rtt_p95_s=0.02,
        min_round_trip_budget_s=0.05,
    )


def _roughness_from_profile(profile: str) -> float:
    # Mission terrain category prior from route profile type (nap-earth hugs terrain).
    return {
        "nap_earth": 0.85, "pop_up": 0.55, "spiral": 0.45, "crossing": 0.3, "offset": 0.25, "direct": 0.15,
    }.get(str(profile), 0.3)


class AdaptiveInterceptController:
    """Selects guidance/estimation parameters from mission+threat+condition priors.

    Note: estimation parameters belong to the environment's track filter, so
    callers pass ``env_kwargs`` (with ``singer_estimator_params``) to
    ``run_episode(..., env_kwargs=...)`` via ``env_kwargs_for_config(cfg)`` and use
    this controller with the same cfg so estimator and guidance stay matched.
    """

    def __init__(self, cfg: MissionConfig):
        self.cfg = cfg
        est = cfg.estimator
        self.max_coast_s = float(est["max_coast_s"])
        self.coast_confidence = float(est["coast_confidence"])
        g = cfg.interceptor
        self.guidance = PurePursuitGuidance(
            N_prime=float(g["n_prime"]),
            adaptive=True,
            terminal_law=str(g["terminal_law"]),
            lead_cap_s=float(g.get("lead_cap_s", 4.0)),
            own_acc_gain=float(g["own_acc_gain"]),
            terminal_closing_gain=float(g["terminal_closing_gain"]),
            terminal_min_closing=float(g["terminal_min_closing"]),
            terminal_max_closing=float(g["terminal_max_closing"]),
        )
        self.residual_apn = False
        self.observation_version = "v2"

    def predict(self, observation, env):
        state = env.controller_state()
        track = dict(state["track"])
        fresh = bool(track.get("detected"))
        age = track.get("track_age_s")
        has_track = age is not None
        if fresh:
            track["coasting"] = False
        else:
            coast_ok = bool(has_track and float(age) < self.max_coast_s)
            track["coasting"] = coast_ok
            if coast_ok:
                track["confidence"] = self.coast_confidence
                track["track_confidence"] = self.coast_confidence
            else:
                track["confidence"] = 0.0
                track["track_confidence"] = 0.0
        sp = self.guidance.compute_guidance(state["interceptor"], track)
        if sp.accel is None:
            return np.zeros(3, dtype=np.float32)
        accel = np.asarray(ned_to_enu(sp.accel), dtype=np.float32)
        return np.clip(accel / np.asarray([90.0, 90.0, 60.0], dtype=np.float32), -1.0, 1.0)


def context_from_fixed_scenario(scenario, tuning: MissionTuning, *, min_round_trip_budget_s: float = 0.05) -> MissionConfig:
    ctx = context_from_scenario_priors(scenario, "intercept")
    ctx = replace(ctx, min_round_trip_budget_s=float(min_round_trip_budget_s))
    return build_mission_config(ctx, tuning)


def env_kwargs_for_config(cfg: MissionConfig) -> dict:
    est = cfg.estimator
    return {
        "singer_estimator_params": {
            "beta": float(est["beta"]),
            "process_noise": float(est["process_noise"]),
            "max_acceleration_mps2": float(est["max_acceleration_mps2"]),
        }
    }
