"""Offline adapter connecting the standalone early selector to PD and ZEM."""

import numpy as np

from guidance.intercept import PurePursuitGuidance
from guidance.setpoint import ned_to_enu
from prototypes.crosswind_selector import EarlyCrosswindSelector, SelectorConfig


class EarlySelectorController:
    """Evaluate the early selector without changing production guidance laws."""

    def __init__(self, config=SelectorConfig()):
        self.selector = EarlyCrosswindSelector(config)
        self.pd_guidance = PurePursuitGuidance(terminal_law="pd")
        self.zem_guidance = PurePursuitGuidance(terminal_law="zem")
        self.last_selection = None

    def predict(self, observation, env):
        raw_state = env.controller_state()
        interceptor = dict(raw_state["interceptor"])
        battery_fraction = float(getattr(env, "battery_fraction", 1.0))
        interceptor["energy_remaining_fraction"] = (
            float(np.clip(battery_fraction, 0.0, 1.0))
            if np.isfinite(battery_fraction)
            else 0.0
        )
        track = dict(raw_state["track"])
        measured_confidence = float(getattr(
            env,
            "track_confidence",
            track.get("confidence", track.get("track_confidence", 1.0)),
        ))
        track["confidence"] = (
            float(np.clip(measured_confidence, 0.0, 1.0))
            if np.isfinite(measured_confidence)
            else 0.0
        )
        state = {"interceptor": interceptor, "track": track}
        self.last_selection = self.selector.evaluate(state["interceptor"], state["track"])
        guidance = self.zem_guidance if self.last_selection.law == "zem" else self.pd_guidance
        setpoint = guidance.compute_guidance(state["interceptor"], state["track"])
        if setpoint.accel is None:
            return np.zeros(3, dtype=np.float32)
        acceleration = np.asarray(ned_to_enu(setpoint.accel), dtype=np.float32)
        return np.clip(
            acceleration / np.asarray([90.0, 90.0, 60.0], dtype=np.float32),
            -1.0,
            1.0,
        )
