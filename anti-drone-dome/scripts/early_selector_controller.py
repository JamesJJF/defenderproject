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
        state = env.controller_state()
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
