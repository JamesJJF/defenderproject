"""Early selector, multi-objective, and offline adapter regressions."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from prototypes.crosswind_selector import (
    EarlyCrosswindSelector,
    SelectorConfig,
    evaluate_objectives,
)
from scripts.early_selector_controller import EarlySelectorController


def _state(**overrides):
    track = {
        "detected": True,
        "position_estimate": (100.0, 0.0, 0.0),
        "velocity": (-10.0, 10.0, 0.0),
        "acceleration": (0.0, 0.0, 0.0),
        "confidence": 1.0,
    }
    track.update(overrides)
    interceptor = {"position": (0.0, 0.0, 0.0), "velocity": (0.0, 0.0, 0.0)}
    return interceptor, track


def test_close_high_los_confident_crossing_enters_zem_early():
    decision = EarlyCrosswindSelector().evaluate(*_state())
    assert decision.law == "zem"
    assert decision.reason == "early high-LOS confident crossing"
    assert decision.range_m == 100.0
    assert decision.closing_speed_mps == 10.0
    assert decision.transition_count == 1


def test_low_los_rate_and_low_closing_speed_stay_on_pd():
    direct = EarlyCrosswindSelector().evaluate(*_state(velocity=(-10.0, 0.0, 0.0)))
    assert direct.law == "pd"
    opening = EarlyCrosswindSelector().evaluate(*_state(velocity=(0.0, 10.0, 0.0)))
    assert opening.law == "pd"
    assert opening.reason == "closing speed below threshold"


def test_low_confidence_and_excess_maneuver_reject_zem():
    low_confidence = EarlyCrosswindSelector().evaluate(*_state(confidence=0.5))
    assert low_confidence.law == "pd"
    assert low_confidence.reason == "confidence below threshold"
    maneuver = EarlyCrosswindSelector().evaluate(*_state(acceleration=(0.0, 3.0, 0.0)))
    assert maneuver.law == "pd"
    assert maneuver.reason == "target maneuver exceeds trusted ZEM bound"


def test_zem_latches_until_range_reopens():
    selector = EarlyCrosswindSelector()
    assert selector.evaluate(*_state()).law == "zem"
    latched = selector.evaluate(*_state(position_estimate=(50.0, 0.0, 0.0), velocity=(-10.0, 0.0, 0.0)))
    assert latched.law == "zem"
    assert latched.reason == "ZEM latch retained"
    reopened = selector.evaluate(*_state(position_estimate=(200.0, 0.0, 0.0)))
    assert reopened.law == "pd"
    assert reopened.reason == "range reopened beyond rearm threshold"
    assert reopened.transition_count == 2


def test_confidence_drop_exits_latched_zem():
    selector = EarlyCrosswindSelector()
    assert selector.evaluate(*_state()).law == "zem"
    decision = selector.evaluate(*_state(confidence=0.0))
    assert decision.law == "pd"
    assert decision.reason == "confidence below threshold"


def test_invalid_or_missing_samples_fail_to_pd_without_zem_latch():
    selector = EarlyCrosswindSelector()
    assert selector.evaluate(*_state()).law == "zem"
    invalid = selector.evaluate(*_state(position_estimate=(float("nan"), 0.0, 0.0)))
    assert invalid.law == "pd"
    assert "invalid selector input" in invalid.reason
    missing = selector.evaluate(*_state(detected=False))
    assert missing.law == "pd"
    assert missing.reason == "track not detected"


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_range_m": 0.0},
        {"max_range_m": 100.0, "rearm_range_m": 100.0},
        {"min_confidence": -0.1},
        {"min_confidence": 1.1},
        {"min_los_rate_rad_s": float("nan")},
    ],
)
def test_selector_config_validation(overrides):
    with pytest.raises(ValueError):
        SelectorConfig(**overrides)


def test_multi_objective_gate_cannot_hide_duration_or_energy_failure():
    gates = {
        "minimum_intercept_rate": 0.95,
        "maximum_duration_p95_s": 35.0,
        "maximum_energy_p95": 8.0,
        "maximum_action_saturation_fraction": 0.3,
    }
    metrics = {
        "intercepted": True,
        "duration_s": 46.6,
        "energy_used": 14.968,
        "action_saturation_fraction": 0.155,
    }
    result = evaluate_objectives(metrics, gates)
    assert result["schema"] == "aegis.selector-objective-evaluation.v1"
    assert result["objectives"]["intercepted"] is True
    assert result["objectives"]["duration_within_limit"] is False
    assert result["objectives"]["energy_within_limit"] is False
    assert result["objectives"]["saturation_within_limit"] is True
    assert result["all_passed"] is False


def test_multi_objective_gate_accepts_only_complete_success_and_rejects_bad_types():
    gates = {
        "minimum_intercept_rate": 0.95,
        "maximum_duration_p95_s": 35.0,
        "maximum_energy_p95": 8.0,
        "maximum_action_saturation_fraction": 0.3,
    }
    metrics = {
        "intercepted": True,
        "duration_s": 7.85,
        "energy_used": 2.079,
        "action_saturation_fraction": 0.086,
    }
    assert evaluate_objectives(metrics, gates)["all_passed"] is True
    assert evaluate_objectives({**metrics, "intercepted": "true"}, gates)["all_passed"] is False
    assert evaluate_objectives({**metrics, "energy_used": float("nan")}, gates)["all_passed"] is False


def test_offline_adapter_selects_zem_without_production_selector_coupling():
    controller = EarlySelectorController()
    interceptor, track = _state()
    env = SimpleNamespace(controller_state=lambda: {"interceptor": interceptor, "track": track})
    action = controller.predict(None, env)
    assert controller.last_selection.law == "zem"
    assert action.shape == (3,)
    assert np.all(np.isfinite(action))


def test_adapter_uses_measured_confidence_and_battery_not_optimistic_defaults():
    interceptor, track = _state()
    env = SimpleNamespace(
        controller_state=lambda: {"interceptor": interceptor, "track": track},
        track_confidence=0.1,
        battery_fraction=0.5,
    )
    controller = EarlySelectorController()
    controller.predict(None, env)
    assert controller.last_selection.law == "pd"
    assert controller.last_selection.confidence == 0.1

    env.track_confidence = float("nan")
    controller.predict(None, env)
    assert controller.last_selection.law == "pd"
    assert controller.last_selection.confidence == 0.0


def test_prototype_selector_has_no_production_imports():
    source = (
        Path(__file__).parents[1] / "prototypes" / "crosswind_selector" / "selector.py"
    ).read_text(encoding="utf-8")
    forbidden = ("from sensors", "from guidance", "from integration", "from comms")
    assert not any(line.startswith(forbidden) for line in source.splitlines())
