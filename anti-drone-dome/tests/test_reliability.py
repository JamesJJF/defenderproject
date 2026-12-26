"""Reliability gates for process status, profiles, and empty swarm inputs."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main  # noqa: E402
from hardware.profile import validate_hardware_profile  # noqa: E402
from swarm.runner import run_scenario  # noqa: E402
from swarm.scenario import get_swarm_scenario  # noqa: E402


def test_mission_failure_status_propagates_through_main(monkeypatch):
    monkeypatch.setattr(main.sys, "argv", ["main.py", "--external-viewer-only"])
    monkeypatch.setattr(main, "_mission_loop", lambda *args: 1)
    assert main.main() == 1


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_hardware_profile_rejects_nonfinite_numbers(bad_value):
    path = Path(__file__).resolve().parents[1] / "hardware_profiles" / "reference_sil.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["vehicle"]["mass_kg"] = bad_value
    with pytest.raises(ValueError, match="finite"):
        validate_hardware_profile(data)
    data["vehicle"]["mass_kg"] = 1.5
    data["validation_gates"]["maximum_energy_p95"] = bad_value
    with pytest.raises(ValueError, match="finite"):
        validate_hardware_profile(data)


@pytest.mark.parametrize("empty_field", ["threats", "interceptors"])
def test_empty_programmatic_swarm_inputs_return_defined_result(empty_field):
    scenario = replace(
        get_swarm_scenario("saturation_6v4"),
        **{empty_field: ()},
    )
    result = run_scenario(scenario, max_time_s=0.2)
    assert result.threats_total == (0 if empty_field == "threats" else 6)
    assert result.interceptors_total == (0 if empty_field == "interceptors" else 4)
    assert result.link_health == {}
    if empty_field == "threats":
        assert result.threat_outcomes == []
    else:
        assert len(result.threat_outcomes) == 6
        assert all(row["status"] == "LEAKER" for row in result.threat_outcomes)
