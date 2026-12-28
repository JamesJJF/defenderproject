"""Exact entry, exit, and reset regressions for standalone gate policy."""

from pathlib import Path

import pytest

from prototypes.gate_policy.gate import GateConfig, GatePolicy, GateSample, evaluate_ab


def fresh(**overrides):
    values = {
        "timestamp_s": 10.0,
        "age_s": 0.0,
        "position_uncertainty_radius_m": 0.0,
        "uncertain_speed_mps": 0.0,
        "response_time_s": 0.1,
        "safe_radius_m": 10.0,
        "nis": 0.0,
        "nees": 0.0,
        "cusum_alarm": False,
        "cusum_consecutive": 0,
        "independent_disagreement": False,
        "heartbeat_age_s": 0.0,
    }
    values.update(overrides)
    return GateSample(**values)


def test_fresh_sample_allows_expansion():
    decision = GatePolicy().evaluate(fresh())
    assert decision.status == "ALLOW"
    assert decision.allow_expansion
    assert not decision.hold_required


def test_age_thresholds_are_strict_and_ordered():
    assert GatePolicy().evaluate(fresh(age_s=0.5)).status == "ALLOW"
    assert GatePolicy().evaluate(fresh(age_s=0.500001)).status == "REJECT_NEW"
    assert GatePolicy().evaluate(fresh(age_s=1.0)).status == "REJECT_NEW"
    assert GatePolicy().evaluate(fresh(age_s=1.000001)).status == "HOLD"


def test_heartbeat_timeout_holds():
    decision = GatePolicy().evaluate(fresh(heartbeat_age_s=1.01))
    assert decision.status == "HOLD"
    assert "heartbeat timeout" in decision.reasons


def test_invalid_timestamp_immediately_holds():
    decision = GatePolicy().evaluate(fresh(timestamp_s=float("nan")))
    assert decision.status == "HOLD"
    assert decision.hold_required


def test_uncertainty_boundary_uses_u99_speed_response_product():
    allowed = fresh(
        position_uncertainty_radius_m=8.0,
        uncertain_speed_mps=5.0,
        response_time_s=0.3999999999,
        safe_radius_m=10.0,
    )
    assert GatePolicy().evaluate(allowed).status == "ALLOW"
    blocked = fresh(
        position_uncertainty_radius_m=8.0,
        uncertain_speed_mps=5.0,
        response_time_s=0.4000000001,
        safe_radius_m=10.0,
    )
    assert GatePolicy().evaluate(blocked).status == "HOLD"


def test_nis_reject_clears_after_exactly_three_clean_windows():
    policy = GatePolicy()
    assert policy.evaluate(fresh(nis=20.0)).status == "REJECT_NEW"
    assert policy.evaluate(fresh()).status == "REJECT_NEW"
    assert policy.evaluate(fresh()).status == "REJECT_NEW"
    assert policy.evaluate(fresh()).status == "ALLOW"


def test_nees_inconsistency_becomes_hold_on_second_window():
    policy = GatePolicy()
    assert policy.evaluate(fresh(nees=20.0)).status == "REJECT_NEW"
    assert policy.evaluate(fresh(nees=20.0)).status == "HOLD"
    assert policy.evaluate(fresh()).status == "HOLD"


def test_cusum_requires_independent_disagreement_for_spoof_hold():
    single = fresh(cusum_alarm=True, cusum_consecutive=1)
    assert GatePolicy().evaluate(single).status == "REJECT_NEW"
    repeated = fresh(cusum_alarm=True, cusum_consecutive=2)
    assert GatePolicy().evaluate(repeated).status == "REJECT_NEW"
    confirmed = fresh(
        cusum_alarm=True,
        cusum_consecutive=2,
        independent_disagreement=True,
    )
    assert GatePolicy().evaluate(confirmed).status == "HOLD"


def test_hold_requires_operator_reset_with_healthy_sample():
    policy = GatePolicy()
    policy.evaluate(fresh(age_s=2.0))
    assert policy.reset(fresh(), operator_authorized=False).status == "HOLD"
    assert policy.reset(fresh(age_s=2.0), operator_authorized=True).status == "HOLD"
    decision = policy.reset(fresh(), operator_authorized=True)
    assert decision.status == "ALLOW"
    assert decision.allow_expansion


def test_ab_full_policy_rejects_uncertainty_that_age_only_ignores():
    sample = fresh(position_uncertainty_radius_m=20.0, safe_radius_m=10.0)
    report = evaluate_ab(sample)
    assert report["schema"] == "aegis.gate-policy-ab.v1"
    assert report["age_only"]["status"] == "ALLOW"
    assert report["full_policy"]["status"] == "HOLD"
    assert report["hardware_actuation_authorized"] is False


def test_invalid_cusum_metadata_fails_closed():
    sample = fresh(cusum_alarm=True, cusum_consecutive=0)
    assert GatePolicy().evaluate(sample).status == "HOLD"
    with pytest.raises(ValueError, match="hold_age_s"):
        GateConfig(reject_age_s=2.0, hold_age_s=1.0)


def test_prototype_has_no_production_imports():
    source = (Path(__file__).parents[1] / "prototypes" / "gate_policy" / "gate.py").read_text(encoding="utf-8")
    forbidden = ("from sensors", "from guidance", "from integration", "from comms")
    assert not any(line.startswith(forbidden) for line in source.splitlines())
