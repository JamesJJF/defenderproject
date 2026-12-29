"""Paired shadow-estimator replay and quality-metric regressions."""

import json
import math

import pytest

from prototypes.imm_estimator.ab_benchmark import (
    REPORT_SCHEMA,
    SAMPLE_SCHEMA,
    build_report,
    generate_recording,
    load_replay,
    run_episode,
)


def test_synthetic_recording_is_deterministic_and_shared():
    first = generate_recording("cv", 1000, steps=80)
    second = generate_recording("cv", 1000, steps=80)
    assert first == second
    assert all(sample["schema"] == SAMPLE_SCHEMA for sample in first)
    assert any(sample["quality"] == "dropout" for sample in first)
    assert any(sample["quality"] == "outlier" for sample in first)
    assert first[0]["measurement_m"] is not None
    clean = generate_recording("cv", 1000, steps=80, impairments=False)
    assert all(sample["quality"] == "valid" for sample in clean)
    assert all(sample["recording_variant"] == "clean" for sample in clean)
    for stressed, control in zip(first, clean):
        if stressed["quality"] == "valid":
            assert stressed["measurement_m"] == control["measurement_m"]


def test_report_preserves_shadow_boundary_and_paired_metrics():
    episodes = [
        (model, 1000 + index, generate_recording(model, 1000 + index, steps=80))
        for index, model in enumerate(("cv", "ca", "ct"))
    ]
    report = build_report(episodes, source_revision="test-revision")
    assert report["schema"] == REPORT_SCHEMA
    assert report["source_revision"] == "test-revision"
    assert set(report["scenarios"]) == {"cv", "ca", "ct"}
    assert len(report["episodes"]) == 3
    assert report["evaluation_configuration"]["dt_s"] == [0.05]
    assert report["evaluation_configuration"]["seeds"] == [1000, 1001, 1002]
    assert report["evaluation_configuration"]["steps_per_episode"] == [80]
    assert report["controller_changes_authorized"] is False
    assert report["production_integration"] is False
    assert report["hardware_actuation_authorized"] is False
    for scenario in report["scenarios"].values():
        assert scenario["baseline"]["evaluated_samples"] == scenario["candidate"]["evaluated_samples"]
        for estimator in ("baseline", "candidate"):
            assert math.isfinite(scenario[estimator]["position_rmse_m"])
            assert math.isfinite(scenario[estimator]["velocity_rmse_mps"])
            assert scenario[estimator]["update_ms"]["max"] >= 0.0
            assert scenario[estimator]["position_error_max_m"] >= scenario[estimator]["position_error_mean_m"]
            assert scenario[estimator]["position_error_std_m"] >= 0.0
        assert 0.0 <= scenario["candidate"]["nees_coverage_fraction"] <= 1.0
        consistency = scenario["candidate_consistency"]
        assert consistency["nees_p95_within_limit"] == (
            scenario["candidate"]["nees_p95"] <= consistency["nees_limit"]
        )
        assert consistency["controller_review_allowed"] is False


def test_outlier_is_rejected_by_candidate_without_changing_input():
    samples = generate_recording("cv", 1000, steps=100)
    result = run_episode("cv", 1000, samples)
    assert result["candidate_rejected"] > 0
    assert result["candidate_invalid"] == 0
    assert samples == generate_recording("cv", 1000, steps=100)


def test_dropout_never_fabricates_candidate_freshness():
    samples = generate_recording("cv", 1000, steps=100)
    dropout_indices = [index for index, sample in enumerate(samples) if sample["measurement_m"] is None]
    assert dropout_indices
    result = run_episode("cv", 1000, samples)
    assert any(not sample["fresh"] for sample in result["series"]["candidate"])
    for index in dropout_indices:
        assert samples[index]["measurement_m"] is None
        if index <= 20:
            continue
        previous = max(
            earlier for earlier in range(index)
            if samples[earlier]["measurement_m"] is not None
        )
        age = samples[index]["timestamp_s"] - samples[previous]["timestamp_s"]
        if age > 0.12:
            assert result["series"]["candidate"][index - 21]["fresh"] is False
            break
    else:
        pytest.fail("fixture did not produce an evaluated stale dropout")


def test_replay_roundtrip_and_invalid_records(tmp_path):
    samples = generate_recording("ct", 1007, steps=40)
    path = tmp_path / "recording.jsonl"
    path.write_text("".join(json.dumps(sample) + "\n" for sample in samples), encoding="utf-8")
    scenario, seed, loaded = load_replay(path)
    assert scenario == "ct" and seed == 1007
    assert loaded == samples
    broken = tmp_path / "broken.jsonl"
    invalid = dict(samples[0])
    invalid["measurement_m"] = [float("nan"), 0.0]
    broken.write_text(json.dumps(invalid) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_replay(broken)
    with pytest.raises(ValueError):
        run_episode("cv", 1007, samples)
    changed_variance = [dict(sample) for sample in samples]
    changed_variance[1]["measurement_variance_m2"] = 2.0
    with pytest.raises(ValueError):
        run_episode("ct", 1007, changed_variance)


def test_configuration_and_empty_campaign_validation():
    with pytest.raises(ValueError):
        generate_recording("unknown", 1000)
    with pytest.raises(ValueError):
        generate_recording("cv", 1000, steps=1)
    with pytest.raises(ValueError):
        build_report([])


def test_report_is_json_finite_and_does_not_import_controllers():
    report = build_report([("cv", 1000, generate_recording("cv", 1000, steps=60))])
    encoded = json.dumps(report, allow_nan=False)
    assert "controller_changes_authorized" in encoded
    from pathlib import Path
    source = (
        Path(__file__).parents[1] / "prototypes" / "imm_estimator" / "ab_benchmark.py"
    ).read_text(encoding="utf-8")
    assert "from ml.controllers" not in source
    assert "from guidance" not in source
    assert "from comms" not in source
