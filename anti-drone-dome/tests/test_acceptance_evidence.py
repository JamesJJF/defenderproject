"""Structural and outcome regressions for offline BLUE evidence validation."""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from validation.acceptance_evidence import validate_blue_evidence_package

_COMMIT = "86825165313b218276b6653c5b72a2ef73afd1ed"
_CALIBRATION_NAMES = ("camera", "imu", "barometer", "altimeter", "dem", "geodetic", "time_sync")


def _documents(status):
    passed = status == "PASS"
    pending = status in {"BLOCKED", "NOT_RUN"}
    return {
        "manifest.json": {
            "schema": "aegis.acceptance-manifest.v1",
            "run_id": "synthetic-evidence-fixture",
            "test_id": "BN-01",
            "software_commit": _COMMIT,
            "board_serial": "fixture-only",
            "carrier_serial": "fixture-only",
            "fmu_serial": "fixture-only",
            "px4_hash": "fixture-only",
            "jetpack": "fixture-only",
            "cuda": "fixture-only",
            "operator": "pytest",
            "started_utc": "2026-12-28T00:00:00Z",
            "ended_utc": "2026-12-28T00:01:00Z",
            "monotonic_start_s": 0.0,
            "monotonic_end_s": 1.0,
            "dirty_tree": False,
            "config_hashes": {"blue_rev3.json": "fixture-hash"},
        },
        "environment.json": {
            "schema": "aegis.acceptance-environment.v1",
            "supply_voltage_v": 24.0,
            "supply_current_a": 1.0,
            "ambient_temperature_c": 20.0,
            "power_mode": "fixture",
            "cooling_configuration": "fixture",
            "network_topology": "isolated",
            "rf_environment": "fixture",
        },
        "calibration.json": {
            "schema": "aegis.acceptance-calibration.v1",
            "records": {
                name: {
                    "id": f"fixture-{name}",
                    "date": "2026-12-28",
                    "status": "pending" if pending else "measured",
                }
                for name in _CALIBRATION_NAMES
            },
        },
        "metrics.json": {
            "schema": "aegis.acceptance-metrics.v1",
            "sample_count": 0 if pending else 2,
            "latency_ms": None if pending else {"p50": 1.0, "p95": 2.0, "p99": 3.0, "max": 4.0},
            "counters": {
                "errors": 0,
                "dropped_frames": 0,
                "overruns": 0,
                "watchdog_events": 0,
                "resets": 0,
                "timeouts": 0,
            },
        },
        "result.json": {
            "schema": "aegis.acceptance-result.v1",
            "run_id": "synthetic-evidence-fixture",
            "test_id": "BN-01",
            "status": status,
            "thresholds": [{
                "id": "fixture-gate",
                "threshold": 1.0,
                "observed": 1.0,
                "passed": passed,
                "required": True,
            }] if status in {"PASS", "FAIL"} else [],
            "blockers": ["fixture blocker"] if status == "BLOCKED" else [],
            "rationale": f"synthetic {status} fixture",
        },
        "defects.json": {
            "schema": "aegis.acceptance-defects.v1",
            "defects": [],
        },
    }


def _package(tmp_path, status="PASS"):
    root = tmp_path / status
    root.mkdir()
    (root / "raw").mkdir()
    if status in {"PASS", "FAIL"}:
        (root / "raw" / "fixture.log").write_text("synthetic fixture\n", encoding="utf-8")
    for name, document in _documents(status).items():
        (root / name).write_text(json.dumps(document), encoding="utf-8")
    return root


def test_pass_package_is_valid_without_authorizing_hardware(tmp_path):
    summary = validate_blue_evidence_package(_package(tmp_path))
    assert summary["valid"]
    assert summary["status"] == "PASS"
    assert summary["sample_count"] == 2
    assert summary["raw_file_count"] == 1
    assert summary["threshold_count"] == 1
    assert summary["hardware_actuation_authorized"] is False


def test_fail_package_requires_a_failed_gate(tmp_path):
    summary = validate_blue_evidence_package(_package(tmp_path, "FAIL"))
    assert summary["status"] == "FAIL"


@pytest.mark.parametrize("status", ["BLOCKED", "NOT_RUN"])
def test_blocked_and_not_run_allow_zero_samples(tmp_path, status):
    summary = validate_blue_evidence_package(_package(tmp_path, status))
    assert summary["status"] == status
    assert summary["sample_count"] == 0
    assert summary["raw_file_count"] == 0


def test_missing_required_artifact_fails_closed(tmp_path):
    root = _package(tmp_path)
    (root / "environment.json").unlink()
    with pytest.raises(ValueError, match="missing required evidence file"):
        validate_blue_evidence_package(root)


def test_missing_raw_directory_fails_closed(tmp_path):
    root = _package(tmp_path, "BLOCKED")
    (root / "raw").rmdir()
    with pytest.raises(ValueError, match="missing required evidence directory"):
        validate_blue_evidence_package(root)


def test_pass_cannot_hide_a_failed_required_threshold(tmp_path):
    root = _package(tmp_path)
    result = json.loads((root / "result.json").read_text(encoding="utf-8"))
    result["status"] = "PASS"
    result["thresholds"][0]["passed"] = False
    (root / "result.json").write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="every required threshold"):
        validate_blue_evidence_package(root)


def test_result_identity_must_match_manifest(tmp_path):
    root = _package(tmp_path)
    result = json.loads((root / "result.json").read_text(encoding="utf-8"))
    result["run_id"] = "different-run"
    (root / "result.json").write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="must match manifest"):
        validate_blue_evidence_package(root)


def test_nonfinite_metric_is_rejected(tmp_path):
    root = _package(tmp_path)
    metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    metrics["latency_ms"]["p50"] = float("nan")
    (root / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON value"):
        validate_blue_evidence_package(root)


def test_not_run_cannot_contain_raw_results(tmp_path):
    root = _package(tmp_path, "NOT_RUN")
    (root / "raw" / "unexpected.log").write_text("unexpected", encoding="utf-8")
    with pytest.raises(ValueError, match="NOT_RUN requires zero samples and no raw logs"):
        validate_blue_evidence_package(root)
