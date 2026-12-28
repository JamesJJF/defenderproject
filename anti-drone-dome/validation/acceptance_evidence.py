"""Fail-closed validation for BLUE acceptance evidence packages.

This module validates evidence structure and outcome consistency only. It never
creates measurements, approves hardware, or authorizes actuation or flight.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

_SCHEMAS = {
    "manifest.json": "aegis.acceptance-manifest.v1",
    "environment.json": "aegis.acceptance-environment.v1",
    "calibration.json": "aegis.acceptance-calibration.v1",
    "metrics.json": "aegis.acceptance-metrics.v1",
    "result.json": "aegis.acceptance-result.v1",
    "defects.json": "aegis.acceptance-defects.v1",
}
_STATUSES = {"PASS", "FAIL", "BLOCKED", "NOT_RUN"}
_MAX_JSON_BYTES = 1_048_576


def _mapping(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _text(mapping, key, label):
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}.{key} must be a non-empty string")
    return value


def _number(mapping, key, label, *, minimum=None):
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}.{key} must be a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{label}.{key} must be a finite number")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label}.{key} must be at least {minimum}")
    return value


def _integer(mapping, key, label, *, minimum=0):
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label}.{key} must be an integer of at least {minimum}")
    return value


def _load(root: Path, name: str):
    path = root / name
    if not path.is_file():
        raise ValueError(f"missing required evidence file: {name}")
    if path.stat().st_size > _MAX_JSON_BYTES:
        raise ValueError(f"{name} exceeds the {_MAX_JSON_BYTES}-byte limit")
    def reject_constant(value):
        raise ValueError(f"{name} contains non-finite JSON value {value}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON in {name}: {exc}") from exc
    payload = _mapping(payload, name)
    expected = _SCHEMAS[name]
    if payload.get("schema") != expected:
        raise ValueError(f"{name}.schema must be {expected}")
    return payload


def _validate_manifest(manifest):
    for key in (
        "run_id", "test_id", "software_commit", "board_serial", "carrier_serial",
        "fmu_serial", "px4_hash", "jetpack", "cuda", "operator", "started_utc", "ended_utc",
    ):
        _text(manifest, key, "manifest.json")
    if not isinstance(manifest.get("dirty_tree"), bool):
        raise ValueError("manifest.json.dirty_tree must be boolean")
    start = _number(manifest, "monotonic_start_s", "manifest.json", minimum=0.0)
    end = _number(manifest, "monotonic_end_s", "manifest.json", minimum=0.0)
    if end < start:
        raise ValueError("manifest.json monotonic end must not precede start")
    hashes = _mapping(manifest.get("config_hashes"), "manifest.json.config_hashes")
    if not hashes or any(not isinstance(value, str) or not value for value in hashes.values()):
        raise ValueError("manifest.json.config_hashes must contain non-empty hashes")


def _validate_environment(environment):
    for key in ("power_mode", "cooling_configuration", "network_topology", "rf_environment"):
        _text(environment, key, "environment.json")
    _number(environment, "supply_voltage_v", "environment.json", minimum=0.0)
    _number(environment, "supply_current_a", "environment.json", minimum=0.0)
    _number(environment, "ambient_temperature_c", "environment.json")


def _validate_calibration(calibration):
    records = _mapping(calibration.get("records"), "calibration.json.records")
    required = {"camera", "imu", "barometer", "altimeter", "dem", "geodetic", "time_sync"}
    if set(records) != required:
        raise ValueError(f"calibration records must be exactly {sorted(required)}")
    for name, record in records.items():
        record = _mapping(record, f"calibration.json.records.{name}")
        _text(record, "id", f"calibration.json.records.{name}")
        _text(record, "date", f"calibration.json.records.{name}")
        status = _text(record, "status", f"calibration.json.records.{name}")
        if status not in {"measured", "pending"}:
            raise ValueError(f"calibration status for {name} must be measured or pending")
    return all(record["status"] == "measured" for record in records.values())


def _validate_metrics(metrics):
    sample_count = _integer(metrics, "sample_count", "metrics.json")
    counters = _mapping(metrics.get("counters"), "metrics.json.counters")
    for key in ("errors", "dropped_frames", "overruns", "watchdog_events", "resets", "timeouts"):
        _integer(counters, key, "metrics.json.counters")
    if sample_count:
        latency = _mapping(metrics.get("latency_ms"), "metrics.json.latency_ms")
        values = [
            _number(latency, key, "metrics.json.latency_ms", minimum=0.0)
            for key in ("p50", "p95", "p99", "max")
        ]
        if values != sorted(values):
            raise ValueError("metrics.json latency percentiles must be non-decreasing")
    return sample_count


def _validate_result(result, manifest):
    if result.get("run_id") != manifest["run_id"] or result.get("test_id") != manifest["test_id"]:
        raise ValueError("result.json run_id/test_id must match manifest.json")
    status = _text(result, "status", "result.json")
    if status not in _STATUSES:
        raise ValueError(f"result.json.status must be one of {sorted(_STATUSES)}")
    _text(result, "rationale", "result.json")
    thresholds = result.get("thresholds")
    if not isinstance(thresholds, list):
        raise ValueError("result.json.thresholds must be a list")
    for index, threshold in enumerate(thresholds):
        label = f"result.json.thresholds[{index}]"
        threshold = _mapping(threshold, label)
        _text(threshold, "id", label)
        if "threshold" not in threshold or "observed" not in threshold:
            raise ValueError(f"{label} requires threshold and observed values")
        for key in ("passed", "required"):
            if not isinstance(threshold.get(key), bool):
                raise ValueError(f"{label}.{key} must be boolean")
    blockers = result.get("blockers")
    if not isinstance(blockers, list) or any(not isinstance(item, str) or not item for item in blockers):
        raise ValueError("result.json.blockers must be a list of non-empty strings")
    if status == "BLOCKED" and not blockers:
        raise ValueError("BLOCKED result requires at least one blocker")
    return status, thresholds


def _validate_defects(defect_document):
    defects = defect_document.get("defects")
    if not isinstance(defects, list):
        raise ValueError("defects.json.defects must be a list")
    for index, defect in enumerate(defects):
        label = f"defects.json.defects[{index}]"
        defect = _mapping(defect, label)
        _text(defect, "id", label)
        _text(defect, "severity", label)
        _text(defect, "description", label)
        if not isinstance(defect.get("blocking"), bool):
            raise ValueError(f"{label}.blocking must be boolean")
    return defects


def validate_blue_evidence_package(root) -> dict:
    """Validate one directory and return its consistent acceptance status."""
    root = Path(root)
    if not root.is_dir():
        raise ValueError("evidence package root must be a directory")
    documents = {name: _load(root, name) for name in _SCHEMAS}
    manifest = documents["manifest.json"]
    _validate_manifest(manifest)
    _validate_environment(documents["environment.json"])
    calibration_complete = _validate_calibration(documents["calibration.json"])
    sample_count = _validate_metrics(documents["metrics.json"])
    status, thresholds = _validate_result(documents["result.json"], manifest)
    defects = _validate_defects(documents["defects.json"])
    blocking_defects = sum(defect["blocking"] for defect in defects)
    raw_dir = root / "raw"
    if not raw_dir.is_dir():
        raise ValueError("missing required evidence directory: raw/")
    raw_files = sum(path.is_file() for path in raw_dir.rglob("*"))

    if status in {"PASS", "FAIL"}:
        if not calibration_complete:
            raise ValueError(f"{status} requires measured calibration for every required sensor")
        if sample_count == 0 or raw_files == 0:
            raise ValueError(f"{status} requires positive samples and at least one raw log")
    if status == "PASS":
        if not thresholds or any(not threshold["passed"] for threshold in thresholds if threshold["required"]):
            raise ValueError("PASS requires every required threshold to pass")
        if blocking_defects:
            raise ValueError("PASS cannot contain blocking defects")
    elif status == "FAIL":
        failed_gate = any(not threshold["passed"] for threshold in thresholds if threshold["required"])
        if not failed_gate and not blocking_defects:
            raise ValueError("FAIL requires a failed required threshold or blocking defect")
    elif status == "NOT_RUN" and (sample_count or raw_files):
        raise ValueError("NOT_RUN requires zero samples and no raw logs")

    return {
        "schema": "aegis.acceptance-evidence-validation.v1",
        "valid": True,
        "status": status,
        "run_id": manifest["run_id"],
        "test_id": manifest["test_id"],
        "sample_count": sample_count,
        "raw_file_count": raw_files,
        "threshold_count": len(thresholds),
        "blocking_defect_count": blocking_defects,
        "hardware_actuation_authorized": False,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    try:
        summary = validate_blue_evidence_package(args.root)
    except ValueError as exc:
        parser.exit(2, f"INVALID: {exc}\n")
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
