"""Validate PX4 companion transport manifests without enabling offboard control."""

from __future__ import annotations

import json
import math
from pathlib import Path

_SCHEMA = "aegis.px4-transport-manifest.v1"
_VALIDATION_SCHEMA = "aegis.px4-transport-validation.v1"
_DIRECTIONS = {"px4_to_companion", "companion_to_px4"}
_ROLES = {"telemetry", "offboard_mode", "trajectory_setpoint"}


def _mapping(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _text(mapping, key, label):
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}.{key} must be a non-empty string")
    return value


def _number(mapping, key, label, *, minimum=0.0):
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}.{key} must be a finite number")
    value = float(value)
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{label}.{key} must be finite and at least {minimum}")
    return value


def _counter(mapping, key, label):
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label}.{key} must be a non-negative integer")
    return value


def _validate_message_definitions(document):
    definitions = _mapping(document.get("message_definitions"), "message_definitions")
    for key in ("px4_release", "px4_msgs_ref", "dds_topics_sha256"):
        _text(definitions, key, "message_definitions")
    evidence = _mapping(definitions.get("evidence"), "message_definitions.evidence")
    status = _text(evidence, "status", "message_definitions.evidence")
    if status not in {"design-placeholder", "measured"}:
        raise ValueError("message-definition evidence must be design-placeholder or measured")
    digest = definitions["dds_topics_sha256"]
    if status == "measured" and (
        len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise ValueError("measured message definitions require an exact SHA-256")


def _validate_network(document):
    network = _mapping(document.get("network"), "network")
    for key in ("dedicated_link", "localhost_only", "shared_wireless_allowed"):
        if not isinstance(network.get(key), bool):
            raise ValueError(f"network.{key} must be boolean")
    if not network["dedicated_link"] or not network["localhost_only"]:
        raise ValueError("PX4 DDS must use a dedicated, localhost-only link")
    if network["shared_wireless_allowed"]:
        raise ValueError("unauthenticated DDS must not use a shared or wireless network")
    if network.get("uxrce_dds_ptcfg") != "localhost":
        raise ValueError("network.uxrce_dds_ptcfg must be localhost")
    if network.get("ros_discovery") != "LOCALHOST":
        raise ValueError("network.ros_discovery must be LOCALHOST")


def _validate_qos(topic, label):
    qos = _mapping(topic.get("qos"), f"{label}.qos")
    if qos.get("reliability") != "best_effort":
        raise ValueError(f"{label}.qos.reliability must match PX4 best_effort")
    expected_durability = (
        "transient_local" if topic["direction"] == "px4_to_companion" else "volatile"
    )
    if qos.get("durability") != expected_durability:
        raise ValueError(f"{label}.qos.durability must match PX4 {expected_durability}")
    if qos.get("history") != "keep_last":
        raise ValueError(f"{label}.qos.history must be keep_last")
    depth = _counter(qos, "depth", f"{label}.qos")
    if topic["direction"] == "companion_to_px4" and depth == 0:
        raise ValueError(f"{label}.qos.depth must be positive for companion publishers")


def _validate_measurement(topic, label):
    measurement = _mapping(topic.get("measurement"), f"{label}.measurement")
    status = _text(measurement, "status", f"{label}.measurement")
    if status not in {"pending", "measured"}:
        raise ValueError(f"{label}.measurement.status must be pending or measured")
    age = _mapping(measurement.get("timestamp_age_ms"), f"{label}.measurement.timestamp_age_ms")
    if status == "pending":
        if measurement.get("update_rate_hz") is not None:
            raise ValueError(f"{label} cannot claim an update rate while pending")
        if any(value is not None for value in age.values()):
            raise ValueError(f"{label} cannot claim timestamp ages while pending")
        for key in ("queue_depth", "dropped", "sequence_gaps"):
            if measurement.get(key) is not None:
                raise ValueError(f"{label} cannot claim {key} while pending")
        return status
    _number(measurement, "update_rate_hz", f"{label}.measurement", minimum=1e-9)
    values = [
        _number(age, key, f"{label}.measurement.timestamp_age_ms", minimum=0.0)
        for key in ("p50", "p95", "p99", "max")
    ]
    if values != sorted(values):
        raise ValueError(f"{label} timestamp-age percentiles must be non-decreasing")
    for key in ("queue_depth", "dropped", "sequence_gaps"):
        _counter(measurement, key, f"{label}.measurement")
    return status


def _v18_status(mapping, label):
    status = _text(mapping, "evidence_status", label)
    if status not in {"pending", "measured"}:
        raise ValueError(f"{label}.evidence_status must be pending or measured")
    return status


def _string_list(mapping, key, label, required):
    values = mapping.get(key)
    if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
        raise ValueError(f"{label}.{key} must be a list of strings")
    missing = set(required) - set(values)
    if missing:
        raise ValueError(f"{label}.{key} is missing required values: {sorted(missing)}")
    return values


def _sha256_text(mapping, key, label):
    value = _text(mapping, key, label)
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{label}.{key} must be an exact SHA-256")
    return value


def _validate_hashed_artifact(mapping, label):
    _text(mapping, "artifact", label)
    _sha256_text(mapping, "sha256", label)


def _validate_v18_signing(document):
    signing = _mapping(document.get("signing"), "px4_v18.signing")
    for key in ("spec_compliant", "key_change_requires_disarm", "setup_signing_never_forwarded", "all_links_require_signed_messages"):
        if signing.get(key) is not True:
            raise ValueError(f"px4_v18.signing.{key} must be true")
    if signing.get("encryption_enabled") is not False:
        raise ValueError("px4_v18.signing.encryption_enabled must be false")
    _text(signing, "key_provisioning_status", "px4_v18.signing")
    _string_list(signing, "unsigned_allowlist", "px4_v18.signing", ("HEARTBEAT", "RADIO_STATUS"))
    _string_list(signing, "traffic_unsigned_allowlist", "px4_v18.signing", ("ADSB_VEHICLE", "COLLISION"))
    status = _v18_status(signing, "px4_v18.signing")
    if status == "measured":
        if signing["key_provisioning_status"].strip().lower() != "provisioned":
            raise ValueError("px4_v18.signing measured evidence requires key_provisioning_status=provisioned")
        _validate_hashed_artifact(signing, "px4_v18.signing")
    return status


def _validate_v18_sbom(document):
    sbom = _mapping(document.get("sbom"), "px4_v18.sbom")
    if sbom.get("format") != "SPDX 2.3" or sbom.get("required") is not True:
        raise ValueError("px4_v18.sbom requires SPDX 2.3 and required=true")
    status = _v18_status(sbom, "px4_v18.sbom")
    if status == "measured":
        _validate_hashed_artifact(sbom, "px4_v18.sbom")
    return status


def _validate_v18_estimator(document):
    estimator = _mapping(document.get("estimator"), "px4_v18.estimator")
    if estimator.get("source_parameter") != "EKF2_SENS_EN":
        raise ValueError("px4_v18.estimator.source_parameter must be EKF2_SENS_EN")
    if estimator.get("removed_legacy_parameter") != "EKF2_EN_BOOT":
        raise ValueError("px4_v18.estimator.removed_legacy_parameter must be EKF2_EN_BOOT")
    if estimator.get("fusion_status_topic") != "ESTIMATOR_SENSOR_FUSION_STATUS":
        raise ValueError("px4_v18.estimator.fusion_status_topic must be ESTIMATOR_SENSOR_FUSION_STATUS")
    if estimator.get("runtime_change_requires_operator") is not True:
        raise ValueError("px4_v18.estimator.runtime_change_requires_operator must be true")
    if estimator.get("removed_legacy_delay_parameter") != "EKF2_GPS_DELAY":
        raise ValueError("px4_v18.estimator.removed_legacy_delay_parameter must be EKF2_GPS_DELAY")
    _string_list(estimator, "per_receiver_delay_parameters", "px4_v18.estimator", ("SENS_GPS0_DELAY", "SENS_GPS1_DELAY"))
    _string_list(estimator, "auxiliary_source_id_parameters", "px4_v18.estimator", tuple(f"EKF2_AGP{index}_ID" for index in range(4)))
    if estimator.get("pps_receiver_parameter") != "PPS_CAP_GPS_ID":
        raise ValueError("px4_v18.estimator.pps_receiver_parameter must be PPS_CAP_GPS_ID")
    status = _v18_status(estimator, "px4_v18.estimator")
    if status == "measured":
        fusion = _mapping(estimator.get("fusion_status"), "px4_v18.estimator.fusion_status")
        _counter(fusion, "intended_mask", "px4_v18.estimator.fusion_status")
        _counter(fusion, "active_mask", "px4_v18.estimator.fusion_status")
    return status


def _validate_v18_continuity(document):
    continuity = _mapping(document.get("continuity"), "px4_v18.continuity")
    for key in (
        "invalid_attitude_setpoint_dropped", "nonfinite_thrust_dropped",
        "invalid_setpoint_not_offboard_signal", "nan_thrust_motor_stop",
        "udp_send_timeout_required", "unused_command_parameters_rejected",
    ):
        if continuity.get(key) is not True:
            raise ValueError(f"px4_v18.continuity.{key} must be true")
    _number(continuity, "new_source_port_rediscovery_seconds", "px4_v18.continuity", minimum=3.0)
    if continuity.get("deprecated_request_commands_replaced_by") != "MAV_CMD_REQUEST_MESSAGE":
        raise ValueError("px4_v18.continuity.deprecated_request_commands_replaced_by must be MAV_CMD_REQUEST_MESSAGE")
    status = _v18_status(continuity, "px4_v18.continuity")
    if status == "measured":
        faults = _string_list(continuity, "observed_faults", "px4_v18.continuity", ())
        if not faults or any(not fault.strip() for fault in faults):
            raise ValueError("px4_v18.continuity measured evidence requires non-empty observed_faults")
    return status


def _validate_v18_bench(document):
    bench = _mapping(document.get("bench"), "px4_v18.bench")
    if bench.get("tool") != "px4bench":
        raise ValueError("px4_v18.bench.tool must be px4bench")
    for key in ("firmware_hash_required", "timeout_failure_named", "skip_is_not_pass"):
        if bench.get(key) is not True:
            raise ValueError(f"px4_v18.bench.{key} must be true")
    if bench.get("arming_enabled") is not False or bench.get("allow_armed_sih") is not False:
        raise ValueError("px4_v18.bench must disable arming and armed SIH by default")
    status = _v18_status(bench, "px4_v18.bench")
    if status == "measured":
        report = _mapping(bench.get("report"), "px4_v18.bench.report")
        _text(report, "path", "px4_v18.bench.report")
        if report.get("status") != "PASS":
            raise ValueError("px4_v18.bench.report.status must be PASS")
    return status


def _validate_v18_hitl(document):
    hitl = _mapping(document.get("hitl"), "px4_v18.hitl")
    if hitl.get("pwm_out_sim_required") is not True:
        raise ValueError("px4_v18.hitl.pwm_out_sim_required must be true")
    if hitl.get("sensor_calibration_disabled") is not True:
        raise ValueError("px4_v18.hitl.sensor_calibration_disabled must be true")
    status = _v18_status(hitl, "px4_v18.hitl")
    if status == "measured":
        _validate_hashed_artifact(hitl, "px4_v18.hitl")
    return status


def _validate_v18_evidence(document):
    v18 = _mapping(document.get("px4_v18"), "px4_v18")
    _text(v18, "board_revision", "px4_v18")
    return {
        "signing": _validate_v18_signing(v18),
        "sbom": _validate_v18_sbom(v18),
        "estimator": _validate_v18_estimator(v18),
        "continuity": _validate_v18_continuity(v18),
        "bench": _validate_v18_bench(v18),
        "hitl": _validate_v18_hitl(v18),
    }


def validate_transport_manifest(document) -> dict:
    """Validate topic ownership, QoS, rates, freshness, and pending evidence."""
    document = _mapping(document, "transport manifest")
    if document.get("schema") != _SCHEMA:
        raise ValueError(f"transport manifest schema must be {_SCHEMA}")
    _text(document, "profile_id", "transport manifest")
    if document.get("offboard_commands_enabled") is not False:
        raise ValueError("transport validation requires offboard_commands_enabled=false")
    _validate_message_definitions(document)
    _validate_network(document)
    v18_statuses = _validate_v18_evidence(document)
    topics = document.get("topics")
    if not isinstance(topics, list) or not topics:
        raise ValueError("transport manifest requires at least one topic")
    names = set()
    roles = set()
    statuses = []
    for index, topic in enumerate(topics):
        label = f"topics[{index}]"
        topic = _mapping(topic, label)
        name = _text(topic, "name", label)
        if name in names:
            raise ValueError(f"duplicate transport topic: {name}")
        names.add(name)
        _text(topic, "message_type", label)
        if topic.get("direction") not in _DIRECTIONS:
            raise ValueError(f"{label}.direction is unsupported")
        role = topic.get("role")
        if role not in _ROLES:
            raise ValueError(f"{label}.role is unsupported")
        roles.add(role)
        configured_max_rate = _number(topic, "configured_max_rate_hz", label, minimum=1e-9)
        _number(topic, "freshness_budget_ms", label, minimum=1e-9)
        _validate_qos(topic, label)
        measurement_status = _validate_measurement(topic, label)
        statuses.append(measurement_status)
        if role == "offboard_mode":
            minimum_stream_rate = _number(topic, "minimum_stream_rate_hz", label, minimum=2.0)
            if minimum_stream_rate > configured_max_rate:
                raise ValueError(f"{label}.minimum_stream_rate_hz exceeds configured_max_rate_hz")
            if (
                measurement_status == "measured"
                and topic["measurement"]["update_rate_hz"] < minimum_stream_rate
            ):
                raise ValueError(f"{label} measured update rate is below minimum_stream_rate_hz")
            if topic.get("stale_action") != "stop-offboard":
                raise ValueError(f"{label}.stale_action must be stop-offboard")
    if "offboard_mode" not in roles or "trajectory_setpoint" not in roles:
        raise ValueError("manifest requires offboard mode and trajectory setpoint topics")
    return {
        "schema": _VALIDATION_SCHEMA,
        "valid": True,
        "profile_id": document["profile_id"],
        "topic_count": len(topics),
        "pending_topics": statuses.count("pending"),
        "measured_topics": statuses.count("measured"),
        "offboard_commands_enabled": False,
        "v18_pending_sections": sum(status == "pending" for status in v18_statuses.values()),
        "v18_measured_sections": sum(status == "measured" for status in v18_statuses.values()),
        "hardware_actuation_authorized": False,
    }


def load_transport_manifest(path) -> dict:
    """Load JSON with non-finite values rejected before validation."""
    def reject_constant(value):
        raise ValueError(f"transport manifest contains non-finite value {value}")
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject_constant)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid transport manifest: {exc}") from exc
    return validate_transport_manifest(document)
