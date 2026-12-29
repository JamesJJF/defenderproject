"""Regression tests for the versioned PX4 transport manifest."""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from validation.px4_transport import load_transport_manifest, validate_transport_manifest

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
MANIFEST = Path(ROOT) / "hardware_profiles" / "blue_rev3_transport.json"


def _document():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _measure_offboard(document, rate_hz):
    definitions = document["message_definitions"]
    definitions["evidence"]["status"] = "measured"
    definitions["dds_topics_sha256"] = "a" * 64
    topic = next(topic for topic in document["topics"] if topic["role"] == "offboard_mode")
    topic["measurement"] = {
        "status": "measured",
        "update_rate_hz": rate_hz,
        "timestamp_age_ms": {"p50": 0.1, "p95": 0.2, "p99": 0.3, "max": 0.4},
        "queue_depth": 0,
        "dropped": 0,
        "sequence_gaps": 0,
    }


def test_blue_manifest_is_valid_and_pending_without_offboard_commands():
    summary = load_transport_manifest(MANIFEST)
    assert summary["valid"]
    assert summary["profile_id"] == "blue-rev3-v1"
    assert summary["topic_count"] == 5
    assert summary["pending_topics"] == 5
    assert summary["measured_topics"] == 0
    assert summary["offboard_commands_enabled"] is False
    assert summary["hardware_actuation_authorized"] is False


def test_measured_topic_requires_real_metrics_and_message_hash():
    document = _document()
    definitions = document["message_definitions"]
    definitions["evidence"]["status"] = "measured"
    definitions["dds_topics_sha256"] = "a" * 64
    topic = document["topics"][0]
    topic["measurement"] = {
        "status": "measured",
        "update_rate_hz": 50.0,
        "timestamp_age_ms": {"p50": 0.1, "p95": 0.2, "p99": 0.3, "max": 0.4},
        "queue_depth": 0,
        "dropped": 0,
        "sequence_gaps": 0,
    }
    summary = validate_transport_manifest(document)
    assert summary["measured_topics"] == 1
    assert summary["pending_topics"] == 4


def test_shared_or_nonlocal_dds_network_is_rejected():
    document = _document()
    document["network"]["localhost_only"] = False
    with pytest.raises(ValueError, match="localhost-only"):
        validate_transport_manifest(document)
    document = _document()
    document["network"]["shared_wireless_allowed"] = True
    with pytest.raises(ValueError, match="shared or wireless"):
        validate_transport_manifest(document)


def test_duplicate_topic_names_are_rejected():
    document = _document()
    document["topics"].append(document["topics"][0])
    with pytest.raises(ValueError, match="duplicate transport topic"):
        validate_transport_manifest(document)


def test_reliable_qos_does_not_match_px4_defaults():
    document = _document()
    document["topics"][0]["qos"]["reliability"] = "reliable"
    with pytest.raises(ValueError, match="best_effort"):
        validate_transport_manifest(document)


def test_px4_publishers_allow_zero_depth_but_require_transient_local():
    document = _document()
    document["topics"][0]["qos"]["depth"] = 0
    assert validate_transport_manifest(document)["valid"]

    document["topics"][0]["qos"]["durability"] = "volatile"
    with pytest.raises(ValueError, match="must match PX4 transient_local"):
        validate_transport_manifest(document)


def test_companion_publishers_require_volatile_positive_depth_qos():
    document = _document()
    topic = next(topic for topic in document["topics"] if topic["role"] == "offboard_mode")
    topic["qos"]["depth"] = 0
    with pytest.raises(ValueError, match="positive for companion publishers"):
        validate_transport_manifest(document)

    document = _document()
    topic = next(topic for topic in document["topics"] if topic["role"] == "offboard_mode")
    topic["qos"]["durability"] = "transient_local"
    with pytest.raises(ValueError, match="must match PX4 volatile"):
        validate_transport_manifest(document)


def test_pending_topic_cannot_claim_measured_rates():
    document = _document()
    document["topics"][0]["measurement"]["update_rate_hz"] = 50.0
    with pytest.raises(ValueError, match="cannot claim an update rate while pending"):
        validate_transport_manifest(document)


def test_measured_evidence_requires_exact_message_definition_hash():
    document = _document()
    document["message_definitions"]["evidence"]["status"] = "measured"
    with pytest.raises(ValueError, match="exact SHA-256"):
        validate_transport_manifest(document)


def test_timestamp_age_percentiles_must_be_ordered():
    document = _document()
    document["topics"][0]["measurement"] = {
        "status": "measured",
        "update_rate_hz": 50.0,
        "timestamp_age_ms": {"p50": 0.5, "p95": 0.2, "p99": 0.3, "max": 0.4},
        "queue_depth": 0,
        "dropped": 0,
        "sequence_gaps": 0,
    }
    with pytest.raises(ValueError, match="non-decreasing"):
        validate_transport_manifest(document)


def test_measured_offboard_stream_must_meet_minimum_rate():
    document = _document()
    _measure_offboard(document, 2.0)
    assert validate_transport_manifest(document)["measured_topics"] == 1

    document = _document()
    _measure_offboard(document, 1.999)
    with pytest.raises(ValueError, match="measured update rate is below minimum_stream_rate_hz"):
        validate_transport_manifest(document)


def test_offboard_minimum_cannot_exceed_configured_maximum_rate():
    document = _document()
    topic = next(topic for topic in document["topics"] if topic["role"] == "offboard_mode")
    topic["minimum_stream_rate_hz"] = topic["configured_max_rate_hz"] + 1.0
    with pytest.raises(ValueError, match="minimum_stream_rate_hz exceeds configured_max_rate_hz"):
        validate_transport_manifest(document)


def test_offboard_enablement_and_missing_control_topics_fail_closed():
    document = _document()
    document["offboard_commands_enabled"] = True
    with pytest.raises(ValueError, match="offboard_commands_enabled=false"):
        validate_transport_manifest(document)
    document = _document()
    document["topics"] = [
        topic for topic in document["topics"] if topic["role"] != "offboard_mode"
    ]
    with pytest.raises(ValueError, match="offboard mode and trajectory setpoint"):
        validate_transport_manifest(document)


def test_nonfinite_json_is_rejected(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text('{"configured_max_rate_hz": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite value NaN"):
        load_transport_manifest(path)
