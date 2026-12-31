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


def test_v18_evidence_is_pending_by_default():
    summary = load_transport_manifest(MANIFEST)
    assert summary["v18_pending_sections"] == 6
    assert summary["v18_measured_sections"] == 0


def test_v18_signing_requires_disarm_and_no_encryption():
    document = _document()
    document["px4_v18"]["signing"]["key_change_requires_disarm"] = False
    with pytest.raises(ValueError, match="key_change_requires_disarm"):
        validate_transport_manifest(document)
    document = _document()
    document["px4_v18"]["signing"]["encryption_enabled"] = True
    with pytest.raises(ValueError, match="encryption_enabled"):
        validate_transport_manifest(document)


def test_v18_sbom_measured_requires_artifact_and_exact_hash():
    document = _document()
    sbom = document["px4_v18"]["sbom"]
    sbom["evidence_status"] = "measured"
    with pytest.raises(ValueError, match="artifact"):
        validate_transport_manifest(document)
    sbom["artifact"] = "firmware.spdx.json"
    with pytest.raises(ValueError, match="sha256"):
        validate_transport_manifest(document)
    sbom["sha256"] = "a" * 64
    assert validate_transport_manifest(document)["v18_measured_sections"] == 1


def test_v18_estimator_measured_requires_fusion_masks():
    document = _document()
    estimator = document["px4_v18"]["estimator"]
    estimator["evidence_status"] = "measured"
    with pytest.raises(ValueError, match="fusion_status"):
        validate_transport_manifest(document)
    estimator["fusion_status"] = {"intended_mask": 3, "active_mask": 1}
    assert validate_transport_manifest(document)["v18_measured_sections"] == 1


def test_v18_continuity_and_bench_require_observed_pass():
    document = _document()
    continuity = document["px4_v18"]["continuity"]
    continuity["new_source_port_rediscovery_seconds"] = 2.0
    with pytest.raises(ValueError, match="new_source_port_rediscovery_seconds"):
        validate_transport_manifest(document)
    document = _document()
    bench = document["px4_v18"]["bench"]
    bench["evidence_status"] = "measured"
    bench["report"] = {"path": "bench/report.json", "status": "SKIP"}
    with pytest.raises(ValueError, match="status must be PASS"):
        validate_transport_manifest(document)
    bench["report"]["status"] = "PASS"
    assert validate_transport_manifest(document)["v18_measured_sections"] == 1


def test_v18_block_is_required():
    document = _document()
    del document["px4_v18"]
    with pytest.raises(ValueError, match="px4_v18"):
        validate_transport_manifest(document)


def test_v18_runbooks_document_matching_gates():
    acceptance = (Path(ROOT) / "documentation" / "validation" / "orin-sm87-hitl-acceptance.md").read_text(encoding="utf-8")
    evidence_track = (Path(ROOT) / "documentation" / "validation" / "orin-full3d-evidence-track.md").read_text(encoding="utf-8")
    for required in (
        "MAVLink signing", "SPDX 2.3", "EKF2_SENS_EN",
        "ESTIMATOR_SENSOR_FUSION_STATUS", "SENS_GPS0_DELAY", "SENS_GPS1_DELAY",
        "PPS_CAP_GPS_ID", "NaN-thrust", "new-source-port rediscovery after 3 s",
        "MAV_CMD_REQUEST_MESSAGE", "px4bench", "pwm_out_sim", "MISSION_ITEM_INT",
        "v18_pending_sections=6", "v18_measured_sections=0",
    ):
        assert required in acceptance or required in evidence_track
    for runbook in (acceptance, evidence_track):
        assert "offboard_commands_enabled=false" in runbook
        assert "HITL-BLOCKED" in runbook
        assert "main" in runbook.lower()


def test_v18_signing_measured_requires_provisioned_key_and_hashed_artifact():
    document = _document()
    signing = document["px4_v18"]["signing"]
    signing["evidence_status"] = "measured"
    with pytest.raises(ValueError, match="key_provisioning_status=provisioned"):
        validate_transport_manifest(document)
    signing["key_provisioning_status"] = "unverified"
    with pytest.raises(ValueError, match="key_provisioning_status=provisioned"):
        validate_transport_manifest(document)
    signing["key_provisioning_status"] = "provisioned"
    with pytest.raises(ValueError, match="artifact"):
        validate_transport_manifest(document)
    signing["artifact"] = "signing/evidence.json"
    with pytest.raises(ValueError, match="sha256"):
        validate_transport_manifest(document)
    signing["sha256"] = "a" * 64
    assert validate_transport_manifest(document)["v18_measured_sections"] == 1


def test_v18_continuity_measured_rejects_empty_or_blank_faults():
    document = _document()
    continuity = document["px4_v18"]["continuity"]
    continuity["evidence_status"] = "measured"
    for faults in ([], ["", "   "]):
        continuity["observed_faults"] = faults
        with pytest.raises(ValueError, match="non-empty observed_faults"):
            validate_transport_manifest(document)
    continuity["observed_faults"] = ["invalid-attitude"]
    assert validate_transport_manifest(document)["v18_measured_sections"] == 1


def test_v18_hitl_measured_requires_hashed_artifact():
    document = _document()
    hitl = document["px4_v18"]["hitl"]
    hitl["evidence_status"] = "measured"
    with pytest.raises(ValueError, match="artifact"):
        validate_transport_manifest(document)
    hitl["artifact"] = "hitl/module-and-calibration-evidence.json"
    with pytest.raises(ValueError, match="sha256"):
        validate_transport_manifest(document)
    hitl["sha256"] = "b" * 64
    assert validate_transport_manifest(document)["v18_measured_sections"] == 1
