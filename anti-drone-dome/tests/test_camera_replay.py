"""Deterministic camera delay/dropout and replay-verification regressions."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from prototypes.camera_replay.benchmark import main
from prototypes.camera_replay.replay import (
    CameraConfig,
    build_recording,
    simulate_camera,
    verify_replay,
)


def _digest(document):
    payload = dict(document)
    payload.pop("sha256", None)
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def test_default_trace_is_deterministic_and_json_round_trips():
    first = build_recording()
    second = build_recording()
    assert first == second
    encoded = json.dumps(first, allow_nan=False)
    assert verify_replay(json.loads(encoded))["valid"]


def test_default_ab_counts_and_delay_bounds_are_exact():
    recording = build_recording()
    summary = recording["summary"]
    assert summary["delivered_frames"] == 29
    assert summary["dropped_captures"] == 3
    assert summary["forced_drops"] == 2
    assert summary["backpressure_drops"] == 1
    assert summary["max_pending_depth"] == 3
    assert summary["timestamp_gap_count"] == 4
    assert summary["arrival_reset"]["stale_accepted_frames"] == 2
    assert summary["arrival_reset"]["accepted_capture_age_max_steps"] == 24
    assert summary["capture_time"]["accepted_frames"] == 27
    assert summary["capture_time"]["stale_accepted_frames"] == 0
    assert summary["capture_time"]["rejected_stale_frames"] == 2
    assert summary["capture_time"]["accepted_capture_age_max_steps"] == 8


def test_delivered_ids_are_consecutive_but_capture_time_reveals_drops():
    recording = build_recording()
    frames = recording["frames"]
    assert [frame["frame_id"] for frame in frames] == list(range(len(frames)))
    assert len({frame["capture_index"] for frame in frames}) == len(frames)
    accounted = {frame["capture_index"] for frame in frames} | {
        drop["capture_index"] for drop in recording["drops"]
    }
    assert accounted == set(range(32))
    assert recording["summary"]["consecutive_frame_ids"]
    assert recording["summary"]["timestamp_gap_count"] > 0


def test_capture_time_is_preserved_and_base_delay_is_never_shortened():
    config = CameraConfig()
    frames, _, _ = simulate_camera(config)
    assert frames
    for frame in frames:
        age = frame["delivery_step"] - frame["capture_step"]
        assert age >= config.render_delay_steps
    assert max(frame["delivery_step"] - frame["capture_step"] for frame in frames) == 24


def test_pending_queue_is_bounded_and_backpressure_is_explicit():
    config = CameraConfig()
    _, drops, stats = simulate_camera(config)
    assert stats["max_pending_depth"] <= config.max_pending
    backpressure = [drop for drop in drops if drop["reason"] == "backpressure"]
    assert len(backpressure) == 1
    assert backpressure[0]["pending_depth"] == config.max_pending


def test_capture_time_policy_rejects_only_frames_above_age_budget():
    recording = build_recording()
    config = CameraConfig()
    stale = [
        frame for frame in recording["frames"]
        if frame["delivery_step"] - frame["capture_step"] > config.max_age_steps
    ]
    assert len(stale) == 2
    assert recording["summary"]["capture_time"]["rejected_stale_frames"] == len(stale)
    assert recording["summary"]["arrival_reset"]["stale_accepted_frames"] == len(stale)


def test_valid_replay_has_explicit_proof_limits_and_no_actuation():
    result = verify_replay(build_recording())
    assert result["schema"] == "aegis.camera-replay-validation.v1"
    assert result["valid"]
    assert result["reasons"] == []
    assert "no authenticity" in result["proof_scope"]
    assert result["hardware_actuation_authorized"] is False


def test_replay_detects_frame_tampering_even_with_recomputed_checksum():
    recording = copy.deepcopy(build_recording())
    recording["frames"][0]["delivery_step"] += 1
    recording["sha256"] = _digest(recording)
    result = verify_replay(recording)
    assert not result["valid"]
    assert "frame/drop trace does not match deterministic replay" in result["reasons"]


def test_replay_detects_summary_tampering_even_with_recomputed_checksum():
    recording = copy.deepcopy(build_recording())
    recording["summary"]["capture_time"]["accepted_frames"] += 1
    recording["sha256"] = _digest(recording)
    result = verify_replay(recording)
    assert not result["valid"]
    assert "summary does not match deterministic replay" in result["reasons"]


def test_replay_distinguishes_boolean_and_integer_summary_values():
    recording = copy.deepcopy(build_recording())
    recording["summary"]["backpressure_drops"] = True  # Python equality would treat True == 1.
    recording["summary"]["consecutive_frame_ids"] = 1  # JSON equality must not treat 1 == true.
    recording["sha256"] = _digest(recording)
    result = verify_replay(recording)
    assert not result["valid"]
    assert "summary does not match deterministic replay" in result["reasons"]


def test_proof_scope_cannot_be_promoted_by_recomputing_checksum():
    recording = copy.deepcopy(build_recording())
    recording["proof_scope"] = "hardware and flight evidence"
    recording["sha256"] = _digest(recording)
    result = verify_replay(recording)
    assert not result["valid"]
    assert "proof_scope does not match the versioned replay contract" in result["reasons"]


def test_checksum_mismatch_and_nonfinite_values_fail_closed():
    recording = copy.deepcopy(build_recording())
    recording["sha256"] = "0" * 64
    assert "checksum does not match recording" in verify_replay(recording)["reasons"]
    recording = copy.deepcopy(build_recording())
    recording["summary"]["arrival_reset"]["accepted_capture_age_p95_steps"] = float("nan")
    assert not verify_replay(recording)["valid"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"capture_count": 0},
        {"forced_drops": (0, 0)},
        {"forced_drops": (32,)},
        {"delay_overrides": ((2, 7),)},
        {"delay_overrides": ((2, 24), (2, 25))},
    ],
)
def test_invalid_camera_configuration_is_rejected(overrides):
    with pytest.raises(ValueError):
        CameraConfig(**overrides)


def test_cli_writes_verifiable_recording(tmp_path, capsys):
    output = tmp_path / "camera-replay.json"
    assert main(["--output", str(output)]) == 0
    document = json.loads(output.read_text(encoding="utf-8"))
    assert verify_replay(document)["valid"]
    printed = json.loads(capsys.readouterr().out)
    assert printed["verification"]["valid"]


def test_prototype_has_no_production_imports():
    source = (
        Path(__file__).parents[1] / "prototypes" / "camera_replay" / "replay.py"
    ).read_text(encoding="utf-8")
    forbidden = ("from sensors", "from guidance", "from integration", "from comms")
    assert not any(line.startswith(forbidden) for line in source.splitlines())
