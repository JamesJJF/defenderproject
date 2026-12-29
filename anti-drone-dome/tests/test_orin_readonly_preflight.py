"""Read-only Orin evidence-capture regressions."""

import hashlib
import json
from pathlib import Path

import pytest

from scripts.orin_readonly_preflight import SCHEMA, capture_preflight


def _success(argv, cwd):
    return {"returncode": 0, "stdout": f"native:{argv[0]}\n", "stderr": "", "error": None}


def test_capture_hashes_raw_evidence_without_system_changes(tmp_path):
    calls = []

    def runner(argv, cwd):
        calls.append(argv)
        return _success(argv, cwd)

    native = tmp_path / "native.txt"
    native.write_text("R39 (release)\n", encoding="utf-8")
    output = tmp_path / "evidence"
    manifest = capture_preflight(
        output,
        repo_root=tmp_path,
        runner=runner,
        file_paths=[native],
    )
    assert manifest["schema"] == SCHEMA
    assert manifest["status"] == "CAPTURED"
    assert manifest["read_only_system"] is True
    assert manifest["hardware_actuation_authorized"] is False
    assert manifest["offboard_commands_sent"] is False
    assert manifest["configuration_changes"] == []
    assert all(argv[0] != "sudo" for argv in calls)
    assert all("--store" not in argv and "--restore" not in argv for argv in calls)
    assert not manifest["unavailable_or_failed_commands"]
    assert len(manifest["native_files"]) == 1
    sums = (output / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    assert any(line.endswith("manifest.json") for line in sums)
    for line in sums:
        digest, relative = line.split("  ", 1)
        assert digest == hashlib.sha256((output / relative).read_bytes()).hexdigest()


def test_missing_native_tool_is_recorded_not_promoted_to_pass(tmp_path):
    def runner(argv, cwd):
        if argv[0] == "nvpmodel":
            return {"returncode": None, "stdout": "", "stderr": "", "error": "not found"}
        return _success(argv, cwd)

    manifest = capture_preflight(tmp_path / "out", repo_root=tmp_path, runner=runner, file_paths=[])
    assert manifest["status"] == "CAPTURED"
    assert manifest["unavailable_or_failed_commands"] == ["power-mode"]
    command = next(item for item in manifest["commands"] if item["name"] == "power-mode")
    assert command["returncode"] is None
    assert command["error"] == "not found"


def test_tf_capture_is_opt_in_and_static_qos_is_latched(tmp_path):
    calls = []

    def runner(argv, cwd):
        calls.append(argv)
        return _success(argv, cwd)

    capture_preflight(tmp_path / "default", repo_root=tmp_path, runner=runner, file_paths=[])
    assert not any(argv[0] == "ros2" for argv in calls)
    calls.clear()
    capture_preflight(
        tmp_path / "tf",
        repo_root=tmp_path,
        runner=runner,
        file_paths=[],
        ros2_tf=True,
        base_frame="base_link",
        lidar_frame="lidar",
    )
    static_echo = next(argv for argv in calls if "/tf_static" in argv and "echo" in argv)
    assert "transient_local" in static_echo
    assert "reliable" in static_echo
    monitor = next(argv for argv in calls if "tf2_monitor" in argv)
    assert monitor[-2:] == ["base_link", "lidar"]


def test_bounded_tf_monitor_timeout_is_expected(tmp_path):
    def runner(argv, cwd):
        if "tf2_monitor" in argv or "hz" in argv:
            return {
                "returncode": None,
                "stdout": "partial rate sample\n",
                "stderr": "",
                "error": "command exceeded the 8 s read-only capture timeout",
            }
        return _success(argv, cwd)

    manifest = capture_preflight(
        tmp_path / "tf-timeout",
        repo_root=tmp_path,
        runner=runner,
        file_paths=[],
        ros2_tf=True,
    )
    timed = [item for item in manifest["commands"] if item["expected_timeout"]]
    assert {item["name"] for item in timed} == {"tf-dynamic-rate", "tf-lidar-monitor"}
    assert manifest["unavailable_or_failed_commands"] == []


def test_capture_refuses_to_overwrite_existing_manifest(tmp_path):
    output = tmp_path / "evidence"
    capture_preflight(output, repo_root=tmp_path, runner=_success, file_paths=[])
    with pytest.raises(FileExistsError):
        capture_preflight(output, repo_root=tmp_path, runner=_success, file_paths=[])
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == SCHEMA


def test_frame_validation_fails_before_capture(tmp_path):
    with pytest.raises(ValueError):
        capture_preflight(
            tmp_path / "invalid",
            repo_root=tmp_path,
            runner=_success,
            file_paths=[],
            base_frame="lidar",
            lidar_frame="lidar",
        )
    assert not (tmp_path / "invalid" / "manifest.json").exists()
