from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest

from prototypes.independent_sil.gate_race_adapter import (
    acceptance_matrix,
    build_plan,
    validate_result_artifact,
    write_plan,
)


def simulator_tree(tmp_path):
    root = tmp_path / "gate-race-sim"
    (root / "gate_race").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    (root / "uv.lock").write_text("lock\n", encoding="utf-8")
    (root / "gate_race" / "__init__.py").write_text("VERSION='0.3.0'\n", encoding="utf-8")
    return root


def result_document(team="blue-shadow"):
    races = []
    for seed in range(10):
        commands = [[0, 0.25, 0.0, 0.0, 0.0]]
        races.append({
            "seed": seed,
            "reason": "finished",
            "gates": 1,
            "time": 1.0,
            "late": 0.0,
            "skipped": 0.0,
            "commands": commands,
            "sha256": sha256(json.dumps(commands, separators=(",", ":")).encode()).hexdigest(),
        })
    return {
        "version": "0.3.0",
        "track": "easy",
        "team": team,
        "seeds": list(range(10)),
        "races": races,
    }


def test_plan_is_dry_run_with_identity_and_acceptance_matrix(tmp_path):
    root = simulator_tree(tmp_path)
    plan = build_plan(root, tmp_path / "evidence", source_revision="test-revision")
    assert plan["mode"] == "DRY_RUN_ONLY"
    assert plan["execution"]["enabled"] is False
    assert plan["execution"]["controller_integration"] is False
    assert plan["execution"]["production_coupling"] is False
    assert plan["execution"]["actuation_authorized"] is False
    assert plan["ranked_result"] is True
    assert plan["identity_files"]["uv.lock"]["sha256"] is not None
    assert plan["commands"]["simulator"][:3] == ["uv", "run", "gate-race"]
    assert plan["commands"]["verify"][:4] == ["uv", "run", "gate-race", "verify"]
    identifiers = {row["id"] for row in plan["acceptance_matrix"]}
    assert identifiers == {
        "ENV-001", "PLANT-001", "SENSOR-001", "TRACK-001", "CONT-001",
        "REPLAY-001", "TRANSPORT-001", "TIMING-001", "HITL-001",
    }
    output = write_plan(plan, tmp_path / "evidence" / "independent_sil_plan.json")
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["execution"]["enabled"] is False


def test_valid_result_structure_and_command_hashes_do_not_claim_replay(tmp_path):
    artifact = tmp_path / "result.json"
    artifact.write_text(json.dumps(result_document()), encoding="utf-8")
    review = validate_result_artifact(artifact)
    assert review["structure_valid"] is True
    assert review["command_sha256_valid"] is True
    assert review["external_replay_verification_required"] is True
    assert review["gate_race_replay_verified"] is False
    assert review["hitl_or_flight_verified"] is False
    assert review["artifact_sha256"] == sha256(artifact.read_bytes()).hexdigest()


def test_checksum_mismatch_and_invalid_values_fail_closed(tmp_path):
    document = result_document()
    document["races"][0]["commands"][0][1] = 0.5
    artifact = tmp_path / "bad-checksum.json"
    artifact.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        validate_result_artifact(artifact)

    document = result_document()
    document["races"][0]["late"] = 0.2
    artifact.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="lateness"):
        validate_result_artifact(artifact)

    document = result_document()
    document["races"][0]["commands"].append([0, 0.25, 0.0, 0.0, 0.0])
    artifact.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="strictly increase"):
        validate_result_artifact(artifact)


def test_nonfinite_missing_and_oversized_artifacts_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        validate_result_artifact(tmp_path / "missing.json")
    nonfinite = tmp_path / "nan.json"
    nonfinite.write_text('{"version": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        validate_result_artifact(nonfinite)
    oversized = tmp_path / "oversized.json"
    oversized.write_bytes(b" " * (20_000_001))
    with pytest.raises(ValueError, match="exceeds 20 MB"):
        validate_result_artifact(oversized)


def test_invalid_plan_inputs_and_matrix_status(tmp_path):
    root = simulator_tree(tmp_path)
    with pytest.raises(ValueError, match="track"):
        build_plan(root, tmp_path / "out", track="unknown")
    with pytest.raises(ValueError, match="races"):
        build_plan(root, tmp_path / "out", races=0)
    with pytest.raises(ValueError, match="team"):
        build_plan(root, tmp_path / "out", team="bad/team")
    with pytest.raises(ValueError, match="source_revision"):
        build_plan(root, tmp_path / "out", source_revision=" ")
    with pytest.raises(ValueError, match="existing directory"):
        build_plan(tmp_path / "missing", tmp_path / "out")
    statuses = {row["id"]: row["current_status"] for row in acceptance_matrix()}
    assert statuses["TRACK-001"] == "BLOCKED"
    assert statuses["CONT-001"] == "BLOCKED"
    assert statuses["TRANSPORT-001"] == "BLOCKED"
    assert statuses["HITL-001"] == "BLOCKED"


def test_cli_plan_writes_no_execution_artifact(tmp_path):
    root = simulator_tree(tmp_path)
    output = tmp_path / "evidence"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "prototypes.independent_sil.gate_race_adapter",
            "plan",
            "--simulator-root",
            str(root),
            "--output-root",
            str(output),
            "--source-revision",
            "test-revision",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["execution_enabled"] is False
    plan = json.loads((output / "independent_sil_plan.json").read_text(encoding="utf-8"))
    assert plan["execution"]["enabled"] is False
