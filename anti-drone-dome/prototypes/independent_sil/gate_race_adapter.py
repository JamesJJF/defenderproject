"""Dry-run gate-race independent-SIL adapter and evidence validation.

No simulator command is executed by this module. It cannot import or modify a
controller, production runtime, actuator, or flight-authorization state.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re

MAX_RESULT_BYTES = 20_000_000
TRACKS = ("easy", "medium", "hard", "hall")
REASONS = ("finished", "gate hit", "ground hit", "time limit")
TOP_FIELDS = {"version", "track", "team", "seeds", "races"}
RACE_FIELDS = {"seed", "reason", "gates", "time", "late", "skipped", "commands", "sha256"}
TEAM_PATTERN = re.compile(r"[A-Za-z0-9 ._-]{1,40}")


def acceptance_matrix():
    """Return the dry-run independent-SIL entry/exit evidence matrix."""
    rows = [
        ("ENV-001", "Exact independent simulator commit, uv.lock, dependency and result identity", "Simulator identity hashes and external revision", "PLANNED", "Configuration manager"),
        ("PLANT-001", "Independent RotorPy plant, track and seed coverage with no tuning on evaluation seeds", "Four tracks, ten races per track, raw commands and outcomes", "PLANNED", "Simulation/V&V lead"),
        ("SENSOR-001", "Bias, noise, NaN/wild samples, image delay and perception dropout coverage", "Seeded fault logs, invalid/freshness/dropout counters", "PLANNED", "Perception lead"),
        ("TRACK-001", "Estimator accuracy and covariance validity on independent streams", "Position/velocity RMSE and fused/block NEES on fresh seeds", "BLOCKED", "GNC/estimation lead"),
        ("CONT-001", "Track and recovery continuity without unreported resets or stale estimates", "Recovery traces, reset jumps, post-reset acceptance and trace agreement", "BLOCKED", "Validation lead"),
        ("REPLAY-001", "Independent command replay and artifact integrity", "External gate-race verify result, command checksums and immutable artifact hash", "PLANNED", "Independent V&V"),
        ("TRANSPORT-001", "Bounded UDP reassembly, freshness and loss accounting", "Pending-frame caps/expiry, malformed/loss/duplicate/stale counters", "BLOCKED", "Avionics lead"),
        ("TIMING-001", "Host-only stage and end-to-end timing with no real-time claim", "p50/p95/p99/max samples under recorded host load", "PLANNED", "Embedded lead"),
        ("HITL-001", "No evidence-tier promotion until P2 SIL and P3 Orin gates pass", "Signed P2/P3 evidence and physical test authorization", "BLOCKED", "System owner and independent V&V"),
    ]
    return [
        {
            "id": identifier,
            "requirement": requirement,
            "objective_evidence": evidence,
            "current_status": status,
            "approver": approver,
        }
        for identifier, requirement, evidence, status, approver in rows
    ]


def _sha256_file(path):
    return sha256(path.read_bytes()).hexdigest()


def build_plan(simulator_root, output_root, *, track="easy", races=10, team="blue-shadow", source_revision="UNVERIFIED"):
    """Build commands and evidence requirements without executing them."""
    simulator_root = Path(simulator_root).resolve()
    output_root = Path(output_root).resolve()
    if not simulator_root.is_dir():
        raise ValueError("simulator_root must be an existing directory")
    if track not in TRACKS:
        raise ValueError(f"track must be one of {TRACKS}")
    if isinstance(races, bool) or not isinstance(races, int) or not 1 <= races <= 10:
        raise ValueError("races must be an integer from 1 to 10")
    if not isinstance(team, str) or not TEAM_PATTERN.fullmatch(team):
        raise ValueError("team must contain 1-40 permitted characters")
    if not isinstance(source_revision, str) or not source_revision.strip():
        raise ValueError("source_revision must be non-empty")
    result_path = output_root / f"{team}-{track}.json"
    identity = {}
    for name in ("pyproject.toml", "uv.lock", "gate_race/__init__.py"):
        path = simulator_root / name
        identity[name] = {"present": path.is_file(), "sha256": _sha256_file(path) if path.is_file() else None}
    return {
        "schema": "aegis.independent-sil-plan.v1",
        "mode": "DRY_RUN_ONLY",
        "simulator_root": str(simulator_root),
        "source_revision": source_revision,
        "identity_files": identity,
        "track": track,
        "races": races,
        "ranked_result": races == 10,
        "team": team,
        "result_artifact": str(result_path),
        "commands": {
            "simulator": ["uv", "run", "gate-race", "--track", track, "--seeds", str(races), "--team", team, "--out", str(result_path)],
            "example_client": ["uv", "run", "examples/client.py"],
            "verify": ["uv", "run", "gate-race", "verify", str(result_path)],
        },
        "execution": {
            "enabled": False,
            "operator_required_before_any_run": True,
            "controller_integration": False,
            "production_coupling": False,
            "actuation_authorized": False,
        },
        "acceptance_matrix": acceptance_matrix(),
        "interpretation": (
            "Planning and artifact validation only. No simulator, client, verifier, controller, "
            "production runtime, actuator, Orin, PX4, HITL, or flight action is executed. "
            "External replay verification and independent review are still required."
        ),
    }


def write_plan(plan, output_path):
    """Write a dry-run plan atomically as strict JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    return output_path


def _finite_number(value, low, high):
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high


def _command_checksum(commands):
    return sha256(json.dumps(commands, separators=(",", ":")).encode()).hexdigest()


def _reject_constant(value):
    raise ValueError(f"non-finite JSON constant {value}")


def validate_result_artifact(path):
    """Validate structure and command hashes, without claiming replay verification."""
    path = Path(path)
    if not path.is_file():
        raise ValueError("result artifact does not exist")
    size = path.stat().st_size
    if size > MAX_RESULT_BYTES:
        raise ValueError("result artifact exceeds 20 MB")
    try:
        result = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        raise ValueError(f"invalid result JSON: {exc}") from exc
    if not isinstance(result, dict) or set(result) != TOP_FIELDS:
        raise ValueError("incorrect top-level result fields")
    if result["track"] not in TRACKS:
        raise ValueError("unknown result track")
    if not isinstance(result["team"], str) or not TEAM_PATTERN.fullmatch(result["team"]):
        raise ValueError("invalid team")
    races = result["races"]
    seeds = result["seeds"]
    if seeds != list(range(10)) or any(type(seed) is not int for seed in seeds):
        raise ValueError("seeds must be integers 0 through 9")
    if not isinstance(races, list) or len(races) != 10:
        raise ValueError("exactly ten races are required")
    for index, race in enumerate(races):
        if not isinstance(race, dict) or set(race) != RACE_FIELDS:
            raise ValueError(f"race {index}: incorrect fields")
        if type(race["seed"]) is not int or race["seed"] != index:
            raise ValueError(f"race {index}: seed mismatch")
        if race["reason"] not in REASONS:
            raise ValueError(f"race {index}: invalid reason")
        if type(race["gates"]) is not int or not 0 <= race["gates"] <= 1000:
            raise ValueError(f"race {index}: invalid gate count")
        if not _finite_number(race["time"], 0.0, 120.1):
            raise ValueError(f"race {index}: invalid time")
        if not _finite_number(race["late"], 0.0, 0.1):
            raise ValueError(f"race {index}: invalid or excessive lateness")
        if not _finite_number(race["skipped"], 0.0, 1.0):
            raise ValueError(f"race {index}: invalid skipped-image fraction")
        commands = race["commands"]
        if not isinstance(commands, list) or not commands:
            raise ValueError(f"race {index}: commands must be non-empty")
        previous = -1
        for command in commands:
            if not isinstance(command, list) or len(command) != 5:
                raise ValueError(f"race {index}: command must contain five values")
            step, thrust, *rates = command
            if type(step) is not int or step <= previous:
                raise ValueError(f"race {index}: command steps must strictly increase")
            if not _finite_number(thrust, 0.0, 1.0) or not all(
                _finite_number(rate, -3.4028235e38, 3.4028235e38) for rate in rates
            ):
                raise ValueError(f"race {index}: invalid command value")
            previous = step
        if race["sha256"] != _command_checksum(commands):
            raise ValueError(f"race {index}: command checksum mismatch")
    return {
        "schema": "aegis.independent-sil-artifact-review.v1",
        "artifact": str(path.resolve()),
        "artifact_sha256": _sha256_file(path),
        "artifact_bytes": size,
        "track": result["track"],
        "team": result["team"],
        "races": len(races),
        "structure_valid": True,
        "command_sha256_valid": True,
        "external_replay_verification_required": True,
        "gate_race_replay_verified": False,
        "hitl_or_flight_verified": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    plan_parser = subparsers.add_parser("plan")
    plan_parser.add_argument("--simulator-root", type=Path, required=True)
    plan_parser.add_argument("--output-root", type=Path, required=True)
    plan_parser.add_argument("--track", choices=TRACKS, default="easy")
    plan_parser.add_argument("--races", type=int, default=10)
    plan_parser.add_argument("--team", default="blue-shadow")
    plan_parser.add_argument("--source-revision", default="UNVERIFIED")
    verify_parser = subparsers.add_parser("verify-structure")
    verify_parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        plan = build_plan(
            args.simulator_root, args.output_root, track=args.track,
            races=args.races, team=args.team, source_revision=args.source_revision,
        )
        output = write_plan(plan, args.output_root / "independent_sil_plan.json")
        print(json.dumps({"plan": str(output), "execution_enabled": False}, indent=2))
    else:
        print(json.dumps(validate_result_artifact(args.artifact), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
