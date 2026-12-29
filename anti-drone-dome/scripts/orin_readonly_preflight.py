"""Capture read-only Orin bench evidence without changing system configuration.

The output directory is the only intended write target. No sudo, shell, clock
lock, power-mode change, device initialization, mission command, or actuation is
performed. Missing tools and permission errors are evidence, not a PASS.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import glob
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

SCHEMA = "aegis.orin-readonly-preflight.v1"
_TIMEOUT_EVIDENCE = {"tf-dynamic-rate", "tf-lidar-monitor"}
_TIMER_CODE = """import json, time
samples = []
previous = time.perf_counter_ns()
for _ in range(10000):
    current = time.perf_counter_ns()
    if current > previous:
        samples.append(current - previous)
    previous = current
minimum = min(samples) if samples else None
print(json.dumps({
    'minimum_nonzero_increment_ns': minimum,
    'minimum_nonzero_increment_ms': minimum / 1e6 if minimum is not None else None,
}))
"""

_FILE_PATTERNS = (
    "/etc/nv_tegra_release",
    "/usr/local/cuda/version",
    "/usr/local/cuda/version.json",
    "/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq",
    "/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_max_freq",
    "/sys/class/thermal/thermal_zone*/type",
    "/sys/class/thermal/thermal_zone*/temp",
    "/sys/class/devfreq/*/cur_freq",
    "/sys/kernel/debug/bpmp/debug/clk/emc/rate",
    "/sys/devices/platform/17000000.gpu/tpc_pg_mask",
)


def _commands(repo_root: Path, ros2_tf: bool, base_frame: str, lidar_frame: str):
    package_format = "${binary:Package}\\t${Version}\\n"
    commands = [
        ("git-revision", ["git", "rev-parse", "HEAD"], repo_root),
        ("git-status", ["git", "status", "--short"], repo_root),
        ("kernel", ["uname", "-srmo"], None),
        ("jetpack-package", ["dpkg-query", "-W", f"-f={package_format}", "nvidia-jetpack"], None),
        ("cuda-compiler", ["nvcc", "--version"], None),
        (
            "tensorrt-packages",
            ["dpkg-query", "-W", f"-f={package_format}", "tensorrt", "libnvinfer10", "libnvinfer-dev"],
            None,
        ),
        ("tensorrt-python", ["python3", "-c", "import tensorrt; print(tensorrt.__version__)"], None),
        (
            "gpu-identity",
            ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
            None,
        ),
        ("power-mode", ["nvpmodel", "-q", "--verbose"], None),
        ("clock-state", ["jetson_clocks", "--show"], None),
        ("chrony-tracking", ["chronyc", "tracking"], None),
        ("chrony-sources", ["chronyc", "sources", "-v"], None),
        ("timer-resolution", [sys.executable, "-c", _TIMER_CODE], None),
    ]
    if ros2_tf:
        commands.extend([
            ("tf-topic", ["ros2", "topic", "info", "/tf", "--verbose"], None),
            ("tf-static-topic", ["ros2", "topic", "info", "/tf_static", "--verbose"], None),
            (
                "tf-static-latched-sample",
                [
                    "ros2", "topic", "echo", "--once",
                    "--qos-reliability", "reliable",
                    "--qos-durability", "transient_local", "/tf_static",
                ],
                None,
            ),
            ("tf-dynamic-rate", ["ros2", "topic", "hz", "/tf"], None),
            (
                "tf-lidar-monitor",
                ["ros2", "run", "tf2_ros", "tf2_monitor", base_frame, lidar_frame],
                None,
            ),
        ])
    return commands


def _run_command(argv, cwd):
    try:
        completed = subprocess.run(
            argv,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=8.0,
            check=False,
            shell=False,
        )
        return {
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
            "error": None,
        }
    except FileNotFoundError as exc:
        return {"returncode": None, "stdout": "", "stderr": "", "error": str(exc)}
    except subprocess.TimeoutExpired as exc:
        return {
            "returncode": None,
            "stdout": _as_text(exc.stdout),
            "stderr": _as_text(exc.stderr),
            "error": "command exceeded the 8 s read-only capture timeout",
        }
    except OSError as exc:
        return {"returncode": None, "stdout": "", "stderr": "", "error": str(exc)}


def _as_text(value):
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return {
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size,
    }



def capture_preflight(
    output: Path,
    *,
    repo_root: Path,
    ros2_tf: bool = False,
    base_frame: str = "base_link",
    lidar_frame: str = "lidar_frame",
    runner=None,
    file_paths=None,
):
    """Write a manifest, raw command output, native files, and SHA256SUMS."""
    output = Path(output)
    repo_root = Path(repo_root)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"refusing to overwrite existing evidence: {manifest_path}")
    if not base_frame or not lidar_frame or base_frame == lidar_frame:
        raise ValueError("base_frame and lidar_frame must be non-empty and distinct")
    output.mkdir(parents=True, exist_ok=True)
    raw_dir = output / "raw"
    raw_dir.mkdir(exist_ok=True)
    runner = runner or _run_command
    command_results = []
    unavailable = []
    for index, (name, argv, cwd) in enumerate(_commands(repo_root, ros2_tf, base_frame, lidar_frame), start=1):
        started = time.perf_counter_ns()
        result = runner(argv, cwd)
        duration_ms = (time.perf_counter_ns() - started) / 1e6
        stem = f"{index:02d}-{name}"
        stdout_path = _write_text(raw_dir / f"{stem}.stdout.txt", result["stdout"])
        stderr_path = _write_text(raw_dir / f"{stem}.stderr.txt", result["stderr"])
        returncode = result["returncode"]
        expected_timeout = name in _TIMEOUT_EVIDENCE and result["error"] == (
            "command exceeded the 8 s read-only capture timeout"
        )
        if returncode != 0 and not expected_timeout:
            unavailable.append(name)
        command_results.append({
            "name": name,
            "argv": argv,
            "cwd": str(cwd) if cwd else None,
            "returncode": returncode,
            "duration_ms": duration_ms,
            "expected_timeout": expected_timeout,
            "error": result["error"],
            "stdout": stdout_path,
            "stderr": stderr_path,
        })

    paths = sorted({str(path) for path in file_paths}) if file_paths is not None else sorted({
        path
        for pattern in _FILE_PATTERNS
        for path in glob.glob(pattern)
    })
    file_results = []
    for index, source in enumerate(paths, start=1):
        source_path = Path(source)
        destination = raw_dir / f"native-{index:03d}-{source_path.name}.txt"
        try:
            text = source_path.read_text(encoding="utf-8")
            error = None
        except (OSError, UnicodeError) as exc:
            text = ""
            error = str(exc)
        captured = _write_text(destination, text)
        file_results.append({
            "source": str(source_path),
            "error": error,
            "capture": captured,
        })

    manifest = {
        "schema": SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "CAPTURED",
        "read_only_system": True,
        "hardware_actuation_authorized": False,
        "offboard_commands_sent": False,
        "configuration_changes": [],
        "commands": command_results,
        "native_files": file_results,
        "unavailable_or_failed_commands": unavailable,
        "interpretation": (
            "Evidence capture only. CAPTURED is not ENV-PASS, HITL-PASS, real-time, "
            "or flight readiness. Review every raw result against the target contract."
        ),
    }
    manifest_text = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    _write_text(manifest_path, manifest_text)
    files_to_hash = sorted(path for path in output.rglob("*") if path.is_file() and path.name != "SHA256SUMS")
    sums = "".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(output).as_posix()}\n"
        for path in files_to_hash
    )
    _write_text(output / "SHA256SUMS", sums)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--ros2-tf", action="store_true", help="Add read-only ROS 2 topic/TF subscribers")
    parser.add_argument("--base-frame", default="base_link")
    parser.add_argument("--lidar-frame", default="lidar_frame")
    args = parser.parse_args()
    manifest = capture_preflight(
        args.output,
        repo_root=args.repo_root,
        ros2_tf=args.ros2_tf,
        base_frame=args.base_frame,
        lidar_frame=args.lidar_frame,
    )
    print(json.dumps({
        "schema": manifest["schema"],
        "status": manifest["status"],
        "output": str(args.output),
        "commands": len(manifest["commands"]),
        "native_files": len(manifest["native_files"]),
        "unavailable_or_failed_commands": manifest["unavailable_or_failed_commands"],
    }, indent=2))


if __name__ == "__main__":
    main()
