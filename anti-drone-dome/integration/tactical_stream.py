"""Validated tactical telemetry for Unreal, Cesium, ROS, or custom clients."""

from __future__ import annotations

import json
import math
import os
import socket
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


SCHEMA = "aegis.tactical.v1"
RECORDING_WRITER_STATS_SCHEMA = "aegis.recording-writer-stats.v1"
MAX_UDP_PAYLOAD = 65_507


def _require_number(value, label: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    if minimum is not None and value < minimum:
        raise ValueError(f"{label} must be at least {minimum}")
    return value


def _require_vector(value, label: str, length: int) -> None:
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{label} must contain {length} numbers")
    for index, component in enumerate(value):
        _require_number(component, f"{label}[{index}]")


def _validate_track(track: dict | None, label: str) -> None:
    if track is None:
        return
    if not isinstance(track, dict):
        raise ValueError(f"{label} must be an object or null")
    for key in ("id", "role", "asset_id", "type"):
        if not isinstance(track.get(key), str) or not track[key]:
            raise ValueError(f"{label}.{key} must be a non-empty string")
    _require_vector(track.get("position_enu_m"), f"{label}.position_enu_m", 3)
    _require_vector(track.get("velocity_enu_mps"), f"{label}.velocity_enu_mps", 3)
    orientation = track.get("orientation_xyzw")
    _require_vector(orientation, f"{label}.orientation_xyzw", 4)
    magnitude = math.sqrt(sum(float(component) ** 2 for component in orientation))
    if magnitude < 1e-6:
        raise ValueError(f"{label}.orientation_xyzw cannot be a zero quaternion")


def validate_tactical_packet(packet: dict) -> None:
    """Validate fields required by external presentation clients."""
    if not isinstance(packet, dict):
        raise ValueError("tactical packet must be an object")
    if packet.get("schema") != SCHEMA:
        raise ValueError(f"tactical packet schema must be {SCHEMA}")
    sequence = packet.get("sequence")
    if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence < 0:
        raise ValueError("sequence must be a non-negative integer")
    mission_id = packet.get("mission_id")
    if mission_id is not None and (
        not isinstance(mission_id, str) or not mission_id or len(mission_id) > 64
    ):
        raise ValueError("mission_id must be a non-empty string of at most 64 characters")
    _require_number(packet.get("mission_time_s"), "mission_time_s", minimum=0.0)
    if packet.get("timestamp_clock") != "simulation-relative":
        raise ValueError("timestamp_clock must be simulation-relative")
    for key in ("status", "site", "guidance"):
        if not isinstance(packet.get(key), str) or not packet[key]:
            raise ValueError(f"{key} must be a non-empty string")

    frame = packet.get("coordinate_frame")
    expected_frame = {
        "type": "local-tangent-plane",
        "axes": "ENU",
        "position_unit": "m",
        "velocity_unit": "m/s",
        "orientation": "xyzw",
    }
    if frame != expected_frame:
        raise ValueError("coordinate_frame must declare local ENU metres and xyzw")

    georeference = packet.get("georeference")
    if not isinstance(georeference, dict):
        raise ValueError("georeference must be an object")
    origin = georeference.get("origin")
    if not isinstance(origin, dict):
        raise ValueError("georeference.origin must be an object")
    latitude = _require_number(origin.get("latitude"), "origin.latitude")
    longitude = _require_number(origin.get("longitude"), "origin.longitude")
    _require_number(origin.get("altitude_m"), "origin.altitude_m")
    if not -90.0 <= latitude <= 90.0:
        raise ValueError("origin.latitude must be in [-90, 90]")
    if not -180.0 <= longitude <= 180.0:
        raise ValueError("origin.longitude must be in [-180, 180]")
    if georeference.get("status") not in {"placeholder", "approved"}:
        raise ValueError("georeference.status must be placeholder or approved")

    terrain = packet.get("terrain")
    if not isinstance(terrain, dict):
        raise ValueError("terrain must be an object")
    if not isinstance(terrain.get("source"), str) or not terrain["source"]:
        raise ValueError("terrain.source must be a non-empty string")
    if terrain.get("collision_authoritative") is not True:
        raise ValueError("terrain.collision_authoritative must be true")

    tracks = packet.get("tracks")
    if not isinstance(tracks, dict):
        raise ValueError("tracks must be an object")
    if "intruder" not in tracks or "interceptor" not in tracks:
        raise ValueError("tracks must contain intruder and interceptor")
    _validate_track(tracks["intruder"], "tracks.intruder")
    _validate_track(tracks["interceptor"], "tracks.interceptor")
    if tracks["intruder"] is None:
        raise ValueError("tracks.intruder cannot be null")


def encode_tactical_packet(packet: dict) -> bytes:
    validate_tactical_packet(packet)
    payload = json.dumps(
        packet,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    if len(payload) > MAX_UDP_PAYLOAD:
        raise ValueError(
            f"tactical packet exceeds UDP payload limit: {len(payload)} bytes"
        )
    return payload


def _open_unique_recording(path: Path):
    for index in range(10_000):
        candidate = (
            path
            if index == 0
            else path.with_name(f"{path.stem}.{index:03d}{path.suffix}")
        )
        try:
            return candidate, candidate.open("xb")
        except FileExistsError:
            continue
    raise FileExistsError(f"no unused tactical recording path available for {path}")


class BoundedRecordingWriter:
    """Write records on one bounded worker with explicit loss and failure state."""

    def __init__(self, path, *, capacity=128, stream=None, on_write=None):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("recording writer capacity must be a positive integer")
        if stream is None:
            _path, stream = _open_unique_recording(Path(path))
        self._stream = stream
        self._on_write = on_write
        self._capacity = capacity
        self._queue = deque()
        self._condition = threading.Condition()
        self._closed = False
        self._error = None
        self.submitted = 0
        self.written = 0
        self.dropped_on_full = 0
        self.dropped_on_error = 0
        self._worker = threading.Thread(
            target=self._run,
            name="tactical-recording-writer",
            daemon=True,
        )
        self._worker.start()

    def submit(self, payload):
        """Submit bytes without blocking; return False only for a full queue."""
        if not isinstance(payload, bytes):
            raise TypeError("recording payload must be bytes")
        with self._condition:
            if self._error is not None:
                raise OSError(self._error)
            if self._closed:
                raise RuntimeError("recording writer is closed")
            self.submitted += 1
            if len(self._queue) >= self._capacity:
                self.dropped_on_full += 1
                return False
            self._queue.append(payload)
            self._condition.notify_all()
            return True

    def _run(self):
        while True:
            with self._condition:
                while not self._queue and not self._closed:
                    self._condition.wait()
                if not self._queue and self._closed:
                    return
                payload = self._queue.popleft()
            try:
                written = self._stream.write(payload)
                if written is not None and written != len(payload):
                    raise OSError(
                        f"short capture write: {written} of {len(payload)} bytes"
                    )
                self._stream.flush()
                if self._on_write is not None:
                    self._on_write()
            except Exception as exc:
                with self._condition:
                    self._error = f"{type(exc).__name__}: {exc}"
                    self.dropped_on_error += 1 + len(self._queue)
                    self._queue.clear()
                    self._closed = True
                    self._condition.notify_all()
                return
            with self._condition:
                self.written += 1
                self._condition.notify_all()

    def close(self, timeout_s=5.0):
        """Drain accepted records, close the stream, and surface any failure."""
        if not math.isfinite(timeout_s) or timeout_s <= 0.0:
            raise ValueError("close timeout must be finite and positive")
        with self._condition:
            if not self._closed:
                self._closed = True
                self._condition.notify_all()
        self._worker.join(timeout_s)
        if self._worker.is_alive():
            raise TimeoutError("recording writer did not drain before timeout")
        try:
            if self._error is not None:
                raise OSError(self._error)
        finally:
            self._stream.close()

    def stats(self):
        with self._condition:
            complete = (
                self._closed
                and not self._worker.is_alive()
                and self._error is None
                and self.written == self.submitted - self.dropped_on_full - self.dropped_on_error
            )
            return {
                "schema": RECORDING_WRITER_STATS_SCHEMA,
                "submitted": self.submitted,
                "written": self.written,
                "dropped_on_full": self.dropped_on_full,
                "dropped_on_error": self.dropped_on_error,
                "error": self._error,
                "queue_depth": len(self._queue),
                "capacity": self._capacity,
                "closed": self._closed,
                "worker_alive": self._worker.is_alive(),
                "complete": complete,
            }


class TacticalSequenceTracker:
    """Reject duplicate/out-of-order packets and report sequence gaps."""

    def __init__(self):
        self.last_sequence: int | None = None
        self.last_mission_time_s: float | None = None
        self.mission_id: str | None = None
        self._seen_mission_ids: set[str] = set()

    def accept(self, packet: dict) -> int:
        validate_tactical_packet(packet)
        mission_id = packet.get("mission_id")
        if mission_id is not None:
            if mission_id in self._seen_mission_ids and mission_id != self.mission_id:
                raise ValueError(f"mission_id epoch moved backwards to {mission_id}")
            if mission_id not in self._seen_mission_ids:
                self._seen_mission_ids.add(mission_id)
                self.mission_id = mission_id
                self.last_sequence = None
                self.last_mission_time_s = None
        elif self.mission_id is not None:
            raise ValueError("mission_id is required after an identified epoch")
        sequence = packet["sequence"]
        mission_time_s = float(packet["mission_time_s"])
        if self.last_sequence is not None and sequence <= self.last_sequence:
            raise ValueError(
                f"stale tactical sequence {sequence}; last was {self.last_sequence}"
            )
        if (
            self.last_mission_time_s is not None
            and mission_time_s < self.last_mission_time_s
        ):
            raise ValueError("mission_time_s moved backwards")
        dropped = (
            max(0, sequence - self.last_sequence - 1)
            if self.last_sequence is not None else 0
        )
        self.last_sequence = sequence
        self.last_mission_time_s = mission_time_s
        return dropped


@dataclass(frozen=True)
class UdpEndpoint:
    host: str
    port: int

    @classmethod
    def parse(cls, value: str) -> "UdpEndpoint":
        host, separator, port_text = value.rpartition(":")
        if not separator or not host:
            raise ValueError("UDP endpoint must use HOST:PORT format")
        port = int(port_text)
        if not 1 <= port <= 65535:
            raise ValueError("UDP port must be between 1 and 65535")
        return cls(host, port)


class TacticalUdpPublisher:
    """Publishes compact, engine-agnostic mission snapshots over UDP."""

    def __init__(
        self,
        endpoint: UdpEndpoint,
        *,
        recording_path: str | os.PathLike | None = None,
        mission_id: str | None = None,
        recording_queue_size: int = 128,
    ):
        self.endpoint = endpoint
        self.mission_id = uuid.uuid4().hex if mission_id is None else mission_id
        if (
            not isinstance(self.mission_id, str)
            or not self.mission_id
            or len(self.mission_id) > 64
        ):
            raise ValueError("mission_id must be a non-empty string of at most 64 characters")
        self._sequence = 0
        self._recording = None
        self.recording_path: Path | None = None
        if recording_path is not None:
            path = Path(recording_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self.recording_path, stream = _open_unique_recording(path)
            self._recording = BoundedRecordingWriter(
                self.recording_path,
                capacity=recording_queue_size,
                stream=stream,
            )
        try:
            self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        except OSError:
            if self._recording is not None:
                self._recording.close()
                self._recording = None
            raise

    @classmethod
    def from_endpoint(
        cls,
        value: str,
        *,
        recording_path: str | os.PathLike | None = None,
        recording_queue_size: int = 128,
    ) -> "TacticalUdpPublisher":
        return cls(
            UdpEndpoint.parse(value),
            recording_path=recording_path,
            recording_queue_size=recording_queue_size,
        )

    def publish(self, state: dict) -> dict:
        packet = {
            **state,
            # The publisher owns transport identity and ordering; callers supply
            # mission state only and cannot replace these reserved fields.
            "schema": SCHEMA,
            "sequence": self._sequence,
        }
        mission_id = getattr(self, "mission_id", None)
        if mission_id is not None:
            packet["mission_id"] = mission_id
        payload = encode_tactical_packet(packet)
        self._socket.sendto(payload, (self.endpoint.host, self.endpoint.port))
        # The network epoch is consumed once the datagram is sent. Recording
        # failures must not reuse that sequence on a later packet.
        self._sequence += 1
        if self._recording is not None:
            self._recording.submit(payload + b"\n")
        return packet

    def close(self) -> None:
        self._socket.close()
        if self._recording is not None:
            self._recording.close()
            self._recording = None


def iter_tactical_recording(path: str | os.PathLike) -> Iterator[dict]:
    """Yield validated, strictly ordered packets from JSONL."""
    tracker = TacticalSequenceTracker()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                packet = json.loads(line)
                tracker.accept(packet)
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(
                    f"invalid tactical recording at line {line_number}: {exc}"
                ) from exc
            yield packet


def replay_tactical_recording(
    path: str | os.PathLike,
    endpoint: UdpEndpoint,
    *,
    rate: float = 1.0,
    wait: bool = True,
) -> int:
    """Replay exact recorded packets while preserving sequence and mission time."""
    rate = _require_number(rate, "rate", minimum=1e-9)
    packets = iter_tactical_recording(path)
    sent = 0
    previous_time: float | None = None
    udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for packet in packets:
            mission_time = float(packet["mission_time_s"])
            if wait and previous_time is not None:
                time.sleep(max(0.0, mission_time - previous_time) / rate)
            udp_socket.sendto(
                encode_tactical_packet(packet),
                (endpoint.host, endpoint.port),
            )
            previous_time = mission_time
            sent += 1
    finally:
        udp_socket.close()
    if sent == 0:
        raise ValueError("tactical recording contains no packets")
    return sent
