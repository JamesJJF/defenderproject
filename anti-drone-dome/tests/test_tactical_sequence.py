"""Tactical UDP sequence behavior under recording failures."""

from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from integration.tactical_stream import TacticalUdpPublisher, UdpEndpoint  # noqa: E402


def _state():
    return {
        "mission_time_s": 1.25,
        "timestamp_clock": "simulation-relative",
        "status": "TRACKING",
        "site": "test-site",
        "guidance": "apn",
        "coordinate_frame": {
            "type": "local-tangent-plane",
            "axes": "ENU",
            "position_unit": "m",
            "velocity_unit": "m/s",
            "orientation": "xyzw",
        },
        "georeference": {
            "origin": {"latitude": 43.0, "longitude": -79.0, "altitude_m": 0.0},
            "status": "placeholder",
        },
        "terrain": {"source": "test", "collision_authoritative": True},
        "tracks": {
            "intruder": {
                "id": "track-1",
                "role": "intruder",
                "asset_id": "test-target",
                "type": "quadcopter",
                "position_enu_m": [100.0, 200.0, 50.0],
                "velocity_enu_mps": [-10.0, 0.0, 0.0],
                "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
            },
            "interceptor": None,
        },
    }


class _Socket:
    def __init__(self):
        self.payloads = []

    def sendto(self, payload, endpoint):
        self.payloads.append(payload)


class _FailingRecording:
    def submit(self, payload):
        raise OSError("simulated recording failure")


def test_recording_failure_does_not_reuse_network_sequence():
    publisher = TacticalUdpPublisher.__new__(TacticalUdpPublisher)
    publisher.endpoint = UdpEndpoint("127.0.0.1", 49000)
    publisher._sequence = 0
    publisher._socket = _Socket()
    publisher._recording = _FailingRecording()

    with pytest.raises(OSError, match="simulated recording failure"):
        publisher.publish(_state())
    assert publisher._sequence == 1

    publisher._recording = None
    packet = publisher.publish(_state())
    assert packet["sequence"] == 1
    assert publisher._sequence == 2
    sequences = [json.loads(payload)["sequence"] for payload in publisher._socket.payloads]
    assert sequences == [0, 1]


def test_publisher_owns_reserved_packet_fields():
    publisher = TacticalUdpPublisher.__new__(TacticalUdpPublisher)
    publisher.endpoint = UdpEndpoint("127.0.0.1", 49000)
    publisher._sequence = 0
    publisher._socket = _Socket()
    publisher._recording = None
    publisher.mission_id = "publisher-epoch"
    state = _state()
    state.update({"schema": "spoofed", "sequence": 99, "mission_id": "spoofed"})

    packet = publisher.publish(state)

    assert packet["schema"] == "aegis.tactical.v1"
    assert packet["sequence"] == 0
    assert packet["mission_id"] == "publisher-epoch"
    assert publisher._sequence == 1
    transmitted = json.loads(publisher._socket.payloads[0])
    assert transmitted["schema"] == "aegis.tactical.v1"
    assert transmitted["sequence"] == 0
    assert transmitted["mission_id"] == "publisher-epoch"


def test_publisher_assigns_unique_mission_ids():
    first = TacticalUdpPublisher(UdpEndpoint("127.0.0.1", 49000))
    second = TacticalUdpPublisher(UdpEndpoint("127.0.0.1", 49000))
    try:
        assert first.mission_id != second.mission_id
        assert len(first.mission_id) == 32
    finally:
        first.close()
        second.close()
