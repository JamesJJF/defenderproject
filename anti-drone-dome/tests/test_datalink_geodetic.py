"""Pytest-collected MAVLink geodetic and datalink behavior tests."""

from __future__ import annotations

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from comms.datalink import (  # noqa: E402
    _BASE_LAT,
    _BASE_LON,
    DataLink,
    _pos_to_mavlink,
)


def test_mavlink_longitude_uses_latitude_scaling():
    x_m = 1000.0
    lat, lon, alt = _pos_to_mavlink(x_m, 0.0, 42.0)
    expected_lat = _BASE_LAT
    expected_lon = _BASE_LON + int(
        x_m / (111111.0 * math.cos(math.radians(_BASE_LAT / 1e7))) * 1e7
    )
    assert lat == expected_lat
    # MAVLink geodetic fields are integers in 1e-7-degree units.
    assert lon == pytest.approx(expected_lon, abs=1)
    assert alt == 42_000


class _Message:
    def __init__(self, lat, lon, alt):
        self.lat, self.lon, self.alt = lat, lon, alt
        self.vx, self.vy, self.vz = 100, -50, 20


class _Mav:
    def __init__(self, message=None):
        self.message = message
        self.sent = []

    def global_position_int_send(self, *args):
        self.sent.append(args)


class _Connection:
    def __init__(self, message=None):
        self.mav = _Mav(message)

    def recv_match(self, **kwargs):
        return self.mav.message


def test_geodetic_round_trip_preserves_enu_position():
    expected = (1000.0, -500.0, 42.0)
    lat, lon, alt = _pos_to_mavlink(*expected)
    link = DataLink.__new__(DataLink)
    link._conn = _Connection(_Message(lat, lon, alt))
    track = link.receive_track()
    # One 1e-7-degree quantum is approximately 0.011 m at this latitude.
    assert track["position_estimate"] == pytest.approx(expected, abs=0.0111)
    assert track["velocity"] == (1.0, -0.5, 0.2)


def test_successful_send_logging_is_rate_limited(capsys):
    link = DataLink.__new__(DataLink)
    link._conn = _Connection()
    link._seq = 0
    link._last_send_log = 0.0
    link._last_send_error_log = 0.0
    track = {
        "detected": True,
        "position_estimate": (1000.0, 0.0, 42.0),
        "velocity": (1.0, -0.5, 0.2),
    }
    link.send_track(track)
    link.send_track(track)
    assert capsys.readouterr().out.count("Broadcasting track") == 1
    assert link._seq == 2
