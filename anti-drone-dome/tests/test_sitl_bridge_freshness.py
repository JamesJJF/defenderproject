import time
from types import SimpleNamespace

import pytest

from comms.sitl_bridge import SITLBridge


class _RecordingMav:
    def __init__(self):
        self.calls = []

    def set_position_target_local_ned_send(self, *args):
        self.calls.append(args)


def _setpoint():
    return SimpleNamespace(position=(1.0, 2.0, 3.0), velocity=None, accel=None, yaw=None)


def _bridge(age_s):
    bridge = SITLBridge()
    bridge._connected = True
    bridge._guided = True
    bridge._last_state_monotonic = time.monotonic() - age_s
    bridge._conn = SimpleNamespace(
        mav=_RecordingMav(), target_system=1, target_component=1
    )
    return bridge


def test_stale_state_is_unhealthy_and_inhibits_setpoints():
    bridge = _bridge(age_s=10.0)
    assert not bridge.is_fresh()
    bridge.send_setpoint(_setpoint())
    assert bridge._conn.mav.calls == []
    assert bridge.health()["fresh"] is False


def test_fresh_state_preserves_normal_setpoint_stream():
    bridge = _bridge(age_s=0.0)
    assert bridge.is_fresh()
    bridge.send_setpoint(_setpoint())
    assert len(bridge._conn.mav.calls) == 1
    assert bridge.health()["fresh"] is True


class _OneMessageConnection:
    def __init__(self, owner, message):
        self.owner = owner
        self.message = message
        self.mav = _RecordingMav()
        self.target_system = 1
        self.target_component = 1

    def recv_match(self, **kwargs):
        self.owner._recv_running = False
        return self.message


def _message(**overrides):
    values = {"x": 1.0, "y": 2.0, "z": 3.0, "vx": 4.0, "vy": 5.0, "vz": 6.0}
    values.update(overrides)
    return SimpleNamespace(**values)


def _receive(bridge, message):
    bridge._conn = _OneMessageConnection(bridge, message)
    bridge._recv_running = True
    bridge._recv_loop()


def _bridge_with_known_state():
    bridge = _bridge(age_s=0.1)
    bridge._pos_enu = (10.0, 11.0, 12.0)
    bridge._vel_enu = (13.0, 14.0, 15.0)
    return bridge, bridge._last_state_monotonic


@pytest.mark.parametrize("field", ["x", "y", "z", "vx", "vy", "vz"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_state_fails_closed_without_refreshing_known_good_state(field, value):
    bridge, previous_timestamp = _bridge_with_known_state()
    _receive(bridge, _message(**{field: value}))

    assert bridge.get_state() == ((10.0, 11.0, 12.0), (13.0, 14.0, 15.0))
    assert bridge._last_state_monotonic == previous_timestamp
    assert bridge.health()["connected"] is False
    assert bridge.health()["fresh"] is False
    assert "non-finite LOCAL_POSITION_NED sample" in bridge.health()["last_receive_error"]
    bridge.send_setpoint(_setpoint())
    assert bridge._conn.mav.calls == []


def test_next_fully_finite_sample_recovers_state_and_setpoints():
    bridge, previous_timestamp = _bridge_with_known_state()
    _receive(bridge, _message(x=float("nan")))
    assert not bridge.is_fresh()
    bridge.send_setpoint(_setpoint())
    assert bridge._conn.mav.calls == []

    _receive(bridge, _message(x=4.0, y=5.0, z=6.0, vx=7.0, vy=8.0, vz=9.0))

    assert bridge.get_state() == ((5.0, 4.0, -6.0), (8.0, 7.0, -9.0))
    assert bridge._last_state_monotonic > previous_timestamp
    assert bridge.health()["connected"] is True
    assert bridge.health()["fresh"] is True
    assert bridge.health()["last_receive_error"] is None
    bridge.send_setpoint(_setpoint())
    assert len(bridge._conn.mav.calls) == 1
