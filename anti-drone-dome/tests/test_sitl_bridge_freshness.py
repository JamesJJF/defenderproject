import time
from types import SimpleNamespace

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
