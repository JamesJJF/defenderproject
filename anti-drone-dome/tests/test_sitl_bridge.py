import time

from comms.sitl_bridge import SITLBridge
from guidance.setpoint import GuidanceSetpoint


class FakeMav:
    def __init__(self):
        self.commands = []
        self.setpoints = []
        self.fail = False

    def command_long_send(self, *args):
        self.commands.append(args)

    def set_position_target_local_ned_send(self, *args):
        if self.fail:
            raise OSError("injected UDP failure")
        self.setpoints.append(args)


class FakeConnection:
    def __init__(self):
        self.mav = FakeMav()
        self.target_system = 1
        self.target_component = 1
        self.closed = False

    def close(self):
        self.closed = True


def test_close_disarms_and_resets_all_public_state():
    bridge = SITLBridge()
    conn = FakeConnection()
    bridge._conn = conn
    bridge._connected = True
    bridge._guided = True
    bridge._armed = True

    bridge.close()

    assert conn.mav.commands, "an armed bridge must be disarmed before closing"
    assert conn.closed
    health = bridge.health()
    assert health["connected"] is False
    assert health["guided"] is False
    assert health["armed"] is False
    assert health["state_age_s"] is None
    assert health["last_receive_error"] is None


def test_send_errors_are_reported_and_cleared_after_recovery():
    bridge = SITLBridge()
    conn = FakeConnection()
    bridge._conn = conn
    bridge._connected = True
    bridge._guided = True
    bridge._last_state_monotonic = time.monotonic()
    conn.mav.fail = True
    setpoint = GuidanceSetpoint(accel=(1.0, 2.0, 3.0))

    bridge.send_setpoint(setpoint)
    assert "injected UDP failure" in bridge.health()["last_receive_error"]

    conn.mav.fail = False
    bridge.send_setpoint(setpoint)
    assert bridge.health()["last_receive_error"] is None
    assert len(conn.mav.setpoints) == 1
