import time
from pymavlink import mavutil

from comms.sitl_bridge import SITLBridge
from guidance.setpoint import GuidanceSetpoint


class FakeMav:
    def __init__(self):
        self.commands = []
        self.setpoints = []
        self.fail = False
        self.fail_commands = False

    def command_long_send(self, *args):
        if self.fail_commands:
            raise OSError("injected disarm failure")
        self.commands.append(args)

    def set_position_target_local_ned_send(self, *args):
        if self.fail:
            raise OSError("injected UDP failure")
        self.setpoints.append(args)


class FakeAck:
    def __init__(self, command, result):
        self.command = command
        self.result = result


class FakeConnection:
    def __init__(self):
        self.mav = FakeMav()
        self.target_system = 1
        self.target_component = 1
        self.closed = False
        self.ack_timeout = False
        self.ack_result = mavutil.mavlink.MAV_RESULT_ACCEPTED

    def recv_match(self, **_kwargs):
        if self.ack_timeout:
            return None
        return FakeAck(
            mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, self.ack_result
        )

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


def test_close_disarm_send_failure_is_reported_not_hidden():
    bridge = SITLBridge()
    conn = FakeConnection()
    conn.mav.fail_commands = True
    bridge._conn = conn
    bridge._connected = True
    bridge._guided = True
    bridge._armed = True

    bridge.close()

    health = bridge.health()
    assert conn.closed
    assert health["connected"] is False
    assert health["armed"] is True
    assert "injected disarm failure" in health["last_receive_error"]


def test_repeated_close_preserves_disarm_failure():
    bridge = SITLBridge()
    conn = FakeConnection()
    conn.mav.fail_commands = True
    bridge._conn = conn
    bridge._connected = True
    bridge._guided = True
    bridge._armed = True

    bridge.close()
    first_error = bridge.health()["last_receive_error"]
    bridge.close()

    health = bridge.health()
    assert health["armed"] is True
    assert health["last_receive_error"] == first_error


def test_close_armed_without_connection_is_unconfirmed():
    bridge = SITLBridge()
    bridge._armed = True

    bridge.close()

    health = bridge.health()
    assert health["armed"] is True
    assert "no active connection" in health["last_receive_error"]


def test_close_disarm_ack_timeout_is_not_confirmed():
    bridge = SITLBridge()
    conn = FakeConnection()
    conn.ack_timeout = True
    bridge._conn = conn
    bridge._connected = True
    bridge._guided = True
    bridge._armed = True

    bridge.close()

    health = bridge.health()
    assert health["armed"] is True
    assert "acknowledgment timeout" in health["last_receive_error"]


def test_close_rejected_disarm_ack_is_not_confirmed():
    bridge = SITLBridge()
    conn = FakeConnection()
    conn.ack_result = mavutil.mavlink.MAV_RESULT_DENIED
    bridge._conn = conn
    bridge._connected = True
    bridge._guided = True
    bridge._armed = True

    bridge.close()

    health = bridge.health()
    assert health["armed"] is True
    assert "disarm rejected" in health["last_receive_error"]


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
