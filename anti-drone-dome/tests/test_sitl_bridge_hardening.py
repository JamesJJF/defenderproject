"""Unit tests for SITLBridge Stage-B hardening and pad/hard-fail fixes.

Uses fake MAVLink connections injected through a pymavlink stub, so no real
ArduPilot, serial hardware, or pymavlink installation is required.
"""

from __future__ import annotations

import sys
import time
import types

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Minimal pymavlink stub installed BEFORE importing comms.sitl_bridge.
# ---------------------------------------------------------------------------


def _fake_mavlink_ns():
    return types.SimpleNamespace(
        POSITION_TARGET_TYPEMASK_X_IGNORE=1,
        POSITION_TARGET_TYPEMASK_Y_IGNORE=2,
        POSITION_TARGET_TYPEMASK_Z_IGNORE=4,
        POSITION_TARGET_TYPEMASK_VX_IGNORE=8,
        POSITION_TARGET_TYPEMASK_VY_IGNORE=16,
        POSITION_TARGET_TYPEMASK_VZ_IGNORE=32,
        POSITION_TARGET_TYPEMASK_AX_IGNORE=64,
        POSITION_TARGET_TYPEMASK_AY_IGNORE=128,
        POSITION_TARGET_TYPEMASK_AZ_IGNORE=256,
        POSITION_TARGET_TYPEMASK_YAW_IGNORE=512,
        POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE=1024,
        MAV_DATA_STREAM_POSITION=6,
        MAV_CMD_DO_SET_HOME=179,
        MAV_CMD_COMPONENT_ARM_DISARM=400,
        MAV_CMD_NAV_TAKEOFF=22,
        MAV_RESULT_ACCEPTED=0,
        MAV_RESULT_TEMPORARILY_REJECTED=1,
        MAV_RESULT_DENIED=2,
        MAV_RESULT_UNSUPPORTED=3,
        MAV_RESULT_FAILED=4,
        MAV_RESULT_IN_PROGRESS=5,
        MAV_RESULT_CANCELLED=6,
        MAV_MODE_FLAG_CUSTOM_MODE_ENABLED=1,
        MAV_FRAME_LOCAL_NED=1,
    )


_NEXT_CONN = {"conn": None}


def _mavlink_connection(_url, source_system=255, source_component=0):
    return _NEXT_CONN["conn"]


_mavutil_mod = types.SimpleNamespace(
    mavlink=_fake_mavlink_ns(),
    mavlink_connection=_mavlink_connection,
)
sys.modules["pymavlink.mavutil"] = _mavutil_mod
sys.modules["pymavlink"] = types.SimpleNamespace(mavutil=_mavutil_mod)
# Force re-import of the bridge with our fake pymavlink even if an earlier test
# module imported comms.sitl_bridge with real pymavlink first.
sys.modules.pop("comms.sitl_bridge", None)

from comms.sitl_bridge import SITLBridge, SITLBridgeUnavailableError  # noqa: E402


class _FakeMsg:
    def __init__(self, type_, **fields):
        self._type = type_
        for k, v in fields.items():
            setattr(self, k, v)

    def get_type(self):
        return self._type


class _FakeMav:
    def __init__(self, owner):
        self.owner = owner
        self.sent = []

    def request_data_stream_send(self, *args):
        self.sent.append(("request_data_stream_send", args))

    def command_long_send(self, *args):
        self.sent.append(("command_long_send", args))

    def set_mode_send(self, *args):
        self.sent.append(("set_mode_send", args))

    def set_position_target_local_ned_send(self, *args):
        self.sent.append(("set_position_target_local_ned_send", args))


class FakeConnection:
    def __init__(self, script=None, pos_ned_z=0.0):
        self.script = list(script or [])
        self.mav = _FakeMav(self)
        self.target_system = 1
        self.target_component = 1
        self.closed = False
        self.hb = _FakeMsg("HEARTBEAT", custom_mode=4)
        self.pos_ned_z = pos_ned_z
        self.hb_calls = 0

    def wait_heartbeat(self, timeout=30.0):
        self.hb_calls += 1
        return self.hb

    def recv_match(self, type=None, blocking=False, timeout=None):
        wanted = type
        if wanted is None:
            wanted = []
        if isinstance(wanted, str):
            wanted = [wanted]
        for i, msg in enumerate(self.script):
            if not wanted or msg.get_type() in wanted:
                return self.script.pop(i)
        # Real SITL emits periodic heartbeats regardless of other queued traffic.
        if "HEARTBEAT" in wanted:
            return self.hb
        # Empty queue: simulate a quiet link without spinning the CPU.
        time.sleep(0.002)
        return None

    def close(self):
        self.closed = True

    def mode_mapping(self):
        return {"GUIDED": 4}


def _pos(z_ned=0.0):
    return _FakeMsg("LOCAL_POSITION_NED", x=0.0, y=0.0, z=z_ned, vx=0.0, vy=0.0, vz=0.0)


def _ack(result, command=400):
    return _FakeMsg("COMMAND_ACK", result=result, command=command)


def _text(s):
    return _FakeMsg("STATUSTEXT", text=s)


def _bridge(timeout=0.02):
    b = SITLBridge(
        addr="127.0.0.1", port=14560,
        prearm_position_timeout_s=0.01,
        arm_retry_timeout_s=timeout,
        arm_retry_interval_s=0.001,
        max_arm_attempts=12,
        takeoff_timeout_s=timeout,
    )
    return b


def test_prearm_position_wait_arm_retry_and_takeoff_gating_success():
    conn = FakeConnection(script=[
        _text("PreArm: Need Position Estimate"),
        _pos(0.0),
        _ack(4),  # first arm attempt rejected (as in real SITL after home reset)
        _ack(0),  # second attempt accepted
        _pos(-4.6),  # altitude 4.6 m AGL (>= PAD_ALTITUDE_M(5.0) - TAKEOFF_TOL_M(0.6))
    ], pos_ned_z=-4.6)
    _NEXT_CONN["conn"] = conn
    b = _bridge(timeout=0.2)
    assert b.connect() is True
    assert b.arm_attempt_count == 2
    assert b.takeoff_complete is True
    assert b.health()["takeoff_complete"] is True
    assert any("PreArm: Need Position Estimate" in s for s in b.status_messages)
    assert b.last_error is None
    # Takeoff and arm command_long_send both recorded.
    cmds = [args for name, args in conn.mav.sent if name == "command_long_send"]
    assert any(a[2] == 400 for a in cmds)
    assert any(a[2] == 22 for a in cmds)
    b.close()


def test_prearm_position_timeout_fails_closed_with_descriptive_error():
    conn = FakeConnection(script=[])  # no LOCAL_POSITION_NED ever
    _NEXT_CONN["conn"] = conn
    b = _bridge()
    assert b.connect() is False
    assert "pre-arm EKF position estimate timeout" in (b.last_error or "")
    assert b.takeoff_complete is False


def test_arm_retry_preserves_all_statustext_reasons():
    conn = FakeConnection(script=[
        _pos(0.0),
        _text("PreArm: Need Position Estimate"),
        _ack(4),
        _text("PreArm: Motors: check firmware"),
        _ack(4),
        _ack(0),
        _pos(-4.6),
    ], pos_ned_z=-4.6)
    _NEXT_CONN["conn"] = conn
    b = _bridge(timeout=0.3)
    assert b.connect() is True
    assert b.arm_attempt_count == 3
    assert "PreArm: Need Position Estimate" in b.status_messages
    assert "PreArm: Motors: check firmware" in b.status_messages
    b.close()


def test_takeoff_timeout_fails_closed_and_setpoint_gated_before_completion():
    conn = FakeConnection(script=[_pos(0.0), _ack(0)], pos_ned_z=0.0)
    _NEXT_CONN["conn"] = conn
    b = _bridge(timeout=0.03)
    assert b.connect() is False
    assert "takeoff completion timeout" in (b.last_error or "")
    assert b.takeoff_complete is False

    # Setpoint before takeoff complete must NOT be transmitted.
    from guidance.setpoint import GuidanceSetpoint
    b2 = _bridge()
    b2._conn = conn
    b2._guided = True
    b2._connected = True
    b2._takeoff_complete = False
    b2._takeoff_pending = True
    before = len([s for s in conn.mav.sent if s[0] == "set_position_target_local_ned_send"])
    sp = GuidanceSetpoint(frame="LOCAL_NED", position=(1.0, 2.0, -5.0))
    b2.send_setpoint(sp)
    after = len([s for s in conn.mav.sent if s[0] == "set_position_target_local_ned_send"])
    assert after == before

    # Once takeoff is complete/pending cleared and state fresh, one setpoint goes out.
    b2._takeoff_pending = False
    b2._takeoff_complete = True
    b2._last_state_monotonic = time.monotonic()
    b2.send_setpoint(sp)
    after2 = len([s for s in conn.mav.sent if s[0] == "set_position_target_local_ned_send"])
    assert after2 == after + 1


def test_force_disarm_param2_for_sitl_and_safe_default():
    # MAV_CMD_COMPONENT_ARM_DISARM: param1=0 requests disarm; param2=21196
    # is the MAVLink force-disarm magic value for SITL/bench use only.
    conn = FakeConnection()
    b = _bridge()
    b._force_disarm = True
    b._conn = conn
    b._connected = True
    b._guided = True
    b._armed = True
    b._takeoff_pending = False
    b._takeoff_complete = True
    b._last_state_monotonic = time.monotonic()
    b._request_disarm(timeout_s=0.1)
    arm_cmds = [args for name, args in conn.mav.sent if name == "command_long_send" and args[2] == 400]
    assert arm_cmds, "expected disarm command"
    assert len(arm_cmds[-1]) == 11
    assert arm_cmds[-1][3] == 0  # confirmation
    assert arm_cmds[-1][4] == 0  # param1: disarm
    assert arm_cmds[-1][5] == 21196  # param2: force-disarm magic

    # Safe default: force_disarm=False sends param1=0, param2=0 (land-only disarm).
    conn2 = FakeConnection()
    b2 = _bridge()
    b2._conn = conn2
    b2._connected = True
    b2._guided = True
    b2._armed = True
    b2._takeoff_pending = False
    b2._takeoff_complete = True
    b2._last_state_monotonic = time.monotonic()
    b2._request_disarm(timeout_s=0.1)
    arm_cmds2 = [args for name, args in conn2.mav.sent if name == "command_long_send" and args[2] == 400]
    assert arm_cmds2, "expected disarm command"
    assert len(arm_cmds2[-1]) == 11
    assert arm_cmds2[-1][3] == 0  # confirmation
    assert arm_cmds2[-1][4] == 0  # param1: disarm
    assert arm_cmds2[-1][5] == 0  # param2: normal, land-only disarm


def test_recv_ack_or_status_preserves_statustext_order():
    conn = FakeConnection(script=[_text("A"), _text("B"), _ack(0)])
    b = _bridge()
    b._conn = conn
    result = b._recv_ack_or_status(400, time.time() + 0.1)
    assert result == 0
    assert b.status_messages == ["A", "B"]


def test_main_connect_sitl_hard_fails_instead_of_placeholder_fallback(monkeypatch):
    import main as main_mod

    class _FailingBridge:
        def __init__(self, *a, **kw):
            self.last_error = "no SITL process listening"

        def connect(self):
            return False

    monkeypatch.setattr(main_mod, "SITLBridge", _FailingBridge)
    monkeypatch.setattr(main_mod, "USE_SITL", True)
    with pytest.raises(main_mod.SITLBridgeUnavailableError, match="no placeholder FC substitution"):
        main_mod._connect_sitl_for_mission()

    class _GoodBridge:
        def __init__(self, *a, **kw):
            self.last_error = None

        def connect(self):
            return True

    monkeypatch.setattr(main_mod, "SITLBridge", _GoodBridge)
    b = main_mod._connect_sitl_for_mission()
    assert b is not None


def test_pad_ned_uses_actual_pad_xy_not_dome_origin():
    from sim.geospatial import pad_ned_from_start
    import main as main_mod
    import config
    import inspect

    for pad_key in ("north", "south", "mid", "far", "near"):
        try:
            enu = main_mod._pad_start_enu(pad_key)
        except KeyError:
            continue
        expected = (float(enu[0]), float(enu[1]), -float(config.PAD_ALTITUDE_M))
        assert pad_ned_from_start(enu, config.PAD_ALTITUDE_M) == expected
        assert pad_ned_from_start(enu, config.PAD_ALTITUDE_M)[:2] != (0.0, 0.0) or expected[:2] == (0.0, 0.0)

    # Structural check: mission no longer hardcodes pad_position_ned to origin.
    src = inspect.getsource(main_mod._run_one_mission)
    assert "pad_position_ned = pad_ned_from_start(int_start, PAD_ALTITUDE_M)" in src
    assert "pad_position_ned = (0.0, 0.0, -PAD_ALTITUDE_M)" not in src
