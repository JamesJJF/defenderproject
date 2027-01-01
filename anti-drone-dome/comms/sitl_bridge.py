"""
MAVLink bridge to ArduCopter SITL — Stage B interceptor flight control.

The guidance module produces a GuidanceSetpoint (LOCAL_NED) each step.
This bridge forwards it as SET_POSITION_TARGET_LOCAL_NED to ArduPilot
SITL and reads back LOCAL_POSITION_NED so the caller can sync the
PyBullet interceptor body used for rendering and intercept detection.

The PyBullet Drone.apply_setpoint() call is replaced entirely; guidance/
and dome/ code require no changes — they still see an interceptor with
position, velocity, and state identical to what they've always consumed.

Quick-start (Windows)
─────────────────────
Option A — Mission Planner SITL (easiest):
  1. Open Mission Planner → Simulation tab → ArduCopter → Start
  2. Mission Planner connects on TCP 5760; SITL also outputs to UDP 14550
  3. python main.py --sitl --sitl-port 14550

Option B — standalone ArduCopter binary (WSL2 / Linux):
  sim_vehicle.py -v ArduCopter \\
      --home=43.0,-79.0,0,0 \\
      --out=udp:127.0.0.1:14560 -w
  python main.py --sitl --sitl-port 14560

Option C — SITL binary direct (Windows native):
  ArduCopter.exe --home=43.0,-79.0,0,0
  python main.py --sitl --sitl-port 5762

Coordinate frames
─────────────────
  Sim  : ENU — East=+X, North=+Y, Up=+Z, origin = dome centre.
  ArduPilot LOCAL_NED: North=+X, East=+Y, Down=-Z.
  GuidanceSetpoint already stores LOCAL_NED — fields pass to MAVLink unchanged.
  Incoming LOCAL_POSITION_NED  → ned_to_enu() → sim ENU cached in _pos_enu/_vel_enu.
"""

import math
import threading
import time

from pymavlink import mavutil

import config
from guidance.setpoint import ned_to_enu

# ── MAVLink type-mask bit constants ─────────────────────────────────────────
# Each bit SET = "ignore this field in SET_POSITION_TARGET_LOCAL_NED"
_M = mavutil.mavlink
_IGNORE_POS      = (_M.POSITION_TARGET_TYPEMASK_X_IGNORE |
                    _M.POSITION_TARGET_TYPEMASK_Y_IGNORE |
                    _M.POSITION_TARGET_TYPEMASK_Z_IGNORE)
_IGNORE_VEL      = (_M.POSITION_TARGET_TYPEMASK_VX_IGNORE |
                    _M.POSITION_TARGET_TYPEMASK_VY_IGNORE |
                    _M.POSITION_TARGET_TYPEMASK_VZ_IGNORE)
_IGNORE_ACCEL    = (_M.POSITION_TARGET_TYPEMASK_AX_IGNORE |
                    _M.POSITION_TARGET_TYPEMASK_AY_IGNORE |
                    _M.POSITION_TARGET_TYPEMASK_AZ_IGNORE)
_IGNORE_YAW      = _M.POSITION_TARGET_TYPEMASK_YAW_IGNORE
_IGNORE_YAW_RATE = _M.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE


def _build_type_mask(sp) -> int:
    """Build MAVLink type_mask from GuidanceSetpoint: set IGNORE bits for None fields."""
    mask = _IGNORE_YAW_RATE  # never use yaw_rate in this bridge
    if sp.position is None:
        mask |= _IGNORE_POS
    if sp.velocity is None:
        mask |= _IGNORE_VEL
    if sp.accel is None:
        mask |= _IGNORE_ACCEL
    if sp.yaw is None:
        mask |= _IGNORE_YAW
    return mask


class SITLBridgeUnavailableError(RuntimeError):
    """Raised when SITL is requested but the ArduPilot bridge cannot be established.

    Stage B must never silently substitute the placeholder PyBullet FC for a
    requested ArduPilot SITL run: that would make SITL intercept results look
    like they were measured on ArduPilot when they were not.
    """


# ── Bridge class ─────────────────────────────────────────────────────────────
class SITLBridge:
    """
    Connects to ArduCopter SITL, arms it, issues takeoff, then streams
    GuidanceSetpoints as SET_POSITION_TARGET_LOCAL_NED messages.

    Thread-safe: state is cached by a background recv thread and accessed
    via a lock, so the caller's 240 Hz physics loop never blocks on socket I/O.
    """

    HEARTBEAT_TIMEOUT = 90.0   # s — bounded wait for heartbeat on loaded CI/bench hosts
    ARM_TIMEOUT       = 10.0   # s
    MODE_TIMEOUT      =  5.0   # s
    STATE_TIMEOUT_S   =  1.0   # s — maximum LOCAL_POSITION_NED age for control
    PREARM_POSITION_TIMEOUT_S = 90.0  # s — bounded wait for EKF position after DO_SET_HOME
    ARM_RETRY_TIMEOUT_S = 90.0        # s — bounded total arm-retry window (95 retries seen in SITL)
    ARM_RETRY_INTERVAL_S = 0.5        # s — settle delay between arm attempts
    MAX_ARM_ATTEMPTS = 200            # hard cap, independent of interval
    TAKEOFF_TIMEOUT_S = 45.0          # s — bounded wait for takeoff completion before setpoints

    def __init__(
        self,
        addr: str = "127.0.0.1",
        port: int = 14560,
        *,
        prearm_position_timeout_s: float = PREARM_POSITION_TIMEOUT_S,
        arm_retry_timeout_s: float = ARM_RETRY_TIMEOUT_S,
        arm_retry_interval_s: float = ARM_RETRY_INTERVAL_S,
        max_arm_attempts: int = MAX_ARM_ATTEMPTS,
        takeoff_timeout_s: float = TAKEOFF_TIMEOUT_S,
        force_disarm: bool = False,
    ):
        # force_disarm=True is used only for SITL/bench runs (main.py with
        # USE_SITL=True), because ArduPilot otherwise rejects disarm while in
        # flight with MAV_RESULT 4 (param1=0 is land-only disarm). On real
        # hardware, leave force_disarm=False (operator-approved disarm flow).
        self._force_disarm = bool(force_disarm)
        self._addr = addr
        self._port = port
        self._conn = None

        self._lock    = threading.Lock()
        self._pos_enu = (0.0, 0.0, 0.0)   # interceptor position in sim ENU
        self._vel_enu = (0.0, 0.0, 0.0)   # interceptor velocity in sim ENU

        self._connected    = False
        self._guided       = False
        self._armed        = False
        self._recv_running = False
        self._recv_thread  = None
        self._last_state_monotonic = None
        self._last_receive_error = None

        # Stage-B hardening knobs (bounded; overridable in unit tests).
        self._prearm_position_timeout_s = float(prearm_position_timeout_s)
        self._arm_retry_timeout_s = float(arm_retry_timeout_s)
        self._arm_retry_interval_s = float(arm_retry_interval_s)
        self._max_arm_attempts = int(max_arm_attempts)
        self._takeoff_timeout_s = float(takeoff_timeout_s)

        self._takeoff_complete = False
        self._takeoff_pending = False
        self._force_disarm = bool(force_disarm)
        self._last_error: str | None = None
        self.arm_attempt_count = 0
        self.status_messages: list[str] = []

    @property
    def last_error(self) -> str | None:
        """Descriptive failure reason recorded by the last failed lifecycle step."""
        return self._last_error

    @property
    def takeoff_complete(self) -> bool:
        """True only once pad altitude was reached before setpoint streaming begins."""
        return self._takeoff_complete

    def _record_statustext(self, msg) -> None:
        """Preserve (and log) every STATUSTEXT instead of silently discarding it."""
        text = getattr(msg, "text", "")
        if isinstance(text, bytes):
            text = text.decode("utf-8", errors="replace")
        text = str(text).strip("\x00").strip()
        if not text:
            return
        self.status_messages.append(text)
        if len(self.status_messages) > 200:
            self.status_messages = self.status_messages[-200:]
        print(f"[SITL][STATUSTEXT] {text}")

    def _recv_ack_or_status(self, ack_command: int, deadline_s: float):
        """Receive until a matching COMMAND_ACK or deadline; preserve STATUSTEXT always.

        Returns the MAV_RESULT integer of the matching COMMAND_ACK, or None on timeout.
        Uses untyped recv_match so STATUSTEXT is never dropped while waiting.
        """
        while True:
            remaining = deadline_s - time.time()
            if remaining <= 0.0:
                return None
            try:
                msg = self._conn.recv_match(blocking=True, timeout=min(1.0, remaining))
            except Exception as exc:
                self._last_receive_error = str(exc)
                print(f"[SITL] ack receive error: {exc}")
                return None
            if msg is None:
                continue
            mtype = msg.get_type()
            if mtype == "STATUSTEXT":
                self._record_statustext(msg)
                continue
            if mtype == "COMMAND_ACK" and msg.command == ack_command:
                return int(msg.result)

    # ── Lifecycle ─────────────────────────────────────────────────────────────
    def connect(self) -> bool:
        """
        Connect to SITL, wait for heartbeat, set home, arm, enter GUIDED
        mode, and issue takeoff to PAD_ALTITUDE_M.  Returns True on success.
        """
        url = f"udpin:0.0.0.0:{self._port}"
        print(f"[SITL] Connecting  {url}  (SITL must be sending to 127.0.0.1:{self._port})")
        try:
            self._conn = mavutil.mavlink_connection(
                url, source_system=255, source_component=0)
        except Exception as exc:
            print(f"[SITL] mavlink_connection failed: {exc}")
            return False

        # ── Wait for heartbeat ───────────────────────────────────────────────
        print("[SITL] Waiting for heartbeat …")
        hb = self._conn.wait_heartbeat(timeout=self.HEARTBEAT_TIMEOUT)
        if hb is None:
            print("[SITL] No heartbeat — is SITL running and outputting to this port?")
            self._conn.close()
            self._conn = None
            return False
        tgt_sys  = self._conn.target_system
        tgt_comp = self._conn.target_component
        print(f"[SITL] Heartbeat received  system={tgt_sys}  comp={tgt_comp}")

        # ── Request LOCAL_POSITION_NED stream at 50 Hz ───────────────────────
        self._conn.mav.request_data_stream_send(
            tgt_sys, tgt_comp,
            mavutil.mavlink.MAV_DATA_STREAM_POSITION, 50, 1)

        # ── Pin home to match sim reference site ─────────────────────────────
        self._conn.mav.command_long_send(
            tgt_sys, tgt_comp,
            mavutil.mavlink.MAV_CMD_DO_SET_HOME,
            0,                           # confirmation
            0,                           # param1: use specified location
            0, 0, 0,                     # param2-4 unused
            config.HOME_LAT,
            config.HOME_LON,
            config.HOME_ALT,
        )
        print(f"[SITL] Home set  ({config.HOME_LAT}, {config.HOME_LON})")

        # ── Pre-arm: wait for EKF position estimate after home reset ─────────
        # DO_SET_HOME resets the EKF home/origin; ArduPilot refuses to arm until
        # EKF has a position estimate again (PreArm: Need Position Estimate).
        # LOCAL_POSITION_NED is only emitted once EKF has position, so waiting for
        # it here is the correct readiness signal instead of arming immediately.
        if not self._wait_for_position_ready(self._prearm_position_timeout_s):
            print(f"[SITL] {self._last_error}")
            self.close()
            return False

        # ── GUIDED mode ──────────────────────────────────────────────────────
        if not self._set_guided():
            self._last_error = "failed to enter GUIDED mode"
            print(f"[SITL] {self._last_error}")
            self.close()
            return False

        # ── Arm with bounded retries and STATUSTEXT preserved ────────────────
        if not self._arm():
            print(f"[SITL] Failed to arm: {self._last_error}")
            self.close()
            return False

        # ── Takeoff ──────────────────────────────────────────────────────────
        self._conn.mav.command_long_send(
            tgt_sys, tgt_comp,
            mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
            0, 0, 0, 0, 0, 0, 0,
            float(config.PAD_ALTITUDE_M),
        )
        self._takeoff_pending = True
        print(f"[SITL] Takeoff commanded  target={config.PAD_ALTITUDE_M} m")

        # ── Start background recv thread ─────────────────────────────────────
        self._connected    = True
        self._recv_running = True
        self._recv_thread  = threading.Thread(
            target=self._recv_loop, daemon=True, name="sitl-recv")
        self._recv_thread.start()

        # ── Gate on takeoff completion BEFORE returning control to the caller.
        # Sending SET_POSITION_TARGET_LOCAL_NED before takeoff completes cancels
        # takeoff on ArduPilot, which was a real Stage-B failure mechanism.
        if not self._wait_takeoff_complete(self._takeoff_timeout_s):
            print(f"[SITL] {self._last_error}")
            self.close()
            return False

        print("[SITL] Bridge ready — takeoff complete, interceptor under SITL control")
        return True

    def _request_disarm(self, timeout_s: float = 1.0) -> str | None:
        """Return None only for an accepted disarm; otherwise return an error."""
        try:
            self._conn.mav.command_long_send(
                self._conn.target_system,
                self._conn.target_component,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                0, 0, 21196 if self._force_disarm else 0, 0, 0, 0, 0, 0,
            )
            deadline = time.monotonic() + timeout_s
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return "disarm acknowledgment timeout"
                ack = self._conn.recv_match(
                    type="COMMAND_ACK", blocking=True, timeout=remaining
                )
                if ack is None:
                    return "disarm acknowledgment timeout"
                if ack.command != mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM:
                    continue
                if ack.result != mavutil.mavlink.MAV_RESULT_ACCEPTED:
                    return f"disarm rejected with MAV_RESULT {ack.result}"
                return None
        except Exception as exc:
            return f"disarm failed: {exc}"

    def close(self):
        """Close the bridge without hiding a failed or unconfirmed disarm."""
        self._recv_running = False
        if self._recv_thread is not None:
            self._recv_thread.join(timeout=1.0)
        disarm_error = self._last_receive_error if self._armed else None
        if self._armed:
            if self._conn:
                disarm_error = self._request_disarm()
            elif not disarm_error:
                disarm_error = "disarm unconfirmed: no active connection"
            if disarm_error:
                print(f"[SITL] {disarm_error}")
        if self._conn:
            try:
                self._conn.close()
            except Exception:
                pass
        self._conn = None
        self._connected = False
        self._guided = False
        # A missing, rejected, or failed acknowledgement is not confirmation.
        # Conservatively retain armed=True rather than reporting a false safe state.
        self._armed = disarm_error is not None
        self._recv_thread = None
        self._last_state_monotonic = None
        self._last_receive_error = disarm_error
        print("[SITL] Bridge closed")

    # ── Setpoint streaming ────────────────────────────────────────────────────
    def send_setpoint(self, sp) -> None:
        """
        Forward a GuidanceSetpoint to ArduPilot as SET_POSITION_TARGET_LOCAL_NED.

        sp.position/velocity/accel are already in LOCAL_NED (from guidance/)
        so they pass through to the MAVLink message fields without conversion.
        None fields get their IGNORE bits set in type_mask.
        """
        # Never stream position setpoints while takeoff is still pending (ArduPilot
        # cancels NAV_TAKEOFF on early SET_POSITION_TARGET_LOCAL_NED).
        # _takeoff_pending is only set when connect() issued a real takeoff, so
        # directly-constructed bridges used by existing tests/callers keep working.
        if self._conn is None or not self._guided or self._takeoff_pending or not self.is_fresh():
            return

        mask  = _build_type_mask(sp)
        pos   = sp.position or (0.0, 0.0, 0.0)
        vel   = sp.velocity or (0.0, 0.0, 0.0)
        acc   = sp.accel    or (0.0, 0.0, 0.0)
        yaw   = float(sp.yaw) if sp.yaw is not None else 0.0

        try:
            if not hasattr(self, "_boot_time"):
                self._boot_time = time.time()
            time_boot_ms = int((time.time() - self._boot_time) * 1000) & 0xFFFFFFFF
            self._conn.mav.set_position_target_local_ned_send(
                time_boot_ms,
                self._conn.target_system,
                self._conn.target_component,
                mavutil.mavlink.MAV_FRAME_LOCAL_NED,
                mask,
                float(pos[0]), float(pos[1]), float(pos[2]),  # N, E, D
                float(vel[0]), float(vel[1]), float(vel[2]),  # vN, vE, vD
                float(acc[0]), float(acc[1]), float(acc[2]),  # aN, aE, aD
                yaw, 0.0,                                      # yaw, yaw_rate
            )
            self._last_receive_error = None
        except Exception as exc:
            self._last_receive_error = str(exc)
            print(f"[SITL] send_setpoint error: {exc}")

    # ── State access ──────────────────────────────────────────────────────────
    def get_state(self) -> tuple:
        """Return (pos_enu, vel_enu) in sim ENU coordinates (metres, m/s)."""
        with self._lock:
            return self._pos_enu, self._vel_enu

    def is_at_pad_altitude(self) -> bool:
        """True when SITL interceptor has climbed to within TAKEOFF_TOL_M of PAD_ALTITUDE_M."""
        _, _, z = self._pos_enu          # ENU z = altitude
        return z >= (config.PAD_ALTITUDE_M - config.TAKEOFF_TOL_M)

    def is_fresh(self) -> bool:
        """True only while connected with a recent LOCAL_POSITION_NED sample."""
        if not self._connected or self._last_state_monotonic is None:
            return False
        return (time.monotonic() - self._last_state_monotonic) <= self.STATE_TIMEOUT_S

    def health(self) -> dict:
        age_s = None
        if self._last_state_monotonic is not None:
            age_s = max(0.0, time.monotonic() - self._last_state_monotonic)
        return {
            "connected": self._connected,
            "guided": self._guided,
            "armed": self._armed,
            "state_age_s": age_s,
            "fresh": self.is_fresh(),
            "state_timeout_s": self.STATE_TIMEOUT_S,
            "takeoff_complete": self._takeoff_complete,
            "takeoff_pending": self._takeoff_pending,
            "last_error": self._last_error,
            "last_receive_error": self._last_receive_error,
        }

    # ── Private ───────────────────────────────────────────────────────────────
    def _set_guided(self) -> bool:
        mode_map = self._conn.mode_mapping() or {}
        mode_id  = mode_map.get("GUIDED", 4)   # 4 = ArduCopter GUIDED fallback

        self._conn.mav.set_mode_send(
            self._conn.target_system,
            mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
            mode_id,
        )
        deadline = time.time() + self.MODE_TIMEOUT
        while time.time() < deadline:
            msg = self._conn.recv_match(type="HEARTBEAT", blocking=True, timeout=1.0)
            if msg and msg.custom_mode == mode_id:
                self._guided = True
                print(f"[SITL] GUIDED mode confirmed  (id={mode_id})")
                return True
        return False

    def _wait_for_position_ready(self, timeout_s: float) -> bool:
        """Wait (bounded) for EKF position estimate after DO_SET_HOME before arming."""
        deadline = time.time() + float(timeout_s)
        print("[SITL] Waiting for EKF position estimate after home reset …")
        while True:
            remaining = deadline - time.time()
            if remaining <= 0.0:
                self._last_error = (
                    f"pre-arm EKF position estimate timeout after {float(timeout_s):.1f}s "
                    f"(last STATUSTEXT: {self.status_messages[-1] if self.status_messages else 'none'})"
                )
                return False
            try:
                msg = self._conn.recv_match(blocking=True, timeout=min(1.0, remaining))
            except Exception as exc:
                self._last_error = f"position readiness receive error: {exc}"
                return False
            if msg is None:
                continue
            if msg.get_type() == "STATUSTEXT":
                self._record_statustext(msg)
                continue
            if msg.get_type() == "LOCAL_POSITION_NED":
                print("[SITL] EKF position estimate available")
                return True

    def _wait_takeoff_complete(self, timeout_s: float) -> bool:
        """Block until takeoff reaches pad altitude (bounded), before setpoint streaming."""
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            if self.is_fresh() and self.is_at_pad_altitude():
                self._takeoff_complete = True
                self._takeoff_pending = False
                print(f"[SITL] Takeoff complete at pad altitude ({config.PAD_ALTITUDE_M} m)")
                return True
            time.sleep(0.05)
        self._last_error = (
            f"takeoff completion timeout after {float(timeout_s):.1f}s "
            f"(last STATUSTEXT: {self.status_messages[-1] if self.status_messages else 'none'})"
        )
        self._takeoff_complete = False
        self._takeoff_pending = False
        return False

    def _arm(self) -> bool:
        """Arm with bounded retries; preserve STATUSTEXT and surface the last rejection reason."""
        deadline = time.time() + self._arm_retry_timeout_s
        attempt = 0
        while attempt < self._max_arm_attempts and time.time() < deadline:
            attempt += 1
            self.arm_attempt_count = attempt
            self._conn.mav.command_long_send(
                self._conn.target_system,
                self._conn.target_component,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                0, 1, 0, 0, 0, 0, 0, 0,
            )
            result = self._recv_ack_or_status(
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                min(deadline, time.time() + 2.0),
            )
            if result == mavutil.mavlink.MAV_RESULT_ACCEPTED:
                self._armed = True
                print(f"[SITL] Armed after {attempt} attempt(s)")
                return True
            if attempt % 10 == 0:
                last = self.status_messages[-1] if self.status_messages else "no STATUSTEXT"
                print(f"[SITL] Arm attempt {attempt} rejected (MAV_RESULT={result}); last text: {last}")
            time.sleep(self._arm_retry_interval_s)
        self._last_error = (
            f"arm rejected after {attempt} attempt(s) "
            f"(last STATUSTEXT: {self.status_messages[-1] if self.status_messages else 'none'})"
        )
        return False

    def _recv_loop(self):
        """Background thread: drain LOCAL_POSITION_NED and cache as ENU."""
        while self._recv_running:
            try:
                msg = self._conn.recv_match(
                    type=["LOCAL_POSITION_NED"],
                    blocking=True, timeout=0.05)
                if msg is None:
                    continue
                values = tuple(float(value) for value in (
                    msg.x, msg.y, msg.z, msg.vx, msg.vy, msg.vz,
                ))
                if not all(math.isfinite(value) for value in values):
                    with self._lock:
                        self._connected = False
                        self._last_receive_error = "non-finite LOCAL_POSITION_NED sample"
                    continue
                # LOCAL_NED: x=North, y=East, z=Down → ENU via ned_to_enu
                pos_enu = ned_to_enu(values[:3])
                vel_enu = ned_to_enu(values[3:])
                with self._lock:
                    self._pos_enu = pos_enu
                    self._vel_enu = vel_enu
                    self._last_state_monotonic = time.monotonic()
                    self._last_receive_error = None
                    self._connected = True
            except Exception as exc:
                self._connected = False
                self._last_receive_error = str(exc)
                if self._recv_running:
                    print(f"[SITL] receive error: {exc}")
                time.sleep(0.05)
