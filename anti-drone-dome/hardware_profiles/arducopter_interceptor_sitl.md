# ArduCopter SITL interceptor `.parm` — usage and mapping

**File:** `arducopter_interceptor_sitl.parm` (this directory). **Simulation only.**

## Load it in a SITL run

- **Direct binary:** `arducopter --defaults arducopter_interceptor_sitl.parm --home=43.0,-79.0,0,0`
- **`sim_vehicle.py`:** `python3 Tools/autotest/sim_vehicle.py -v ArduCopter --home=43.0,-79.0,0,0 --defaults /absolute/path/to/arducopter_interceptor_sitl.parm --out=udp:127.0.0.1:14560 -w`
- After ArduPilot prints `Waiting for heartbeat ...`, connect the repo bridge (`comms.sitl_bridge.SITLBridge`) which now waits for EKF position, retries arming with STATUSTEXT preserved, and gates position setpoints until takeoff completes.

## Mapping to `hardware_profiles/ardupilot_sitl.json`

| Profile field | `.parm` setting |
|---|---|
| `vehicle.max_speed_mps = 70.0` | `WP_SPD = 7000` cm/s |
| `vehicle.max_accel_mps2 = 166.77` | `WP_ACC = 16677` cm/s² |
| `vehicle.mass_kg = 1.5` | SITL default quad-X frame (not a direct parameter key) |
| `safety.actuation_enabled = false` (profile metadata) | Simulation only; no physical actuation implied |
| Interceptor lean/rate authority | `ANGLE_MAX = 8000`, `ATC_ANG_RLL_P/PIT_P = 8.0`, `ATC_RATE_R/P_MAX = 400` |
| Position/velocity/accel tracking | `PSC_JERK_XY = 100`, `PSC_JERK_Z = 20`, `PSC_ACCZ_*`, `PSC_VELZ_P = 1.5` |
| Deterministic paired-seed bench | `SIM_WIND_SPD = 0`, `SIM_GYR_RND = 0`, `SIM_ACC_RND = 0`, `SIM_GPS_NOISE = 0`, `SIM_SPEEDUP = 1.0` (repo PyBullet world owns wind/noise) |
| Offline loopback bench only | `FS_GCS_ENABLE = 0`, `FS_THR_ENABLE = 0`, `GUID_OPTIONS = 0` |

## Why not `ARMING_CHECK = 0`

Pre-arm checks and arming sequencing are intentionally left **enabled**. The fair fix is in `comms/sitl_bridge.py` on `fix/sitlbridge-stage-b-hardening`: wait for EKF position after `DO_SET_HOME`, bounded arm retries with STATUSTEXT preserved, takeoff completion before position setpoints, and hard-fail (never placeholder FC substitution) on connection failure. Turning off arming checks would hide the exact Stage-B integration defects this profile is meant to expose and measure fairly.
