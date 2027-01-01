"""Mission-mode navigation controllers (terrain following, obstacle avoidance, GNSS-denied waypoints).

Controllers receive ONLY estimated navigation state, prior DEM lookups at their
estimated positions, and simulated LiDAR range measurements. Ground-truth position
and truth obstacle positions are never passed.
"""

from __future__ import annotations

import math

import numpy as np


def _clamp(v, lo, hi):
    return min(max(float(v), lo), hi)


class TerrainFollowController:
    """Follow XY route at target AGL with lookahead DEM slope feedforward and braking limits."""

    def __init__(self, nav_cfg: dict, max_speed_mps: float = 36.0, max_accel_mps2: float = 22.0):
        self.nav_cfg = dict(nav_cfg)
        self.max_speed = float(max_speed_mps)
        self.max_accel = float(max_accel_mps2)
        self.wp_index = 1

    def _route_frame(self, est_pos, waypoints, accept_m: float = 40.0):
        wps = np.asarray(waypoints, dtype=float)
        for _ in range(len(wps)):
            if self.wp_index >= len(wps) - 1:
                break
            cur = wps[self.wp_index]
            nxt = wps[self.wp_index + 1]
            dx, dy = cur[0] - est_pos[0], cur[1] - est_pos[1]
            d_cur = math.hypot(dx, dy)
            seg_x, seg_y = nxt[0] - cur[0], nxt[1] - cur[1]
            seg_len = max(math.hypot(seg_x, seg_y), 1e-6)
            # Signed progress past current waypoint along the outgoing segment direction
            past_m = (dx * seg_x + dy * seg_y) / seg_len
            cross_m = abs(dx * (-seg_y) + dy * seg_x) / seg_len
            if d_cur < accept_m or (past_m > 18.0 and cross_m < 95.0):
                self.wp_index += 1
            else:
                break
        goal = wps[self.wp_index]
        to_goal = np.array([goal[0] - est_pos[0], goal[1] - est_pos[1], 0.0])
        d = float(np.linalg.norm(to_goal))
        return d, to_goal / max(d, 1e-6), len(wps) - 1

    def compute_accel(self, est_pos, est_vel, waypoints, obstacle_clear_m: float = 500.0,
                      ground_now_est: float | None = None, ground_ahead_est: float | None = None,
                      agl_meas: float | None = None, lookahead_s: float = 2.0) -> np.ndarray:
        est_pos = np.asarray(est_pos, dtype=float)
        est_vel = np.asarray(est_vel, dtype=float)
        dist_goal, dir_xy, last_idx = self._route_frame(est_pos, waypoints)
        agl_floor = float(self.nav_cfg["terrain_agl_floor_m"])
        agl_target = float(self.nav_cfg["terrain_agl_target_m"])

        # AGL vertical feedback (measured AGL + vertical velocity damping) plus DEM slope climb feedforward
        agl_now = float(agl_meas) if agl_meas is not None else agl_target
        slope_vz_ff = 0.0
        if ground_now_est is not None and ground_ahead_est is not None:
            slope_vz_ff = _clamp((float(ground_ahead_est) - float(ground_now_est)) / max(lookahead_s, 0.5), -8.0, 12.0)
        agl_err = agl_target - agl_now
        v_z_des = _clamp(1.8 * agl_err, -12.0, 25.0) + slope_vz_ff
        # Extra climb if close to hard floor
        a_z_extra = min(16.0, 2.2 * (agl_floor - agl_now)) if agl_now < agl_floor else 0.0

        speed_base = self.max_speed * float(self.nav_cfg.get("terrain_speed_scale", 1.0))
        # Obstacle-only braking (ground returns never brake forward speed; they trigger climb)
        v_brake = math.sqrt(max(0.0, 2.0 * 0.7 * self.max_accel * max(obstacle_clear_m - 22.0, 0.0)))
        v_des_speed = min(speed_base, v_brake)
        if self.wp_index == last_idx:
            v_des_speed = min(v_des_speed, math.sqrt(max(0.0, 2.0 * 5.0 * max(dist_goal - 8.0, 0.0))))

        v_des = np.array([dir_xy[0] * v_des_speed, dir_xy[1] * v_des_speed, v_z_des])
        az = min(self.max_accel, max(-self.max_accel, 2.4 * (v_des[2] - est_vel[2]) + a_z_extra))
        # Reserve vertical accel authority first (terrain safety priority), then horizontal.
        h_budget = math.sqrt(max(self.max_accel ** 2 - az ** 2, 0.25 * self.max_accel ** 2))
        ah_xy = np.array([2.2 * (v_des[0] - est_vel[0]), 2.2 * (v_des[1] - est_vel[1])])
        hn = float(np.linalg.norm(ah_xy))
        if hn > h_budget:
            ah_xy *= h_budget / hn
        return np.array([ah_xy[0], ah_xy[1], az])


class ObstacleEvadeController(TerrainFollowController):
    """VFH hard-clearance valley selection over 360-deg LiDAR beams.

    Candidate headings passing a stopping/clearance margin filter are scored by
    route-goal alignment and turn smoothness. Collisions terminate episodes in
    the simulator, so safe corridor selection is enforced physically.
    """

    def __init__(self, nav_cfg: dict, max_speed_mps: float = 26.0, max_accel_mps2: float = 25.0):
        super().__init__(nav_cfg, max_speed_mps, max_accel_mps2)
        self._prev_yaw = None
        self._cand_offsets = np.linspace(-math.pi, math.pi, 72, endpoint=False)

    def compute_accel(self, est_pos, est_vel, waypoints, obstacle_clear_m: float = 500.0,
                      ground_now_est: float | None = None, ground_ahead_est: float | None = None,
                      agl_meas: float | None = None, lookahead_s: float = 2.0,
                      side_clear: tuple[float, float] = (500.0, 500.0),
                      ray_ranges=None, ray_dirs_xy=None, ray_angles=None) -> np.ndarray:
        est_pos = np.asarray(est_pos, dtype=float)
        est_vel = np.asarray(est_vel, dtype=float)
        dist_goal, u_goal, last_idx = self._route_frame(est_pos, waypoints, accept_m=32.0)
        goal_yaw = math.atan2(float(u_goal[1]), float(u_goal[0]))
        if self._prev_yaw is None:
            self._prev_yaw = goal_yaw

        # Candidate headings are anchored to the smoothed previous command heading
        # so candidate angles do not rotate purely with the transient turn of the aircraft.
        cand_yaw = self._prev_yaw + self._cand_offsets
        clearance_req = float(self.nav_cfg.get("evade_clearance_m", 16.0))
        corridor_half_w = max(14.0, clearance_req * float(self.nav_cfg.get("evade_corridor_scale", 1.4)))

        near_goal_hover = False
        if ray_ranges is not None and ray_angles is not None:
            rr = np.asarray(ray_ranges, dtype=float)
            ry = np.asarray(ray_angles, dtype=float)
            rel = np.angle(np.exp(1j * (ry[None, :] - cand_yaw[:, None])))  # (72, N_rays)
            fwd = rr[None, :] * np.cos(rel)
            lat = rr[None, :] * np.sin(rel)
            in_corridor = (np.abs(lat) < corridor_half_w) & (fwd > -8.0)
            cand_clear = np.min(np.where(in_corridor, fwd, 1e6), axis=1)
            cand_clear = np.minimum(cand_clear, 280.0)

            # Turning radius / braking requirement: slower when obstacles are close
            v_cruise = min(float(self.nav_cfg.get("evade_cruise_mps", 21.0)), self.max_speed)
            decel = 0.55 * self.max_accel
            req_clear = (v_cruise * v_cruise) / (2.0 * decel) + 20.0
            hard_ok = cand_clear >= req_clear
            goal_err = np.angle(np.exp(1j * (cand_yaw - goal_yaw)))
            prev_err = np.angle(np.exp(1j * (cand_yaw - self._prev_yaw)))
            prox = np.clip((120.0 - cand_clear) / 120.0, 0.0, 1.0) ** 2
            cost = np.where(hard_ok, 1.0 * goal_err ** 2 + 1.4 * prev_err ** 2 + 3.5 * prox, 1e9)
            if not np.any(hard_ok):
                cost = -cand_clear + 14.0 * prev_err ** 2
            best = int(np.argmin(cost))
            target_yaw = float(cand_yaw[best])
            turn_delta = float(np.angle(np.exp(1j * (target_yaw - self._prev_yaw))))
            max_step = 1.4 * 0.05
            self._prev_yaw = float(self._prev_yaw + np.clip(turn_delta, -max_step, max_step))
            self._prev_yaw = float(np.angle(np.exp(1j * self._prev_yaw)))
            v_hat_xy = np.array([math.cos(self._prev_yaw), math.sin(self._prev_yaw)])
            clear_here = float(cand_clear[best])
            v_brake = math.sqrt(max(0.0, 2.0 * decel * max(clear_here - 24.0, 0.0)))
            align = max(0.3, math.cos(min(abs(turn_delta), math.pi)))
            v_speed = min(v_cruise * (0.5 + 0.5 * align), v_brake) if hard_ok.any() else min(10.0, v_brake)
            if clear_here < req_clear * 1.25:
                v_speed = min(v_speed, 14.0)
            # Smooth terminal approach & hover over final waypoint
            if self.wp_index == last_idx:
                goal_dir = np.array([u_goal[0], u_goal[1]])
                blend = _clamp((80.0 - dist_goal) / 50.0, 0.0, 1.0) if hard_ok.any() else 0.0
                dir_mix = (1.0 - blend) * v_hat_xy + blend * goal_dir
                dn = float(np.linalg.norm(dir_mix))
                if dn > 1e-6:
                    v_hat_xy = dir_mix / dn
                v_goal = min(math.sqrt(max(0.0, 2.0 * 3.0 * max(dist_goal - 5.0, 0.0))), v_cruise)
                v_speed = min(v_speed, v_goal)
                if dist_goal < 6.0:
                    near_goal_hover = True
        else:
            self._prev_yaw = goal_yaw
            v_hat_xy = np.array([u_goal[0], u_goal[1]])
            v_speed = min(20.0, math.sqrt(max(0.0, 2.0 * 3.0 * max(dist_goal - 5.0, 0.0)))) if self.wp_index == last_idx else 20.0

        v_des_xy = v_hat_xy * v_speed
        agl_target = float(self.nav_cfg["terrain_agl_target_m"])
        agl_now = float(agl_meas) if agl_meas is not None else agl_target
        v_z_des = _clamp(1.5 * (agl_target - agl_now), -7.0, 10.0)
        gain_xy = 2.5 if (near_goal_hover or (self.wp_index == last_idx and dist_goal < 4.0)) else 2.8
        a = np.array([gain_xy * (v_des_xy[0] - est_vel[0]), gain_xy * (v_des_xy[1] - est_vel[1]), 2.5 * (v_z_des - est_vel[2])])
        n = float(np.linalg.norm(a))
        if n > self.max_accel:
            a *= self.max_accel / n
        return a


class GnssDeniedWaypointController(TerrainFollowController):
    """Waypoint navigation using estimated position and AGL measurements."""

    def compute_accel(self, est_pos, est_vel, waypoints, obstacle_clear_m: float = 500.0,
                      ground_now_est: float | None = None, ground_ahead_est: float | None = None,
                      agl_meas: float | None = None, lookahead_s: float = 2.0) -> np.ndarray:
        est_pos = np.asarray(est_pos, dtype=float)
        est_vel = np.asarray(est_vel, dtype=float)
        dist_goal, dir_xy, last_idx = self._route_frame(est_pos, waypoints, accept_m=28.0)
        agl_target = max(float(self.nav_cfg["terrain_agl_target_m"]), float(self.nav_cfg["terrain_agl_floor_m"]) + 5.0)
        agl_now = float(agl_meas) if agl_meas is not None else agl_target
        v_z = _clamp(1.4 * (agl_target - agl_now), -7.0, 9.0)
        slope_vz = 0.0
        if ground_now_est is not None and ground_ahead_est is not None:
            slope_vz = _clamp((float(ground_ahead_est) - float(ground_now_est)) / max(lookahead_s, 0.5), -6.0, 9.0)
        spd = min(26.0 * float(self.nav_cfg.get("terrain_speed_scale", 1.0)), math.sqrt(max(0.0, 2.0 * 5.0 * max(dist_goal - 6.0, 0.0))))
        if self.wp_index != last_idx:
            spd = min(spd, math.sqrt(max(0.0, 2.0 * 8.0 * max(obstacle_clear_m - 20.0, 0.0))))
        v_des = np.array([dir_xy[0] * spd, dir_xy[1] * spd, v_z + slope_vz])
        a = 2.2 * (v_des - est_vel)
        n = float(np.linalg.norm(a))
        if n > self.max_accel:
            a *= self.max_accel / n
        return a
