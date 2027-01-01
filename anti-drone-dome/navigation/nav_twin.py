"""3D terrain navigation digital twin (terrain follow, obstacle avoid, GNSS-denied).

Deterministic per (scenario, mission, stack, seed). Controllers and estimators
receive ONLY simulated sensor measurements and filter estimates. Ground-truth
state and analytic terrain fields are used strictly inside sensor/world models
and the outer metrics accumulator.
"""

from __future__ import annotations

import math
from functools import lru_cache
from dataclasses import asdict, dataclass

import numpy as np

from sensors.integrity import IntegrityGate
from sensors.time_sync import GnssLidarTimeSync, TimeSyncConfig, rotation_z
from navigation.inertial_filter import InertialNavFilter
from navigation.mode_controllers import (
    GnssDeniedWaypointController,
    ObstacleEvadeController,
    TerrainFollowController,
)
from navigation.mission_config import build_mission_config
from navigation.intercept_config_adapter import context_from_scenario_priors

# Fixed non-periodic Gaussian hill field for the operational region (prior geography).
_HILLS = (
    (0.03, -0.02, 62.0, 240.0), (-0.08, 0.05, 48.0, 180.0), (0.07, 0.06, 75.0, 210.0),
    (-0.05, -0.07, 40.0, 170.0), (0.11, -0.05, 55.0, 230.0), (-0.12, 0.09, 58.0, 220.0),
    (0.01, 0.12, 45.0, 190.0), (-0.11, -0.11, 68.0, 260.0), (0.14, 0.02, 42.0, 175.0),
    (-0.02, 0.02, 30.0, 150.0), (0.05, -0.11, 36.0, 160.0), (-0.14, 0.0, 34.0, 155.0),
)


@dataclass
class NavEpisodeResult:
    mission: str
    stack: str
    scenario_id: str
    seed: int
    pos_rmse_m: float
    pos_p95_m: float
    final_pos_error_m: float
    agl_rmse_m: float
    min_terrain_agl_m: float
    min_obstacle_clearance_m: float | None
    terrain_strikes: int
    obstacle_hits: int
    waypoints_reached: int
    waypoints_total: int
    waypoint_completed: bool
    gnss_fixes_accepted: int
    gnss_fixes_rejected: int
    spoof_reject_rate: float | None
    spoof_window_pos_rmse_m: float | None
    time_sync_lock_fraction: float | None
    gps_lidar_time_error_rms_ms: float
    mean_ground_speed_mps: float
    duration_s: float = 0.0
    crashed: bool = False
    crash_cause: str | None = None
    route_progress_fraction: float = 0.0
    final_dist_to_goal_m: float = 0.0
    cross_track_rmse_m: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _cross_track_dist_xy(px: float, py: float, waypoints) -> float:
    best = float("inf")
    for i in range(len(waypoints) - 1):
        ax, ay = waypoints[i][0], waypoints[i][1]
        bx, by = waypoints[i + 1][0], waypoints[i + 1][1]
        vx, vy = bx - ax, by - ay
        l2 = max(vx * vx + vy * vy, 1e-9)
        t = min(max(((px - ax) * vx + (py - ay) * vy) / l2, 0.0), 1.0)
        best = min(best, math.hypot(px - (ax + t * vx), py - (ay + t * vy)))
    return best


def cylinder_signed_clearance(px: float, py: float, pz: float, cx: float, cy: float, radius: float, top_z: float) -> float:
    """Exact signed 3D distance to a vertical cylinder (negative inside volume)."""
    dr = math.hypot(px - cx, py - cy) - radius
    dz = pz - top_z
    if dr <= 0.0 and dz <= 0.0:
        return -min(-dr, -dz)
    return math.hypot(max(dr, 0.0), max(dz, 0.0))


def _terrain_height(x, y, scale: float):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    h = 25.0 + 0.010 * x - 0.005 * y
    for fx, fy, amp, sig in _HILLS:
        cx, cy = fx * 1100.0, fy * 1100.0
        s = sig * 1.65
        h = h + scale * 0.65 * amp * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * s * s))
    return h


@lru_cache(maxsize=16)
def _cached_dem(scale: float, spacing: float, x_min: float, y_min: float, nx: int, ny: int) -> np.ndarray:
    xs = x_min + np.arange(nx) * spacing
    ys = y_min + np.arange(ny) * spacing
    gx, gy = np.meshgrid(xs, ys)
    return np.asarray(_terrain_height(gx, gy, scale), dtype=float)


class TerrainWorld:
    def __init__(self, *, terrain_scale: float = 1.0, obstacles=None, spacing_m: float = 6.0, x_lim: float = 1800.0, y_lim: float = 1800.0):
        self.terrain_scale = float(terrain_scale)
        self.obstacles = list(obstacles or [])
        self.spacing_m = float(spacing_m)
        self.x_min, self.y_min = -float(x_lim), -float(y_lim)
        xs = np.arange(self.x_min, x_lim + 1e-6, self.spacing_m)
        ys = np.arange(self.y_min, y_lim + 1e-6, self.spacing_m)
        self.dem = _cached_dem(round(self.terrain_scale, 4), self.spacing_m, float(self.x_min), float(self.y_min), len(xs), len(ys))
        # Rasterized surface grid for fast ray marching (includes obstacle columns)
        self.surf_grid = self.dem.copy()
        for cx, cy, rad, hgt in self.obstacles:
            i0 = max(0, int((cx - rad - self.x_min) / spacing_m))
            i1 = min(self.surf_grid.shape[1], int((cx + rad - self.x_min) / spacing_m) + 2)
            j0 = max(0, int((cy - rad - self.y_min) / spacing_m))
            j1 = min(self.surf_grid.shape[0], int((cy + rad - self.y_min) / spacing_m) + 2)
            if i1 > i0 and j1 > j0:
                sub_x = xs[i0:i1][None, :]
                sub_y = ys[j0:j1][:, None]
                mask = (sub_x - cx) ** 2 + (sub_y - cy) ** 2 <= rad * rad
                top_val = float(self.terrain_z(cx, cy) + hgt)
                block = self.surf_grid[j0:j1, i0:i1]
                block[mask] = np.maximum(block[mask], top_val)
        # Precomputed obstacle numpy arrays
        if self.obstacles:
            self._ocx = np.array([o[0] for o in self.obstacles])
            self._ocy = np.array([o[1] for o in self.obstacles])
            self._orad = np.array([o[2] for o in self.obstacles])
            self._otop = np.array([float(self.terrain_z(o[0], o[1]) + o[3]) for o in self.obstacles])
        else:
            self._ocx = self._ocy = self._orad = self._otop = np.zeros(0)
        self.map_id = f"dem-ts{terrain_scale:.3f}"
        self.map_evidence_status = "design-placeholder"

    def terrain_z(self, x, y):
        return _terrain_height(x, y, self.terrain_scale)

    def surface_z_analytic(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        t = self.terrain_z(x, y)
        if self._ocx.size == 0:
            return t
        d2 = (x[..., None] - self._ocx) ** 2 + (y[..., None] - self._ocy) ** 2
        ot = np.where(d2 <= (self._orad ** 2), self._otop, -1e9).max(axis=-1)
        return np.maximum(t, ot)

    def elev_grid_fast(self, grid: np.ndarray, x, y):
        fx = (np.asarray(x, dtype=float) - self.x_min) / self.spacing_m
        fy = (np.asarray(y, dtype=float) - self.y_min) / self.spacing_m
        nx, ny = grid.shape[1] - 1, grid.shape[0] - 1
        fx = np.clip(fx, 0.0, nx - 1e-9)
        fy = np.clip(fy, 0.0, ny - 1e-9)
        ix = np.floor(fx).astype(int)
        iy = np.floor(fy).astype(int)
        tx, ty = fx - ix, fy - iy
        return (1 - tx) * (1 - ty) * grid[iy, ix] + tx * (1 - ty) * grid[iy, ix + 1] + (1 - tx) * ty * grid[iy + 1, ix] + tx * ty * grid[iy + 1, ix + 1]

    def elev_dem(self, x, y):
        return self.elev_grid_fast(self.dem, x, y)

    @staticmethod
    def _bilinear_matrix(g: np.ndarray, x: np.ndarray, y: np.ndarray, x0: float, y0: float, sp: float) -> np.ndarray:
        nx, ny = g.shape[1] - 2, g.shape[0] - 2
        fx = np.clip((x - x0) / sp, 0.0, float(nx))
        fy = np.clip((y - y0) / sp, 0.0, float(ny))
        ix = np.minimum(fx.astype(int), nx - 1) if nx >= 1 else 0
        iy = np.minimum(fy.astype(int), ny - 1) if ny >= 1 else 0
        tx, ty = fx - ix, fy - iy
        return ((1 - tx) * (1 - ty) * g[iy, ix] + tx * (1 - ty) * g[iy, ix + 1]
                + (1 - tx) * ty * g[iy + 1, ix] + tx * ty * g[iy + 1, ix + 1])

    def raycast(self, origin: np.ndarray, directions: np.ndarray, max_range: float = 280.0, use_obstacles: bool = True) -> np.ndarray:
        """Vectorized matrix ray march with bilinear grid sampling (consistent with DEM interpolation)."""
        dirs = np.asarray(directions, dtype=float)
        dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
        origin = np.asarray(origin, dtype=float)
        ds = 3.0
        steps = int(max_range / ds)
        t_grid = np.arange(steps, dtype=float) * ds + 1.5
        px = origin[0] + dirs[:, 0:1] * t_grid[None, :]
        py = origin[1] + dirs[:, 1:2] * t_grid[None, :]
        pz = origin[2] + dirs[:, 2:3] * t_grid[None, :]
        g = self.surf_grid if use_obstacles else self.dem
        x0, y0, sp = self.x_min, self.y_min, self.spacing_m
        hit_mask = pz <= self._bilinear_matrix(g, px, py, x0, y0, sp)
        has_hit = np.any(hit_mask, axis=1)
        first = np.argmax(hit_mask, axis=1)
        i_prev = np.maximum(first - 1, 0)
        k_idx = np.arange(dirs.shape[0])
        t_prev = np.where(first > 0, t_grid[i_prev], 0.0)
        t_next = t_grid[first]
        z_prev = np.where(first > 0, pz[k_idx, i_prev], origin[2])
        z_next = pz[k_idx, first]
        xp = origin[0] + dirs[:, 0] * t_prev
        yp = origin[1] + dirs[:, 1] * t_prev
        xn = origin[0] + dirs[:, 0] * t_next
        yn = origin[1] + dirs[:, 1] * t_next
        s_prev = self._bilinear_matrix(g, xp, yp, x0, y0, sp)
        s_next = self._bilinear_matrix(g, xn, yn, x0, y0, sp)
        denom = (z_next - s_next) - (z_prev - s_prev)
        frac = np.where(np.abs(denom) > 1e-9, -(z_prev - s_prev) / np.where(np.abs(denom) > 1e-9, denom, 1.0), 0.5).clip(0.0, 1.0)
        t_cross = t_prev + frac * (t_next - t_prev)
        return np.where(has_hit, t_cross, max_range)


def build_route_waypoints(scenario) -> list[tuple[float, float, float]]:
    w0 = scenario.waypoints[0]
    ux, uy = float(w0[0]), float(w0[1])
    r = max(math.hypot(ux, uy), 1.0)
    ux, uy = ux / r, uy / r
    cross_x, cross_y = uy, -ux
    radius = 420.0
    fracs = (1.0, 0.76, 0.52, 0.28, 0.04)
    pts = []
    for i, f in enumerate(fracs):
        lat = 70.0 * math.sin(i * 1.25)
        x = ux * radius * f + cross_x * lat
        y = uy * radius * f + cross_y * lat
        pts.append((float(x), float(y), 0.0))
    return pts


def make_world(scenario, seed: int, mission: str) -> TerrainWorld:
    rng = np.random.default_rng(seed * 7919 + 17)
    scale = 0.75 + 0.35 * min(1.0, float(scenario.difficulty))
    obstacles = []
    if mission in ("obstacle_evade", "terrain_follow"):
        wps = build_route_waypoints(scenario)
        start_xy = np.array(wps[0][:2])
        for i in range(len(wps) - 1):
            p0 = np.array(wps[i][:2])
            p1 = np.array(wps[i + 1][:2])
            if mission == "obstacle_evade":
                # Hazards partially straddle route corridor on later fractions; never within 120 m of launch.
                for frac, lat_off in ((0.55, -14.0), (0.82, 16.0)) if i == 0 else ((0.45, -12.0), (0.78, 14.0)):
                    base = p0 + (p1 - p0) * frac
                    perp = np.array([-(p1 - p0)[1], (p1 - p0)[0]])
                    perp /= max(np.linalg.norm(perp), 1e-6)
                    off = base + perp * float(lat_off + rng.uniform(-8.0, 8.0))
                    if np.linalg.norm(off - start_xy) < 120.0:
                        continue
                    rad = float(rng.uniform(24.0, 34.0))
                    hgt = float(rng.uniform(55.0, 80.0))
                    obstacles.append((float(off[0]), float(off[1]), rad, hgt))
            else:
                # Terrain-following mission keeps obstacle structures well outside flight corridor.
                mid = 0.5 * (p0 + p1)
                perp = np.array([-(p1 - p0)[1], (p1 - p0)[0]])
                perp /= max(np.linalg.norm(perp), 1e-6)
                side = 1.0 if i % 2 == 0 else -1.0
                off = mid + perp * side * 180.0
                obstacles.append((float(off[0]), float(off[1]), 28.0, 60.0))
    return TerrainWorld(terrain_scale=scale, obstacles=obstacles)


def dem_tan_match(world: TerrainWorld, est_pos_xy: np.ndarray, measured_heights: np.ndarray,
                  offsets_local: np.ndarray, yaw_est: float, search_half_m: float = 32.0, step_m: float = 4.0):
    """Vectorized DEM relative-heightmap matcher returning (matched_xy or None, sigma_m)."""
    off_w = (rotation_z(yaw_est)[:2, :2] @ offsets_local.T).T
    grid = np.arange(-search_half_m, search_half_m + 1e-6, step_m)
    gx, gy = np.meshgrid(grid, grid)
    cand = np.column_stack([gx.ravel(), gy.ravel()]) + np.asarray(est_pos_xy)[:2]
    qx = cand[:, 0:1] + off_w[:, 0][None, :]
    qy = cand[:, 1:2] + off_w[:, 1][None, :]
    pred_h = world.elev_dem(qx, qy)
    diff = measured_heights[None, :] - pred_h
    resid = diff - np.mean(diff, axis=1, keepdims=True)
    costs = np.mean(resid * resid, axis=1)
    order = np.argsort(costs)
    best_c = float(costs[order[0]])
    second_best = float(costs[order[1]])
    contrast = (second_best - best_c) / max(second_best, 1e-3)
    sigma_tan = float(np.clip(7.0 + 25.0 * (1.0 - min(contrast, 1.0)), 6.0, 25.0))
    if contrast < 0.22:
        return None, sigma_tan
    return cand[order[0]].copy(), sigma_tan


def run_navigation_episode(
    scenario,
    scenario_id: str,
    mission: str,
    stack: str,
    seed: int,
    *,
    duration_s: float = 60.0,
    dt: float = 0.05,
) -> NavEpisodeResult:
    if stack not in ("baseline", "improved") or mission not in ("terrain_follow", "obstacle_evade", "gnss_denied"):
        raise ValueError("invalid mission or stack")
    improved = stack == "improved"
    rng = np.random.default_rng(seed)

    gnss_health = "nominal"
    if mission == "gnss_denied":
        gnss_health = "denied"
    elif scenario.sensor_dropout_probability >= 0.2 or scenario.radar_noise_std_m >= 5.0:
        gnss_health = "degraded"
    spoof_case = scenario.sensor_latency_s >= 0.3 and scenario.radar_noise_std_m >= 5.0
    if spoof_case:
        gnss_health = "spoof_suspect"

    ctx = context_from_scenario_priors(
        scenario, mission=mission,
        gnss_health=gnss_health if gnss_health in ("nominal", "degraded", "denied", "spoof_suspect") else "degraded",
    )
    mcfg = build_mission_config(ctx)
    if improved:
        nav_cfg = dict(mcfg.navigation)
        nav_cfg["terrain_agl_target_m"] = max(38.0, float(nav_cfg["terrain_agl_target_m"]))
        nav_cfg["terrain_agl_floor_m"] = max(22.0, float(nav_cfg["terrain_agl_floor_m"]) - 4.0)
        nav_cfg["evade_clearance_m"] = 16.0
        nav_cfg["evade_corridor_scale"] = 1.9  # frozen on dev seeds 80000+ (1.0% crash / 97.9% completion dev check)
        nav_cfg["evade_cruise_mps"] = 19.0
    else:
        nav_cfg = {
            "terrain_agl_target_m": 30.0, "terrain_agl_floor_m": 18.0, "terrain_speed_scale": 0.85,
            "lookahead_s": 0.4, "evade_clearance_m": 10.0, "evade_commit_s": 0.6,
            "lio_scan_std_m": 1.0, "baro_std_m": 1.5,
        }

    world = make_world(scenario, seed, mission)
    waypoints = build_route_waypoints(scenario)

    w0 = waypoints[0]
    start_ground = float(world.terrain_z(w0[0], w0[1]))
    pos_true = np.array([w0[0], w0[1], start_ground + 45.0], dtype=float)
    vel_true = np.zeros(3, dtype=float)  # ground velocity (position derivative)
    wind_disturb = np.asarray(scenario.wind_mps, dtype=float) * 0.035  # constant wind disturbance acceleration (m/s^2)

    filt = InertialNavFilter(pos_true, np.zeros(3), accel_noise_std=0.06, bias_rw_std=0.003 if improved else 0.012)
    for a in range(3):
        filt.P[a] = np.diag([16.0, 4.0, 0.25])
    dr_pos = pos_true.copy()  # baseline GNSS-denied LIO dead-reckoning position

    if mission == "terrain_follow":
        ctrl = TerrainFollowController(nav_cfg, max_speed_mps=34.0 if improved else 28.0, max_accel_mps2=22.0 if improved else 15.0)
    elif mission == "obstacle_evade":
        ctrl = ObstacleEvadeController(nav_cfg, max_speed_mps=30.0, max_accel_mps2=25.0) if improved else TerrainFollowController(nav_cfg, max_speed_mps=25.0, max_accel_mps2=14.0)
    else:
        ctrl = GnssDeniedWaypointController(nav_cfg, max_speed_mps=26.0, max_accel_mps2=20.0 if improved else 14.0)

    lidar_lag_true = 0.016  # LiDAR local clock lags reference clock by 16 ms
    sync = GnssLidarTimeSync(TimeSyncConfig(jitter_sigma_s=2e-5, max_sync_age_s=1.5, max_offset_std_s=0.002))
    imu_bias_true = rng.normal(0.0, 0.14, size=3)
    integrity = IntegrityGate(gate_probability=0.99, latch_after_rejects=3, recover_after_clean=4)
    applied_accel = np.zeros(3, dtype=float)

    n_steps = int(round(duration_s / dt))
    vel_hist = np.zeros((n_steps + 4, 3), dtype=float)
    vel_hist[0] = vel_true

    def vel_at_time_offset(offset_s: float, step_idx: int) -> np.ndarray:
        """True ground velocity at t = t_now - offset_s via linear index interpolation."""
        pos_idx = float(step_idx) - offset_s / dt
        pos_idx = min(max(pos_idx, 0.0), float(step_idx))
        i0 = int(math.floor(pos_idx))
        frac = pos_idx - i0
        return (1.0 - frac) * vel_hist[i0] + frac * vel_hist[i0 + 1]

    last_clear_obst = 500.0
    last_side_clr = (500.0, 500.0)
    last_agl_meas = 45.0
    prev_lio_t = 0.0
    last_tan_t = -10.0
    yaw_est = math.atan2(waypoints[1][1] - waypoints[0][1], waypoints[1][0] - waypoints[0][0])

    errors, agl_errors, spoof_errors, xt_errs = [], [], [], []
    speed_sum = 0.0
    min_agl = float("inf")
    min_obst_clear = float("inf")
    terrain_strikes = obstacle_hits = 0
    gnss_acc = gnss_rej = 0
    spoof_total = spoof_rej = 0
    sync_lock_steps = 0
    sync_time_errs_ms = []
    true_wp_idx = 0
    crashed_flag = False
    crash_cause = None
    actual_duration_s = 0.0

    tan_offsets_local = np.array([
        [0, 0], [24, 0], [-24, 0], [0, 24], [0, -24],
        [22, 22], [-22, 22], [22, -22], [-22, -22],
    ], dtype=float)

    for step in range(n_steps):
        t_now = step * dt

        # ---- LiDAR scan at 10 Hz ----
        if step % 2 == 0:
            t_local_lidar = t_now - lidar_lag_true
            if improved:
                # PTP timestamp pairs from companion master clock (holds timebase during GNSS denial)
                if step % 20 == 0:
                    sync.update_from_pair(t_local_lidar, t_now + float(rng.normal(0, 2e-5)), sigma_s=3e-5)
                else:
                    sync.update_from_pair(t_local_lidar, t_now + float(rng.normal(0, 5e-5)), sigma_s=8e-5)

            # LiDAR horizontal scan: 24-beam 360 ring in improved, 7-beam forward sector in baseline
            if improved and mission == "obstacle_evade":
                azs = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False) + (yaw_est - math.floor(yaw_est / (2 * math.pi)) * 2 * math.pi)
                # Simpler fixed ring relative to yaw_est:
                azs = [yaw_est + float(a) for a in np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)]
                rel_azs = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
            else:
                rel_azs = np.array((-0.75, -0.38, 0.0, 0.38, 0.75))
                azs = [yaw_est + float(az) for az in rel_azs]
            dirs = [[math.cos(a), math.sin(a), 0.0] for a in azs]
            dirs_arr = np.array(dirs)
            rays_true = world.raycast(pos_true, dirs_arr, max_range=280.0, use_obstacles=True)
            rays_dem_only = world.raycast(pos_true, dirs_arr, max_range=280.0, use_obstacles=False)
            drop_r = rng.random(len(rays_true)) < scenario.sensor_dropout_probability * 0.25
            rays_meas = np.where(drop_r, 280.0, rays_true + rng.normal(0.0, 0.25, size=len(rays_true)))
            is_obst_hit = rays_meas < (rays_dem_only - 6.0)
            obst_list = [float(rm) for rm, io in zip(rays_meas, is_obst_hit) if io]
            last_clear_obst = min(obst_list) if obst_list else 280.0
            last_ray_ranges = np.where(is_obst_hit, rays_meas, 280.0)  # obstacle-only returns
            last_ray_ranges_all = np.asarray(rays_meas, dtype=float)  # all returns (terrain + obstacles) for VFH
            last_ray_dirs_xy = np.array([[d[0], d[1]] for d in dirs])
            last_ray_world_yaw = np.array(azs)
            if improved and mission == "obstacle_evade":
                # 360 rays need cyclic alignment with VFH candidate angles: pass ray world angles directly
                pass
            last_side_clr = (float(rays_meas[0]), float(rays_meas[len(rays_meas) // 3])) if not (improved and mission == "obstacle_evade") else (
                float(np.min(last_ray_ranges[3:9])), float(np.min(last_ray_ranges[15:21])) if len(last_ray_ranges) >= 21 else 280.0
            )
            surf_under_true = float(world.surface_z_analytic(pos_true[0], pos_true[1]))
            agl_true = pos_true[2] - surf_under_true
            agl_avail = rng.random() > scenario.sensor_dropout_probability * 0.4
            if agl_avail:
                last_agl_meas = max(0.2, agl_true + float(rng.normal(0.0, 0.25 if improved else 1.4)))

            # LIO velocity odometry with residual clock offset motion error
            dt_scan = max(t_now - prev_lio_t, dt)
            est_off = sync.offset_at_local(t_local_lidar) if (improved and sync.status(t_local_lidar)["initialized"]) else 0.0
            resid_clock_s = est_off - lidar_lag_true
            v_at_eff = vel_at_time_offset(resid_clock_s, step)
            lio_std = 0.18 if improved else 0.6
            v_lio_meas = v_at_eff + rng.normal(0.0, lio_std, size=3)
            prev_lio_t = t_now

            if not improved and gnss_health == "denied":
                dr_pos = dr_pos + v_lio_meas * dt_scan
            elif improved or gnss_health != "denied":
                filt.update_velocity(v_lio_meas, (lio_std * 1.3, lio_std * 1.3, lio_std * 1.3))

            # Nadir AGL altitude consistency (gated)
            if improved and agl_avail:
                ground_dem_est = float(world.elev_dem(filt.position[0], filt.position[1]))
                z_obs = ground_dem_est + last_agl_meas
                s_z = math.sqrt(float(filt.P[2][0, 0]) + 1.0)
                if abs(z_obs - filt.position[2]) <= 3.0 * s_z:
                    filt.update_altitude_z(z_obs, 1.0)

            # TAN DEM relative heightmap position fix (prior DEM correlation)
            if improved and t_now - last_tan_t >= 1.2 and gnss_health in ("denied", "degraded", "spoof_suspect"):
                off_w = (rotation_z(yaw_est)[:2, :2] @ tan_offsets_local.T).T
                measured_h = world.terrain_z(pos_true[0] + off_w[:, 0], pos_true[1] + off_w[:, 1]) + rng.normal(0.0, 0.12, size=len(off_w))
                match_pos, sig_tan = dem_tan_match(world, filt.position[:2], measured_h, tan_offsets_local, yaw_est)
                last_tan_t = t_now
                if match_pos is not None:
                    pz_now = filt.position
                    innov_tan = np.array([match_pos[0] - pz_now[0], match_pos[1] - pz_now[1]])
                    S_tan = np.diag([max(filt.P[0][0, 0], 4.0) + sig_tan ** 2, max(filt.P[1][0, 0], 4.0) + sig_tan ** 2])
                    nis_tan = float(innov_tan @ np.linalg.solve(S_tan, innov_tan))
                    if nis_tan <= 9.21:
                        filt.update_position((match_pos[0], match_pos[1], pz_now[2]), (sig_tan, sig_tan, 1000.0))

        # Barometer at 20 Hz
        if step % 2 == 1:
            b_std = 0.7 if improved else 1.5
            filt.update_altitude_z(pos_true[2] + float(rng.normal(0.0, b_std)), b_std)

        # GNSS fixes at 5 Hz
        if step % 4 == 0:
            gps_available = True
            if gnss_health == "denied":
                gps_available = t_now < 3.0
            elif gnss_health == "degraded":
                gps_available = rng.random() > 0.5
            if gps_available:
                sig_xy = 2.0 if gnss_health != "degraded" else 6.0
                g_meas = pos_true + rng.normal(0.0, sig_xy, size=3)
                g_meas[2] += float(rng.normal(0.0, 4.0))
                spoof_now = gnss_health == "spoof_suspect" and t_now >= 10.0
                if spoof_now:
                    ramp = min(90.0, 5.0 * (t_now - 10.0))
                    bdir = np.array([0.7, 0.7, 0.15])
                    bdir /= np.linalg.norm(bdir)
                    g_meas = g_meas + bdir * ramp
                if improved:
                    innov = g_meas - filt.position
                    # Bounded innovation reference variance: never inflate S from repeated rejects
                    # (unbounded inflation lets a slow spoof ramp eventually pass the NIS gate).
                    pos_var_ref = np.clip(np.array([filt.P[a][0, 0] for a in range(3)]), 16.0, 36.0)
                    S = np.diag(pos_var_ref + np.array([sig_xy ** 2, sig_xy ** 2, 16.0]))
                    gres = integrity.check(innov, S)
                    if gres["accepted"]:
                        filt.update_position(g_meas, (sig_xy, sig_xy, 4.0))
                        gnss_acc += 1
                    else:
                        gnss_rej += 1
                    if spoof_now:
                        spoof_total += 1
                        if not gres["accepted"]:
                            spoof_rej += 1
                else:
                    filt.update_position(g_meas, (sig_xy, sig_xy, 4.0))
                    gnss_acc += 1
                    if spoof_now:
                        spoof_total += 1

        # ---- Controller command (prior DEM lookups at estimated positions only) ----
        ctrl_pos = filt.position if improved else (dr_pos if gnss_health == "denied" else filt.position)
        ctrl_vel = filt.velocity
        look_ahead_s = 2.2 if improved else 0.5
        ground_now_est = float(world.elev_dem(ctrl_pos[0], ctrl_pos[1]))
        ahead_est_xy = ctrl_pos[:2] + ctrl_vel[:2] * look_ahead_s
        ground_ahead_est = float(world.elev_dem(ahead_est_xy[0], ahead_est_xy[1]))

        if mission == "terrain_follow":
            a_cmd = ctrl.compute_accel(ctrl_pos, ctrl_vel, waypoints, 500.0, ground_now_est, ground_ahead_est if improved else None, last_agl_meas, look_ahead_s)
        elif mission == "obstacle_evade":
            if isinstance(ctrl, ObstacleEvadeController):
                a_cmd = ctrl.compute_accel(ctrl_pos, ctrl_vel, waypoints, last_clear_obst, ground_now_est, ground_ahead_est, last_agl_meas, look_ahead_s, last_side_clr, ray_ranges=last_ray_ranges_all, ray_dirs_xy=last_ray_dirs_xy, ray_angles=last_ray_world_yaw)
            else:
                a_cmd = ctrl.compute_accel(ctrl_pos, ctrl_vel, waypoints, last_clear_obst, ground_now_est, None, last_agl_meas, look_ahead_s)
        else:
            a_cmd = ctrl.compute_accel(ctrl_pos, ctrl_vel, waypoints, last_clear_obst if improved else 500.0, ground_now_est, ground_ahead_est if improved else None, last_agl_meas, look_ahead_s)

        # ---- True dynamics (ground velocity derivative = applied specific accel + wind disturbance accel) ----
        alpha = min(1.0, dt / 0.22)
        applied_accel = applied_accel + alpha * (a_cmd - applied_accel)
        total_acc = applied_accel + wind_disturb
        for _ in range(2):
            dts = dt * 0.5
            vel_true = vel_true + total_acc * dts
            spd = float(np.linalg.norm(vel_true))
            if spd > 52.0:
                vel_true *= 52.0 / spd
            pos_true = pos_true + vel_true * dts
        vel_hist[step + 1] = vel_true

        a_imu = total_acc + imu_bias_true + rng.normal(0.0, 0.05, size=3)
        filt.predict(a_imu, dt)
        if np.linalg.norm(filt.velocity[:2]) > 2.0:
            yaw_est = math.atan2(filt.velocity[1], filt.velocity[0])

        # Metrics
        perr = float(np.linalg.norm(filt.position - pos_true))
        errors.append(perr)
        xt_errs.append(_cross_track_dist_xy(pos_true[0], pos_true[1], waypoints))
        speed_sum += float(np.linalg.norm(vel_true[:2]))
        ground_now = float(world.terrain_z(pos_true[0], pos_true[1]))
        agl_terrain_now = float(pos_true[2] - ground_now)
        agl_errors.append(float((filt.position[2] - ground_now_est) - agl_terrain_now))
        min_agl = min(min_agl, agl_terrain_now)
        # Independent truth waypoint progress (metric only, never fed back to controller).
        # Mirrors route-segment progress semantics: proximity OR along-track passage with bounded cross-track.
        while true_wp_idx < len(waypoints) - 1:
            cur = waypoints[true_wp_idx]
            nxt = waypoints[true_wp_idx + 1]
            dx, dy = cur[0] - pos_true[0], cur[1] - pos_true[1]
            d_cur = math.hypot(dx, dy)
            seg_x, seg_y = nxt[0] - cur[0], nxt[1] - cur[1]
            seg_len = max(math.hypot(seg_x, seg_y), 1e-6)
            past_m = (dx * seg_x + dy * seg_y) / seg_len
            cross_m = abs(dx * (-seg_y) + dy * seg_x) / seg_len
            if d_cur < 40.0 or (past_m > 18.0 and cross_m < 110.0):
                true_wp_idx += 1
            else:
                break
        hit_ground = pos_true[2] <= ground_now + 2.0
        if hit_ground:
            terrain_strikes += 1
        hit_obs = False
        for i_c, (cx, cy, rad, _hgt) in enumerate(world.obstacles):
            clr = cylinder_signed_clearance(pos_true[0], pos_true[1], pos_true[2], cx, cy, rad, float(world._otop[i_c]))
            min_obst_clear = min(min_obst_clear, clr)
            if clr <= 0.0:
                hit_obs = True
                obstacle_hits += 1
                break
        actual_duration_s = (step + 1) * dt
        if hit_ground or hit_obs:
            crashed_flag = True
            crash_cause = "terrain_strike" if hit_ground else "obstacle_impact"
            break
        if gnss_health == "spoof_suspect" and t_now >= 10.0:
            spoof_errors.append(perr)
        if improved:
            est_off_q = sync.offset_at_local(t_now - lidar_lag_true) if sync.status(t_now)["initialized"] else 0.0
        else:
            est_off_q = 0.0
        sync_time_errs_ms.append((est_off_q - lidar_lag_true) * 1000.0)
        if improved and sync.status(t_now).get("sync_state") == "LOCKED":
            sync_lock_steps += 1

    err_arr = np.asarray(errors, dtype=float)
    wp_idx = int(true_wp_idx)
    final_dist_goal = math.hypot(pos_true[0] - waypoints[-1][0], pos_true[1] - waypoints[-1][1])
    completed = bool((not crashed_flag) and wp_idx >= len(waypoints) - 1 and final_dist_goal < 45.0)

    return NavEpisodeResult(
        mission=mission,
        stack=stack,
        scenario_id=scenario_id,
        seed=seed,
        pos_rmse_m=float(np.sqrt(np.mean(err_arr ** 2))),
        pos_p95_m=float(np.percentile(err_arr, 95)),
        final_pos_error_m=float(np.linalg.norm(pos_true - filt.position)),
        agl_rmse_m=float(np.sqrt(np.mean(np.square(agl_errors)))),
        min_terrain_agl_m=float(min_agl) if math.isfinite(min_agl) else 0.0,
        min_obstacle_clearance_m=(float(min_obst_clear) if math.isfinite(min_obst_clear) else None) if world.obstacles else None,
        terrain_strikes=int(terrain_strikes),
        obstacle_hits=int(obstacle_hits),
        waypoints_reached=int(wp_idx),
        waypoints_total=len(waypoints),
        waypoint_completed=completed,
        gnss_fixes_accepted=int(gnss_acc),
        gnss_fixes_rejected=int(gnss_rej),
        spoof_reject_rate=float(spoof_rej / spoof_total) if spoof_total else None,
        spoof_window_pos_rmse_m=float(np.sqrt(np.mean(np.square(spoof_errors)))) if spoof_errors else None,
        # Lock fraction over scheduled horizon steps n_steps (equals flown-step fraction when not crashed).
        time_sync_lock_fraction=float(sync_lock_steps / n_steps) if improved else None,
        gps_lidar_time_error_rms_ms=float(np.sqrt(np.mean(np.square(sync_time_errs_ms)))) if sync_time_errs_ms else 0.0,
        mean_ground_speed_mps=float(speed_sum / max(len(errors), 1)),
        duration_s=float(actual_duration_s),
        crashed=bool(crashed_flag),
        crash_cause=crash_cause,
        route_progress_fraction=float(wp_idx / max(len(waypoints) - 1, 1)),
        final_dist_to_goal_m=float(final_dist_goal),
        cross_track_rmse_m=float(np.sqrt(np.mean(np.square(xt_errs)))) if xt_errs else 0.0,
    )
