"""Sensor calibration algorithms (pure NumPy, deterministic, evidence-tagged).

Algorithms:
- 3x3 accelerometer scale/misalignment matrix + bias linear least squares.
- Gyroscope stationary bias and non-overlapping cluster Allan deviation at multiple tau.
- LiDAR clock-offset calibration by correlating LiDAR velocity against reference
  velocity (requires motion excitation; constant velocity is unobservable).
- Pinhole camera projection-matrix DLT calibration with RQ decomposition and
  reprojection RMSE.

Outputs carry evidence_provenance ("simulation" vs "hardware") and never promote
physical profile status automatically.
"""

from __future__ import annotations

import math

import numpy as np

CALIBRATION_SCHEMA = "aegis.sensor-calibration.v1"


def _evidence_block(provenance: str, method: str) -> dict:
    if provenance not in ("simulation", "hardware", "recorded_log"):
        raise ValueError("provenance must be simulation, hardware, or recorded_log")
    status = "measured" if provenance in ("hardware", "recorded_log") else "design-placeholder"
    return {
        "status": status,
        "provenance": provenance,
        "method": method,
        "note": (
            "Measured on hardware/recorded log input; bench review still required before profile promotion."
            if status == "measured"
            else "Computed from synthetic simulator data; NOT a hardware calibration."
        ),
    }


def calibrate_accelerometer(meas_mps2, true_specific_force_mps2, *, provenance: str = "simulation") -> dict:
    """Fit a_fit = M @ a_meas + b to reference specific force (3x3 M + 3-vector b)."""
    a = np.asarray(meas_mps2, dtype=float)
    r = np.asarray(true_specific_force_mps2, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or r.shape != a.shape or a.shape[0] < 4:
        raise ValueError("accelerometer calibration needs >=4 samples of shape (N,3)")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(r)):
        raise ValueError("non-finite accelerometer data")
    X = np.column_stack([a, np.ones(a.shape[0])])
    beta, *_ = np.linalg.lstsq(X, r, rcond=None)
    M = beta[:3, :].T
    bias = beta[3, :]
    pred = (a @ M.T) + bias
    resid = pred - r
    return {
        "schema": CALIBRATION_SCHEMA,
        "sensor": "accelerometer",
        "sample_count": int(a.shape[0]),
        "bias_mps2": [float(v) for v in bias],
        "scale_misalignment_matrix": [[float(v) for v in row] for row in M],
        "raw_rmse_mps2": float(np.sqrt(np.mean(np.sum((a - r) ** 2, axis=1)))),
        "calibrated_rmse_mps2": float(np.sqrt(np.mean(np.sum(resid ** 2, axis=1)))),
        "evidence": _evidence_block(provenance, "linear_least_squares_scale_misalignment_bias"),
        "automatic_profile_mutation": False,
    }


def allan_deviation(rates, sample_dt_s: float, taus_s=(1.0, 5.0, 10.0)) -> dict:
    r = np.asarray(rates, dtype=float)
    if r.ndim != 1 or r.size < 10 or not math.isfinite(sample_dt_s) or sample_dt_s <= 0 or not np.all(np.isfinite(r)):
        raise ValueError("allan_deviation expects 1-D finite rate array and positive dt")
    out = {}
    for tau in taus_s:
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError("taus_s values must be finite and positive")
        m = max(1, int(round(tau / sample_dt_s)))
        n_clusters = r.size // m
        if n_clusters < 2:
            continue
        means = r[: n_clusters * m].reshape(n_clusters, m).mean(axis=1)
        var = 0.5 * float(np.mean(np.diff(means) ** 2))
        out[f"{tau:g}"] = math.sqrt(max(var, 0.0))
    return out


def calibrate_gyro_bias(stationary_gyro_rad_s, sample_dt_s: float, *, provenance: str = "simulation") -> dict:
    g = np.asarray(stationary_gyro_rad_s, dtype=float)
    if g.ndim != 2 or g.shape[1] != 3 or g.shape[0] < 20:
        raise ValueError("gyro bias calibration needs >=20 samples of shape (N,3)")
    if not np.all(np.isfinite(g)) or not math.isfinite(sample_dt_s) or sample_dt_s <= 0:
        raise ValueError("invalid gyro data")
    bias = np.mean(g, axis=0)
    ad_x = allan_deviation(g[:, 0] - bias[0], sample_dt_s)
    return {
        "schema": CALIBRATION_SCHEMA,
        "sensor": "gyroscope",
        "sample_count": int(g.shape[0]),
        "duration_s": float(g.shape[0] * sample_dt_s),
        "bias_rad_s": [float(v) for v in bias],
        "bias_deg_s": [float(math.degrees(v)) for v in bias],
        "allan_deviation_rad_s_x_axis": ad_x,
        "evidence": _evidence_block(provenance, "stationary_mean_and_allan_deviation"),
        "automatic_profile_mutation": False,
    }


def calibrate_lidar_clock_offset(lidar_local_times_s, lidar_velocity_mps, ref_times_s, ref_velocity_mps,
                                 *, search_half_window_s: float = 0.25, provenance: str = "simulation") -> dict:
    """Estimate t_ref = t_lidar_local + offset by aligning velocity sequences.

    Offset is observable only when velocity varies over time (excitation).
    Raises ValueError if reference velocity variance is too small (unobservable).
    """
    tl = np.asarray(lidar_local_times_s, dtype=float)
    vl = np.asarray(lidar_velocity_mps, dtype=float)
    tr = np.asarray(ref_times_s, dtype=float)
    vr = np.asarray(ref_velocity_mps, dtype=float)
    if len(tl) < 10 or len(tr) < 10 or vl.shape[0] != len(tl) or vr.shape[0] != len(tr):
        raise ValueError("mismatched velocity/time arrays")
    if np.mean(np.var(vr, axis=0)) < 1e-3:
        raise ValueError("unobservable clock offset: insufficient velocity excitation")

    def cost(offset: float) -> float:
        mapped = tl + offset
        mask = (mapped >= tr[0]) & (mapped <= tr[-1])
        if np.count_nonzero(mask) < 5:
            return 1e12
        interp = np.column_stack([np.interp(mapped[mask], tr, vr[:, k]) for k in range(3)])
        diff = vl[mask] - interp
        return float(np.mean(np.sum(diff * diff, axis=1)))

    coarse = np.linspace(-search_half_window_s, search_half_window_s, 501)
    vals = [cost(float(o)) for o in coarse]
    best_c = float(coarse[int(np.argmin(vals))])
    fine = np.linspace(best_c - 0.001, best_c + 0.001, 201)
    best_off = min(fine, key=cost)

    # Curvature-based uncertainty estimate around minimum
    eps = 5e-5
    second_deriv = (cost(best_off + eps) - 2.0 * cost(best_off) + cost(best_off - eps)) / (eps * eps)
    rmse_at_best = math.sqrt(max(cost(best_off), 0.0))
    rmse_unshifted = math.sqrt(max(cost(0.0), 0.0))
    return {
        "schema": CALIBRATION_SCHEMA,
        "sensor": "lidar_clock_offset",
        "offset_s_lidar_to_reference": float(best_off),
        "velocity_rmse_at_offset_mps": rmse_at_best,
        "velocity_rmse_unshifted_mps": rmse_unshifted,
        "curvature_s2_per_m2s2": float(max(second_deriv, 0.0)),
        "sample_count": int(len(tl)),
        "evidence": _evidence_block(provenance, "velocity_cross_correlation_grid_search"),
        "automatic_profile_mutation": False,
    }


def _rq_decomposition(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """RQ decomposition A = K @ Q with K upper-triangular and positive diagonal."""
    n = a.shape[0]
    j = np.eye(n)[::-1]
    q1, r1 = np.linalg.qr(j @ a.T @ j)
    k_raw = j @ r1.T @ j
    q_rot = j @ q1.T @ j
    signs = np.sign(np.diag(k_raw))
    signs[signs == 0] = 1.0
    d = np.diag(signs)
    k = k_raw @ d
    q = d @ q_rot
    return k, q


def calibrate_camera_pinhole(points_world, pixels_uv, *, provenance: str = "simulation") -> dict:
    """DLT pinhole camera calibration returning K, R, t and reprojection RMSE."""
    Xw = np.asarray(points_world, dtype=float)
    uv = np.asarray(pixels_uv, dtype=float)
    if Xw.ndim != 2 or Xw.shape[1] != 3 or uv.shape != (Xw.shape[0], 2) or Xw.shape[0] < 8:
        raise ValueError("camera calibration needs >=8 3D points and matching (N,2) pixels")
    n = Xw.shape[0]
    Xh = np.column_stack([Xw, np.ones(n)])
    A = np.zeros((2 * n, 12), dtype=float)
    for i in range(n):
        u, v = uv[i]
        A[2 * i, 0:4] = Xh[i]
        A[2 * i, 8:12] = -u * Xh[i]
        A[2 * i + 1, 4:8] = Xh[i]
        A[2 * i + 1, 8:12] = -v * Xh[i]
    _, s, vt = np.linalg.svd(A)
    P = vt[-1].reshape(3, 4)
    if P[2, 3] < 0:
        P = -P
    P = P / P[2, 3]

    K, R = _rq_decomposition(P[:, :3])
    K = K / K[2, 2]
    # Compute camera center C from P: P[:, :3] C + P[:, 3] = 0
    c_world = -np.linalg.solve(P[:, :3], P[:, 3])
    t = -R @ c_world

    proj = (P @ Xh.T).T
    uv_hat = proj[:, :2] / proj[:, 2:3]
    reproj_err = np.sqrt(np.sum((uv_hat - uv) ** 2, axis=1))
    return {
        "schema": CALIBRATION_SCHEMA,
        "sensor": "pinhole_camera",
        "sample_count": int(n),
        "intrinsic_matrix_K": [[float(v) for v in row] for row in K],
        "rotation_R_world_to_cam": [[float(v) for v in row] for row in R],
        "translation_t_cam_m": [float(v) for v in t],
        "reprojection_rmse_px": float(np.sqrt(np.mean(reproj_err ** 2))),
        "reprojection_p95_px": float(np.percentile(reproj_err, 95)),
        "min_singular_value_last_ratio": float(s[-1] / max(s[-2], 1e-12)),
        "evidence": _evidence_block(provenance, "normalized_dlt_svd_with_rq_decomposition"),
        "automatic_profile_mutation": False,
    }
