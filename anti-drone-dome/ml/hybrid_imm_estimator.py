"""Three-model hybrid Interacting Multiple Model (IMM) track estimator.

Advisory track estimator for kinetic quadcopter interception (design-placeholder
parameters; never promotes `evidence.status`). Corrects the common reference IMM
defects found in external design notes:

* All models share one physical 9-D state ``[px, py, pz, vx, vy, vz, ax, ay, az]``
  (per-axis 3-D Singer transition ``F`` and process noise ``Q`` from
  ``ml.singer_track_estimator.singer_f_and_unit_q``), so mixing is exact:
  ``x_mix_j = sum_i mu_{i|j} x_i`` and
  ``P_mix_j = sum_i mu_{i|j} (P_i + (x_i - x_mix_j)(x_i - x_mix_j)^T)``
  including the cross-term spread covariance.
* Gaussian log-likelihood includes the log-determinant term ``log|S|`` via the
  Cholesky factor diagonal (not just ``-d^2/2``), so a diffuse high-noise model
  cannot win likelihoods purely from a larger innovation determinant.
* Posterior covariance uses the Joseph form plus explicit symmetrization, and
  innovation solves use Cholesky factors / LU solve rather than pseudo-inverse
  (which silently drops small eigenvalues).
* Strict fail-closed input validation before any internal mutation: non-finite
  positions or timestamps, non-monotonic timestamps, invalid Markov matrices,
  and non-finite configuration parameters raise ``ValueError`` and leave the
  filter state untouched.

Versioned state contract: ``aegis.hybrid_imm_state.v1``.
"""

from __future__ import annotations

import math

import numpy as np

from ml.singer_track_estimator import singer_f_and_unit_q

_STATE_SCHEMA = "aegis.hybrid_imm_state.v1"
_LOG_2PI = math.log(2.0 * math.pi)


def _axis_embedding(f_1d: np.ndarray) -> np.ndarray:
    """Place three independent 1-D Singer 3x3 blocks on [p, v, a] indices of 9-D state."""
    out = np.zeros((9, 9), dtype=float)
    for axis in range(3):
        rows = (axis, axis + 3, axis + 6)
        out[np.ix_(rows, rows)] = f_1d
    return out


def _system_matrices(dt: float, betas: tuple[float, float, float], qs: tuple[float, float, float]):
    f_list = []
    q_list = []
    for beta, q_s in zip(betas, qs):
        f_1d, u_1d = singer_f_and_unit_q(dt, beta)
        f_list.append(_axis_embedding(f_1d))
        q_list.append(_axis_embedding(u_1d * q_s))
    return f_list, q_list


class HybridIMMEstimator:
    """Three-mode Singer-family IMM position tracker (CV-like, maneuver, agile-maneuver).

    Mode 0 uses a fast acceleration decay (large ``beta``) and low process noise to
    represent near-constant-velocity flight; mode 1 uses nominal ``beta`` and process
    noise; mode 2 uses slower decay and elevated process noise for agile maneuvers.
    """

    def __init__(
        self,
        *,
        meas_std: float,
        process_noise: float = 1800.0,
        beta: float = 4.0,
        betas: tuple[float, float, float] | None = None,
        process_noise_scales: tuple[float, float, float] = (0.05, 1.0, 10.0),
        transition_matrix: tuple | list | np.ndarray | None = None,
        initial_mode_probabilities: tuple[float, float, float] = (0.6, 0.3, 0.1),
        min_mode_probability: float = 1e-4,
        max_speed_mps: float = 200.0,
        max_acceleration_mps2: float = 80.0,
        initial_velocity_std: float = 30.0,
        initial_acceleration_std: float = 15.0,
    ) -> None:
        self._meas_std = float(meas_std)
        self._r_var = self._meas_std ** 2
        base_beta = float(beta)
        base_q = float(process_noise)
        if not math.isfinite(self._meas_std) or self._meas_std <= 0.0:
            raise ValueError("meas_std must be finite and positive")
        if not math.isfinite(base_beta) or base_beta <= 0.0:
            raise ValueError("beta must be finite and positive")
        if not math.isfinite(base_q) or base_q <= 0.0:
            raise ValueError("process_noise must be finite and positive")

        if betas is None:
            self._betas = (25.0, base_beta, 0.8)
        else:
            if len(betas) != 3:
                raise ValueError("betas must have exactly 3 entries")
            self._betas = tuple(float(b) for b in betas)
        if any((not math.isfinite(b)) or b <= 0.0 for b in self._betas):
            raise ValueError("all betas must be finite and positive")

        scales = tuple(float(s) for s in process_noise_scales)
        if len(scales) != 3 or any((not math.isfinite(s)) or s <= 0.0 for s in scales):
            raise ValueError("process_noise_scales must be 3 finite positive values")
        self._qs = tuple(base_q * s for s in scales)

        if transition_matrix is None:
            pi = np.array([
                [0.90, 0.08, 0.02],
                [0.08, 0.84, 0.08],
                [0.02, 0.13, 0.85],
            ], dtype=float)
        else:
            pi = np.asarray(transition_matrix, dtype=float)
        if pi.shape != (3, 3) or not np.all(np.isfinite(pi)):
            raise ValueError("transition_matrix must be finite 3x3")
        if np.any(pi < 0.0):
            raise ValueError("transition_matrix entries must be non-negative")
        row_sums = pi.sum(axis=1)
        if not np.all(np.abs(row_sums - 1.0) <= 1e-9):
            raise ValueError("transition_matrix rows must sum to 1")
        self._pi = pi

        mu0 = np.asarray(initial_mode_probabilities, dtype=float)
        if mu0.shape != (3,) or not np.all(np.isfinite(mu0)) or np.any(mu0 < 0.0):
            raise ValueError("initial_mode_probabilities must be 3 finite non-negative values")
        s0 = float(mu0.sum())
        if s0 <= 0.0:
            raise ValueError("initial_mode_probabilities must sum to > 0")
        self._mu0 = mu0 / s0

        self._mu_floor = float(min_mode_probability)
        if not math.isfinite(self._mu_floor) or not (0.0 <= self._mu_floor < 1.0 / 3.0):
            raise ValueError("min_mode_probability must be finite in [0, 1/3)")
        self._vmax = float(max_speed_mps)
        self._amax = float(max_acceleration_mps2)
        self._init_vvar = float(initial_velocity_std) ** 2
        self._init_avar = float(initial_acceleration_std) ** 2
        if not (math.isfinite(self._vmax) and self._vmax > 0.0
                and math.isfinite(self._amax) and self._amax > 0.0):
            raise ValueError("speed/acceleration bounds must be finite and positive")
        if self._init_vvar <= 0.0 or not math.isfinite(self._init_vvar):
            raise ValueError("initial_velocity_std must be finite and positive")
        if self._init_avar <= 0.0 or not math.isfinite(self._init_avar):
            raise ValueError("initial_acceleration_std must be finite and positive")

        self._r_mat = np.eye(3, dtype=float) * self._r_var
        self._eye9 = np.eye(9, dtype=float)
        self._initialized = False
        self._last_t: float | None = None
        self._x = np.zeros((3, 9), dtype=float)
        self._P = np.zeros((3, 9, 9), dtype=float)
        self._mu = self._mu0.copy()
        self._count = 0

    @property
    def measurement_count(self) -> int:
        return self._count

    @property
    def last_measurement_time_s(self) -> float | None:
        return self._last_t

    @property
    def mode_probabilities(self) -> tuple[float, float, float]:
        return tuple(float(v) for v in self._mu)

    def _predict_modes(
        self,
        x_in: np.ndarray,
        p_in: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        f_list, q_list = _system_matrices(dt, self._betas, self._qs)
        x_out = np.empty_like(x_in)
        p_out = np.empty_like(p_in)
        for j in range(3):
            xj = f_list[j] @ x_in[j]
            pj = f_list[j] @ p_in[j] @ f_list[j].T + q_list[j]
            x_out[j] = xj
            p_out[j] = 0.5 * (pj + pj.T)
        return x_out, p_out

    def update(self, position, timestamp_s: float) -> None:
        timestamp_s = float(timestamp_s)
        position = np.asarray(position, dtype=float)
        # Validate everything BEFORE touching any filter state.
        if not math.isfinite(timestamp_s) or timestamp_s < 0.0:
            raise ValueError("timestamp_s must be finite and non-negative")
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("position must contain three finite values")
        if self._last_t is not None and timestamp_s <= self._last_t:
            raise ValueError("measurement timestamps must strictly increase")

        if not self._initialized:
            x0 = np.zeros((3, 9), dtype=float)
            p0 = np.zeros((3, 9, 9), dtype=float)
            for j in range(3):
                x0[j, 0:3] = position
                for axis in range(3):
                    p0[j][np.ix_((axis, axis + 3, axis + 6), (axis, axis + 3, axis + 6))] = np.diag(
                        [self._r_var, self._init_vvar, self._init_avar]
                    )
            self._x = x0
            self._P = p0
            self._mu = self._mu0.copy()
            self._last_t = timestamp_s
            self._initialized = True
            self._count = 1
            return

        dt = timestamp_s - float(self._last_t)
        # IMM mixing probabilities mu_{i|j} and predicted model probabilities c_j.
        c_bar = self._pi.T @ self._mu  # c_bar[j] = sum_i pi[i, j] * mu[i]
        c_bar_safe = np.where(c_bar > 1e-300, c_bar, 1.0)
        mu_mix = (self._pi * self._mu[:, None]) / c_bar_safe[None, :]  # (i, j) -> transpose below
        mu_cond = mu_mix.T  # mu_cond[j, i] = P(model i at t-1 | model j at t)

        x_mix = np.empty((3, 9), dtype=float)
        p_mix = np.empty((3, 9, 9), dtype=float)
        for j in range(3):
            xm = mu_cond[j] @ self._x
            pm = np.zeros((9, 9), dtype=float)
            for i in range(3):
                dx = self._x[i] - xm
                pm += mu_cond[j, i] * (self._P[i] + np.outer(dx, dx))
            x_mix[j] = xm
            p_mix[j] = 0.5 * (pm + pm.T)

        x_pred, p_pred = self._predict_modes(x_mix, p_mix, dt)

        x_post = np.empty((3, 9), dtype=float)
        p_post = np.empty((3, 9, 9), dtype=float)
        log_lik = np.empty(3, dtype=float)
        for j in range(3):
            s_mat = p_pred[j][0:3, 0:3] + self._r_mat
            # Cholesky with tiny bounded jitter retries on numerical roundoff only.
            chol = None
            for jitter in (0.0, 1e-12, 1e-10, 1e-8):
                try:
                    s_try = s_mat + (jitter * max(1.0, float(np.trace(s_mat)) / 3.0)) * np.eye(3)
                    chol = np.linalg.cholesky(s_try)
                    break
                except np.linalg.LinAlgError:
                    continue
            if chol is None:
                raise RuntimeError("innovation covariance is not positive definite")
            innov = position - x_pred[j, 0:3]
            y_white = np.linalg.solve(chol, innov)
            d2 = float(y_white @ y_white)
            logdet_s = 2.0 * float(np.sum(np.log(np.diag(chol))))
            log_lik[j] = -0.5 * (d2 + logdet_s + 3.0 * _LOG_2PI)

            # K = P_pred[:, 0:3] @ S^{-1}, computed via transpose solve (no pinv).
            gain = np.linalg.solve(s_mat, p_pred[j][:, 0:3].T).T
            xj = x_pred[j] + gain @ innov
            i_kh = self._eye9.copy()
            i_kh[:, 0:3] -= gain
            pj = i_kh @ p_pred[j] @ i_kh.T + self._r_var * (gain @ gain.T)
            p_post[j] = 0.5 * (pj + pj.T)
            x_post[j] = xj

        # Model probability update with overflow-safe softmax and probability floor.
        prior_mu = np.where(c_bar > 1e-300, c_bar, 1e-300)
        log_post = np.log(prior_mu) + log_lik
        finite_mask = np.isfinite(log_post)
        if not np.any(finite_mask):
            mu_new = self._mu0.copy()
        else:
            max_lp = float(np.max(log_post[finite_mask]))
            w = np.zeros(3, dtype=float)
            w[finite_mask] = np.exp(log_post[finite_mask] - max_lp)
            w_sum = float(w.sum())
            mu_new = w / w_sum if w_sum > 0.0 else self._mu0.copy()
            mu_new = mu_new + self._mu_floor
            mu_new = mu_new / float(mu_new.sum())

        # Bounded physical velocity/acceleration projection per model (same policy as Singer).
        for j in range(3):
            v = x_post[j, 3:6]
            nv = float(np.linalg.norm(v))
            if nv > self._vmax:
                x_post[j, 3:6] = v * (self._vmax / nv)
            a = x_post[j, 6:9]
            na = float(np.linalg.norm(a))
            if na > self._amax:
                x_post[j, 6:9] = a * (self._amax / na)

        self._x = x_post
        self._P = p_post
        self._mu = mu_new
        self._last_t = timestamp_s
        self._count += 1

    def _combined_at(self, timestamp_s: float) -> tuple[np.ndarray, np.ndarray, float]:
        age = max(0.0, timestamp_s - float(self._last_t))
        if age == 0.0:
            x_use, p_use = self._x, self._P
        else:
            x_use, p_use = self._predict_modes(self._x, self._P, age)
        x_comb = self._mu @ x_use
        p_comb = np.zeros((9, 9), dtype=float)
        for j in range(3):
            dx = x_use[j] - x_comb
            p_comb += self._mu[j] * (p_use[j] + np.outer(dx, dx))
        p_comb = 0.5 * (p_comb + p_comb.T)
        return x_comb, p_comb, age

    def state(self, timestamp_s: float | None = None) -> dict:
        if not self._initialized:
            return {
                "schema": _STATE_SCHEMA,
                "evidence_status": "design-placeholder",
                "position_estimate": (0.0, 0.0, 0.0),
                "velocity": (0.0, 0.0, 0.0),
                "acceleration": (0.0, 0.0, 0.0),
                "covariance": tuple(tuple(0.0 for _ in range(3)) for _ in range(3)),
                "position_std_m": None,
                "mode_probabilities": tuple(float(v) for v in self._mu),
                "measurement_time_s": None,
                "projected_to_time_s": timestamp_s,
                "track_age_s": None,
                "measurement_count": self._count,
            }
        if timestamp_s is None:
            timestamp_s = float(self._last_t)
        timestamp_s = float(timestamp_s)
        if not math.isfinite(timestamp_s):
            raise ValueError("timestamp_s must be finite")
        x_comb, p_comb, age = self._combined_at(timestamp_s)
        pvar = float(p_comb[0, 0] + p_comb[1, 1] + p_comb[2, 2])
        cov3 = tuple(tuple(float(p_comb[r, c]) for c in range(3)) for r in range(3))
        return {
            "schema": _STATE_SCHEMA,
            "evidence_status": "design-placeholder",
            "position_estimate": tuple(float(c) for c in x_comb[0:3]),
            "velocity": tuple(float(c) for c in x_comb[3:6]),
            "acceleration": tuple(float(c) for c in x_comb[6:9]),
            "covariance": cov3,
            "position_std_m": math.sqrt(max(pvar, 0.0)),
            "mode_probabilities": tuple(float(v) for v in self._mu),
            "measurement_time_s": float(self._last_t),
            "projected_to_time_s": timestamp_s,
            "track_age_s": age,
            "measurement_count": self._count,
        }
