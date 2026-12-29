"""PSD-guarded EKF covariance update with no production coupling."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.stats import chi2


@dataclass(frozen=True)
class UpdateResult:
    accepted: bool
    nis: float
    x: np.ndarray
    P: np.ndarray
    reason: str


class GuardedEkfUpdater:
    """Checked Cholesky/NIS gate followed by a Joseph-form covariance update."""

    def __init__(self, n_state: int, n_meas: int) -> None:
        for name, value in (("n_state", n_state), ("n_meas", n_meas)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        self.n = n_state
        self.m = n_meas

    @staticmethod
    def _is_pd(matrix: np.ndarray) -> bool:
        if not np.all(np.isfinite(matrix)):
            return False
        try:
            np.linalg.cholesky(matrix)
            return True
        except np.linalg.LinAlgError:
            return False

    def update(
        self,
        x: np.ndarray,
        P: np.ndarray,
        z: np.ndarray,
        H: np.ndarray,
        R: np.ndarray,
        *,
        confidence: float = 0.99,
    ) -> UpdateResult:
        if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
            raise ValueError("confidence must be in (0, 1)")
        x = np.asarray(x, dtype=np.float64)
        P = np.asarray(P, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        H = np.asarray(H, dtype=np.float64)
        R = np.asarray(R, dtype=np.float64)
        expected = ((self.n,), (self.n, self.n), (self.m,), (self.m, self.n), (self.m, self.m))
        for name, value, shape in zip(("x", "P", "z", "H", "R"), (x, P, z, H, R), expected):
            if value.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {value.shape}")
        x_work = x.copy()
        P_work = P.copy()

        if not all(np.all(np.isfinite(value)) for value in (x_work, P_work, z, H, R)):
            return UpdateResult(False, math.inf, x_work, P_work, "non-finite input")
        innovation = z - H @ x_work
        HP = H @ P_work
        S = HP @ H.T + R
        S = 0.5 * (S + S.T)
        if not self._is_pd(S):
            return UpdateResult(False, math.inf, x_work, P_work, "innovation covariance is not positive definite")

        try:
            solved = np.linalg.solve(S, np.column_stack((HP, innovation)))
        except np.linalg.LinAlgError:
            return UpdateResult(False, math.inf, x_work, P_work, "innovation solve failed")
        K = solved[:, :self.m].T
        nis = float(innovation.T @ solved[:, -1])
        if not np.all(np.isfinite(K)) or not math.isfinite(nis):
            return UpdateResult(False, math.inf, x_work, P_work, "non-finite gain or NIS")
        if nis > float(chi2.ppf(confidence, df=self.m)):
            return UpdateResult(False, nis, x_work, P_work, "NIS gate rejected measurement")

        A = np.eye(self.n, dtype=np.float64) - K @ H
        P_post = A @ P_work @ A.T + K @ R @ K.T
        P_post = 0.5 * (P_post + P_post.T)
        if not np.allclose(P_post, P_post.T, atol=1e-12, rtol=0.0):
            return UpdateResult(False, nis, x_work, P_work, "posterior covariance is not symmetric")
        if not self._is_pd(P_post):
            return UpdateResult(False, nis, x_work, P_work, "posterior covariance is not positive definite")
        x_post = x_work + K @ innovation
        if not np.all(np.isfinite(x_post)):
            return UpdateResult(False, nis, x_work, P_work, "non-finite posterior state")
        return UpdateResult(True, nis, x_post, P_post, "accepted")
