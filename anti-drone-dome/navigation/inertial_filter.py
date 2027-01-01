"""9-state inertial navigation Kalman filter ([p, v, b_accel] per axis).

Each axis carries state [position, velocity, accelerometer bias] with exact
constant-acceleration transition F and diagonal measurement R, so 1-D sequential
measurement updates per axis are algebraically identical to simultaneous block
updates with diagonal covariance. Pure NumPy 3x3 blocks for speed.
"""

from __future__ import annotations

import numpy as np


class InertialNavFilter:
    def __init__(self, initial_pos, initial_vel, accel_noise_std: float = 0.08, bias_rw_std: float = 0.002):
        self.x = np.zeros((3, 3), dtype=float)  # row=axis, cols=[p, v, b]
        self.x[:, 0] = np.asarray(initial_pos, dtype=float)
        self.x[:, 1] = np.asarray(initial_vel, dtype=float)
        self.x[:, 2] = 0.0
        self.P = np.zeros((3, 3, 3), dtype=float)
        for a in range(3):
            self.P[a] = np.diag([4.0, 4.0, 0.25])
        self._accel_noise_var = float(accel_noise_std) ** 2
        self._bias_q = float(bias_rw_std) ** 2
        self.inflation_scale = 1.0  # tests/audit hook

    def predict(self, accel_meas_enu, dt: float) -> None:
        dt = float(dt)
        if dt <= 0.0:
            return
        # Apply estimated accelerometer bias to specific acceleration
        a_corr = np.asarray(accel_meas_enu, dtype=float) - self.x[:, 2]
        # Mean propagation uses bias-corrected specific force; covariance uses
        # error-state transition w.r.t. bias state [dp, dv, db] where p'' = u - b.
        self.x[:, 0] = self.x[:, 0] + self.x[:, 1] * dt + 0.5 * a_corr * dt * dt
        self.x[:, 1] = self.x[:, 1] + a_corr * dt
        F_err = np.array([
            [1.0, dt, -0.5 * dt * dt],
            [0.0, 1.0, -dt],
            [0.0, 0.0, 1.0],
        ])
        for a in range(3):
            P = self.P[a]
            Pn = F_err @ P @ F_err.T
            q = self._accel_noise_var * np.array([
                [0.25 * dt**4, 0.5 * dt**3, 0.0],
                [0.5 * dt**3, dt**2, 0.0],
                [0.0, 0.0, 0.0],
            ])
            q[2, 2] += self._bias_q * dt
            Pn = Pn + q
            self.P[a] = 0.5 * (Pn + Pn.T) * self.inflation_scale

    @property
    def position(self) -> np.ndarray:
        return self.x[:, 0].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.x[:, 1].copy()

    @property
    def position_std(self) -> np.ndarray:
        return np.sqrt(np.maximum(np.array([self.P[a][0, 0] for a in range(3)]), 1e-9))

    def _update_1d(self, axis: int, col_idx: int, z: float, r_var: float) -> None:
        if not np.isfinite(z) or not np.isfinite(r_var) or r_var <= 0.0:
            return
        P = self.P[axis]
        # Measurement row H picks component col_idx (0 pos or 1 vel)
        h = np.zeros(3)
        h[col_idx] = 1.0
        y = float(z - self.x[axis, col_idx])
        S = float(h @ P @ h + r_var)
        K = (P @ h) / S
        self.x[axis] = self.x[axis] + K * y
        I_KH = np.eye(3) - np.outer(K, h)
        Pn = I_KH @ P @ I_KH.T + np.outer(K, K) * r_var
        self.P[axis] = 0.5 * (Pn + Pn.T)

    def inflate_position_covariance(self, extra_var_m2: float) -> None:
        for a in range(3):
            self.P[a][0, 0] += float(extra_var_m2)

    def update_position(self, pos_meas, std_xyz) -> None:
        for a in range(3):
            self._update_1d(a, 0, float(pos_meas[a]), float(std_xyz[a]) ** 2)

    def update_velocity(self, vel_meas, std_xyz) -> None:
        for a in range(3):
            self._update_1d(a, 1, float(vel_meas[a]), float(std_xyz[a]) ** 2)

    def update_altitude_z(self, z_meas: float, std_m: float) -> None:
        self._update_1d(2, 0, float(z_meas), float(std_m) ** 2)
