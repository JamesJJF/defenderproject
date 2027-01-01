"""Exact variable-dt Singer correlated-acceleration Kalman estimator.

Singer (1970) models acceleration as a zero-mean first-order Markov process
``da/dt = -beta * a + w`` (Li & Jilkov, IEEE TAES 2003 survey). Its decaying
acceleration extrapolation matches UAV waypoint/evasion dynamics and avoids
quadratic position or linear velocity divergence over sensor-latency horizons.

Consumes position measurements and exact capture timestamps only.
"""

from __future__ import annotations

from collections import deque
from functools import lru_cache
import math

import numpy as np


_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(20)


@lru_cache(maxsize=512)
def _singer_unit_cached(key: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Bounded LRU cache of (F, unit Q) for rounded (dt, beta) keys (<=512 entries max)."""
    d = key[0]
    b = key[1]
    a = b
    alpha = math.exp(-a * d)
    F = np.array([
        [1.0, d, d / a - (1.0 - alpha) / (a * a)],
        [0.0, 1.0, (1.0 - alpha) / a],
        [0.0, 0.0, alpha],
    ], dtype=float)
    tau = 0.5 * d * (_GL_NODES + 1.0)
    w = 0.5 * d * _GL_WEIGHTS
    U = np.zeros((3, 3), dtype=float)
    for taui, wi in zip(tau, w):
        al = math.exp(-a * float(taui))
        g = np.array([taui / a - (1.0 - al) / (a * a), (1.0 - al) / a, al])
        U += float(wi) * np.outer(g, g)
    U = 0.5 * (U + U.T)
    return F, U


def singer_f_and_unit_q(dt: float, beta: float) -> tuple[np.ndarray, np.ndarray]:
    key = (round(float(dt), 7), round(float(beta), 5))
    return _singer_unit_cached(key)


def singer_accel_displacement(t_go: float, beta: float) -> float:
    """S_a(T) = T/beta - (1 - exp(-beta*T))/beta^2, displacement integral of a decaying accel."""
    t = max(float(t_go), 0.0)
    b = max(float(beta), 1e-6)
    return t / b - (1.0 - math.exp(-b * t)) / (b * b)


class SingerTrackEstimator:
    def __init__(
        self,
        *,
        meas_std: float,
        beta: float = 4.0,
        process_noise: float = 1800.0,
        max_speed_mps: float = 200.0,
        max_acceleration_mps2: float = 80.0,
        initial_velocity_std: float = 30.0,
        initial_acceleration_std: float = 15.0,
    ) -> None:
        self._meas_std = max(float(meas_std), 1e-3)
        self._r_var = self._meas_std ** 2
        self._beta = float(beta)
        self._q_s = float(process_noise)
        self._vmax = float(max_speed_mps)
        self._amax = float(max_acceleration_mps2)
        self._init_vvar = float(initial_velocity_std) ** 2
        self._init_avar = float(initial_acceleration_std) ** 2
        if not (math.isfinite(self._beta) and self._beta > 0.0):
            raise ValueError("beta must be finite and positive")
        if not (math.isfinite(self._q_s) and self._q_s > 0.0):
            raise ValueError("process_noise must be finite and positive")
        if not (math.isfinite(self._vmax) and self._vmax > 0.0 and math.isfinite(self._amax) and self._amax > 0.0):
            raise ValueError("speed/acceleration bounds must be finite and positive")

        self._initialized = False
        self._last_t: float | None = None
        self._x = np.zeros((3, 3), dtype=float)
        self._P = np.zeros((3, 3, 3), dtype=float)
        self._count = 0
        self._measurements: deque = deque(maxlen=20)

    @property
    def measurement_count(self) -> int:
        return self._count

    @property
    def last_measurement_time_s(self) -> float | None:
        return self._last_t

    def update(self, position, timestamp_s: float) -> None:
        timestamp_s = float(timestamp_s)
        position = np.asarray(position, dtype=float)
        if not math.isfinite(timestamp_s) or timestamp_s < 0.0:
            raise ValueError("timestamp_s must be finite and non-negative")
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("position must contain three finite values")
        if self._last_t is not None and timestamp_s <= self._last_t:
            raise ValueError("measurement timestamps must strictly increase")

        self._measurements.append((timestamp_s, position.copy()))

        if not self._initialized:
            self._x[:, 0] = position
            for axis in range(3):
                self._P[axis] = np.diag([self._r_var, self._init_vvar, self._init_avar])
            self._last_t = timestamp_s
            self._initialized = True
            self._count = 1
            return

        dt = timestamp_s - float(self._last_t)
        self._last_t = timestamp_s
        F, U = singer_f_and_unit_q(dt, self._beta)
        Q = U * self._q_s
        for axis in range(3):
            x = F @ self._x[axis]
            P = F @ self._P[axis] @ F.T + Q
            S = P[0, 0] + self._r_var
            K = P[:, 0] / S
            x = x + K * (position[axis] - x[0])
            I_KH = np.eye(3)
            I_KH[:, 0] -= K
            P = I_KH @ P @ I_KH.T + np.outer(K, K) * self._r_var
            self._x[axis] = x
            self._P[axis] = 0.5 * (P + P.T)

        v = self._x[:, 1]
        nv = float(np.linalg.norm(v))
        if nv > self._vmax:
            self._x[:, 1] *= self._vmax / nv
        a = self._x[:, 2]
        na = float(np.linalg.norm(a))
        if na > self._amax:
            self._x[:, 2] *= self._amax / na
        self._count += 1

    def state(self, timestamp_s: float | None = None) -> dict:
        if not self._initialized:
            return {
                "position_estimate": (0.0, 0.0, 0.0),
                "velocity": (0.0, 0.0, 0.0),
                "acceleration": (0.0, 0.0, 0.0),
                "measurement_time_s": None,
                "projected_to_time_s": timestamp_s,
                "track_age_s": None,
                "position_std_m": None,
            }
        if timestamp_s is None:
            timestamp_s = float(self._last_t)
        timestamp_s = float(timestamp_s)
        age = max(0.0, timestamp_s - float(self._last_t))
        p = np.zeros(3)
        v = np.zeros(3)
        a = self._x[:, 2].copy()
        pvar = 0.0
        if age == 0.0:
            p = self._x[:, 0].copy()
            v = self._x[:, 1].copy()
            for axis in range(3):
                pvar += max(float(self._P[axis][0, 0]), 0.0)
        else:
            F, U = singer_f_and_unit_q(age, self._beta)
            Q = U * self._q_s
            for axis in range(3):
                xp = F @ self._x[axis]
                p[axis], v[axis] = xp[0], xp[1]
                Pp = F @ self._P[axis] @ F.T + Q
                pvar += max(float(Pp[0, 0]), 0.0)
        return {
            "position_estimate": tuple(float(c) for c in p),
            "velocity": tuple(float(c) for c in v),
            "acceleration": tuple(float(c) for c in a),
            "measurement_time_s": self._last_t,
            "projected_to_time_s": timestamp_s,
            "track_age_s": age,
            "position_std_m": math.sqrt(pvar),
        }
