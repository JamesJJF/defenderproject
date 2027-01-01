"""RAIM-inspired innovation integrity gating and protection-level bounds.

Pure NumPy/stdlib (chi-square survival from sensors.corroboration). Used to
cross-check GNSS position fixes against an independent LIO/IMU prediction so a
biased or spoofed GNSS stream cannot drag the navigation state without warning.
This is a defensive integrity monitor only; it never drives jamming or RF actions.
"""

from __future__ import annotations

import math

import numpy as np

from sensors.corroboration import chi2_quantile, chi2_sf


INTEGRITY_SCHEMA = "aegis.integrity-gate.v1"


class IntegrityGate:
    def __init__(
        self,
        *,
        gate_probability: float = 0.99,
        dim: int = 3,
        latch_after_rejects: int = 3,
        recover_after_clean: int = 5,
        protection_level_k: float = 5.0,
    ):
        if not (0.5 < gate_probability < 1.0):
            raise ValueError("gate_probability must be in (0.5, 1.0)")
        if dim < 1 or latch_after_rejects < 1 or recover_after_clean < 1 or protection_level_k <= 0:
            raise ValueError("invalid integrity gate parameters")
        self._n = int(dim)
        self._threshold = chi2_quantile(gate_probability, int(dim))
        self._gate_prob = float(gate_probability)
        self._latch_n = int(latch_after_rejects)
        self._recover_n = int(recover_after_clean)
        self._kpl = float(protection_level_k)
        self.reset()

    def reset(self) -> None:
        self._consecutive_rejects = 0
        self._consecutive_clean = 0
        self._latched = False
        self._accepted_count = 0
        self._rejected_count = 0

    @property
    def latched(self) -> bool:
        return self._latched

    def check(self, innovation, innovation_covariance) -> dict:
        innov = np.asarray(innovation, dtype=float)
        S = np.asarray(innovation_covariance, dtype=float)
        if innov.shape != (self._n,) or not np.all(np.isfinite(innov)):
            raise ValueError("innovation shape/non-finite")
        if S.shape != (self._n, self._n) or not np.all(np.isfinite(S)):
            raise ValueError("covariance shape/non-finite")
        S = 0.5 * (S + S.T)
        try:
            np.linalg.cholesky(S)
        except np.linalg.LinAlgError as exc:
            raise ValueError("innovation covariance must be positive definite") from exc

        nis = float(innov @ np.linalg.solve(S, innov))
        p_val = chi2_sf(nis, self._n)
        clean = nis <= self._threshold

        if self._latched:
            if clean:
                self._consecutive_clean += 1
                if self._consecutive_clean >= self._recover_n:
                    self._latched = False
                    self._consecutive_rejects = 0
            else:
                self._consecutive_clean = 0
            accepted = False  # stay conservative throughout latch cycle
        else:
            if clean:
                self._consecutive_rejects = 0
                self._consecutive_clean = 0
                accepted = True
            else:
                self._consecutive_rejects += 1
                self._consecutive_clean = 0
                accepted = False
                if self._consecutive_rejects >= self._latch_n:
                    self._latched = True

        if accepted:
            self._accepted_count += 1
        else:
            self._rejected_count += 1

        eig_max = float(np.max(np.linalg.eigvalsh(S)))
        hpl = self._kpl * math.sqrt(max(eig_max, 0.0))
        vpl = self._kpl * math.sqrt(max(float(S[2, 2]) if self._n >= 3 else float(S[0, 0]), 0.0))
        state = "LATCHED_REJECT" if self._latched else ("REJECTING" if not accepted else "MONITORING")
        return {
            "schema": INTEGRITY_SCHEMA,
            "accepted": bool(accepted),
            "nis": nis,
            "p_value": p_val,
            "threshold_nis": self._threshold,
            "gate_probability": self._gate_prob,
            "state": state,
            "latched": self._latched,
            "horizontal_protection_level_m": hpl,
            "vertical_protection_level_m": vpl,
            "accepted_total": self._accepted_count,
            "rejected_total": self._rejected_count,
        }
