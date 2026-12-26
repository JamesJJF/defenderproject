"""Independent Swerling references and Shnidman correction boundaries.

The production model remains NumPy-only. These tests use SciPy's independent
special functions and noncentral chi-square implementation to evaluate the
exact square-law detection equations, then invert them numerically.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest
from scipy import optimize, special, stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sensors.radar_model import probability_of_detection, required_snr_db  # noqa: E402


def _exact_pd(snr_db: float, pfa: float, n: int, swerling: int) -> float:
    """Exact noncoherent square-law Pd, independently evaluated with SciPy."""
    snr = 10.0 ** (snr_db / 10.0)
    threshold = special.gammainccinv(n, pfa)
    if swerling == 0:
        # Marcum Q, expressed as a noncentral chi-square survival function.
        return float(stats.ncx2.sf(2.0 * threshold, 2 * n, 2 * n * snr))
    if swerling == 1:
        if n == 1:
            return math.exp(-threshold / (1.0 + snr))
        c = 1.0 + 1.0 / (n * snr)
        # Q(N-1, T) avoids cancellation in 1-P near Pd = 1.
        return (
            special.gammaincc(n - 1, threshold)
            + c ** (n - 1)
            * special.gammainc(n - 1, threshold / c)
            * math.exp(-threshold / (1.0 + n * snr))
        )
    if swerling == 2:
        return float(special.gammaincc(n, threshold / (1.0 + snr)))
    if swerling == 3:
        b = 1.0 + n * snr / 2.0
        k0 = (
            (1.0 + 2.0 / (n * snr)) ** (n - 2)
            * (1.0 + threshold / b - 2.0 * (n - 2) / (n * snr))
            * math.exp(-threshold / b)
        )
        if n <= 2:
            return k0
        lead = math.exp(
            (n - 1) * math.log(threshold) - threshold - math.lgamma(n - 1)
        ) / b
        return (
            lead
            + special.gammaincc(n - 1, threshold)
            + k0 * special.gammainc(n - 1, threshold / (1.0 + 2.0 / (n * snr)))
        )
    if swerling == 4:
        c = 1.0 + snr / 2.0
        total = 0.0
        for j in range(n + 1):
            log_weight = (
                math.lgamma(n + 1)
                - math.lgamma(j + 1)
                - math.lgamma(n - j + 1)
                - j * math.log(c)
                + ((n - j) * math.log(1.0 - 1.0 / c) if n > j else 0.0)
            )
            total += math.exp(log_weight) * special.gammaincc(
                2 * n - j, threshold / c
            )
        return float(total)
    raise ValueError(f"unsupported Swerling case: {swerling}")


def _exact_required_snr(pd: float, pfa: float, n: int, swerling: int) -> float:
    """Invert the exact forward equation, not another Shnidman implementation."""
    return float(
        optimize.brentq(
            lambda snr_db: _exact_pd(snr_db, pfa, n, swerling) - pd,
            # The grid's roots lie well inside this interval. A wider lower
            # bracket needlessly overflows the closed forms at near-zero SNR.
            -30.0,
            120.0,
            xtol=1e-10,
        )
    )


def _shnidman_reference(pd: float, pfa: float, n: int, swerling: int) -> float:
    """Textbook equation used only to pin its two conditional terms exactly."""
    alpha = 0.0 if n < 40 else 0.25
    eta = math.sqrt(-0.8 * math.log(4.0 * pfa * (1.0 - pfa))) + math.copysign(
        1.0, pd - 0.5
    ) * math.sqrt(-0.8 * math.log(4.0 * pd * (1.0 - pd)))
    x_inf = eta * (eta + 2.0 * math.sqrt(n / 2.0 + alpha - 0.25))
    k = {0: math.inf, 1: 1.0, 2: float(n), 3: 2.0, 4: 2.0 * n}[swerling]
    if math.isinf(k):
        c_db = 0.0
    else:
        c_db = (((17.7006 * pd - 18.4496) * pd + 14.5339) * pd - 3.525) / k
        if pd > 0.872:
            c_db += (
                math.exp(27.31 * pd - 25.14)
                + (pd - 0.8)
                * (0.7 * math.log(1e-5 / pfa) + (2.0 * n - 20.0) / 80.0)
            ) / k
    return 10.0 * math.log10(10.0 ** (c_db / 10.0) * x_inf / n)


@pytest.mark.parametrize("n", [39, 40, 100])
@pytest.mark.parametrize("swerling", [0, 1, 2, 3, 4])
def test_long_integration_alpha_matches_textbook_boundary(n, swerling):
    pd, pfa = 0.5, 1e-9
    assert required_snr_db(pd, pfa, n, swerling) == pytest.approx(
        _shnidman_reference(pd, pfa, n, swerling), abs=1e-12
    )


@pytest.mark.parametrize("swerling", [1, 2, 3, 4])
def test_high_pd_correction_activates_only_above_0872(swerling):
    pfa, n = 1e-6, 20
    for pd in (0.872, np.nextafter(0.872, 1.0), 0.9):
        assert required_snr_db(pd, pfa, n, swerling) == pytest.approx(
            _shnidman_reference(pd, pfa, n, swerling), abs=1e-12
        )


def test_vectorized_inversion_matches_scalar_at_correction_boundaries():
    pds = np.array([0.1, 0.3, 0.5, 0.872, np.nextafter(0.872, 1.0), 0.9, 0.99])
    for swerling in (0, 1, 2, 3, 4):
        for n in (39, 40, 100):
            snrs = np.array([required_snr_db(pd, 1e-6, n, swerling) for pd in pds])
            actual = probability_of_detection(snrs, 1e-6, n, swerling)
            np.testing.assert_allclose(actual, pds, atol=1e-6, rtol=0.0)


def test_shnidman_model_matches_exact_swerling_reference():
    """Check required SNR and public Pd at the same 450 exact-model points."""
    snr_errors = []
    pd_errors = []
    for swerling in range(5):
        for pd in (0.1, 0.3, 0.5, 0.9, 0.95, 0.99):
            for pfa in (1e-9, 1e-6, 1e-3):
                for n in (1, 4, 20, 40, 100):
                    exact_snr = _exact_required_snr(pd, pfa, n, swerling)
                    snr_errors.append(
                        required_snr_db(pd, pfa, n, swerling) - exact_snr
                    )
                    pd_errors.append(
                        probability_of_detection(exact_snr, pfa, n, swerling) - pd
                    )
    snr_errors = np.asarray(snr_errors)
    pd_errors = np.asarray(pd_errors)
    # Shnidman is approximate at the Pd/Pfa corners; the old equation mistakes
    # produced errors above 5.9 dB and are outside every one of these limits.
    assert np.max(np.abs(snr_errors)) < 1.1
    assert np.mean(np.abs(snr_errors)) < 0.25
    assert np.sqrt(np.mean(snr_errors**2)) < 0.30
    assert np.max(np.abs(pd_errors)) < 0.06
    assert np.mean(np.abs(pd_errors)) < 0.012
    assert np.sqrt(np.mean(pd_errors**2)) < 0.02
