"""Scalar/3-vector hot-path primitives without NumPy call overhead.

These helpers intentionally accept the same array-like three-vectors as the
NumPy expressions they replace. They are for physical guidance quantities, not
general linear algebra or arbitrarily shaped arrays.
"""

from __future__ import annotations

import math
import numpy as np


def clamp(value: float, low: float, high: float) -> float:
    """Match ``np.clip`` for scalars, including NaN propagation."""
    if math.isnan(value):
        return value
    return min(high, max(low, value))


def dot3(a, b) -> float:
    return float(a[0] * b[0] + a[1] * b[1] + a[2] * b[2])


def cross3(a, b) -> np.ndarray:
    return np.array(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ],
        dtype=float,
    )


def norm3(a) -> float:
    return math.sqrt(float(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]))
