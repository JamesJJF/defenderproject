"""Regression tests for bounded geodetic origin-frame caching."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from integration.unreal_bridge import _origin_frame, geodetic_from_enu


def test_origin_cache_is_exact_and_bounded():
    _origin_frame.cache_clear()
    origin = {"latitude": 43.0, "longitude": -79.0, "altitude_m": 125.0}
    first = geodetic_from_enu(origin, 1200.0, -800.0, 300.0)
    second = geodetic_from_enu(origin, 1200.0, -800.0, 300.0)
    assert first == second
    info = _origin_frame.cache_info()
    assert info.hits == 1
    assert info.misses == 1

    for index in range(40):
        geodetic_from_enu(
            {"latitude": index - 20.0, "longitude": -79.0, "altitude_m": 0.0},
            1.0,
            2.0,
            3.0,
        )
    assert _origin_frame.cache_info().currsize <= 32
