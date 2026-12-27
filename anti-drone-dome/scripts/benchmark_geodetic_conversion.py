"""Measure bounded geodetic origin-frame caching with exact parity checks."""

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from integration.unreal_bridge import _ecef_to_geodetic, _geodetic_to_ecef, geodetic_from_enu


def _reference(origin, east, north, up):
    lat0 = float(origin["latitude"])
    lon0 = float(origin["longitude"])
    height0 = float(origin["altitude_m"])
    x0, y0, z0 = _geodetic_to_ecef(lat0, lon0, height0)
    lat = math.radians(lat0)
    lon = math.radians(lon0)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    sin_lon = math.sin(lon)
    cos_lon = math.cos(lon)
    dx = -sin_lon * east - sin_lat * cos_lon * north + cos_lat * cos_lon * up
    dy = cos_lon * east - sin_lat * sin_lon * north + cos_lat * sin_lon * up
    dz = cos_lat * north + sin_lat * up
    return _ecef_to_geodetic(x0 + dx, y0 + dy, z0 + dz)


def _distribution(values):
    ordered = sorted(values)
    return {
        "p50": ordered[len(ordered) // 2],
        "p95": ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)],
        "p99": ordered[max(0, math.ceil(0.99 * len(ordered)) - 1)],
        "max": max(ordered),
        "samples_ms": values,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=int, default=10000)
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.calls <= 0 or args.repetitions <= 0:
        parser.error("calls and repetitions must be positive")
    origin = {"latitude": 43.0, "longitude": -79.0, "altitude_m": 0.0}
    points = [
        (float(index % 1000), float(-index % 700), float(index % 120))
        for index in range(args.calls)
    ]
    expected = [_reference(origin, *point) for point in points]
    timings = {"uncached_reference": [], "bounded_origin_cache": []}
    for name, operation in (
        ("uncached_reference", _reference),
        ("bounded_origin_cache", geodetic_from_enu),
    ):
        for _ in range(args.repetitions):
            started = time.perf_counter()
            actual = [operation(origin, *point) for point in points]
            timings[name].append((time.perf_counter() - started) * 1000.0)
            assert actual == expected
    report = {
        "schema": "aegis.geodetic-conversion-benchmark.v1",
        "calls": args.calls,
        "repetitions": args.repetitions,
        "max_abs_error": 0.0,
        "exact_parity": True,
        "timing": {name: _distribution(values) for name, values in timings.items()},
        "interpretation": "Host-only conversion timing; not Orin, radio-link, or flight latency",
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
