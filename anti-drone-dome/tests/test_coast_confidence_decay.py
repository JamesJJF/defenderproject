"""Rate-invariance tests for MultiTargetRadar coast-confidence decay."""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sensors.radar import MultiTargetRadar


class AlwaysDetects:
    max_range_m = 5000.0

    def p_detect(self, range_m, rcs_m2):
        return 1.0


def _make_radar(dt=1.0 / 240.0, max_coast_s=5.0):
    return MultiTargetRadar(
        station_pos=(0.0, 0.0, 0.0),
        max_range=500.0,
        noise_std=0.0,
        detection_model=AlwaysDetects(),
        seed=17,
        dt=dt,
        max_coast_s=max_coast_s,
        dwell_steps=1,
    )


def _target():
    return {
        "id": "thr-1",
        "type": "consumer_quad",
        "threat_level": "HIGH",
        "position": (100.0, 0.0, 20.0),
        "rcs": 0.05,
    }


def test_coast_confidence_after_one_second_is_invariant_across_call_rates():
    finals = {}
    init_conf = None
    for rate_hz in (240.0, 60.0, 20.0):
        radar = _make_radar(dt=1.0 / 240.0, max_coast_s=5.0)
        first = radar.scan_many([_target()], timestamp_s=0.0)
        assert len(first) == 1 and not first[0]["coasted"]
        if init_conf is None:
            init_conf = float(first[0]["confidence"])
        t = 0.0
        n_steps = int(round(1.0 * rate_hz))
        for k in range(1, n_steps + 1):
            t = k / rate_hz
            out = radar.scan_many([], timestamp_s=t)
            assert len(out) == 1 and out[0]["coasted"]
            coasted = out
        finals[rate_hz] = float(coasted[0]["confidence"])

    # 0.95 per nominal 1/240 s step over 240 steps.
    expected = init_conf * (0.95 ** 240)
    for rate_hz, val in finals.items():
        assert val == pytest.approx(expected, rel=1e-9, abs=1e-12), (rate_hz, val)
    # All rates agree within tiny floating-point exponent noise (no 10,000x spread).
    assert max(finals.values()) == pytest.approx(min(finals.values()), rel=1e-12)


def test_nominal_internal_dt_step_keeps_exact_legacy_factor():
    radar = _make_radar(dt=0.05, max_coast_s=1.0)
    first = radar.scan_many([_target()])
    c0 = float(first[0]["confidence"])
    out = radar.scan_many([])
    assert out[0]["coasted"]
    assert out[0]["confidence"] == pytest.approx(c0 * 0.95, rel=1e-12)


def test_repeated_equal_timestamp_does_not_double_decay():
    radar = _make_radar(dt=0.05, max_coast_s=1.0)
    radar.scan_many([_target()], timestamp_s=0.0)
    once = radar.scan_many([], timestamp_s=0.05)[0]["confidence"]
    again = radar.scan_many([], timestamp_s=0.05)[0]["confidence"]
    assert again == pytest.approx(once, rel=1e-12)


def test_decay_is_monotonic_bounded_and_shorter_than_coast_horizon():
    radar = _make_radar(dt=0.1, max_coast_s=10.0)
    first = radar.scan_many([_target()], timestamp_s=0.0)
    c0 = float(first[0]["confidence"])
    vals = [c0]
    for k in range(1, 21):
        out = radar.scan_many([], timestamp_s=k * 0.1)
        vals.append(float(out[0]["confidence"]))
    assert all(0.0 <= v <= 1.0 for v in vals)
    assert all(b <= a for a, b in zip(vals, vals[1:]))
    assert vals[-1] < c0
