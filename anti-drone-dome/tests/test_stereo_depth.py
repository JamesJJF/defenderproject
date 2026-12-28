"""Geometry, confidence, and fault regressions for standalone stereo depth."""

from pathlib import Path

import numpy as np
import pytest

from prototypes.stereo_depth.benchmark import synthetic_pair
from prototypes.stereo_depth.matcher import StereoConfig, _window_mean, estimate_depth, run_ab


def _reference_window_mean(image, radius):
    if radius == 0:
        return image.astype(np.float64)
    size = 2 * radius + 1
    padded = np.pad(image, radius, mode="constant", constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    return np.nanmean(windows, axis=(-2, -1))


@pytest.mark.parametrize("radius", [0, 1, 2, 3])
def test_window_mean_matches_reference(radius):
    rng = np.random.default_rng(19)
    image = rng.normal(size=(11, 13))
    np.testing.assert_allclose(
        _window_mean(image, radius),
        _reference_window_mean(image, radius),
        rtol=0.0,
        atol=1e-12,
    )


def test_shifted_texture_recovers_disparity_depth_and_confidence():
    left, right, _ = synthetic_pair(disparity=4)
    result = estimate_depth(left, right, StereoConfig(max_disparity_px=16))
    assert result.valid_mask[24, 40]
    assert result.disparity_px[24, 40] == 4
    assert result.depth_m[24, 40] == pytest.approx(12.5)
    assert result.confidence[24, 40] > 0.9
    assert result.left_right_consistent[24, 40]
    assert result.valid_mask.sum() > 500


def test_flat_patch_is_not_promoted_to_valid_depth():
    left, right, _ = synthetic_pair(disparity=4)
    result = estimate_depth(left, right, StereoConfig(max_disparity_px=16))
    assert not result.valid_mask[2, 2]
    assert not np.isfinite(result.depth_m[2, 2])
    assert result.confidence[2, 2] == pytest.approx(0.0)


def test_independent_images_fail_left_right_consistency():
    rng = np.random.default_rng(17)
    left = rng.normal(size=(32, 48))
    right = rng.normal(size=(32, 48))
    result = estimate_depth(left, right, StereoConfig(max_disparity_px=8))
    assert result.valid_mask.mean() < 0.01


def test_raw_and_masked_ab_report_is_deterministic_and_json_safe():
    left, right, truth = synthetic_pair()
    first = run_ab(left, right, truth, StereoConfig(max_disparity_px=16), repetitions=2)
    second = run_ab(left, right, truth, StereoConfig(max_disparity_px=16), repetitions=2)
    assert first["schema"] == "aegis.stereo-depth-ab.v1"
    assert first["raw"]["reference_samples"] == np.count_nonzero(truth)
    assert first["confidence_masked"]["coverage"] > 0.5
    assert first["confidence_masked"]["depth_rmse_m"] < 1e-9
    assert first["confidence_masked"]["disparity_outlier_fraction"] == 0.0
    assert first["raw"]["runtime_ms_p50"] >= 0.0
    assert first["confidence_masked"]["runtime_ms_max"] >= 0.0
    assert "not camera" in first["interpretation"]
    import json
    json.dumps(first, allow_nan=False)
    assert first["confidence_masked"]["disparity_mae_px"] == second["confidence_masked"]["disparity_mae_px"]


@pytest.mark.parametrize("field", ["rectified", "synchronized"])
def test_uncalibrated_inputs_are_rejected(field):
    with pytest.raises(ValueError, match="rectified and synchronized"):
        StereoConfig(**{field: False})


def test_invalid_images_and_configuration_fail_closed():
    left, right, _ = synthetic_pair()
    with pytest.raises(ValueError, match="same-shaped"):
        estimate_depth(left, right[:10], StereoConfig())
    with pytest.raises(ValueError, match="finite and positive"):
        StereoConfig(focal_length_px=0.0)
    bad = left.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite values"):
        estimate_depth(bad, right, StereoConfig())
    with pytest.raises(ValueError, match="smaller than image width"):
        estimate_depth(left, right, StereoConfig(max_disparity_px=left.shape[1]))
    with pytest.raises(ValueError, match="positive integer"):
        run_ab(left, right, np.full(left.shape, 4), repetitions=0)


def test_prototype_has_no_production_imports():
    source = (Path(__file__).parents[1] / "prototypes" / "stereo_depth" / "matcher.py").read_text(encoding="utf-8")
    forbidden = ("from sensors", "from guidance", "from integration", "from comms")
    assert not any(line.startswith(forbidden) for line in source.splitlines())
