"""Regression tests for standalone burst alignment and denoising."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sensors.burst import _align, _overlap_slices, merge_burst


def _scene(height=64, width=64):
    y, x = np.mgrid[:height, :width]
    image = 20.0 + x + 2.0 * y
    image[12:28, 14:34] = 120.0
    image[42:56, 44:60] = 240.0
    return image.astype(np.float32)


def test_identical_frames_are_preserved():
    scene = _scene()
    result = merge_burst(np.stack([scene, scene, scene]))
    np.testing.assert_allclose(result.image, scene, atol=1e-6)
    assert result.reference_index == 0
    assert result.shifts == ((0, 0), (0, 0), (0, 0))
    assert result.valid_fraction == 1.0
    assert result.image.dtype == np.float32

    single = merge_burst(scene[None])
    np.testing.assert_array_equal(single.image, scene)
    assert single.shifts == ((0, 0),)
    assert single.valid_fraction == 1.0


def test_integer_translation_is_recovered_and_aligned():
    scene = _scene()
    shifted = np.roll(scene, shift=(3, 2), axis=(0, 1))
    result = merge_burst(np.stack([scene, shifted]))
    assert result.shifts[1] == (3, 2)
    np.testing.assert_allclose(result.image, scene, atol=1e-4)
    assert 0.95 < result.valid_fraction < 1.0


def test_noisy_integer_translations_are_recovered():
    rng = np.random.default_rng(19)
    scene = _scene()
    translations = ((0, 0), (3, 2), (-2, 1), (1, -1))
    frames = np.stack([
        np.roll(scene + rng.normal(0.0, 8.0, scene.shape), shift, axis=(0, 1))
        for shift in translations
    ])
    result = merge_burst(frames)
    reference_shift = translations[result.reference_index]
    expected = tuple(
        (shift[0] - reference_shift[0], shift[1] - reference_shift[1])
        for shift in translations
    )
    assert result.shifts == expected
    reference_clean = np.roll(scene, reference_shift, axis=(0, 1))
    single_mse = np.mean((frames[result.reference_index] - reference_clean) ** 2)
    merged_mse = np.mean((result.image - reference_clean) ** 2)
    assert merged_mse < single_mse / 2.0
    assert merged_mse < 20.0


def test_sharpest_of_first_three_is_the_reference():
    rng = np.random.default_rng(4)
    sharp = rng.normal(size=(32, 32)).astype(np.float32)
    smooth = (
        sharp
        + np.roll(sharp, 1, axis=0)
        + np.roll(sharp, 1, axis=1)
    ) / 3.0
    result = merge_burst(np.stack([smooth, sharp, smooth]))
    assert result.reference_index == 1


def test_cauchy_merge_rejects_local_ghost_patch():
    reference = _scene()
    ghosted = reference.copy()
    ghosted[20:30, 20:30] += 100.0
    naive = 0.5 * (reference + ghosted)
    robust = merge_burst(np.stack([reference, ghosted])).image
    patch = (slice(20, 30), slice(20, 30))
    assert np.max(np.abs(robust[patch] - reference[patch])) < 0.01
    assert np.mean(np.abs(robust[patch] - reference[patch])) < 0.001
    assert np.mean(np.abs(naive[patch] - reference[patch])) == 50.0


def test_merge_reduces_zero_mean_noise():
    rng = np.random.default_rng(11)
    base = _scene()
    noisy = np.stack([base + rng.normal(0.0, 8.0, base.shape) for _ in range(8)])
    merged = merge_burst(noisy).image
    single_mse = float(np.mean((noisy[0] - base) ** 2))
    merged_mse = float(np.mean((merged - base) ** 2))
    assert merged_mse < single_mse / 4.0


def test_rgb_stacks_are_supported():
    scene = _scene(height=24, width=32)
    rgb = np.stack([scene, scene * 1.5, scene * 0.75], axis=0)
    result = merge_burst(np.stack([rgb, rgb]))
    assert result.image.shape == (3, 24, 32)
    np.testing.assert_allclose(result.image, rgb, atol=1e-5)

    shifted = np.roll(rgb, shift=(1, -2), axis=(1, 2))
    translated = merge_burst(np.stack([rgb, shifted]))
    assert translated.shifts[translated.reference_index] == (0, 0)
    reference = (rgb, shifted)[translated.reference_index]
    np.testing.assert_allclose(translated.image, reference, atol=1e-5)

    channels_last = np.moveaxis(rgb, 0, -1)
    shifted_last = np.moveaxis(shifted, 0, -1)
    translated_last = merge_burst(np.stack([channels_last, shifted_last]))
    assert translated_last.image.shape == channels_last.shape
    reference_last = (channels_last, shifted_last)[translated_last.reference_index]
    np.testing.assert_allclose(translated_last.image, reference_last, atol=1e-5)


def test_wraparound_is_excluded_from_weights():
    scene = _scene()
    aligned, valid = _align(scene, 64, 64)
    assert float(np.sum(valid)) == 0.0
    assert np.isfinite(aligned).all()

    for dy, dx in ((3, 2), (-3, -2), (64, 64), (-64, -64)):
        aligned, valid = _align(scene, dy, dx)
        ref_y, ref_x, cand_y, cand_x = _overlap_slices(scene.shape, dy, dx)
        if np.any(valid > 0.0):
            actual = (aligned - scene)[valid > 0.0]
            expected = (
                scene[cand_y, cand_x] - scene[ref_y, ref_x]
            ).ravel()
            np.testing.assert_array_equal(actual, expected)
        else:
            assert ref_y.start >= ref_y.stop or ref_x.start >= ref_x.stop


def test_invalid_inputs_fail_closed():
    scene = _scene()
    with pytest.raises(ValueError, match="finite"):
        merge_burst(np.stack([scene, np.full(scene.shape, np.nan)]))
    with pytest.raises(ValueError, match="shape"):
        merge_burst(scene)
    with pytest.raises(ValueError, match="spatial detail"):
        merge_burst(np.zeros((2, 16, 16), dtype=np.float32))
    constant_rgb = np.zeros((2, 3, 16, 16), dtype=np.float32)
    constant_rgb[:, 1] = 1.0
    constant_rgb[:, 2] = 2.0
    with pytest.raises(ValueError, match="spatial detail"):
        merge_burst(constant_rgb)
    with pytest.raises(ValueError, match="between 1 and 32"):
        merge_burst(np.zeros((33, 16, 16), dtype=np.float32))
