"""Standalone burst alignment and robust denoising for linear image data.

The reference frame is the sharpest of the first three. Integer translations are
selected from phase-correlation peaks by overlap residual, then a Cauchy-weighted
merge suppresses pixels that disagree with the reference. Valid overlap masks
prevent wraparound content from influencing the result. This is a reference
implementation, not a claim of
real-time suitability or equivalence to a complete camera ISP.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BurstResult:
    """Merged image and alignment metadata in reference-frame coordinates."""

    image: np.ndarray
    reference_index: int
    shifts: tuple[tuple[int, int], ...]
    valid_fraction: float


def _is_channels_first(frames: np.ndarray) -> bool:
    """Recognize unambiguous NCHW input while preferring NHWC for small C."""
    return bool(frames.ndim == 4 and frames.shape[1] <= 4 and frames.shape[-1] > 4)


def _as_image_stack(frames: np.ndarray) -> np.ndarray:
    frames = np.asarray(frames, dtype=np.float32)
    if frames.ndim not in (3, 4):
        raise ValueError("frames must have shape (N,H,W), (N,H,W,C), or (N,C,H,W)")
    if not 1 <= frames.shape[0] <= 32:
        raise ValueError("burst must contain between 1 and 32 frames")
    spatial_shape = (
        frames.shape[2:4] if _is_channels_first(frames) else frames.shape[1:3]
    )
    if min(spatial_shape) < 2:
        raise ValueError("image dimensions must be at least 2x2")
    if not np.all(np.isfinite(frames)):
        raise ValueError("frames must contain only finite values")
    return frames


def _sharpness(image: np.ndarray) -> float:
    """Measure detail without letting wrapped edges or small ghosts dominate."""
    def trimmed_mean_square(gradient: np.ndarray) -> float:
        energy = np.square(gradient).ravel()
        if energy.size >= 20:
            cutoff = np.quantile(energy, 0.95)
            energy = energy[energy <= cutoff]
        return float(np.mean(energy))

    horizontal = np.diff(image, axis=1)
    vertical = np.diff(image, axis=0)
    return trimmed_mean_square(horizontal) + trimmed_mean_square(vertical)


def _windowed_fft(images: np.ndarray, window: np.ndarray) -> np.ndarray:
    centered = images - np.mean(images, axis=(-2, -1), keepdims=True)
    return np.fft.fft2(centered * window, axes=(-2, -1))


def _overlap_slices(
    shape: tuple[int, int], dy: int, dx: int
) -> tuple[slice, slice, slice, slice]:
    height, width = shape
    ref_y = slice(max(0, -dy), min(height, height - dy))
    ref_x = slice(max(0, -dx), min(width, width - dx))
    cand_y = slice(ref_y.start + dy, ref_y.stop + dy)
    cand_x = slice(ref_x.start + dx, ref_x.stop + dx)
    return ref_y, ref_x, cand_y, cand_x


def _translation(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    reference_fft: np.ndarray | None = None,
    window: np.ndarray | None = None,
) -> tuple[int, int]:
    """Select the FFT translation candidate with the lowest overlap residual."""
    if reference.ndim == 2:
        reference = reference[None]
        candidate = candidate[None]
    height, width = reference.shape[-2:]
    if window is None:
        window = np.outer(np.hanning(height), np.hanning(width)).astype(np.float32)
    if reference_fft is None:
        reference_fft = _windowed_fft(reference, window)
    candidate_fft = _windowed_fft(candidate, window)
    cross_power = candidate_fft * np.conj(reference_fft)
    cross_power /= np.maximum(np.abs(cross_power), 1e-12)
    correlation = np.fft.ifft2(cross_power, axes=(-2, -1)).real.sum(axis=0)

    flat = correlation.ravel()
    count = min(4, flat.size)
    indices = np.argpartition(flat, -count)[-count:]
    indices = indices[np.argsort(flat[indices])[::-1]]
    shifts = []
    for index in indices:
        dy, dx = np.unravel_index(index, correlation.shape)
        dy = int(dy - height if dy > height // 2 else dy)
        dx = int(dx - width if dx > width // 2 else dx)
        if (dy, dx) not in shifts:
            shifts.append((dy, dx))
    if (0, 0) not in shifts:
        shifts.append((0, 0))

    best_shift = (0, 0)
    best_cost = float("inf")
    for dy, dx in shifts:
        ref_y, ref_x, cand_y, cand_x = _overlap_slices((height, width), dy, dx)
        if ref_y.start >= ref_y.stop or ref_x.start >= ref_x.stop:
            continue
        residual = (
            candidate[..., cand_y, cand_x]
            - reference[..., ref_y, ref_x]
        )
        cost = float(np.mean(np.abs(residual)))
        if cost < best_cost:
            best_shift = (dy, dx)
            best_cost = cost
    return best_shift


def _align(candidate: np.ndarray, dy: int, dx: int) -> tuple[np.ndarray, np.ndarray]:
    aligned = np.roll(candidate, shift=(-dy, -dx), axis=(0, 1))
    valid = np.ones(candidate.shape[:2], dtype=np.float32)
    if dy > 0:
        valid[-dy:, :] = 0.0
    elif dy < 0:
        valid[:-dy, :] = 0.0
    if dx > 0:
        valid[:, -dx:] = 0.0
    elif dx < 0:
        valid[:, :-dx] = 0.0
    return aligned, valid


def merge_burst(frames: np.ndarray) -> BurstResult:
    """Align and robustly merge a burst, preserving grayscale/RGB layout."""
    frames = _as_image_stack(frames)
    channels_first = _is_channels_first(frames)
    if channels_first:
        frames = np.moveaxis(frames, 1, -1)
    reference_index = 0
    best_sharpness = _sharpness(frames[0])
    for index in range(1, min(3, len(frames))):
        sharpness = _sharpness(frames[index])
        if sharpness > 1.05 * best_sharpness:
            reference_index = index
            best_sharpness = sharpness
    reference = frames[reference_index]
    spatial_std = (
        np.std(reference, axis=(0, 1))
        if reference.ndim == 3
        else np.asarray(np.std(reference))
    )
    if float(np.max(spatial_std)) < 1e-6:
        raise ValueError("reference frame has no spatial detail")
    if len(frames) == 1:
        image = np.moveaxis(reference, -1, 0) if channels_first else reference
        return BurstResult(
            image=image.copy().astype(np.float32),
            reference_index=0,
            shifts=((0, 0),),
            valid_fraction=1.0,
        )

    reference_nd = (
        np.moveaxis(reference, -1, 0) if reference.ndim == 3 else reference[None]
    )
    height, width = reference.shape[:2]
    window = np.outer(np.hanning(height), np.hanning(width)).astype(np.float32)
    reference_fft = _windowed_fft(reference_nd, window)
    shifts = []
    weighted_sum = np.zeros_like(reference, dtype=np.float32)
    weight_sum = np.zeros(reference.shape[:2], dtype=np.float32)
    overlap_sum = np.zeros(reference.shape[:2], dtype=np.float32)
    for index, candidate in enumerate(frames):
        candidate_nd = (
            np.moveaxis(candidate, -1, 0) if candidate.ndim == 3 else candidate[None]
        )
        dy, dx = (
            _translation(
                reference_nd,
                candidate_nd,
                reference_fft=reference_fft,
                window=window,
            )
            if index != reference_index
            else (0, 0)
        )
        aligned, valid = _align(candidate, dy, dx)
        overlap_sum += valid
        shifts.append((dy, dx))
        if index == reference_index:
            weights = valid
        else:
            residual = aligned - reference
            if np.any(valid > 0.0):
                valid_residual = residual[valid > 0.0, ...]
                center = float(np.median(valid_residual))
                mad = float(np.median(np.abs(valid_residual - center)))
                scale = max(1e-3, 3.0 * 1.4826 * mad)
            else:
                scale = 1.0
            weights = 1.0 / (1.0 + (residual / scale) ** 2)
            if weights.ndim == 3:
                weights = np.mean(weights, axis=-1)
            weights = valid * weights
        weighted_sum += aligned * (weights[..., None] if aligned.ndim == 3 else weights)
        weight_sum += weights

    valid_fraction = float(np.mean(overlap_sum) / len(frames))
    if float(np.sum(weight_sum)) <= 0.0:
        merged = reference.copy()
    else:
        denominator = np.maximum(weight_sum, 1e-12)
        merged = weighted_sum / (
            denominator[..., None] if reference.ndim == 3 else denominator
        )
    if channels_first:
        merged = np.moveaxis(merged, -1, 0)
    return BurstResult(
        image=merged.astype(np.float32),
        reference_index=reference_index,
        shifts=tuple(shifts),
        valid_fraction=valid_fraction,
    )
