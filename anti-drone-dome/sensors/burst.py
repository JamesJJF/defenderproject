"""Standalone burst alignment and robust denoising for linear image data.

The reference frame is the sharpest of the first three. Integer translations are
estimated with phase correlation, then a Cauchy-weighted merge suppresses pixels
that disagree with the reference. Valid overlap masks prevent wraparound content
from influencing the result. This is a reference implementation, not a claim of
real-time suitability or equivalence to a complete camera ISP.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BurstResult:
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
    spatial_shape = frames.shape[2:4] if _is_channels_first(frames) else frames.shape[1:3]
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


def _translation(reference: np.ndarray, candidate: np.ndarray) -> tuple[int, int]:
    """Return the candidate's (dy, dx) translation relative to the reference."""
    if reference.ndim == 2:
        reference = reference[None]
        candidate = candidate[None]
    height, width = reference.shape[-2:]
    window = np.outer(np.hanning(height), np.hanning(width)).astype(np.float32)
    correlation = None
    for channel in range(reference.shape[0]):
        ref = reference[channel] - np.mean(reference[channel])
        cand = candidate[channel] - np.mean(candidate[channel])
        ref_fft = np.fft.fft2(ref * window)
        cand_fft = np.fft.fft2(cand * window)
        cross_power = cand_fft * np.conj(ref_fft)
        cross_power /= np.maximum(np.abs(cross_power), 1e-12)
        correlation = (
            np.fft.ifft2(cross_power).real
            if correlation is None
            else correlation + np.fft.ifft2(cross_power).real
        )
    dy, dx = np.unravel_index(np.argmax(correlation), correlation.shape)
    if float(correlation[dy, dx]) <= 1e-6:
        return (0, 0)
    if dy > height // 2:
        dy -= height
    if dx > width // 2:
        dx -= width
    return int(dy), int(dx)


def _align(candidate: np.ndarray, dy: int, dx: int) -> tuple[np.ndarray, np.ndarray]:
    aligned = np.roll(candidate, shift=(-dy, -dx), axis=(0, 1))
    valid = np.ones(candidate.shape[:2], dtype=np.float32)
    valid = np.roll(valid, shift=(-dy, -dx), axis=(0, 1))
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
    if float(np.std(reference)) < 1e-6:
        raise ValueError("reference frame has no spatial detail")

    reference_nd = np.moveaxis(reference, -1, 0) if reference.ndim == 3 else reference[None]
    shifts = []
    weighted_sum = np.zeros_like(reference, dtype=np.float32)
    weight_sum = np.zeros(reference.shape[:2], dtype=np.float32)
    for index, candidate in enumerate(frames):
        candidate_nd = np.moveaxis(candidate, -1, 0) if candidate.ndim == 3 else candidate[None]
        dy, dx = _translation(reference_nd, candidate_nd) if index != reference_index else (0, 0)
        aligned, valid = _align(candidate, dy, dx)
        if index != reference_index and (dy != 0 or dx != 0):
            unaligned, unaligned_valid = _align(candidate, 0, 0)
            aligned_residual = np.abs(aligned - reference)
            unaligned_residual = np.abs(unaligned - reference)
            aligned_cost = (
                float(np.median(aligned_residual[valid > 0.0, ...]))
                if np.any(valid > 0.0)
                else float("inf")
            )
            unaligned_cost = float(np.median(unaligned_residual[unaligned_valid > 0.0, ...]))
            if unaligned_cost < aligned_cost:
                dy, dx = 0, 0
                aligned, valid = unaligned, unaligned_valid
        shifts.append((dy, dx))
        if index == reference_index:
            weights = valid
        else:
            residual = aligned - reference
            mad = float(np.median(np.abs(residual - np.median(residual))))
            scale = max(1e-3, 2.385 * 1.4826 * mad)
            weights = 1.0 / (1.0 + (residual / scale) ** 2)
            if weights.ndim == 3:
                weights = np.mean(weights, axis=-1)
            weights = valid * weights
        weighted_sum += aligned * (weights[..., None] if aligned.ndim == 3 else weights)
        weight_sum += weights

    if float(np.sum(weight_sum)) <= 0.0:
        merged = reference.copy()
        valid_fraction = 0.0
    else:
        denominator = np.maximum(weight_sum, 1e-12)
        merged = weighted_sum / (denominator[..., None] if reference.ndim == 3 else denominator)
        valid_fraction = float(np.mean(weight_sum > 0.0))
    if channels_first:
        merged = np.moveaxis(merged, -1, 0)
    return BurstResult(
        image=merged.astype(np.float32),
        reference_index=reference_index,
        shifts=tuple(shifts),
        valid_fraction=valid_fraction,
    )
