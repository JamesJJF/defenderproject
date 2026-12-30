from __future__ import annotations

import numpy as np
import pytest

from sensors.camera import RenderedCameraSensor


def _sensor() -> RenderedCameraSensor:
    sensor = RenderedCameraSensor.__new__(RenderedCameraSensor)
    sensor.width = 160
    sensor.height = 120
    return sensor


def _clip(sensor: RenderedCameraSensor, col: int, row: int, depth: float) -> np.ndarray:
    return np.array([
        2.0 * (col + 0.5) / sensor.width - 1.0,
        1.0 - 2.0 * (row + 0.5) / sensor.height,
        2.0 * depth - 1.0,
        1.0,
    ])


def test_unproject_identity_returns_normalized_clip_coordinates():
    sensor = _sensor()
    identity = np.eye(4)
    clip = _clip(sensor, 80, 60, 0.75)
    result = sensor._unproject(80, 60, 0.75, identity, identity)
    assert result == pytest.approx(clip[:3] / clip[3])


def test_unproject_matches_explicit_inverse_for_nonsingular_matrices():
    sensor = _sensor()
    rng = np.random.default_rng(20261229)
    for col, row, depth in ((0, 0, 0.1), (80, 60, 0.5), (159, 119, 0.9)):
        view = rng.normal(size=(4, 4)) + np.eye(4) * 4.0
        projection = rng.normal(size=(4, 4)) + np.eye(4) * 4.0
        clip = _clip(sensor, col, row, depth)
        expected_homogeneous = np.linalg.inv(projection @ view) @ clip
        expected = expected_homogeneous[:3] / expected_homogeneous[3]
        result = sensor._unproject(col, row, depth, view, projection)
        assert result == pytest.approx(expected, abs=2e-12)


def test_unproject_rejects_singular_camera_matrix():
    sensor = _sensor()
    with pytest.raises(np.linalg.LinAlgError):
        sensor._unproject(80, 60, 0.5, np.eye(4), np.zeros((4, 4)))
