"""Correctness, integrity, and acceptance tests for standalone sparse/LiDAR replay."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from prototypes.sparse_lidar_replay.acceptance import evaluate_synthetic_acceptance
from prototypes.sparse_lidar_replay.benchmark import (
    load_acceptance_matrix,
    run_benchmark,
    synthetic_lidar_fixture,
    synthetic_tracking_fixture,
)
from prototypes.sparse_lidar_replay.replay import score_lidar_replay
from prototypes.sparse_lidar_replay.tracker import (
    SparseTrackResult,
    SparseTrackerConfig,
    _match_template,
    score_sparse_tracks,
    track_sparse_points,
)


def test_sparse_tracking_recovers_query_and_relative_motion():
    frames, queries, truth, moving = synthetic_tracking_fixture()
    result = track_sparse_points(frames, queries)
    metrics = score_sparse_tracks(result, truth, moving)
    assert result.positions_px.shape[1] <= 1 + 8
    assert metrics["visible_fraction"] == 1.0
    assert metrics["position_rmse_px"] < 0.75
    assert metrics["position_p95_px"] < 1.0
    assert metrics["motion_accuracy"] == 1.0
    assert metrics["nonfinite_output_count"] == 0
    query_moving, motion_valid = result.query_motion()
    assert np.all(motion_valid)
    assert not query_moving[0, 0]
    assert np.all(query_moving[1:, 0])


def test_support_grid_is_deterministic_and_bounded():
    frames, queries, _, _ = synthetic_tracking_fixture(frame_count=2)
    config = SparseTrackerConfig(max_support_per_query=5)
    first = track_sparse_points(frames, queries, config)
    second = track_sparse_points(frames, queries, config)
    assert len(first.query_index) == 6
    assert np.array_equal(first.query_index, second.query_index)
    np.testing.assert_array_equal(first.positions_px[0], second.positions_px[0])
    assert np.count_nonzero(first.is_query) == 1


def test_independent_frames_do_not_create_a_fresh_track():
    rng = np.random.default_rng(73)
    frames = rng.normal(size=(2, 64, 80))
    result = track_sparse_points(
        frames,
        np.array([[40.0, 32.0]]),
        SparseTrackerConfig(max_support_per_query=0, min_ncc=0.95, min_confidence=0.0),
    )
    assert result.visible[0, 0]
    assert not result.visible[1, 0]
    assert result.confidence[1, 0] < 1.0
    assert np.all(np.isfinite(result.positions_px))


def test_flat_texture_fails_closed_without_nan_or_inf():
    frames = np.zeros((2, 64, 80))
    result = track_sparse_points(frames, np.array([[40.0, 32.0]]))
    assert not np.any(result.visible)
    assert not np.any(result.motion_valid)
    assert np.all(np.isfinite(result.positions_px))
    assert np.all(np.isfinite(result.confidence))


@pytest.mark.parametrize("field", ["template_radius", "search_radius", "max_frames", "max_queries"])
def test_invalid_integer_configuration_is_rejected(field):
    with pytest.raises(ValueError, match="positive integer"):
        SparseTrackerConfig(**{field: 0})


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_configuration_is_rejected(value):
    with pytest.raises(ValueError, match="finite"):
        SparseTrackerConfig(motion_threshold_px=value)


def test_invalid_images_queries_and_window_caps_are_rejected():
    frames, queries, _, _ = synthetic_tracking_fixture(frame_count=2)
    bad = frames.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite real numeric"):
        track_sparse_points(bad, queries)
    with pytest.raises(ValueError, match="finite real numeric"):
        track_sparse_points(frames.astype(np.complex128), queries)
    with pytest.raises(ValueError, match="finite values"):
        track_sparse_points(frames, np.array([[np.nan, 20.0]]))
    with pytest.raises(ValueError, match="frame count exceeds"):
        track_sparse_points(frames, queries, SparseTrackerConfig(max_frames=1))
    with pytest.raises(ValueError, match="query count"):
        track_sparse_points(frames, np.vstack([queries, queries]), SparseTrackerConfig(max_queries=1))
    with pytest.raises(ValueError, match="complete reference template"):
        track_sparse_points(frames, np.array([[0.0, 0.0]]))


def test_lidar_replay_has_exact_position_gap_and_jump_metrics():
    timestamps = np.array([0.0, 1.0, 2.0])
    reference = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    estimated = reference + np.array([1.0, 0.0, 0.0])
    metrics = score_lidar_replay(timestamps, estimated, reference, max_gap_s=0.25)
    assert metrics["position_rmse_m"] == pytest.approx(1.0)
    assert metrics["position_p95_m"] == pytest.approx(1.0)
    assert metrics["position_max_m"] == pytest.approx(1.0)
    assert metrics["gap_fraction"] == 1.0
    assert metrics["jump_fraction"] == 0.0
    assert metrics["aligned_sample_fraction"] == 1.0


def test_lidar_excess_jump_uses_reference_motion():
    timestamps = np.array([0.0, 0.1, 0.2])
    reference = np.zeros((3, 3))
    estimated = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    metrics = score_lidar_replay(timestamps, estimated, reference, max_jump_m=2.0)
    assert metrics["jump_fraction"] == 1.0
    assert metrics["max_excess_jump_m"] == 5.0


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_lidar_nonfinite_inputs_are_rejected(value):
    timestamps, estimated, reference = synthetic_lidar_fixture(sample_count=4)
    estimated[0, 0] = value
    with pytest.raises(ValueError, match="finite values"):
        score_lidar_replay(timestamps, estimated, reference)


def test_lidar_reordering_and_shape_faults_are_rejected():
    timestamps, estimated, reference = synthetic_lidar_fixture(sample_count=4)
    timestamps[1] = timestamps[0]
    with pytest.raises(ValueError, match="strictly increasing"):
        score_lidar_replay(timestamps, estimated, reference)
    with pytest.raises(ValueError, match="shape"):
        score_lidar_replay(np.arange(4), estimated[:, :2], reference)


def test_synthetic_acceptance_is_json_safe_and_complete():
    report = run_benchmark(repetitions=1)
    assert report["acceptance"]["disposition"] == "SYNTHETIC_PASS"
    assert report["acceptance"]["recorded_campaign"] == "NOT_RUN"
    assert report["acceptance"]["orin_hitl_flight_qualification"] == "NOT_ESTABLISHED"
    assert len(report["acceptance"]["checks"]) == 14
    assert all(check["passed"] for check in report["acceptance"]["checks"])
    json.dumps(report, allow_nan=False)


def test_acceptance_fails_closed_for_regression_or_missing_metric():
    report = run_benchmark(repetitions=1)
    matrix = load_acceptance_matrix()
    report["sparse_tracking"]["visible_fraction"] = 0.5
    acceptance = evaluate_synthetic_acceptance(report, matrix)
    assert acceptance["disposition"] == "FAIL"
    report = run_benchmark(repetitions=1)
    report["lidar_replay"]["position_rmse_m"] = None
    acceptance = evaluate_synthetic_acceptance(report, matrix)
    assert acceptance["disposition"] == "FAIL"
    assert any(check["actual"] is None and not check["passed"] for check in acceptance["checks"])


def test_matrix_preserves_provenance_and_fresh_holdout_protocol():
    matrix = load_acceptance_matrix()
    assert matrix["schema"] == "aegis.sparse-lidar-replay-acceptance.v1"
    assert matrix["provenance"]["external_tracker_code_or_weights"] is False
    assert matrix["provenance"]["external_tracker_outputs"] is False
    assert matrix["provenance"]["ground_truth_use"] == "scoring_only"
    protocol = matrix["recorded_campaign_gates"]["protocol"]
    assert protocol["screening_runs_per_scenario"] == 30
    assert protocol["fresh_holdout_runs_per_scenario"] == 73
    assert protocol["seed_reuse_for_tuning"] == "prohibited"


def test_tracker_has_no_truth_input_or_production_external_tracker_imports():
    signature = inspect.signature(track_sparse_points)
    assert not any("truth" in name for name in signature.parameters)
    prototype = Path(__file__).parents[1] / "prototypes" / "sparse_lidar_replay"
    forbidden = (
        "from sensors",
        "from guidance",
        "from integration",
        "from comms",
    )
    for path in prototype.glob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert not any(token in source for token in forbidden), path
        import_lines = [line.strip() for line in source.splitlines() if line.strip().startswith(("import ", "from "))]
        assert not any(
            "cowtracker" in line or "facebookresearch" in line or "lidar_slam" in line
            for line in import_lines
        ), path


def test_vectorized_ncc_matches_scalar_reference():
    rng = np.random.default_rng(912)
    source = rng.normal(size=(48, 56))
    destination = rng.normal(size=(48, 56))
    point = np.array([28.0, 24.0])
    config = SparseTrackerConfig(template_radius=2, search_radius=3)
    match = _match_template(source, point, destination, point, config)

    radius = config.template_radius
    template = source[22:27, 26:31]
    template_zero_mean = template - template.mean()
    template_energy = np.sum(template_zero_mean ** 2)
    scores = []
    locations = []
    for y in range(21, 28):
        for x in range(25, 32):
            candidate = destination[y - radius:y + radius + 1, x - radius:x + radius + 1]
            candidate_zero_mean = candidate - candidate.mean()
            denominator = np.sqrt(template_energy * np.sum(candidate_zero_mean ** 2))
            scores.append(np.sum(template_zero_mean * candidate_zero_mean) / denominator if denominator else -1.0)
            locations.append((x, y))
    best_index = int(np.argmax(scores))
    best = scores[best_index]
    second = np.partition(scores, -2)[-2]
    expected_confidence = np.clip(best, 0.0, 1.0) * np.clip((best - second) / 0.05, 0.0, 1.0)
    assert match.matched
    assert match.ncc == pytest.approx(best, abs=1e-12)
    assert match.confidence == pytest.approx(expected_confidence, abs=1e-12)
    assert np.array_equal(np.rint(match.position_px).astype(int), locations[best_index])


def _single_query_result(positions, visible):
    frame_count = len(positions)
    return SparseTrackResult(
        np.asarray(positions, dtype=float)[:, None, :],
        np.asarray(visible, dtype=bool)[:, None],
        np.ones((frame_count, 1)),
        np.zeros((frame_count, 1), dtype=bool),
        np.zeros((frame_count, 1), dtype=bool),
        np.zeros(1, dtype=int),
        np.ones(1, dtype=bool),
    )


def test_tap_style_metrics_match_hand_computed_values():
    result = _single_query_result(
        [[99.0, 0.0], [0.5, 0.0], [3.0, 0.0]],
        [True, True, True],
    )
    metrics = score_sparse_tracks(
        result,
        np.zeros((3, 1, 2)),
        truth_query_visible=np.ones((3, 1), dtype=bool),
        evaluation_mask=np.array([[False], [True], [True]]),
    )
    assert metrics["occlusion_accuracy"] == 1.0
    assert metrics["average_pts_within_thresh"] == pytest.approx(0.8)
    assert metrics["average_jaccard"] == pytest.approx(11.0 / 15.0)
    assert metrics["pts_within_1"] == 0.5
    assert metrics["jaccard_1"] == pytest.approx(1.0 / 3.0)
    assert metrics["jaccard_4"] == 1.0


def test_tap_style_metrics_penalize_false_visible_predictions():
    result = _single_query_result([[0.0, 0.0], [0.0, 0.0]], [True, True])
    metrics = score_sparse_tracks(
        result,
        np.zeros((2, 1, 2)),
        truth_query_visible=np.array([[True], [False]]),
    )
    assert metrics["occlusion_accuracy"] == 0.5
    assert metrics["average_pts_within_thresh"] == 1.0
    assert metrics["average_jaccard"] == 0.5


def test_tap_style_metrics_require_finite_masks_and_evaluation_samples():
    result = _single_query_result([[0.0, 0.0]], [True])
    with pytest.raises(ValueError, match="at least one"):
        score_sparse_tracks(
            result,
            np.zeros((1, 1, 2)),
            truth_query_visible=np.ones((1, 1), dtype=bool),
            evaluation_mask=np.zeros((1, 1), dtype=bool),
        )
    with pytest.raises(ValueError, match="requires truth_query_visible"):
        score_sparse_tracks(
            result,
            np.zeros((1, 1, 2)),
            evaluation_mask=np.ones((1, 1), dtype=bool),
        )


def test_scalar_and_vectorized_backends_have_identical_outputs():
    frames, queries, _, _ = synthetic_tracking_fixture()
    scalar = track_sparse_points(frames, queries, SparseTrackerConfig(matching_backend="scalar"))
    vectorized = track_sparse_points(frames, queries, SparseTrackerConfig(matching_backend="vectorized"))
    np.testing.assert_allclose(scalar.positions_px, vectorized.positions_px, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(scalar.confidence, vectorized.confidence, rtol=0.0, atol=1e-10)
    np.testing.assert_array_equal(scalar.visible, vectorized.visible)
    np.testing.assert_array_equal(scalar.relative_motion, vectorized.relative_motion)
    np.testing.assert_array_equal(scalar.motion_valid, vectorized.motion_valid)
    with pytest.raises(ValueError, match="matching_backend"):
        SparseTrackerConfig(matching_backend="gpu")
