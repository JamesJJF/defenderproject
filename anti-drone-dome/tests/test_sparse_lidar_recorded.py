"""Recorded-package provenance, replay, and paired-comparison regressions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from prototypes.sparse_lidar_replay.compare import compare_campaigns
from prototypes.sparse_lidar_replay.recorded import (
    MANIFEST_SCHEMA,
    create_dry_run_package,
    run_campaign,
    sha256_file,
    validate_manifest,
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def test_dry_run_validates_hashes_and_runs_two_query_groups(tmp_path):
    manifest_path = create_dry_run_package(tmp_path)
    validated = validate_manifest(manifest_path)
    assert len(validated["datasets"]) == 2
    campaign = run_campaign(manifest_path, repetitions=2)
    assert campaign["disposition"] == "DRY_RUN_COMPLETE"
    sparse = campaign["reports"][0]
    assert sparse["metrics"]["query_group_count"] == 2
    assert sparse["metrics"]["average_jaccard"] == 1.0
    assert sparse["metrics"]["occlusion_accuracy"] == 1.0
    assert sparse["metrics"]["visible_fraction"] == pytest.approx(5.0 / 6.0)
    assert sparse["metrics"]["window_reset_count"] == 0
    assert campaign["reports"][1]["metrics"]["position_rmse_m"] < 0.05
    json.dumps(campaign, allow_nan=False)


def test_empty_manifest_is_explicitly_awaiting_dataset(tmp_path):
    path = tmp_path / "manifest.json"
    _write_json(path, {"schema": MANIFEST_SCHEMA, "status": "AWAITING_DATASET", "datasets": []})
    assert validate_manifest(path)["datasets"] == []
    assert run_campaign(path)["disposition"] == "AWAITING_DATASET"
    with pytest.raises(ValueError, match="at least one dataset"):
        validate_manifest(path, require_datasets=True)


def test_hash_mismatch_fails_before_replay(tmp_path):
    path = create_dry_run_package(tmp_path)
    manifest = _load_json(path)
    manifest["datasets"][0]["sha256"] = "0" * 64
    _write_json(path, manifest)
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_manifest(path)


def test_unapproved_or_restricted_dataset_is_rejected(tmp_path):
    path = create_dry_run_package(tmp_path)
    manifest = _load_json(path)
    manifest["datasets"][0]["license_review"]["military_use_allowed"] = False
    _write_json(path, manifest)
    with pytest.raises(ValueError, match="approved license review"):
        validate_manifest(path)
    manifest["datasets"][0]["license_review"]["military_use_allowed"] = True
    manifest["datasets"][0]["source_url"] = "https://github.com/facebookresearch/cowtracker2"
    _write_json(path, manifest)
    with pytest.raises(ValueError, match="restricted FAIR"):
        validate_manifest(path)


def test_object_arrays_are_rejected_without_pickle(tmp_path):
    path = create_dry_run_package(tmp_path)
    manifest = _load_json(path)
    bad_path = tmp_path / "object.npz"
    np.savez(bad_path, unsafe=np.array([{"executable": "object"}], dtype=object))
    manifest["datasets"][0]["path"] = bad_path.name
    manifest["datasets"][0]["sha256"] = sha256_file(bad_path)
    _write_json(path, manifest)
    with pytest.raises(ValueError):
        validate_manifest(path)


def test_non_256_sparse_frames_are_rejected(tmp_path):
    path = create_dry_run_package(tmp_path)
    manifest = _load_json(path)
    source = tmp_path / manifest["datasets"][0]["path"]
    with np.load(source, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["frames"] = arrays["frames"][:, :128, :128]
    np.savez(source, **arrays)
    manifest["datasets"][0]["sha256"] = sha256_file(source)
    _write_json(path, manifest)
    with pytest.raises(ValueError, match="256, 256"):
        validate_manifest(path)


def test_query_subclip_over_125_frames_is_rejected(tmp_path):
    path = create_dry_run_package(tmp_path)
    manifest = _load_json(path)
    bad_path = tmp_path / "long.npz"
    np.savez(
        bad_path,
        frames=np.zeros((126, 256, 256), dtype=np.uint8),
        queries=np.array([[0.0, 128.0, 128.0]]),
        truth_positions=np.zeros((126, 1, 2)),
        occluded=np.zeros((126, 1), dtype=bool),
    )
    manifest["datasets"][0]["path"] = bad_path.name
    manifest["datasets"][0]["sha256"] = sha256_file(bad_path)
    _write_json(path, manifest)
    with pytest.raises(ValueError, match="125-frame"):
        validate_manifest(path)


def test_lidar_nonfinite_values_are_rejected(tmp_path):
    path = create_dry_run_package(tmp_path)
    manifest = _load_json(path)
    source = tmp_path / manifest["datasets"][1]["path"]
    with np.load(source, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["estimated_positions_m"][0, 0] = np.nan
    np.savez(source, **arrays)
    manifest["datasets"][1]["sha256"] = sha256_file(source)
    _write_json(path, manifest)
    with pytest.raises(ValueError, match="finite values"):
        validate_manifest(path)


def _campaign(values, *, metric="average_jaccard", kind="sparse", blocks=("a", "b", "c"), role="holdout"):
    reports = []
    for index, value in enumerate(values):
        reports.append({
            "dataset": {
                "id": f"video-{index}",
                "kind": kind,
                "sha256": "a" * 64,
                "split": "test",
                "role": role,
                "scenario": "scenario",
                "block": blocks[index],
            },
            "metrics": {metric: float(value), "runtime_ms_p50": 10.0},
        })
    return {
        "schema": "aegis.recorded-campaign.v1",
        "status": "RECORDED",
        "reports": reports,
    }


def test_paired_block_bootstrap_detects_consistent_benefit():
    baseline = _campaign([0.5, 0.6, 0.55])
    candidate = _campaign([0.7, 0.8, 0.75])
    result = compare_campaigns(
        baseline, candidate, metrics=("average_jaccard",), bootstrap_samples=500
    )
    comparison = result["comparisons"]["average_jaccard"]
    assert comparison["paired_delta"] == pytest.approx(0.2)
    assert comparison["independent_block_count"] == 3
    assert comparison["statistically_evaluable"]
    assert comparison["ci_entirely_beneficial"]
    assert result["disposition"] == "PAIRED_COMPARISON_COMPLETE"


def test_single_block_is_not_statistically_evaluable():
    baseline = _campaign([0.5, 0.6], blocks=("same", "same"))
    candidate = _campaign([0.7, 0.8], blocks=("same", "same"))
    result = compare_campaigns(
        baseline, candidate, metrics=("average_jaccard",), bootstrap_samples=100
    )
    comparison = result["comparisons"]["average_jaccard"]
    assert not comparison["statistically_evaluable"]
    assert not comparison["ci_entirely_beneficial"]


def test_pairing_rejects_dataset_hash_mismatch():
    baseline = _campaign([0.5, 0.6, 0.55])
    candidate = _campaign([0.7, 0.8, 0.75])
    candidate["reports"][0]["dataset"]["sha256"] = "b" * 64
    with pytest.raises(ValueError, match="mismatched sha256"):
        compare_campaigns(baseline, candidate, metrics=("average_jaccard",), bootstrap_samples=100)


def test_holdout_filter_and_sparse_only_metric_selection():
    baseline = _campaign([0.5, 0.6, 0.55], role="validation")
    candidate = _campaign([0.7, 0.8, 0.75], role="validation")
    with pytest.raises(ValueError, match="identical nonempty"):
        compare_campaigns(
            baseline,
            candidate,
            metrics=("average_jaccard",),
            holdout_only=True,
            bootstrap_samples=100,
        )
    result = compare_campaigns(baseline, candidate, bootstrap_samples=100)
    assert "average_jaccard" in result["comparisons"]
    assert "runtime_ms_p50" in result["comparisons"]
    assert "position_rmse_m" not in result["comparisons"]


def test_dry_run_comparison_cannot_be_mislabeled_as_acceptance(tmp_path):
    path = create_dry_run_package(tmp_path)
    campaign = run_campaign(path)
    result = compare_campaigns(
        campaign, campaign, metrics=("average_jaccard",), bootstrap_samples=100
    )
    assert result["disposition"] == "DRY_RUN_ONLY"
    assert "NOT_AUTOMATICALLY_PASSED" in result["acceptance"]


def test_recorded_package_has_no_pickle_or_production_imports():
    source = (Path(__file__).parents[1] / "prototypes" / "sparse_lidar_replay" / "recorded.py").read_text(encoding="utf-8")
    assert "allow_pickle=True" not in source
    assert "import pickle" not in source
    forbidden = ("from sensors", "from guidance", "from integration", "from comms")
    assert not any(token in source for token in forbidden)
    import_lines = [line.strip() for line in source.splitlines() if line.strip().startswith(("import ", "from "))]
    assert not any("cowtracker" in line or "facebookresearch" in line for line in import_lines)


def test_recorded_scalar_and_vectorized_backends_have_accuracy_parity(tmp_path):
    path = create_dry_run_package(tmp_path)
    scalar = run_campaign(path, matching_backend="scalar")
    vectorized = run_campaign(path, matching_backend="vectorized")
    assert scalar["matching_backend"] == "scalar"
    assert vectorized["matching_backend"] == "vectorized"
    for metric in (
        "average_jaccard",
        "average_pts_within_thresh",
        "occlusion_accuracy",
        "position_rmse_px",
        "position_p95_px",
        "visible_fraction",
        "nonfinite_output_count",
    ):
        assert scalar["reports"][0]["metrics"][metric] == pytest.approx(
            vectorized["reports"][0]["metrics"][metric], abs=1e-10
        )
