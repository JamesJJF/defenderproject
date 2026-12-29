"""Offline DEM, GEM-15 metadata, and zarrscape export regressions."""

import json
from pathlib import Path

import numpy as np
import pytest

from prototypes.dem_evidence import (
    TerrainGrid,
    analyze_terrain,
    build_placeholder_report,
    compare_terrain,
    export_zarrscape,
    load_geotiff,
)


def test_placeholder_report_is_explicitly_synthetic():
    report = build_placeholder_report()
    assert report["schema"] == "aegis.dem-terrain-evidence.v1"
    assert report["source"]["evidence_status"] == "design-placeholder"
    assert report["comparison"]["compared_cells"] == 1024
    assert report["comparison"]["missed_obstacles"] == 0
    assert report["comparison"]["false_obstacles"] == 34
    assert report["controller_changes_authorized"] is False
    assert report["hardware_actuation_authorized"] is False
    json.dumps(report, allow_nan=False)


def test_identical_terrain_has_zero_error():
    transform = (10.0, 0.0, 500000.0, 0.0, -10.0, 5000000.0)
    grid = TerrainGrid(32617, transform, np.ones((3, 3)) * 200.0)
    result = compare_terrain(grid, grid)
    assert result["ground_bias_m"] == 0.0
    assert result["ground_rmse_m"] == 0.0
    assert result["ground_max_abs_error_m"] == 0.0
    assert result["missed_obstacles"] == 0
    assert result["false_obstacles"] == 0


def test_obstacle_false_positive_and_missed_detection_are_counted():
    transform = (10.0, 0.0, 500000.0, 0.0, -10.0, 5000000.0)
    reference = TerrainGrid(32617, transform, np.ones((3, 3)) * 100.0)
    candidate_values = np.ones((3, 3)) * 100.0
    candidate_values[1, 1] = 110.0
    candidate = TerrainGrid(32617, transform, candidate_values)
    result = compare_terrain(reference, candidate)
    assert result["false_obstacles"] == 1
    assert result["missed_obstacles"] == 0
    reverse = compare_terrain(candidate, reference)
    assert reverse["missed_obstacles"] == 1


def test_invalid_grid_and_misalignment_fail_closed():
    with pytest.raises(ValueError):
        TerrainGrid(32617, (1.0, 0.0, 0.0, 0.0, 0.0, 0.0), np.ones((2, 2)))
    with pytest.raises(ValueError):
        TerrainGrid(32617, (10.0, 0.0, 0.0, 0.0, -10.0, 0.0), np.full((2, 2), np.nan))
    first = TerrainGrid(32617, (10.0, 0.0, 0.0, 0.0, -10.0, 0.0), np.ones((2, 2)))
    second = TerrainGrid(32617, (20.0, 0.0, 0.0, 0.0, -20.0, 0.0), np.ones((2, 2)))
    with pytest.raises(ValueError, match="identical"):
        compare_terrain(first, second)


def test_real_zarrscape_export_and_validation(tmp_path):
    pytest.importorskip("zarrscape")
    from zarrscape import Store
    store_path = tmp_path / "blue.zarr"
    report = build_placeholder_report(store_path)
    assert report["zarrscape"]["valid"] is True
    assert report["zarrscape"]["problems"] == []
    store = Store.open(store_path)
    keys = {layer["key"] for layer in store.layers}
    assert {"surface", "obstacle_height", "slope", "uncertainty"} <= keys
    assert store.validate() == []


def test_geotiff_metadata_and_source_hash(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    path = tmp_path / "dem.tif"
    transform = from_origin(500000, 5000000, 10, 10)
    with rasterio.open(
        path, "w", driver="GTiff", height=3, width=3, count=2,
        dtype="float32", crs="EPSG:32617", transform=transform,
    ) as dataset:
        dataset.write(np.ones((3, 3), dtype="float32") * 200.0, 1)
        dataset.write(np.ones((3, 3), dtype="float32") * 0.5, 2)
    source = {
        "dataset": "test",
        "attribution": "test attribution",
        "vertical_datum": "EGM2008",
        "evidence_status": "measured",
    }
    grid = load_geotiff(path, source=source)
    assert grid.crs_epsg == 32617
    assert grid.source["sha256"]
    assert grid.uncertainty_m[0, 0] == 0.5
    with pytest.raises(ValueError, match="source must include"):
        load_geotiff(path, source={})


def test_prototype_has_no_production_terrain_imports():
    source = (
        Path(__file__).parents[1] / "prototypes" / "dem_evidence" / "terrain.py"
    ).read_text(encoding="utf-8")
    forbidden = ("from sim", "from guidance", "from comms", "from integration")
    assert not any(line.startswith(forbidden) for line in source.splitlines())
