"""Offline DEM analysis and optional zarrscape export.

No production terrain, mission, guidance, or actuation code is imported. Real
raster evidence must be supplied by the operator; the included tile is synthetic.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SCHEMA = "aegis.dem-terrain-evidence.v1"


@dataclass(frozen=True)
class TerrainGrid:
    crs_epsg: int
    transform: tuple[float, float, float, float, float, float]
    values_m: np.ndarray
    uncertainty_m: np.ndarray | None = None
    source: dict | None = None

    def __post_init__(self):
        values = np.asarray(self.values_m, dtype=float)
        if values.ndim != 2 or min(values.shape) < 2:
            raise ValueError("terrain values must be a 2D array of at least 2x2")
        if not np.all(np.isfinite(values)):
            raise ValueError("terrain values must be finite before nodata masking")
        if not isinstance(self.crs_epsg, int) or self.crs_epsg <= 0:
            raise ValueError("crs_epsg must be a positive integer")
        if len(self.transform) != 6 or not all(math.isfinite(value) for value in self.transform):
            raise ValueError("transform must contain six finite GDAL/affine values")
        if self.transform[0] <= 0.0 or self.transform[4] >= 0.0:
            raise ValueError("transform must have positive x scale and negative y scale")
        if self.uncertainty_m is not None:
            uncertainty = np.asarray(self.uncertainty_m, dtype=float)
            if uncertainty.shape != values.shape or not np.all(np.isfinite(uncertainty)) or np.any(uncertainty < 0.0):
                raise ValueError("uncertainty must be finite and non-negative")
            object.__setattr__(self, "uncertainty_m", uncertainty)
        object.__setattr__(self, "values_m", values)

    @property
    def shape(self):
        return self.values_m.shape

    @property
    def grid(self):
        from zarrscape import Grid
        return Grid(self.crs_epsg, self.transform, self.shape)


def _percentile(values, percentile):
    values = np.asarray(values, dtype=float)
    return float(np.percentile(values, percentile)) if values.size else None


def analyze_terrain(ground, surface=None):
    """Return slope, above-ground height, and valid-cell counts."""
    dy = abs(ground.transform[4])
    dx = ground.transform[0]
    rows, cols = ground.shape
    row_gradient, col_gradient = np.gradient(ground.values_m, dy, dx)
    slope_deg = np.degrees(np.arctan(np.hypot(row_gradient, col_gradient)))
    obstacle = None if surface is None else surface.values_m - ground.values_m
    return {
        "slope_deg": slope_deg,
        "obstacle_height_m": obstacle,
        "ground_valid_cells": int(np.isfinite(ground.values_m).sum()),
        "surface_valid_cells": int(np.isfinite(obstacle).sum()) if obstacle is not None else None,
    }


def _masked_metric(first, second=None):
    predicate = first if second is None else first & second
    return int(predicate.sum())


def compare_terrain(reference, candidate, *, obstacle_threshold_m=3.0):
    """Compare two aligned terrain models without asserting registration."""
    if reference.shape != candidate.shape or reference.transform != candidate.transform:
        raise ValueError("terrain grids must have identical shape and transform")
    if not math.isfinite(obstacle_threshold_m) or obstacle_threshold_m <= 0.0:
        raise ValueError("obstacle_threshold_m must be finite and positive")
    ground_delta = candidate.values_m - reference.values_m
    candidate_obstacle = ground_delta
    obstacle_delta = candidate_obstacle
    finite_ground = np.isfinite(ground_delta)
    finite_obstacle = np.isfinite(obstacle_delta)
    slope_delta = analyze_terrain(candidate)["slope_deg"] - analyze_terrain(reference)["slope_deg"]
    finite_slope = np.isfinite(slope_delta)
    return {
        "compared_cells": int(finite_ground.sum()),
        "ground_bias_m": float(np.mean(ground_delta[finite_ground])) if finite_ground.any() else None,
        "ground_mae_m": float(np.mean(np.abs(ground_delta[finite_ground]))) if finite_ground.any() else None,
        "ground_rmse_m": float(np.sqrt(np.mean(ground_delta[finite_ground] ** 2))) if finite_ground.any() else None,
        "ground_p95_abs_error_m": _percentile(np.abs(ground_delta[finite_ground]), 95),
        "ground_max_abs_error_m": float(np.max(np.abs(ground_delta[finite_ground]))) if finite_ground.any() else None,
        "slope_p95_abs_delta_deg": _percentile(np.abs(slope_delta[finite_slope]), 95),
        "obstacle_p95_abs_delta_m": _percentile(np.abs(obstacle_delta[finite_obstacle]), 95),
        "missed_obstacles": _masked_metric(candidate_obstacle <= -obstacle_threshold_m),
        "false_obstacles": _masked_metric(candidate_obstacle >= obstacle_threshold_m),
    }


def load_geotiff(path, *, source):
    """Load one operator-supplied DEM band with explicit source provenance."""
    import rasterio
    path = Path(path)
    source = dict(source)
    required = ("dataset", "attribution", "vertical_datum", "evidence_status")
    if any(not source.get(key) for key in required):
        raise ValueError(f"source must include {', '.join(required)}")
    if source["evidence_status"] not in {"design-placeholder", "measured"}:
        raise ValueError("evidence_status must be design-placeholder or measured")
    source["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with rasterio.open(path) as dataset:
        if dataset.crs is None or dataset.crs.to_epsg() is None:
            raise ValueError("DEM CRS is missing")
        values = dataset.read(1, masked=True).filled(np.nan)
        uncertainty = dataset.read(2, masked=True).filled(np.nan) if dataset.count > 1 else None
        if uncertainty is not None and not np.all(np.isfinite(uncertainty)):
            raise ValueError("uncertainty band contains non-finite values")
        return TerrainGrid(
            dataset.crs.to_epsg(), tuple(dataset.transform)[:6], values,
            uncertainty_m=uncertainty, source=source,
        )


def export_zarrscape(ground, surface, output):
    """Export terrain, obstacle height, slope, and uncertainty for offline viewing."""
    from zarrscape import Store
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    store = Store.create(output, base=(ground.values_m, ground.grid), title="BLUE synthetic terrain evidence")
    if surface is not None:
        store.add_layer("surface", (surface.values_m, surface.grid), units="m")
        store.add_layer(
            "obstacle_height", (surface.values_m - ground.values_m, ground.grid),
            kind="difference", label="Surface minus ground", units="m",
        )
    store.add_layer("slope", (analyze_terrain(ground)["slope_deg"], ground.grid), units="deg")
    if ground.uncertainty_m is not None:
        store.add_layer("uncertainty", (ground.uncertainty_m, ground.grid), units="m")
    problems = store.validate()
    return {"store": str(output), "problems": problems, "valid": not problems}


def build_placeholder_report(output=None):
    """Build a deterministic synthetic BLUE tile and optional real zarr export."""
    rows, cols = np.mgrid[0:32, 0:32]
    ground_values = 180.0 + 0.8 * rows + 0.4 * cols + 8.0 * np.sin(rows / 5.0) * np.cos(cols / 7.0)
    surface_values = ground_values.copy()
    surface_values[12:17, 14:19] += 18.0
    surface_values[24:27, 5:8] += 9.0
    transform = (10.0, 0.0, 500000.0, 0.0, -10.0, 5000000.0)
    source = {
        "dataset": "BLUE synthetic placeholder",
        "attribution": "Synthetic project fixture; not measured BLUE terrain",
        "vertical_datum": "synthetic",
        "evidence_status": "design-placeholder",
    }
    ground = TerrainGrid(32617, transform, ground_values, uncertainty_m=np.full((32, 32), 0.75), source=source)
    surface = TerrainGrid(32617, transform, surface_values, source=source)
    report = {
        "schema": SCHEMA,
        "source": source,
        "site": "southern-ontario-placeholder",
        "comparison": compare_terrain(ground, surface),
        "controller_changes_authorized": False,
        "production_integration": False,
        "hardware_actuation_authorized": False,
        "interpretation": (
            "Synthetic zarrscape pipeline evidence only. No real BLUE DEM, GEM-15 "
            "registration, terrain-following, HITL, or flight acceptance is claimed."
        ),
    }
    if output is not None:
        report["zarrscape"] = export_zarrscape(ground, surface, output)
    return report


def write_report(report, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return output
