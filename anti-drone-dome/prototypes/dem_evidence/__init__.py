"""Offline DEM, zarrscape, and terrain-evidence prototype."""

from .terrain import TerrainGrid, analyze_terrain, build_placeholder_report, compare_terrain, export_zarrscape, load_geotiff

__all__ = [
    "TerrainGrid", "analyze_terrain", "build_placeholder_report",
    "compare_terrain", "export_zarrscape", "load_geotiff",
]
