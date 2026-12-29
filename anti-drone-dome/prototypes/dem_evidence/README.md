# Offline DEM and zarrscape evidence prototype

This module analyzes aligned terrain grids and exports optional zarrscape stores. It has no production terrain, mission, guidance, transport, offboard, arming, actuation, or flight-authorization imports.

## Run

```bash
python -m pytest -q tests/test_dem_evidence.py
python -m prototypes.dem_evidence.benchmark \
  --store /tmp/blue.zarr --output /tmp/blue-terrain-report.json
zarrscape validate /tmp/blue.zarr
```

`aegis.dem-terrain-evidence.v1` includes source/evidence status, signed ground and obstacle deltas, slope statistics, false/missed obstacle counts, and no-controller boundary. Real rasters require dataset, attribution, vertical datum, evidence status, and source hash. `load_geotiff` uses band 1 for values and optional band 2 for uncertainty.

The included 32 × 32 tile is **synthetic**, not measured BLUE terrain. It is a real zarrscape export used to validate the offline pipeline. `zarrscape` is an optional offline dependency and is not added to the production runtime.

See the [GEM-15 and zarrscape acceptance matrix](../../documentation/validation/dem-terrain-evidence.md).
