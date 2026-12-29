# DEM and zarrscape terrain-evidence acceptance matrix

## Boundary and current evidence

The offline prototype exports terrain, surface, obstacle height, slope, and
uncertainty to zarrscape without production terrain, mission, guidance,
transport, offboard, arming, actuation, or flight-authorization imports.

**Measured BLUE DEM evidence does not exist in this checkout.** The configured
Southern Ontario location remains an unapproved placeholder. No live DEM was
fetched and no site-approval claim is made.

The actual export test used a clearly labeled synthetic 32 × 32 tile:

| Result | Value |
|---|---:|
| Compared cells | 1,024 |
| Missed obstacles | 0 |
| Raised synthetic cells counted as false obstacles | 34 |
| zarrscape validation problems | 0 |
| CRS / cell size | EPSG:32617 / 10 m |
| Layers | base, surface, obstacle height, slope, uncertainty |

The 34 cells are intentional fixture geometry, not a terrain-model failure. The
zarr export and validation are real; BLUE terrain accuracy is not claimed.

## 1. Real GEM-15 input contract

Use the official experimental dataset and retain its attribution:
<https://developers.google.com/earth-engine/datasets/catalog/projects_climate-and-sustainability_assets_gem-15_v1_1>.

Required per raster and report:

- exact source file and SHA-256, dataset version, license, and attribution
  ("This dataset was created by Google");
- `evidence_status`: `measured` only after supplying an actual raster;
- CRS, affine transform, shape, cell size, and local-ENU registration;
- EGM2008 vertical datum (EPSG:3855) and local UTM zone;
- `dtm` for ground, `dsm` for surface, `dsm - dtm` for above-ground height,
  `dsm_std` for uncertainty, and percentile bands where useful;
- no-data masks, water/snow/ice/low-texture flags, acquisition dates/seams,
  coverage exclusions, and source metadata;
- local GNSS/LiDAR control for absolute vertical registration and bias removal.

Do not treat GEDI as an independent holdout or use GEM-15 to certify terrain.
Higher resolution does not remove stereo, canopy, water, or temporal errors.

## 2. Acceptance matrix

These are proposed initial gates, not existing results. Stricter BLUE profile
limits take precedence.

| ID | Exact test | Pass/fail threshold |
|---|---|---|
| D-01 | Verify source, CRS, transform, shape, vertical datum, and attribution. | Exact identity; no hidden reprojection or datum conversion used to improve results. |
| D-02 | Register DEM against local GNSS/LiDAR control. | Local bias is measured and removed; absolute vertical claims are blocked without control. |
| D-03 | Compare aligned ground and obstacle values. | No accuracy regression > 5% versus incumbent DEM; every comparison includes signed bias, MAE, RMSE, p95/max, and sample count. |
| D-04 | Count missed and false obstacles with declared threshold. | No increase > 5% in missed or false obstacles; threshold and cell counts are explicit. |
| D-05 | Check no-data, water, snow/ice, low-texture, and coverage masks. | No fabricated elevations; every mask is preserved and every missing cell is counted. |
| D-06 | Evaluate slope and above-ground structure. | No unexplained slope/outlier regression > 5%; `dsm_std` and percentile evidence are retained. |
| D-07 | Export and validate zarrscape store. | Zero validation problems; correct layer identities, units, grid, and source hash. |
| D-08 | Inspect viewer traffic and sustained offline use. | Only in-view tiles are requested; no whole-site download is required; memory growth < 2%/h and no unbounded request queue. |
| D-09 | Replay mission scenarios against incumbent DEM. | No mission-outcome, AGL, clearance, or track-continuity regression > 5%; controller remains unchanged. |
| D-10 | Review evidence completeness. | Every gate has observed values and a disposition; missing input is `BLOCKED`, never a pass. |

## 3. `aegis.dem-terrain-evidence.v1` fields

Reports include `schema`, `source`, `site`, `comparison`, `zarrscape`,
`controller_changes_authorized`, `production_integration`,
`hardware_actuation_authorized`, and `interpretation`.

`comparison` contains compared cells, ground bias/MAE/RMSE/p95/max, slope p95,
obstacle p95, missed obstacles, and false obstacles. `zarrscape` contains the
store path, validation problems, and validity flag. A missing source, local
registration, or required metric blocks acceptance.

## 4. Reproduce the placeholder check

Use an isolated offline environment with zarrscape installed:

```bash
python -m pytest -q tests/test_dem_evidence.py
python -m prototypes.dem_evidence.benchmark \
  --store /tmp/blue.zarr --output /tmp/blue-terrain-report.json
zarrscape validate /tmp/blue.zarr
```

The test does not authorize a live site, hardware actuation, a production DEM
migration, or a controller change.
