# Pipeline steps

`main.py --zone <zone> --year <year>` runs the steps below for one zone
(department, NUTS-3 region, bbox...). Each step can be switched off
(`run_classification`, `run_segmentation`, `run_aggregation`). Intermediate
files live in `temp_dir`; it is deleted when the run succeeds and kept when
it crashes, so that rerunning the same command resumes.

```
orthophoto tiles ──► 1 Classification ──► positive patches (temp/segmentation/*.tif)
                     2 Segmentation    ──► arrays_{tag}.geojson
                     3 Characterization ─┐
                     4 Post-processing  ─┴► characteristics_{tag}.csv
                                            arrays_characteristics_{tag}.geojson
```

`tag` = `{zone}_{year}` (e.g. `13_2026`, `CH013_2023`); the year comes from
`--year`, else from the image folder name.

The configuration file `config.yml` centralizes all the pipeline parameters.
Country-specific settings come from the region profile (`regions/{name}.yml`).

## 0. Tile list and resume state

`preprocessing.py`

| function | does |
|---|---|
| `TilesTracker` | lists the tiles of the zone from the tile index (`imagery.py`), marks the ones already in `raw_detection_results.json` as done |
| `TilesTracker.limit(n)` | keeps the first `n` tiles (`--max-tiles`) |
| `PreProcessing.run()` | `{tile_name: raster_path}` of the next batch (`--count` tiles, default all) |
| `imagery.make_index()` | builds the tile index (path, footprint, grid per tile), cached as JSON |

Files: `temp/tiles_list_{zone}.json`, `temp/tiles_index_{zone}.json`.

---

## 1. Classification

`detection.py` — finds the 299 × 299 px patches that contain panels.

**For each tile**

1. **Decode** the tile into a `(3, H, W)` uint8 array (`imagery.read_tile`).
    - `gpu`: nvJPEG2000 via NVIDIA nvImageCodec (JP2 tiles only), a few seconds per tile. The next tile is decoded in a background thread while the current one is classified. A tile whose GPU decode fails is decoded by GDAL.
    - `cpu`: GDAL/OpenJPEG in a process pool, staggered starts.
2. **Cut** the tile into a grid of 299 × 299 patches; edge patches are zero-padded. 299 px is the native input size of InceptionV3.
3. **Classify** by batches on the GPU (InceptionV3, fp16, channels-last).
4. **Keep** the patches with p(panel) ≥ `cls_threshold` as georeferenced GeoTIFFs.
5. **Record** the tile in `raw_detection_results.json` (after every tile: a crash loses one tile at most).

Parameters: [Configuration › Classification](configuration.md#classification).

Output: `temp/segmentation/*.tif`, `temp/raw_detection_results.json`.

---

## 2. Segmentation

`segmentation.py` — draws the panels on the positive patches and turns them into polygons.

1. **Segment** each positive patch (DeepLabV3, fp16); pixels ≥ `seg_threshold` → mask.
2. **Polygonize**: mask contours → working CRS coordinates (`tiles_processing.masks_to_coordinates`).
3. **Assign** each polygon to its parent tile (`tiles_processing.sort_polygons`, STRtree lookup).
4. **Merge** the polygons of a tile that touch or overlap (rasterized on the tile grid, `data_handlers.aggregate_polygons`): one polygon = one contiguous panel area ("array").
5. **Merge across tiles** the polygons of neighbouring tiles that touch at a tile edge (`data_handlers.merge_across_tiles`).
6. **Clip to zone**: polygons whose representative point falls outside the zone polygon are dropped (no-op when the region has no zone polygons).
7. **Export** `arrays_{tag}.geojson` (WGS84); the patches are deleted.

Parameters: [Configuration › Segmentation](configuration.md#segmentation).

Output: `arrays_{tag}.geojson`, `temp/raw_segmentation_results.json`.

---

## 3. Characterization

`characterization.py::Characterizer.characterize` — a tilt, an azimuth, a surface and a kWp for every polygon. Each step only handles the polygons the previous one left without an estimate.

1. **Load** `arrays_{tag}.geojson` in the working CRS, repair invalid geometries; the feature index becomes `polygon_id`.
2. **Primary surface model** (`pypvroof.characterize_roofs`, service from `dsm.primary`):
   - Raster DSM (LiDAR): the surface under the polygon is fitted with a Theil-Sen plane estimator. One plane → `tilt`, `azimuth` (0 = north, clockwise), status `ok`; tilt < 5° → `flat`, azimuth empty. Several planes with `enable_split` → the polygon is **split**, one row per plane.
   - Vector 3D (LOD2): roof faces are extracted from 3D building models, tilt/azimuth computed from face normals.
   - **Split rules** (`splits.resolve`): keep the split or merge the planes back ([details](postprocessing.md#split-rules)).
   - Tilt above `max_lidar_tilt` → `too_steep`, not kept.
3. **Fallback surface model** (`dsm.fallback`): polygons with no primary estimate and ≥ `fallback_min_area` m², on the original polygon, without split.
4. **Imputation** of what is left: tilt = zone × size-class median, azimuth = bounding box (`fallback.py`). Region `default_tilt` if set.
5. **Surface** = projected area / cos(tilt).
6. **kWp** = `kwp_per_m2` × surface (`capacity_method: linear`) or pypvroof's clustered regression.

Parameters: [Configuration › Characterization](configuration.md#characterization).

---

## 4. Post-processing

`postprocessing.py::PostProcessor.postprocess` — on the characterized rows (one per roof plane).

1. **kWp window**: rows with kWp ≤ `kwp_min` are dropped; `kwp_max` sets an upper bound when set.
2. **Solar farms** (`buildings.flag_role` on `solar_farms` layers): rows in a ground-mounted / floating PV plant are dropped or flagged (`in_solar_farm`).
3. **Building check** (`buildings.flag_role` on `buildings` and `parkings` layers): a row is kept when it lies on a building (`on_building`) **or** on a car park (`on_parking`); a row whose check failed is kept. Rows on buildings newer than the surface model are recharacterized (`lidar_status: updated`). Polygons at the plane cap are checked against rooftop plant layers.
4. **Carports** (`carports.merge`): the rows on a car park and off buildings (`is_carport`) are merged into one MultiPolygon row per car park.

Then `export.py::export` adds `is_carport`, removes working columns, and writes `characteristics_{tag}.csv` and `arrays_characteristics_{tag}.geojson` with the same columns.

Details: [Characterization and post-processing](postprocessing.md).
Parameters: [Configuration › Post-processing](configuration.md#post-processing).
