# Pipeline steps

`main.py --dpt 26 --year 2026` runs the steps below for one département.
Each step can be switched off (`run_classification`, `run_segmentation`,
`run_aggregation`). Intermediate files live in `temp_dir`; it is deleted when
the run succeeds and kept when it crashes, so that rerunning the same command
resumes.

```
BD ORTHO tiles ──► 1 Classification ──► positive patches (temp/segmentation/*.tif)
                   2 Segmentation    ──► arrays_{tag}.geojson
                   3 Characterization ─┐
                   4 Post-processing  ─┴► characteristics_{tag}.csv
                                          arrays_characteristics_{tag}.geojson
```

`tag` = `{dpt}_{year}` (e.g. `26_2026`); the year comes from `--year`, else
from the image folder name (`D026_2026`).

The configuration file `config.yml` centralizes all the pipeline parameters.

## 0. Tile list and resume state

`preprocessing.py`

| function | does |
|---|---|
| `TilesTracker` | lists the tiles of the département from `dalles.shp` (or `tiles_list`), marks the ones already in `raw_detection_results.json` as done |
| `TilesTracker.limit(n)` | keeps the first `n` tiles (`--max-tiles`) |
| `PreProcessing.run()` | `{tile_name: jp2_path}` of the next batch (`--count` tiles, default all) |
| `_build_tile_index()` | jp2 path of every tile, in one walk of the image tree (cached) |

Files: `temp/tiles_list_{dpt}.json`, `temp/tile_index_{dpt}.json`.

---

## 1. Classification

`detection.py` — finds the 299 × 299 px patches that contain panels.

**For each tile**

1. **Decode** the JP2 into a `(3, H, W)` uint8 array.
    - `gpu`: nvJPEG2000 via NVIDIA nvImageCodec, ~5 s per tile. The next tile is decoded in a background thread while the
current one is classified, so decoding can be hidden (see the [GPU requirements](running.md#hardware)). A tile whose GPU
decode fails is decoded by GDAL.
    - `cpu`: GDAL/OpenJPEG in a process pool (~6 min of CPU per tile), staggered starts.
2. **Cut** the tile into a grid of 299 × 299 patches (`_build_patch_meta`); edge patches are zero-padded. 299 px is the native input size of InceptionV3, i.e. about 60 × 60 m at 20 cm; the segmentation model takes the same patches.
3. **Classify** by batches on the GPU (InceptionV3, fp16, channels-last); batch `b+1` is sliced on the CPU while batch `b`
runs.
4. **Keep** the patches with p(panel) ≥ `cls_threshold` as georeferenced GeoTIFFs (`save_geotiff`).
5. **Record** the tile in `raw_detection_results.json` (after every tile: a crash loses one tile at most).


Parameters: [Configuration › Classification](configuration.md#classification).

Output: `temp/segmentation/*.tif`, `temp/raw_detection_results.json`.


## 2. Segmentation

`segmentation.py` — draws the panels on the positive patches and turns them into polygons.

1. **Segment** each positive patch (DeepLabV3, fp16); scores min-max normalized per batch, pixels ≥ `seg_threshold` → mask.
2. **Polygonize**: mask contours → Lambert 93 coordinates (`masks_to_coordinates`).
3. **Assign** each polygon to its IGN tile (`sort_polygons`, single lookup of the jp2 paths).
4. **Merge** the polygons of a tile that touch or overlap (rasterized on the tile grid, `aggregate_polygons`): one polygon = one contiguous panel area ("array").
5. **Merge across tiles** the polygons of neighbouring tiles that touch (within 0.3 m) at a tile edge (`data_handlers.merge_across_tiles`); the merged polygon goes to the tile holding most of its area. About 0.1 % of the installations straddle a tile edge.
6. **Export** `arrays_{tag}.geojson` (WGS84); the patches are deleted.

Parameters: [Configuration › Segmentation](configuration.md#segmentation).

Output: `arrays_{tag}.geojson`, `temp/raw_segmentation_results.json`.


## 3. Characterization

`aggregation.py::characterize` — a tilt, an azimuth, a surface and a kWp for every polygon. Each step only handles the polygons the previous one left without an estimate.

1. **Load** `arrays_{tag}.geojson` in Lambert 93, repair invalid geometries (`_polygonal`); the feature index becomes `polygon_id`.
2. **LiDAR HD** (`pypvroof.bulk.characterize_roofs`): the MNS under the polygon (eroded by 0.5 m) is fitted with a Theil-Sen plane estimator.
    - one plane → `tilt`, `azimuth` (0 = north, clockwise), status `ok`; tilt < 5° → `flat`, azimuth empty (undefined);
    - several planes with `enable_split` → the polygon is **split**, one row per plane; a plane without a value → `too_few_points`;
    - **split rules** (`splits.resolve`): keep the split or merge the planes back ([details](postprocessing.md#split-rules));
    - no estimate → `too_few_points`, `fit_failed`, `multimodal`, `no_coverage`; `service_error` is queried again (`dsm_retries`).
    - tilt above `max_lidar_tilt` (60°) → `too_steep`, not kept (facades, fitting artefacts).
3. **MNS Correl** (`dsm_fallback_service`): the polygons with no LiDAR estimate and ≥ `fallback_min_area` m², on the original polygon, without split, same 5° threshold (`correl_status`); a tilt above `max_lidar_tilt` is not kept.
4. **Imputation** of what is left: tilt = département × size-class median of the LiDAR tilts, azimuth = bounding box (`fallback.py`; the bbox azimuth itself is `pypvroof.heuristics.bbox_azimuth`).
5. **Surface** = projected area / cos(tilt); 
6. **kWp** = `kwp_per_m2` × surface (`capacity_method: linear`, 0.1319 kWp/m²: slope through the origin of the capacity on the surface over BDAPPV).


Parameters: [Configuration › Characterization](configuration.md#characterization).


## 4. Post-processing

`aggregation.py::postprocess` — on the characterized rows (one per roof plane).

1. **kWp window**: rows with kWp ≤ `kwp_min` (1.0) are dropped; no upper bound by default.
2. **Solar farms** (`buildings.flag_in_solar_farm`): rows in a BD TOPO ground-mounted / agrivoltaic or floating PV plant are dropped (`in_solar_farm`); rooftop plants are kept.
3. **Building check** (`buildings.flag_on_building`, `buildings.flag_on_parking`, `osm.parkings`): a row is kept when it lies on a BD TOPO building (`on_building`) **or** on a car park, OSM or BD TOPO (`on_parking`); a row whose check failed is kept. Polygons at the plane cap are checked against the BD TOPO rooftop plants (`buildings.flag_in_rooftop_plant`).
4. **Carports** (`carports.merge`): the rows on a car park and off buildings (`is_carport`) are merged into one MultiPolygon row per car park.

Then `export` adds `is_carport`, removes the working columns (`split_category`) and writes `characteristics_{tag}.csv` and `arrays_characteristics_{tag}.geojson`, with the same columns. 


Details: [Characterization and post-processing](postprocessing.md).
Parameters: [Configuration › Post-processing](configuration.md#post-processing).
