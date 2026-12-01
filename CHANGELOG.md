# Changelog

All notable changes to this project will be documented in this file.

## [2.0.1] - 2026-12-01

### Added
- Output column `is_carport`: on a car park and not on a building (the rule
  of the carport merge); empty when the car parks are unknown.

### Changed
- Output column `dsm_status` renamed `lidar_status` (it is the status of the
  LiDAR pass; the Correl pass has its own `correl_status`).

## [2.0.0] - not released separately (included in 2.0.1)

### Added
- `run.sh`: `STEPS=3` runs the characterization + post-processing only, from
  the arrays already in `OUTPUT_DIR` (no image download, CPU is enough).
- Training scaffold for candidate segmentation backbones on BDAPPV, under 
  `training/` (refs #11, contributed by @ojask3150).
- Merge of the polygons cut by a tile border, before `arrays_{dpt}_{year}.geojson`.
- Characterization chain: LiDAR HD (with split into roof planes), then IGN
  MNS Correl on the original polygon for the polygons without a LiDAR
  estimate, then imputation (`dpt_size_median` tilt, bounding-box azimuth).
  Service errors are queried again before falling back.
- Traceability columns: `polygon_id`, `part`, `n_parts`, `tilt_method`,
  `azimuth_method`, `correl_status`, `on_parking`, `in_solar_farm`.
- Post-processing checks: BD TOPO ground-mounted / agrivoltaic and floating PV
  plants (`solar_farm_filter`), car parks from OSM (Geofabrik regional
  extract) and BD TOPO (`parking_check`, keeps solar carports).
- Rules for the split polygons (`split_rules`, `scripts/src/splits.py`): two
  opposite or two flat planes stay split; two planes of the same orientation
  are merged back; other pairs and 3+ planes are merged back and flagged
  `review`. Polygons at the plane cap (mostly ground-mounted plants) are
  merged back and dropped, unless on a BD TOPO building, on an OSM car park
  or in a BD TOPO rooftop PV plant: then kept and flagged `review`
  (`max_split_filter`). New column `review`.
- Carports merged into one row per car park (`carport_merge`,
  `scripts/src/carports.py`): MultiPolygon of the detected polygons, summed
  surface, area-weighted median tilt and circular mean azimuth.
- Tests (`tests/`, no network or GPU).

### Changed
- kWp = 0.1319 x surface by default (`capacity_method: linear`, `kwp_per_m2`
  in config.yml: slope through the origin of kWp on surface over BDAPPV).
  pypvroof's `clustered` regression stays available with
  `capacity_method: clustered`. `ic_method` renamed `capacity_method`.
- pypvroof 0.3.0 (was 0.2.2): `characterize_roofs` is the only entry point,
  the clustered kWp goes through the vectorized `installed_capacity`
  (`MetadataExtraction` and the LUT are gone; same coefficients, same values);
  `bbox_azimuth` is imported from `pypvroof.heuristics` (local copy removed).
- kWp window `]1.0, +inf[` (was `]1.7, 36.1[`), applied to each roof plane.
- `building_filter: drop` by default: an installation is kept when it lies on
  a BD TOPO building or on an OSM car park.
- The GeoJSON output carries the same columns as the CSV.
- Output data licensed under ODbL (OpenStreetMap is now a source).

## [1.0] - 2026-06-17

First tagged stable release — pipeline validated end-to-end.

### Added
- Asynchronous tile decode/prefetch: a background process pool now decodes
  JP2 tiles while the GPU runs classification, instead of loading tiles
  sequentially before each batch. Closes #2.
- `decode_workers` / `decode_stagger_s` config options to tune the decode
  pool size and stagger initial submissions (avoids lockstep bursty waits).

### Changed
- Cleared the leftover single-tile test filter in `config.yml`'s default
  `tiles_list`.
