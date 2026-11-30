# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased] - 2.0.0

### Added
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
  plants (`solar_farm_filter`), OSM car parks from the Geofabrik regional
  extract (`parking_check`, keeps solar carports).
- Tests (`tests/`, no network or GPU).

### Changed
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
