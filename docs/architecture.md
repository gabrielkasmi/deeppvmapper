# Architecture — code map

Role of each file and module in the repository. For the pipeline flow, see
[Pipeline steps](pipeline.md). For country-specific configuration, see
[Adding a country](countries/adding-a-country.md).

## Entry points

| File | Role |
|---|---|
| `main.py` | Pipeline entry point. Runs classification → segmentation → aggregation for one zone. Args: `--zone` (or `--dpt`), `--year`, `--config`, `--max-tiles`, `--clean`, `--profile`. |
| `run.py` | Multi-zone orchestrator. Downloads imagery, runs `main.py` per zone, handles cleanup and resume. The only orchestrator (the historical `run.sh` is removed). Configured via environment variables (`ZONES`, `REGION`, `BBOX`...). |
| `download_images.py` | Downloads imagery tiles for one zone without running the pipeline. Uses the region profile's `imagery.download` spec. |

## Pipeline stages (`scripts/pipeline_components/`)

| File | Role |
|---|---|
| `preprocessing.py` | Tile list management, resume state (`TilesTracker`), batch resolution (`PreProcessing`). Builds and caches the tile index. |
| `detection.py` | Tile decoding (GPU: nvJPEG2000, CPU: OpenJPEG) + InceptionV3 classification. Saves positive patches to `temp/segmentation/`. |
| `segmentation.py` | DeepLabV3 segmentation of positive patches. Masks → polygons → merged arrays. Clips to zone boundary. Exports `arrays_{tag}.geojson`. |
| `characterization.py` | **Characterization chain**: primary surface model (LiDAR/LOD2) → fallback (Correl) → imputation. Computes tilt, azimuth, surface, kWp. Handles roof-plane splitting. `Characterizer` class + `measure()` / `combine()` functions. |
| `postprocessing.py` | **Post-processing filters**: kWp window, solar farm check, building/car park check, max-split filter, carport merge. `PostProcessor` class. |
| `export.py` | **Output writing**: `characteristics_{tag}.csv` + `arrays_characteristics_{tag}.geojson`. Defines the output column schema (`COLUMNS`). |
| `aggregation.py` | Thin orchestrator. Chains `initialize()` → `Characterizer.characterize()` → `PostProcessor.postprocess()` → `export()`. |

## Core modules (`scripts/src/`)

| File | Role |
|---|---|
| `region.py` | Loads region profiles (`regions/{name}.yml`). Exposes `Region` object: `crs`, `layers()`, `dsm_primary`, `zone_geometry()`, `normalize_zone()`. Sets `sources.REGIONS_DIR` for custom module loading. |
| `layers.py` | Reference vector layer abstraction. `VectorLayer` base class with kinds: `wfs`, `arcgis`, `osm`, `download`, `catastro-atom`. Contract: `fetch(bbox) → [(geometry, {id, date})]`. |
| `imagery.py` | Tile index abstraction (`TileIndex`): `ign-dalles`, `raster-folder`. Raster reading (`read_tile`, `raster_header`). CRS and band checking. |
| `buildings.py` | Overlap checks between detection polygons and reference layers. `flag_role()` combines multiple sources with OR. Caching per tile. |
| `osm.py` | OpenStreetMap extract handling. Downloads Geofabrik extracts, extracts tag-filtered geometries in one pass, caches per zone. |
| `net.py` | Unified HTTP client. Retries with backoff, HTTP Range resume, download-once cache (`cached()`). Used by all download code. |
| `fallback.py` | Tilt/azimuth imputation. `fill_tilt()` (department × size-class median), `fill_azimuth()` (bbox normal). |
| `splits.py` | Rules for polygons split into roof planes. Categories: `opposite`, `flat`, `same`, `other`, `multi`, `max`. Decides keep/merge/review. |
| `carports.py` | Solar carport merging. Groups installations per car park, merges into MultiPolygon rows. |
| `data_handlers.py` | Polygon merging within and across tiles. GeoJSON export helpers. |
| `tiles_processing.py` | Tile-level geometry: mask → polygon coordinates, polygon → tile assignment (STRtree), GeoTIFF patch writing. |
| `models.py` | Model weight loading (Hugging Face Hub or local files). |
| `dataset.py` | Patch datasets for classification/segmentation (in-memory tile, GeoTIFF folder). |
| `runtime.py` | Device detection (cuda/mps/cpu), CPU quota detection, thread pool configuration. |
| `timing.py` | Per-stage timing collection (`TIMINGS`), written with `--profile`. |

## Imagery sources (`scripts/src/sources/`)

Generic download mechanisms. Country-specific sources live in `regions/{name}/source.py`.

| File | Role |
|---|---|
| `__init__.py` | Dispatcher. Routes `imagery.download.kind` to the right module. Supports `kind: custom` (loads `regions/{module}`). |
| `fetch.py` | Shared fetch loop. `fetch_all(tiles, zone, workers)` downloads tiles concurrently, handles resume, reprojection, Deflate compression. `Tile` dataclass. |
| `zone.py` | `Zone` dataclass: code, year, geometry, CRS, output dir. Grid cell computation, zone intersection, year selection (`newest()`). |
| `files.py` | `kind: files` — one downloadable file per tile. Catalogs: `grid` (URL template), `listing` (folder listing + regex), `index` (vector layer with links), `stac` (STAC API). |
| `service.py` | `kind: service` — OGC service cut into a grid. Protocols: `wms` (GetMap), `wcs` (GetCoverage). |
| `zips.py` | `kind: zip-index` — tiles inside large zips. HTTP range requests or whole-download. Tile index or extent-based selection. |

## Region profiles (`regions/`)

| Element | Role |
|---|---|
| `{name}.yml` | Country profile. Sections: `crs`, `zone`, `imagery` (gsd, tile_index, bands, download), `dsm` (primary, fallback, date_column, default_tilt), `osm` (extract), `layers` (buildings, parkings, solar_farms, rooftop_plants). |
| `{name}/source.py` | Custom imagery source module. Used when the country's access pattern fits no generic kind. Implements `tiles(spec, zone)` or `download(zone, year, output_dir, spec)`. Loaded via `kind: custom` + `module: {name}/source.py`. |

Existing custom modules: `fr/source.py` (BD ORTHO 7z archives), `ee/source.py` (Estonian per-sheet listing), `be-vlg/source.py` (Flanders order API).

## External dependency: pypvroof

[pypvroof](https://github.com/gabrielkasmi/pypvroof) is a separate package handling **all characterization**:

- Surface model services (raster DSM: `fr-lidar`, `fr-correl`, `de-nw`, `pl`...; vector 3D: `ee-lod2`)
- Theil-Sen tilt/azimuth estimation on raster patches
- Roof-plane splitting
- Installed capacity estimation (linear / clustered regression)
- bbox azimuth heuristic

DeepPVMapper calls `pypvroof.characterize_roofs(polygons, service=name)` and processes the returned rows. The region profile's `dsm.primary` / `dsm.fallback` are pypvroof service names.

## Configuration precedence

Settings are resolved in three levels (highest priority first):

1. **`config.yml`** — run-specific settings (region selection, model weights, hardware, thresholds, paths)
2. **Region profile** (`regions/{name}.yml`) — country defaults (CRS, imagery source, DSM services, reference layers)
3. **Built-in defaults** — hardcoded fallbacks in the code

See [Configuration](configuration.md) for the full reference.
