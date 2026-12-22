# Outputs

Written to `outputs_dir`, with `tag` = `{zone}_{year}` (e.g. `13_2026`,
`CH013_2023`).

| file | content | CRS |
|---|---|---|
| `arrays_{tag}.geojson` | every polygon after segmentation (merged across patches and tiles), before characterization and filtering | WGS84 |
| `characteristics_{tag}.csv` | one row per installation (columns below) | lat / lon WGS84 |
| `arrays_characteristics_{tag}.geojson` | the same rows with their polygons, **same columns** | WGS84 |
| `timings_{tag}.json` | per-stage and per-tile timings, only with `--profile` | |

## One row = one installation

A continuous set of modules on **one roof plane**. Several installations on
the same roof are separate rows; a polygon covering several roof planes
becomes one row per plane (`polygon_id` shared, `part` / `n_parts`), unless
the split rules merge it back (one row, `n_parts` = 1). Exception: the
**solar carports** of a car park are one row, with a MultiPolygon of the
detected canopy rows (`n_parts` = number of rows merged). Rows of
the same building are not merged: the link to the building (RNB) and the
commune are attached downstream by a spatial join. Deduplication across
départements is also left downstream.

**Carports**: `is_carport` True, merged or alone on their car park. See
[Carports](postprocessing.md#7-carports).

## Columns

| column | unit | meaning |
|---|---|---|
| `installation_id` | | row id, unique within the file |
| `polygon_id` | | input polygon (feature of `arrays_{tag}.geojson`) the row comes from |
| `part` | | plane index within the polygon (0 when not split) |
| `n_parts` | | number of rows the polygon gave (before filtering); 1 for a merged-back split; for a carport, the number of canopy rows merged |
| `surface` | m² | panel surface = projected area / cos(tilt); for a merged-back split or a carport, the sum over its parts |
| `tilt` | ° | 0 = horizontal |
| `azimuth` | ° | **0 = north, 90 = east, 180 = south, clockwise**; empty on flat roofs (undefined) and when no method gives one |
| `kWp` | kWp | installed capacity = 0.1319 × surface (`kwp_per_m2`) |
| `lat`, `lon` | ° | centroid, WGS84 |
| `tile_name` | | IGN tile (e.g. `0890_6270`) |
| `tilt_method` | | `lidar`, `correl`, `dpt_size_median`, `dpt_median`, or empty |
| `azimuth_method` | | `lidar`, `correl`, `bbox`, or empty |
| `lidar_status` | | outcome of the LiDAR estimate: `ok`, `flat`, `too_few_points`, `fit_failed`, `multimodal`, `no_coverage`, `service_error`, `too_steep` (above `max_lidar_tilt`), `updated` (LiDAR older than the building, characterized again) ([meaning](postprocessing.md#1-lidar-hd)) |
| `correl_status` | | outcome of the Correl estimate (same values); empty when the Correl was not queried |
| `lidar_date` | | end of the LiDAR acquisition of the tile; LiDAR rows only |
| `on_building` | | on a building (region's `buildings` layers): True / False / empty (check failed or off) |
| `on_parking` | | on a car park (region's `parkings` layers): True / False / empty (all sources failed, or check off) |
| `is_carport` | | solar carport: on a car park and not on a building (the rule of the carport merge); empty when `on_parking` is empty |
| `in_solar_farm` | | in a ground-mounted / floating PV plant (region's `solar_farms` layers): False, or empty (check off or failed); True rows are dropped unless `solar_farm_filter: flag` |
| `review` | | True when the row should come first in the manual review: an ambiguous split merged back (2 planes of no clear pattern, 3+ planes), or a polygon at the plane cap kept on a roof. Tilts imputed after a `too_steep` or `updated` LiDAR are not flagged: `tilt_method` gives them |

With the default `building_filter: drop`, every row has `on_building` or
`on_parking` True, or an empty flag (check failed, row kept).

## Reading the files

```python
import geopandas as gpd
g = gpd.read_file("arrays_characteristics_13_2026.geojson")
g.kWp.sum() / 1e3                                   # MWc
g[g.tilt_method == "lidar"]                         # measured on the LiDAR only
g[g.tilt_method.isin(["lidar", "correl"])]          # measured (LiDAR or Correl)
g[g.is_carport == True]                             # solar carports
g[g.review == True]                                 # to review first
```

## License

Output data: **ODbL**. Sources: IGN (BD ORTHO®, LiDAR HD, MNS Correl, BD
TOPO®, Licence Ouverte) and © OpenStreetMap contributors (car parks, ODbL).
