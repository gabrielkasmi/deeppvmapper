# Configuration

All settings are in `config.yml` (commented). `run.py` rewrites the paths
(`source_images_dir`, `temp_dir`, `outputs_dir`) for each zone; the other
values are used as they are.

## Configuration precedence

Settings are resolved in three levels (highest priority first):

1. **`config.yml`** — run-specific settings
2. **Region profile** (`regions/{name}.yml`) — country defaults
3. **Built-in defaults** — hardcoded fallbacks

Keys that can be set in both `config.yml` and the profile (config.yml wins):
`crs`, `dsm_service` / `dsm.primary`, `dsm_fallback_service` / `dsm.fallback`,
`default_tilt`, `tile_index`, `downloads_dir`.

See [Running outside France](countries/country-agnostic.md#configuration-precedence)
for details.

## Paths and models

| key | default | meaning |
|---|---|---|
| `region` | `fr` | region profile (`regions/{name}.yml` or a path): CRS, imagery, surface models, reference layers; see [Countries](countries/index.md) |
| `source_images_dir` | (set by run.py) | folder with the tiles |
| `temp_dir` | `temp` | intermediate files; deleted on success, kept on crash |
| `outputs_dir` | `data` | final outputs |
| `downloads_dir` | `downloads` | national datasets kept across zones |
| `hf_repo` / `hf_subfolder` | `gabrielkasmi/bdappv-models` / `deeppvmapper` | weights on Hugging Face |
| `hf_revision` | `51db261…` | pinned commit of the weights |

## Run control

| key | default | meaning |
|---|---|---|
| `run_classification` / `run_segmentation` / `run_aggregation` | True | switch a stage off |
| `device` | `auto` | cuda > mps > cpu; a broken CUDA fails instead of falling back to CPU |
| `amp` | True | fp16 autocast on CUDA |
| `tiles_list` | – | restrict to these tiles (tests) |
| `patch_size` | 299 | patch side (px) |

## Classification

| key | default | meaning |
|---|---|---|
| `cls_model` | `model_bdappv_cls` | weights |
| `cls_threshold` | 0.4 | p(panel) for a positive patch |
| `cls_batch_size` | 512 | GPU batch (lower if out of memory) |
| `decoder` | `auto` | `gpu` (nvJPEG2000) / `cpu` (OpenJPEG) |
| `decode_workers` | `auto` | CPU decoders = CPU quota ÷ 2 |
| `decode_stagger_s` | 35 | s between initial CPU decodes |

## Segmentation

| key | default | meaning |
|---|---|---|
| `seg_model` | `model_bdappv_seg` | weights |
| `seg_threshold` | 0.46 | pixel score for a panel |
| `seg_batch_size` | 64 | GPU batch |
| `num_gpu` | 1 | GPUs |

## Characterization

Defaults below are overridden by the region profile (`dsm.primary`, `dsm.fallback`, `default_tilt`).

| key | default | meaning |
|---|---|---|
| `dsm_service` | (profile `dsm.primary`) | pypvroof surface model service name; `none` = no surface model; `auto` = from pypvroof catalogue |
| `dsm_fallback_service` | (profile `dsm.fallback`) | surface model for polygons with no primary estimate; `none` |
| `dsm_workers` | (profile `dsm.workers`, else 8) | concurrent surface-model queries |
| `dsm_retries` | 1 | passes again over the polygons that met a service error |
| `dsm_max_stage_s` | (profile `dsm.max_stage_s`, else 14400 = 4 h) | hard budget (seconds) of a surface-model stage, retries included; on expiry the stage aborts with `TimeoutError` (zone fails, resume state kept). A degraded service can trickle data and defeat the per-request timeout, so without this budget a stage can hang silently — see [Running](running.md#when-an-external-service-is-degraded). The default is generous because legitimate stages can be long (fr-lidar scales with the department size); regions with fast services can lower it via `dsm.max_stage_s` |
| `enable_split` | True | one row per roof plane |
| `split_rules` | True | keep or merge back the split planes by category; False = every plane a row |
| `split_opposite_deg` / `split_same_deg` | 150 / 30 | azimuth gaps of the `opposite` (kept) and `same` (merged) pairs |
| `split_max_planes` | 16 | plane cap: category `max` |
| `fallback_min_area` | 4.0 | min projected area (m²) to query the fallback surface model |
| `max_lidar_tilt` | 60.0 | tilts above it are not kept (`too_steep`); null = no cap |
| `tilt_fallback` | `dpt_size_median` | imputed tilt; `none` leaves tilt, surface and kWp empty |
| `fallback_min_group` | 30 | min measured tilts per size class |
| `azimuth_fallback` | `bbox` | imputed azimuth; `none` |
| `bbox_min_elongation` | 1.3 | min long / short side for a bbox azimuth |
| `capacity_method` | `linear` | `linear`: kWp = `kwp_per_m2` × surface; `clustered`: pypvroof's clustered regression |
| `ic_clusters` | 4 | surface classes of `clustered` |
| `kwp_per_m2` | 0.1319 | kWp per m² of panel surface (slope through the origin on BDAPPV) |

## Post-processing

| key | default | meaning |
|---|---|---|
| `kwp_min` | 1.0 | rows with kWp ≤ this are dropped |
| `kwp_max` | null | upper bound; null = none |
| `max_split_filter` | `drop` | polygons at the plane cap: dropped, unless on a building, a car park or in a rooftop plant (then flagged `review`); `flag` keeps them all, flagged |
| `solar_farm_filter` | `drop` | ground-mounted / floating PV plants (region's `solar_farms` layers): `drop` / `flag` / `off` |
| `building_filter` | `drop` | keep the rows on a building or car park (region's `buildings` / `parkings` layers): `drop` / `flag` / `off` |
| `parking_check` | True | also check the car parks (carports) |
| `lidar_outdated_check` | True | rows whose building was created after the surface model: characterized again (`updated`) |
| `bulk_date_share` | 0.005 | days with more than this share of the buildings created (database loads) are ignored |
| `carport_merge` | True | merge the carports of a car park into one MultiPolygon row |
| `building_buffer_m` | 1.0 | margin around buildings and car parks (m) |
| `building_min_overlap` | 0.5 | share of the area on them |

See [Characterization and post-processing](postprocessing.md).

## Command line (`main.py`)

| option | meaning |
|---|---|
| `--zone` (or `--dpt`) | zone code (department, NUTS-3, FIPS...): `13`, `CH013`, `36081` |
| `--year` | image year, in the output names (default: from the image folder name) |
| `--max-tiles N` | first N tiles only (test) |
| `--count N` | tiles per classification batch (default all) |
| `--clean` | wipe `temp_dir` first (no resume) |
| `--profile` | write `timings_{tag}.json` |
| `--config` | config file (default `config.yml`) |
