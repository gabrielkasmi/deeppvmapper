# Configuration

All settings are in `config.yml` (commented). `run.sh` rewrites the paths
(`source_images_dir`, `temp_dir`, `outputs_dir`) for each département; the
other values are used as they are.

## Paths and models

| key | default | meaning |
|---|---|---|
| `region` | `fr` | region profile (`regions/{name}.yml` or a path): CRS, imagery, surface models, reference layers; see [Outside France](country-agnostic.md) |
| `gsd` | `0.2` | GSD (m) the tiles are read at: `0.2` = the BD ORTHO GSD the models were trained on (other imagery resampled to it); empty = native GSD of the imagery. The models run whatever the GSD |
| `source_images_dir` | (set by run.sh) | folder with the tiles (France: JP2 tiles and `dalles.shp`) |
| `temp_dir` | `temp` | intermediate files; deleted on success, kept on crash |
| `outputs_dir` | `data` | final outputs |
| `hf_repo` / `hf_subfolder` | `gabrielkasmi/bdappv-models` / `deeppvmapper` | weights on Hugging Face |
| `hf_revision` | `51db261…` | pinned commit of the weights |
| `local_model` / `model_dir` | False / – | read `{model_dir}/{name}.pth` instead |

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

| key | default | meaning |
|---|---|---|
| `dsm_service` | `fr-lidar` | pypvroof surface model (LiDAR HD MNS) |
| `dsm_fallback_service` | `fr-correl` | surface model for the polygons with no LiDAR estimate; `none` |
| `dsm_workers` | 8 | concurrent surface-model queries |
| `dsm_retries` | 1 | passes again over the polygons that met a service error |
| `enable_split` | True | one row per roof plane (LiDAR only) |
| `split_rules` | True | keep or merge back the split planes by category; False = every plane a row |
| `split_opposite_deg` / `split_same_deg` | 150 / 30 | azimuth gaps of the `opposite` (kept) and `same` (merged) pairs |
| `split_max_planes` | 16 | plane cap of pypvroof: category `max` |
| `fallback_min_area` | 4.0 | min projected area (m²) to query the Correl |
| `max_lidar_tilt` | 60.0 | LiDAR / Correl tilts above it are not kept (`too_steep`); null = no cap |
| `tilt_fallback` | `dpt_size_median` | imputed tilt; `none` leaves tilt, surface and kWp empty |
| `fallback_min_group` | 30 | min LiDAR tilts per size class |
| `azimuth_fallback` | `bbox` | imputed azimuth; `none` |
| `bbox_min_elongation` | 1.3 | min long / short side for a bbox azimuth |
| `capacity_method` | `linear` | `linear`: kWp = `kwp_per_m2` × surface; `clustered`: pypvroof's clustered regression |
| `ic_clusters` | 4 | surface classes of `clustered` |
| `kwp_per_m2` | 0.1319 | kWp per m² of panel surface (slope through the origin on BDAPPV, see [post-processing](postprocessing.md)) |

## Post-processing

| key | default | meaning |
|---|---|---|
| `kwp_min` | 1.0 | rows with kWp ≤ this are dropped |
| `kwp_max` | null | upper bound; null = none |
| `max_split_filter` | `drop` | polygons at the plane cap: dropped, unless on a building, a car park or in a BD TOPO rooftop plant (then flagged `review`); `flag` keeps them all, flagged |
| `solar_farm_filter` | `drop` | BD TOPO ground-mounted / floating PV plants: `drop` / `flag` / `off` |
| `building_filter` | `drop` | keep the rows on a building or car park: `drop` / `flag` / `off` |
| `parking_check` | True | also check the car parks, OSM and BD TOPO (carports) |
| `lidar_outdated_check` | True | rows whose BD TOPO building was created after the LiDAR: characterized again with the Correl (`updated`) |
| `bulk_date_share` | 0.005 | days with more than this share of the buildings created (database loads) are ignored |
| `carport_merge` | True | merge the carports of a car park into one MultiPolygon row |
| `building_buffer_m` | 1.0 | margin around buildings and car parks (m) |
| `building_min_overlap` | 0.5 | share of the area on them |

See [Characterization and post-processing](postprocessing.md).

## Command line (`main.py`)

| option | meaning |
|---|---|
| `--dpt` | département: `26`, `026`, `2A` |
| `--year` | image year, in the output names (default: from the image folder name) |
| `--max-tiles N` | first N tiles only (test) |
| `--count N` | tiles per classification batch (default all) |
| `--clean` | wipe `temp_dir` first (no resume) |
| `--profile` | write `timings_{tag}.json` |
| `--config` | config file (default `config.yml`) |
