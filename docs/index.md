# DeepPVMapper

Documentation of DeepPVMapper **v2** (current release: see the [releases](https://github.com/gabrielkasmi/deeppvmapper/releases)).

DeepPVMapper (DPVM) maps rooftop photovoltaic installations from IGN aerial
images. For one département and one image vintage, it returns one row per
installation, with its polygon, surface, tilt, azimuth and installed capacity
(kWp).

![DeepPVMapper pipeline](assets/pipeline.svg)

## Overview

The [BD ORTHO](https://cartes.gouv.fr/rechercher-une-donnee/dataset/IGNF_BD-ORTHO) tiles of the département are downloaded, and cut into 299 × 299 px patches. A classifier (InceptionV3) keeps the patches
that contain panels; a segmentation model (DeepLabV3) draws the panels on
them. The masks become polygons, merged into arrays across patches and tiles.
Each array is then characterized using the library [`pypvroof`](https://pypi.org/project/pypvroof/). The tilt and azimuth of the installation are estimated from the IGN LiDAR HD surface model, and its surface and kWp are derived. 
Post-processing filters out installations below 1 kWp, ground-mounted or floating solar farms and merges installations that are located on the same car park. Installations that are neither on a building nor on a car park are also dropped. Post-processing leverages OpenStreetMap data dumps and the IGN's [BD TOPO](https://www.data.gouv.fr/datasets/bd-topo-r).


## What is new in 2.0

| | 1.0 | 2.0 |
|---|---|---|
| Tile decoding | OpenJPEG on CPU, ~6 min per tile | nvJPEG2000 on GPU, ~5 s per tile, overlapped with inference |
| Tilt / azimuth | look-up table (BDAPPV) | measured on the LiDAR HD surface model (pypvroof Theil-Sen), else MNS Correl, else imputed; method recorded |
| Roof planes | one polygon = one row | polygons covering several planes are split |
| Filters | kWp window, BD TOPO buildings | kWp > 1.0 (no upper bound); solar farms dropped; kept on a BD TOPO building or a car park, OSM or BD TOPO (carports) |
| Tile edges | polygons cut by a tile edge stay split | merged across tiles |
| Model weights | local files | Hugging Face, pinned revision |
| Azimuth convention | 0 = south | **0 = north, clockwise** |
| Output names | `characteristics_{dpt}.csv` | `characteristics_{dpt}_{year}.csv`; CSV and GeoJSON with the same columns |
| Data license | CC-BY | ODbL (IGN and OpenStreetMap sources) |
| Deployment | scripts | Docker image `ghcr.io/gabrielkasmi/deeppvmapper` |
| Runtime, one département | ~10 hours | **~1 h** (48–80 min on 10 départements) |

2.0.1 adds the `is_carport` column and renames `dsm_status` to `lidar_status`
(outputs of 2.0.0 runs: `dsm_status`, carports from `on_parking` / `on_building`).
2.1.0: LiDAR tilts above 60° are not kept (`too_steep`), and the rows on a
building more recent than the LiDAR are measured again on the Correl (`updated`).

## Pages

| page | content |
|---|---|
| [Inputs and models](inputs.md) | what is downloaded, what is queried online, where the models are |
| [Pipeline steps](pipeline.md) | the 4 steps, their functions, parameters and intermediate files |
| [Outputs](outputs.md) | files, columns, statuses |
| [Characterization and post-processing](postprocessing.md) | LiDAR → Correl → imputation, kWp window, solar farms, buildings and car parks |
| [Configuration](configuration.md) | every setting of `config.yml` |
| [Running](running.md) | hardware, Docker / RunPod, from source, step 3 only, resuming |
| [Contributing](contributing.md) | report a problem, roadmap, contribute code |

## Code map

```
main.py                          entry point: one département (classification, segmentation, aggregation)
run.sh                           download + main.py + cleanup, for a list of départements
download_images.py               BD ORTHO download (Géoplateforme)
config.yml                       all settings
scripts/pipeline_components/
  preprocessing.py               tile list, resume state, jp2 paths
  detection.py                   JP2 decoding + classification
  segmentation.py                segmentation, masks -> polygons -> arrays
  aggregation.py                 characterization chain, kWp, post-processing, export
scripts/src/
  models.py                      model weights (Hugging Face / local)
  dataset.py                     patch datasets (in-memory tile, GeoTIFF folder)
  tiles_processing.py            GeoTIFF patches, masks -> coordinates, tile lookup
  data_handlers.py               polygon merging (within and across tiles), GeoJSON export
  buildings.py                   BD TOPO buildings and solar farms (WFS)
  osm.py                         OSM car parks (Geofabrik extract)
  fallback.py                    tilt / azimuth imputation
  splits.py                      rules for the polygons split into roof planes
  carports.py                    carports merged per car park
  runtime.py                     device and CPU-quota detection
  timing.py                      per-stage timings (--profile)
```
