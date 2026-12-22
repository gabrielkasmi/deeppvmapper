# Inputs and models

The orthophoto tiles are the only mandatory input. Surface models and reference layers are queried online at run time or downloaded once, depending on the region profile. A run needs network access.

## Input types

| Input | Source | How | Used by |
|---|---|---|---|
| **Orthophoto tiles** | Region's imagery source (`imagery.download`) | **Downloaded** by `run.py` / `download_images.py` | classification, segmentation |
| **Model weights** | Hugging Face `gabrielkasmi/bdappv-models` | **Downloaded once**, cached | classification, segmentation |
| **Surface model** (DSM or LOD2) | pypvroof service (`dsm.primary`, `dsm.fallback`) | **Queried** per polygon by pypvroof | characterization |
| **Reference layers** (buildings, car parks, PV plants) | Region's `layers` spec (WFS, ArcGIS, OSM, file download) | **Queried** per tile or **downloaded** once | post-processing |
| **OSM extract** | Geofabrik (`osm.extract`) | **Downloaded** once into `downloads_dir` | post-processing (car parks, PV plants) |

Country-specific sources and services: [Country equivalences](countries/countries.md).

## Orthophoto tiles

- Format: any GDAL-readable raster (GeoTIFF, COG, JP2...), one file per tile
- CRS: must match the region's working CRS (checked at index time)
- Bands: RGB, 8-bit (band indices set by `imagery.bands`)
- GSD: read at native resolution, whatever the models were trained at (0.20 m)
- Tile index: `ign-dalles` (shapefile + rasters) or `raster-folder` (any folder of rasters)

The download mechanism is set by `imagery.download.kind` in the profile:
`files`, `service`, `zip-index`, `custom` (profile-local module), or `none` (tiles already on disk). See [Adding a country](countries/adding-a-country.md).

## Models

| Model | Architecture | Input | Output | File |
|---|---|---|---|---|
| classifier | InceptionV3 | 299 × 299 RGB patch, ImageNet normalization | p(panel) | `deeppvmapper/model_bdappv_cls.pth` |
| segmentation | DeepLabV3 | 299 × 299 RGB patch | per-pixel score | `deeppvmapper/model_bdappv_seg.pth` |

- Trained on **BDAPPV** ([dataset](https://huggingface.co/datasets/gabrielkasmi/bdappv)) — French BD ORTHO at 20 cm. Outside France, models run zero-shot.
- Repository: [huggingface.co/gabrielkasmi/bdappv-models](https://huggingface.co/gabrielkasmi/bdappv-models), pinned to commit `51db261…` (`hf_revision`).
- Loaded by `scripts/src/models.py`. Legacy mode: `local_model: True` + `model_dir`.

## Surface models (pypvroof)

Surface models are provided by [pypvroof](https://github.com/gabrielkasmi/pypvroof) services, referenced by name in the profile (`dsm.primary`, `dsm.fallback`).

- **Raster DSM** (LiDAR, photogrammetric): Theil-Sen plane estimation on elevation patches. Services: `fr-lidar`, `fr-correl`, `nl-ahn`, `de-nw`, `de-mv`, `pl`, `ch-swisssurface3d`, `be-flanders`, `us-ct`...
- **Vector 3D** (LOD2 building models): roof faces extracted from 3D polygons, tilt/azimuth from face normals. Service: `ee-lod2`.
- **None**: tilt is imputed (zone median or `default_tilt`).

Adding a new surface model means adding a service to pypvroof first, then referencing it in the profile. See [Adding a country](countries/adding-a-country.md#surface-model).

## Reference layers

Reference layers (buildings, car parks, PV plants) are defined per role in the profile's `layers` section. Each role is a list of sources combined with OR.

| Kind | Description | Examples |
|---|---|---|
| `wfs` | OGC WFS 2.0, queried by bbox | BD TOPO (FR), ALKIS (DE), BAG (NL), GRB (BE-VLG), ETAK (EE) |
| `arcgis` | ArcGIS REST MapServer/FeatureServer | PICC (BE-WAL) |
| `download` | National file, downloaded once, read by bbox | swissTLM3D (CH) |
| `osm` | Tag filter on the Geofabrik extract | car parks, PV plants (most countries) |
| `catastro-atom` | Spanish Cadastre ATOM feed | buildings (ES) |

See [Adding a country › Reference layers](countries/adding-a-country.md#reference-layers).
