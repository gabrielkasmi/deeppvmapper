# Inputs and models

The images are the only input of the pipeline. The OSM extract is
downloaded alongside them, and the IGN services are queried at run time, so a
run needs network access.

| input | source | how | used by |
|---|---|---|---|
| **BD ORTHO®** RVB 20 cm, JP2, Lambert 93 | IGN Géoplateforme (`data.geopf.fr/telechargement`) | **downloaded** by `download_images.py`, one archive per département and year | classification |
| **Model weights** | Hugging Face `gabrielkasmi/bdappv-models`, folder `deeppvmapper/` | **downloaded once**, cached (`~/.cache/huggingface`) | classification, segmentation |
| **LiDAR HD surface model** (MNS, 0.5 m) | IGN Géoplateforme WMS-R | **queried** per polygon by pypvroof | characterization |
| **MNS Correl** (surface model from the BD ORTHO images) | IGN Géoplateforme WMS-R | **queried** by pypvroof for the polygons with no LiDAR estimate | characterization |
| **LiDAR HD tile metadata** (acquisition date) | IGN Géoplateforme WFS | **queried**, once per 1 km tile (cached in memory) | characterization (`lidar_date`) |
| **BD TOPO® buildings** (`BDTOPO_V3:batiment`) | IGN Géoplateforme WFS | **queried** per tile with detections (cached in `temp_dir`) | post-processing |
| **BD TOPO® PV plants** (`zone_d_activite_ou_d_interet`) | IGN Géoplateforme WFS | **queried** per tile with detections (cached in `temp_dir`) | post-processing |
| **OpenStreetMap car parks** | Geofabrik regional extract (`.osm.pbf`) | **downloaded** once into `downloads_dir` (`run.sh` or the aggregation), kept for the next zones; car parks cached per zone | post-processing |
| **BD TOPO® car parks** (`equipement_de_transport`) | IGN Géoplateforme WFS | **queried** per tile with detections (cached in `temp_dir`), together with the OSM ones | post-processing |
| kWp coefficient | BDAPPV metadata, bundled in pypvroof | slope through the origin computed once, set in `config.yml` (`kwp_per_m2`) | characterization |

## BD ORTHO

- One archive per département and year: `BDORTHO_{2-0|1-0}_RVB-0M20_JP2-E080_LAMB93_D{dpt}_{year}-01-01`.
  `download_images.py` reads the Géoplateforme catalogue to find the exact name
  (edition 2-0 preferred), and handles single `.7z` and split `.7z.001…` archives.
- Tiles of 25,000 × 25,000 px (5 × 5 km at 20 cm) in JP2, indexed by `dalles.shp`.
- About 15–30 GB per département once extracted (D013: 24 GB), plus as much for the archives during the extraction. `run.sh` deletes them once the département succeeded (disk sizing: [Running](running.md#hardware)).
- Available vintages: [IGN catalogue](https://geoservices.ign.fr/bdortho). The year of
  the images is the year of the output files (`_{dpt}_{year}`).

## Models

| model | architecture | input | output | file |
|---|---|---|---|---|
| classifier | InceptionV3 | 299 × 299 RGB patch, ImageNet normalization | p(panel) | `deeppvmapper/model_bdappv_cls.pth` |
| segmentation | DeepLabV3 | 299 × 299 RGB patch | per-pixel score (min-max normalized) | `deeppvmapper/model_bdappv_seg.pth` |

- 299 × 299 px: the native input size of InceptionV3 (about 60 m at 20 cm).
- Trained on **BDAPPV** ([dataset](https://huggingface.co/datasets/gabrielkasmi/bdappv)).
- Repository: [huggingface.co/gabrielkasmi/bdappv-models](https://huggingface.co/gabrielkasmi/bdappv-models),
  pinned to commit `51db261…` (`hf_revision`): an update of the repository never
  changes a run unless the revision is changed.
- Loaded by `scripts/src/models.py::weights_path` (`hf_hub_download`). Legacy mode:
  `local_model: True` + `model_dir` reads `{model_dir}/{name}.pth`.
- Earlier releases: [Zenodo 10.5281/zenodo.7576814](https://doi.org/10.5281/zenodo.7576814).

## LiDAR HD (pypvroof)

- Service `fr-lidar` = `pypvroof.dsm.IGNLidarService`: MNS layer
  `IGNF_LIDAR-HD_MNS_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93`, 0.5 m, polygon bbox + 1 m margin.
- Requests retried 3 times (exponential backoff + jitter) on HTTP 429, 5xx and network errors.
- Coverage is still partial: where the LiDAR HD is not published, the status is
  `no_coverage` (15 % of the installations in D035, 4 % in D074 in Nov. 2026).
- Concurrency: `dsm_workers` (8).

## BD TOPO

- One WFS query per IGN tile holding detections, on the bbox of its detections
  (+ margin), paged by 5,000 buildings.
- The WFS serves the **current** edition, not the one of the image year:
  acceptable for a noise flag.
- Fail-soft: a tile whose query still fails after the retries gets
  `on_building` empty (unknown) instead of stopping the run.
- Also queried: the PV plants (`nature = 'Centrale électrique'`), filtered on
  `nature_detaillee` (ground-mounted / agrivoltaic and floating plants).

## MNS Correl

- Service `fr-correl` (pypvroof): IGN surface model computed by stereo
  correlation of the BD ORTHO images, so available wherever the images are,
  but coarser and noisier than the LiDAR.
- Queried only for the polygons with no LiDAR estimate and ≥ 4 m² (about
  5–8 % of the polygons), without split.

## OpenStreetMap

- Geofabrik extract of the département's region (France is cut by the former
  regions, 125–535 MB), `https://download.geofabrik.de/europe/france/{region}/{region}-latest.osm.pbf`.
- `run.sh` downloads it in the background while the BD ORTHO downloads, once
  into `{DOWNLOADS_DIR}/osm` (kept for the next départements of the region:
  delete it to get a newer extract); the car parks (`amenity=parking`, areas)
  are extracted with pyosmium and cached in `{TEMP_DIR}/D{dpt}_{year}/osm`.
- Used only for the car parks. © OpenStreetMap contributors, ODbL: the
  output data is released under ODbL.
