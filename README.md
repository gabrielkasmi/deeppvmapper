# DeepPVMapper

[![Docker](https://img.shields.io/badge/Docker-ghcr.io%2Fgabrielkasmi%2Fdeeppvmapper-2496ED?logo=docker&logoColor=white)](https://github.com/gabrielkasmi/deeppvmapper/pkgs/container/deeppvmapper)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![HF Models](https://img.shields.io/badge/🤗%20Models-bdappv--models-orange)](https://huggingface.co/gabrielkasmi/bdappv-models)
[![HF Dataset](https://img.shields.io/badge/🤗%20Dataset-bdappv-orange)](https://huggingface.co/datasets/gabrielkasmi/bdappv)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21534856.svg)](https://doi.org/10.5281/zenodo.21534856)
[![DeepPVMapper MCP connector – tool definition quality and endpoint health on Glama](https://glama.ai/mcp/connectors/io.github.gabrielkasmi/deeppvmapper/badges/score.svg)](https://glama.ai/mcp/connectors/io.github.gabrielkasmi/deeppvmapper)

Large-scale rooftop PV detection pipeline for France. Classifies IGN aerial tiles with InceptionV3, segments positive patches with FCN/DeepLab, and extracts panel characteristics (surface, tilt, azimuth, installed capacity) via [pypvroof](https://pypi.org/project/pypvroof/).

**[🗺️ Official project page](https://deeppvmapper.fr)**  
Work carried out by [Gabriel Kasmi](https://gabrielkasmi.github.io) as part of his PhD at Mines Paris-PSL (2020–2024).

---

## MCP Server

[![DeepPVMapper MCP server](https://glama.ai/mcp/servers/gabrielkasmi/deeppvmapper/badges/card.svg)](https://glama.ai/mcp/servers/gabrielkasmi/deeppvmapper)

DeepPVMapper's detection registry is also exposed as a public **MCP (Model Context Protocol) server** over Streamable HTTP, so any MCP-compatible client (Claude, etc.) can query the 1.14M+ rooftop-solar detections directly via natural language: search detections, aggregate installed capacity by department, explore an area, track yearly deployment, and check data-quality signals.

- **Live endpoint:** `https://zelhliylrlktnasircwp.supabase.co/functions/v1/mcp/mcp`
- **Server source:** [`supabase/functions/mcp`](https://github.com/gabrielkasmi/deeppvmapper/tree/main/supabase/functions/mcp)
- **Registry listing:** [registry.modelcontextprotocol.io](https://registry.modelcontextprotocol.io/v0.1/servers?search=io.github.gabrielkasmi/deeppvmapper) — `io.github.gabrielkasmi/deeppvmapper`

No install required — add the endpoint as a custom connector in any MCP client.

---

## Mapping data

Pre-computed detection results for French departments are available on Zenodo:

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19188878.svg)](https://doi.org/10.5281/zenodo.19188878)

---

## Installation

GDAL must be installed system-wide first, then via pip to match the running Python version:

```bash
# Ubuntu/Debian
apt-get install -y gdal-bin libgdal-dev libopenjp2-7

pip install "GDAL==$(gdal-config --version)"
pip install -r requirements.txt
```

GPU required. CUDA 11.8+, 8 GB VRAM minimum.

---

## Data and model weights

The model weights are loaded directly from Hugging Face at run time (`deeppvmapper/` folder of the repo below, pinned by `hf_revision` in `config.yml`); nothing to download by hand (legacy: `local_model: True` + `model_dir` reads local `.pth` files instead):

[![HF Models](https://img.shields.io/badge/🤗%20Models-bdappv--models-orange)](https://huggingface.co/gabrielkasmi/bdappv-models)

The only input data are the IGN BD ORTHO tiles (downloaded by `run.sh`). The LiDAR surface model and BD TOPO buildings are queried online during aggregation.

Archived weights and runtime data of earlier releases (Zenodo):

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.7576814.svg)](https://doi.org/10.5281/zenodo.7576814)

The training dataset (BDAPPV):

[![HF Dataset](https://img.shields.io/badge/🤗%20Dataset-bdappv-orange)](https://huggingface.co/datasets/gabrielkasmi/bdappv)

Fill in the source paths in `config.yml` before running:

| config key | what goes there |
|---|---|
| `source_images_dir` | IGN JP2 tiles + `dalles.shp` index shapefile |

---

## Usage

```bash
python main.py --dpt 06
```

`--count` sets tiles per classification batch (default: all tiles of the department; progress is saved after every tile):

```bash
python main.py --dpt 06 --count 8
```

`--config` points to an alternative config file (useful for RunPod deployments):

```bash
python main.py --dpt 06 --config /workspace/config_runpod.yml
```

To process a subset of tiles (local testing), set `tiles_list` in `config.yml`:

```yaml
tiles_list:
  - 01-2024-0850-6565-LA93-0M20-E080
  - 01-2024-0850-6570-LA93-0M20-E080
```

Force a full rerun (wipe prior progress):

```bash
python main.py --dpt 06 --clean
```

`--max-tiles N` processes only the first N tiles (profiling); per-stage timings are written to `{outputs_dir}/timings_{dpt}.json` on every run.

### Docker / RunPod

The image ships the code and all dependencies; model weights come from Hugging Face, the BD ORTHO tiles are downloaded by `run.sh`, LiDAR and BD TOPO are queried online.

```bash
docker pull ghcr.io/gabrielkasmi/deeppvmapper:latest
docker run --gpus all -v /path/to/workspace:/workspace \
    -e DEPTS="003:2025" ghcr.io/gabrielkasmi/deeppvmapper:latest
```

`DEPTS` lists `dept:year` pairs (3-character codes, `02A`/`02B` for Corsica). With `DEPTS` set the container runs the whole chain (download, detection, cleanup on success) and writes outputs, timings and `pipeline_log.txt` to `/workspace/output`; without it, it stays idle so you can open a shell. Add `-e MAX_TILES=10` for a short profiling run. The run configuration is the repo's `config.yml`, edited per department by `run.sh`.

---

## Pipeline

Three steps run sequentially inside `main.py`. The only input data are the BD ORTHO tiles: BD TOPO buildings are queried on the fly from the IGN Géoplateforme WFS, and commune codes are left to downstream processing (spatial join on the polygons).

| step | what happens |
|---|---|
| **Classification** | Tiles loaded fully in memory. InceptionV3 classifies 299×299 patches; positives saved as GeoTIFFs to `temp/segmentation/`. |
| **Segmentation** | FCN/DeepLab segments each positive patch. LAMB93 polygons extracted, sorted by tile, merged into pseudo-arrays. |
| **Aggregation** | pypvroof measures tilt/azimuth on the IGN LiDAR HD surface model (Theil-Sen, queried online), splits polygons covering several roof planes, derives surface and kWp. kWp window, then BD TOPO building check (WFS). Results written to `outputs_dir`. |

**On success**: `temp/` is deleted automatically.  
**On crash**: `temp/` is kept. Rerun the same command to resume from where it stopped.

---

## Outputs

Written to `outputs_dir` (default: `data/`):

| file | description |
|---|---|
| `arrays_{dpt}.geojson` | Detected PV polygons in WGS84 |
| `characteristics_{dpt}.csv` | One row per installation: installation_id, surface (m²), tilt (°), azimuth (°, 0 = north, clockwise), kWp, lat, lon, tile_name, on_building, dsm_status (Theil-Sen status: `ok`, `flat`, or why there is no estimate), lidar_date. Tilt/azimuth/surface/kWp are empty when the LiDAR gives no estimate; azimuth is empty on flat planes |
| `arrays_characteristics_{dpt}.geojson` | Same installations with their polygons |

One row = one installation (one continuous set of modules on one roof plane): several installations on the same roof are separate rows, and with `enable_split` a polygon covering several roof planes becomes one row per plane. Only residential-scale installations (`kwp_min`–`kwp_max`, 1.7–36.1 kWp by default) are kept (installations without a LiDAR estimate are kept, kWp empty); `on_building` tells whether the polygon lies on a BD TOPO building (empty if the service was unavailable).

---

## Configuration reference

| parameter | default | description |
|---|---|---|
| `temp_dir` | `temp` | Working directory. Deleted on success, kept on crash. |
| `outputs_dir` | `data` | Final outputs directory. |
| `cls_threshold` | 0.4 | Classification confidence threshold |
| `cls_batch_size` | 512 | Patches per GPU batch (classification) |
| `decode_workers` | 3 | Concurrent JP2 decode processes feeding the GPU — tune to your real CPU quota, not host core count |
| `decode_stagger_s` | 35 | Gap between initial decode submissions, to avoid lockstep bursty waits — rule of thumb: decode_time / decode_workers |
| `seg_threshold` | 0.46 | Segmentation binarization threshold |
| `seg_batch_size` | 64 | Images per GPU batch (segmentation) |
| `building_filter` | `flag` | BD TOPO building check: `flag` (keep all, `on_building` column), `drop` (remove off-building installations) or `off` |
| `kwp_min` / `kwp_max` | 1.7 / 36.1 | kWp window of the kept installations |
| `enable_split` | True | Split polygons covering several roof planes, one row per plane |
| `dsm_workers` | 8 | Concurrent LiDAR queries |
| `ic_method` | `clustered` | pypvroof installed-capacity regression type |
| `tiles_list` | *(empty)* | Optional tile subset for partial runs |

---

## Contributing

Contributions are welcome — both **code** (performance, new imagery sources, models, building filters) and **registry corrections** via the [interactive map](https://gabrielkasmi.github.io/deeppvmapper/content/map.html), no coding required.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution areas, setup instructions and workflow. Issues labelled [`good first issue`](https://github.com/gabrielkasmi/deeppvmapper/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) are the best entry points.

---

## Known issues

**GDAL is fragile to install, for two distinct reasons — and the fix below handles both.**

1. The pip `GDAL` binding must match the system `libgdal` version exactly. `pip install GDAL` fails to build, or segfaults at import, if its version differs from the system library.
2. On images that ship a pre-installed `python3-gdal` apt package (common on RunPod/cloud GPU images), that package bundles its own `osgeo/`, which takes priority over the pip-installed one in `sys.path` — and its `.so` is often broken, regardless of what pip installs.

Run this in place of a plain `pip install`, e.g. right when deploying the pipeline, around the `pip install -r requirements.txt` step:

```bash
#!/usr/bin/env bash
set -e

# --- native GDAL lib (gdal-config must exist before pip can build the python binding) ---
apt-get update
apt-get install -y --no-install-recommends gdal-bin libgdal-dev

# --- purge python3-gdal if present: this apt package ships its own osgeo/,
#     which takes priority over the pip-installed one in sys.path, and its
#     .so is often broken ---
dpkg -l | grep -q python3-gdal && apt-get remove --purge -y python3-gdal || true
rm -rf /usr/lib/python3/dist-packages/osgeo

# --- python deps ---
pip install -r requirements.txt

# --- repin the pip GDAL binding to exactly match the native lib version
#     (requirements.txt only pins GDAL>=3.0, so pip can grab a newer
#     version than the one apt just installed -> ABI mismatch at import) ---
GDAL_VERSION=$(gdal-config --version)
pip install --no-cache-dir --force-reinstall "GDAL==${GDAL_VERSION}"

# --- check ---
python -c "
import torch
from osgeo import gdal
print('torch', torch.__version__, '| cuda', torch.cuda.is_available())
print('gdal', gdal.__version__, '| GTiff driver:', gdal.GetDriverByName('GTiff') is not None)
"
```

---

## Citation

```bibtex
@phdthesis{kasmi2024enhancing,
  title={Enhancing the Reliability of Deep Learning Models to Improve the Observability of French Rooftop Photovoltaic Installations},
  author={Kasmi, Gabriel},
  year={2024},
  school={Universit{\'e} Paris sciences et lettres}
}
```

---

## License

[MIT](LICENSE)
