# DeepPVMapper

[![Docker](https://img.shields.io/badge/Docker-ghcr.io%2Fgabrielkasmi%2Fdeeppvmapper-2496ED?logo=docker&logoColor=white)](https://github.com/gabrielkasmi/deeppvmapper/pkgs/container/deeppvmapper)
[![Docs](https://img.shields.io/badge/Docs-readthedocs-blue)](https://docs.deeppvmapper.fr/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![HF Models](https://img.shields.io/badge/🤗%20Models-bdappv--models-orange)](https://huggingface.co/gabrielkasmi/bdappv-models)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21534856.svg)](https://doi.org/10.5281/zenodo.21534856)
[![MCP](https://glama.ai/mcp/servers/gabrielkasmi/deeppvmapper/badges/card.svg)](https://glama.ai/mcp/servers/gabrielkasmi/deeppvmapper)

**Country-agnostic rooftop PV detection from aerial imagery.** DeepPVMapper detects photovoltaic installations on orthophotos with deep learning, characterizes each installation (surface, tilt, azimuth, capacity), and filters false positives against reference layers (buildings, car parks, PV plants).

What is country-specific (imagery source, CRS, surface models, reference layers) lives in a **profile** (`regions/{name}.yml`); the pipeline code itself knows no country.

**[🗺️ Project page](https://deeppvmapper.fr)** · **[📖 Documentation](https://docs.deeppvmapper.fr)** · Work by [Gabriel Kasmi](https://gabrielkasmi.github.io), started during his PhD at Mines Paris-PSL (2020–2024).

> **Branch `country-agnostic`** — this README describes the multi-country version. The France-only production version is on `main`.

---

## How it works

![Pipeline](assets/pipeline.svg)

For one zone (department, NUTS-3 region, bbox...), `main.py` runs four steps:

| Step | What happens |
|---|---|
| **Classification** | Orthophoto tiles are decoded (GPU: nvJPEG2000; CPU: OpenJPEG fallback), cut into 299×299 patches, and an InceptionV3 classifier flags patches containing panels. |
| **Segmentation** | A DeepLabV3 model segments positive patches; masks become polygons, merged within and across tile borders. |
| **Characterization** | [pypvroof](https://github.com/gabrielkasmi/pypvroof) measures tilt and azimuth on the region's surface model (LiDAR DSM, or LOD2 building models), splits polygons covering several roof planes, and estimates capacity (kWp). Missing values are imputed (median tilt, bbox azimuth). |
| **Post-processing** | Filters against the region's reference layers: drop installations below the kWp threshold, in ground-mounted PV plants, or off buildings/car parks. Solar carports are merged per car park. |

The pipeline input is the orthophoto tiles, downloaded by `run.py` from the region's source. Model weights come from [Hugging Face](https://huggingface.co/gabrielkasmi/bdappv-models) (pinned revision). Surface models and reference layers are queried online at run time. A run can be interrupted and resumed: rerun the same command.

**Hardware**: an NVIDIA GPU with 24 GB VRAM is recommended (JP2 decoding + classification). With less memory, set `decoder: cpu` and/or lower `cls_batch_size` in `config.yml`.

---

## Covered countries

| Profile | Country / region | Imagery | Surface model | Status |
|---|---|---|---|---|
| `fr` | France | BD ORTHO 20 cm (IGN) | LiDAR HD + MNS Correl | production |
| `ch` | Switzerland | SWISSIMAGE 10 cm | swissSURFACE3D | validated |
| `nl` | Netherlands | Beeldmateriaal HR 5-8 cm | AHN | validated |
| `ee` | Estonia | Maa- ja Ruumiamet 20 cm | LOD2 building models | validated |
| `be-wal` | Belgium (Wallonia) | SPW orthophotos 25 cm | none (imputed) | validated |
| `be-vlg` | Belgium (Flanders) | Digitaal Vlaanderen 15 cm | DHMV II | validated |
| `be-bru` | Belgium (Brussels) | UrbIS 5 cm | DHMV II | validated |
| `es` | Spain | PNOA 15-25 cm | none (imputed) | validated |
| `de-mv` | Germany (Mecklenburg-Vorpommern) | LAiV DOP20 20 cm | DOM1 | validated |
| `de-nw` | Germany (North Rhine-Westphalia) | Geobasis NRW DOP10 10 cm | DOM1 | validated |
| `pl` | Poland | GUGiK orthophotomap 25 cm | NMPT | validated |
| `us-nyc` | USA (New York City) | NYS orthoimagery 15 cm | none (imputed) | tested |
| `us-ma` | USA (Massachusetts) | MassGIS 15 cm | none (imputed) | tested |
| `us-ct` | USA (Connecticut) | CT ECO 7.5 cm | CT ECO 2023 LiDAR | tested |

The models were trained on French BD ORTHO (20 cm); outside France they run zero-shot. Details: [Country equivalences](docs/countries/countries.md).

---

## Quick start

```bash
docker pull ghcr.io/gabrielkasmi/deeppvmapper:country-agnostic

# France: Bouches-du-Rhône
docker run --gpus all -v /path/to/workspace:/workspace \
    -e ZONES="013:2024" ghcr.io/gabrielkasmi/deeppvmapper:country-agnostic

# Switzerland: Geneva
docker run --gpus all -v /path/to/workspace:/workspace \
    -e REGION=ch -e ZONES="CH013:2023" ghcr.io/gabrielkasmi/deeppvmapper:country-agnostic

# Any zone: bbox instead of the zone polygon
docker run --gpus all -v /path/to/workspace:/workspace \
    -e REGION=ee -e ZONES="EE001:2025" -e BBOX=24.60,59.37,24.95,59.47 \
    ghcr.io/gabrielkasmi/deeppvmapper:country-agnostic
```

| Variable | Meaning |
|---|---|
| `ZONES` | `zone:year` pairs, space or comma separated; `zone:latest` (or `zone` alone) resolves the latest imagery year available (STAC sources). `DEPTS` is accepted as a legacy alias |
| `REGION` | Region profile (`regions/{name}.yml`), default `fr` |
| `BBOX` | `lon_min,lat_min,lon_max,lat_max` instead of the zone polygon |
| `MAX_TILES` | Process only the first N tiles (test run) |
| `STEPS=3` | Characterization + post-processing only, from existing `arrays_{zone}_{year}.geojson` |
| `KEEP_DATA=1` | Never delete downloaded tiles |
| `DOWNLOADS_DIR` | National datasets kept across zones (e.g. swissTLM3D, LOD2) |

Full reference: [Running outside France](docs/countries/country-agnostic.md).

---

## Adding a country

A country is a **profile** (`regions/{name}.yml`) — no code change needed when its imagery fits a generic access mode (`files`, `service`, `zip-index`). For unique access patterns, a **custom module** (`regions/{name}/source.py`).

1. Check the [sources checklist](docs/countries/adding-a-country.md#1-check-the-sources) (imagery, zones, reference layers, surface model)
2. Write the profile, starting from the closest existing one
3. Test on a few tiles, then full zones
4. Document and open a PR

Full guide: **[Adding a country](docs/countries/adding-a-country.md)**. PRs welcome.

---

## Data

### France

The French registry (1.14M+ detections) is published on the project website:

- **[Interactive map](https://deeppvmapper.fr/content/map.html)** — explore detections, report errors
- **[Data page](https://deeppvmapper.fr/content/data.html)** — datasets and quality
- **[OpenPVMapper](https://doi.org/10.5281/zenodo.21534856)** — multi-source nationwide database (Zenodo)
- **[DeepPVMapper detections](https://doi.org/10.5281/zenodo.19188878)** — raw pipeline outputs (Zenodo)

### Other countries

Run the pipeline on the region of your choice (see [Covered countries](#covered-countries)); outputs are written to `outputs_dir` as GeoJSON + CSV.

### Query with an MCP client

The French registry is exposed as a public **MCP server** over Streamable HTTP. Any MCP-compatible client can query it in natural language.

- **Endpoint:** `https://zelhliylrlktnasircwp.supabase.co/functions/v1/mcp/mcp`
- **Source:** [`supabase/functions/mcp`](supabase/functions/mcp)

---

## Project structure

```
main.py                      Pipeline entry point (classification → segmentation → aggregation)
run.py                       Zone runner (download + main.py per zone)
config.yml                   Run settings (region, thresholds, hardware...)
regions/                     Country profiles
  {name}.yml                 Profile: CRS, imagery, DSM, layers, zone
  {name}/source.py           Custom imagery source (when no generic kind fits)
scripts/
  pipeline_components/       classification, segmentation, characterization, postprocessing, export
  src/
    region.py                Profile loader
    layers.py                Reference vector layers (WFS, ArcGIS, OSM, download...)
    imagery.py               Tile index and raster reading
    sources/                 Generic imagery download (files, service, zip-index)
    buildings.py             Overlap checks against reference layers
    ...
docs/                        Documentation
  countries/                 Multi-country docs (country-agnostic.md, adding-a-country.md, countries.md)
tests/                       Test suite (python -m pytest tests, no GPU, no network)
```

---

## Contributing

Contributions welcome: **new countries** (profiles), **code** (performance, sources, models), **registry corrections** (via the [interactive map](https://deeppvmapper.fr/content/map.html)). See [CONTRIBUTING.md](CONTRIBUTING.md).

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

Code: [MIT](LICENSE). Data produced by the pipeline: [ODbL](https://opendatacommons.org/licenses/odbl/). Source data licences vary by country — see each profile and [Country equivalences](docs/countries/countries.md).
