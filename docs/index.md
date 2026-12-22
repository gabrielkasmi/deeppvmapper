# DeepPVMapper

DeepPVMapper (DPVM) maps rooftop photovoltaic installations from aerial
imagery. For one zone (department, NUTS-3 region, bbox...) and one image
vintage, it returns one row per installation, with its polygon, surface,
tilt, azimuth and installed capacity (kWp).

**Country-agnostic**: what is specific to a country (imagery source, CRS,
surface models, reference layers) lives in a **profile** (`regions/{name}.yml`);
the pipeline code itself knows no country. See [Covered countries](countries/index.md).

![DeepPVMapper pipeline](assets/pipeline.svg)

## How it works

The orthophoto tiles of the zone are downloaded from the region's imagery
source, cut into 299 × 299 px patches, and classified (InceptionV3) to find
patches containing panels. A segmentation model (DeepLabV3) draws the panels
on positive patches; the masks become polygons, merged into arrays across
patches and tiles.

Each array is then characterized using the library
[`pypvroof`](https://github.com/gabrielkasmi/pypvroof): tilt and azimuth are
estimated from the region's surface model (LiDAR DSM, or LOD2 building
models), and surface and kWp are derived. Missing values are imputed.

Post-processing filters out installations below the kWp threshold, in
ground-mounted or floating solar farms, and off buildings or car parks.
Solar carports are merged per car park. Reference layers (buildings, car
parks, PV plants) come from the region's profile — national databases (WFS,
files) and/or OpenStreetMap.

## Pages

| Page | Content |
|---|---|
| [Architecture](architecture.md) | Code map: role of each file and module |
| [Pipeline steps](pipeline.md) | The 4 steps, their functions, parameters and intermediate files |
| [Inputs and models](inputs.md) | Imagery, surface models, reference layers, model weights |
| [Outputs](outputs.md) | Files, columns, statuses |
| [Characterization and post-processing](postprocessing.md) | Surface model → imputation chain, filters, carports |
| [Configuration](configuration.md) | Every setting of `config.yml` + profile precedence |
| [Running](running.md) | Hardware, Docker, from source, resuming |
| [Countries](countries/index.md) | Covered countries, adding a country, country equivalences |
| [Contributing](contributing.md) | Report a problem, roadmap, contribute code |

## Quick links

- **Run it**: [Running](running.md) · [Quick start (README)](https://github.com/gabrielkasmi/deeppvmapper#quick-start)
- **Add a country**: [Adding a country](countries/adding-a-country.md)
- **Country details**: [Country equivalences](countries/countries.md)
- **Multi-country guide**: [Running outside France](countries/country-agnostic.md)
