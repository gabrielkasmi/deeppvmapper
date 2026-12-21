# Running outside France

!!! warning "Work in progress"
    
Branch `country-agnostic`. France runs as before (profile `fr`, the default). 
The models were trained on the BD ORTHO only: outside France they run zero-shot.

The branch will be merged once the detection models will also
support countries outside France.

## Quickstart

### Supported countries

| Country / region | Profile (`REGION`) | Zone (`DEPTS=zone:year`) | Imagery | Surface model | Status |
|---|---|---|---|---|---|
| France | `fr` (default) | département (`013`) | BD ORTHO, 20 cm | LiDAR HD, then MNS Correl | production |
| Switzerland | `ch` | canton, NUTS-3 (`CH013` Geneva) | SWISSIMAGE, 10 cm | swissSURFACE3D | validated on five zones |
| Netherlands | `nl` | COROP region, NUTS-3 (`NL329` Groot-Amsterdam) | Beeldmateriaal HR, 5-8 cm | AHN | validated on five zones |
| Estonia | `ee` | NUTS-3 region (`EE001` Põhja-Eesti) | Maa- ja Ruumiamet, 20 cm | LOD2 building models | validated on five zones |
| United States, New York City | `us-nyc` | borough, county FIPS (`36081` Queens) | NYS orthoimagery, 15 cm | none (tilt imputed) | pipeline tested |
| United States, Massachusetts | `us-ma` | county FIPS (`25025` Suffolk, Boston) | MassGIS, 15 cm | none (tilt imputed) | pipeline tested |
| United States, Connecticut | `us-ct` | planning region FIPS (`09170` South Central) | CT ECO, 7.5 cm | CT ECO 2023 LiDAR | pipeline tested |
| Poland | `pl` | subregion, NUTS-3 (`PL911` Miasto Warszawa) | GUGiK orthophotomap, 25 cm | none (tilt imputed) | validated on five zones |
| Germany, North Rhine-Westphalia | `de-nw` | Kreis, NUTS-3 (`DEA23` Köln) | Geobasis NRW DOP10, 10 cm | DOM1 (Geobasis NRW) | validated on five zones |

Sources, layers and licences country by country: [Country equivalences](countries.md).
A country missing, or a service that broke or moved: see
[Adding a country](adding-a-country.md), pull requests welcome.

### Running the full pipeline

The image of the branch holds every profile; the country is chosen at launch
with `REGION`. Outputs go to `/workspace/output`, the national datasets
downloaded once (swissTLM3D, Estonian LOD2) to `/workspace/downloads`, kept
across runs.

```bash
IMAGE=ghcr.io/gabrielkasmi/deeppvmapper:country-agnostic
WS=/path/to/workspace

# France: Bouches-du-Rhône
docker run --gpus all -v $WS:/workspace -e DEPTS="013:2024" $IMAGE

# Switzerland: Geneva
docker run --gpus all -v $WS:/workspace -e REGION=ch -e DEPTS="CH013:2023" $IMAGE

# Netherlands: Groot-Amsterdam
docker run --gpus all -v $WS:/workspace -e REGION=nl -e DEPTS="NL329:2026" $IMAGE

# Estonia: Tallinn (the city, within Põhja-Eesti)
docker run --gpus all -v $WS:/workspace -e REGION=ee -e DEPTS="EE001:2025" \
    -e BBOX=24.60,59.37,24.95,59.47 $IMAGE

# United States, New York City: Queens
docker run --gpus all -v $WS:/workspace -e REGION=us-nyc -e DEPTS="36081:2024" $IMAGE

# United States, Massachusetts: Suffolk County (Boston)
docker run --gpus all -v $WS:/workspace -e REGION=us-ma -e DEPTS="25025:2025" $IMAGE

# United States, Connecticut: downtown New Haven (tiles of ~300 MB each,
# ~520 MB per km²: a bbox keeps the download small)
docker run --gpus all -v $WS:/workspace -e REGION=us-ct -e DEPTS="09170:2023" \
    -e BBOX=-72.94,41.295,-72.91,41.32 $IMAGE

# Poland: central Warsaw (the GUGiK servers give ~2 MB/s: a bbox keeps the
# download short)
docker run --gpus all -v $WS:/workspace -e REGION=pl -e DEPTS="PL911:2024" \
    -e BBOX=20.90,52.15,21.10,52.27 $IMAGE

# Germany, North Rhine-Westphalia: central Köln (the year caps the flight
# year, which varies by area: 2025 here)
docker run --gpus all -v $WS:/workspace -e REGION=de-nw -e DEPTS="DEA23:2025" \
    -e BBOX=6.88,50.88,7.05,50.99 $IMAGE
```

Options, as environment variables (`-e`):

- `BBOX=lon_min,lat_min,lon_max,lat_max`: a part of the zone only;
- `MAX_TILES=10`: a quick test on the first 10 tiles;
- `STEPS=3`: characterization and post-processing only, from the existing
  `arrays_{zone}_{year}.geojson` (no download, CPU is enough);
- several zones: `DEPTS="CH013:2023 CH011:2023"`, run one after the other.

Without `DEPTS`, the container stays idle (on RunPod: connect over SSH and run
`REGION=ch DEPTS="CH013:2023" /opt/deeppvmapper/run.sh` by hand, in `tmux`).

## Detailed principle

What is specific to a country lives in a **country profile**,
`regions/{name}.yml`, selected by `region:` in `config.yml`. The pipeline
itself knows no country.

| Where | What it describes | Examples |
|---|---|---|
| `regions/{name}.yml` | the country: how to get and read its imagery, what a zone is, its reference layers, the default parameters of the characterization | CRS, imagery download, zone polygons, DSM services, building / car park / PV plant layers |
| `config.yml` | the run: which zone and year, the model, the hardware | `region`, model weights, workers, `downloads_dir`; a DSM key set here wins over the profile |

A section missing from a profile falls back to the generic behaviour: no
reference layer for a role, the check is skipped; no surface model, the tilt
is imputed (`tilt_method`).

Adding a country means adding a profile, as long as its imagery comes through
an access mode the pipeline has (below). A new protocol means new code, added
when a country needs it.

### Zones

The zone is the unit of a run and of its outputs.

- France: a département (`--dpt 13`, `DEPTS="013:2024"`), as before.
- Switzerland: a canton, by its NUTS-3 code (`CH013` Geneva, `CH021` Bern…).
  The polygon comes from the Eurostat GISCO NUTS-3 file, downloaded once into
  `temp/zones/`; the tiles intersecting it (500 m buffer) are downloaded.
- Anywhere: a bbox (`--bbox lon_min,lat_min,lon_max,lat_max`, `BBOX=` in
  `run.sh`).

NUTS-3 is the département in France and the canton in Switzerland; another
European profile can reuse it (`zone.polygons: {source: nuts3}`), or point to
its own polygon file (`{url, id}`).

### Imagery

**Acquisition** (country-specific) puts the tiles of the zone on disk:

| `imagery.download.kind` | How | Used by |
|---|---|---|
| `ign-bdortho` | BD ORTHO archive of the département (JP2 tiles) | `fr` |
| `stac` | STAC items intersecting the zone, assets downloaded (COG / GeoTIFF) | `ch` (SWISSIMAGE 10 cm) |
| `grid` | regular grid of tiles in the profile CRS at a templated URL (`{year}`, `{x}`, `{y}`: lower-left corner); the cells intersecting the zone, a cell without a tile (404) skipped | `nl` (Beeldmateriaal HR, 1 km GeoTIFF) |
| `ee-maaamet` | Estonian orthophoto, 5 km map sheets; per sheet the newest flight of the year or before, the file name read from the sheet's listing page | `ee` (Maa- ja Ruumiamet, 20 cm GeoTIFF) |
| `gugik-orto` | Polish orthophotomap, 1:5000 map sheets listed with their link by the GUGiK sheet index WFS (one layer per year); per place the newest RGB sheet of the year or before (`lookback` years), at its own pixel size | `pl` (GUGiK, 25 cm GeoTIFF) |
| `file-list` | one file per grid cell, named in a folder listing (HTML, XML, JSON) with the cell (`x`, `y`) and the year in the name (`pattern`, a regex); the newest file of the year or before per cell; conformed to RGB GeoTIFF | `de-nw` (Geobasis NRW DOP10, 1 km JP2) |
| `zip-index` | tiles inside a large remote zip, selected with the tile index inside it, read with HTTP range requests (not the whole archive); reprojected to the working CRS | `us-nyc` (NYS orthoimagery, one zip per borough) |
| `tile-index` | a tile index with one download link per tile, as a zipped shapefile or an ArcGIS layer queried by the zone extent; several tiles at a time (`workers`), reprojected when needed | `us-ma` (MassGIS 2025, JP2 tiles), `us-ct` (CT ECO download grid, GeoTIFF tiles) |
| `none` | the tiles are already in `source_images_dir` | any |

```
python download_images.py 017 2024                 # France
python download_images.py CH013 2023 --region ch   # Geneva
DEPTS="CH013:2023" REGION=ch ./run.sh              # full run
DEPTS="NL329:2026" REGION=nl ./run.sh              # Groot-Amsterdam
DEPTS="EE008:2025" REGION=ee BBOX=26.60,58.33,26.85,58.42 ./run.sh   # Tartu
DEPTS="36081:2024" REGION=us-nyc ./run.sh                          # Queens
```

**Ingestion** (common) reads any folder of tiles that meets the input contract:

- georeferenced rasters readable by GDAL, one tile per file;
- in the working CRS of the profile (projected, metres);
- RGB, 8 bits.

The tiles are checked when indexed. A tile outside the contract stops the
run, with the GDAL command that fixes it (`gdalwarp`, `gdal_translate`).

### GSD

The profile declares the native GSD of its imagery (`imagery.gsd`: BD ORTHO
0.20 m, SWISSIMAGE 0.10 m). The tiles are read as they are, and the model
runs on them whatever the GSD it was trained at (0.20 m): a Swiss run feeds
10 cm images to a 20 cm model. No resampling, no check.

A finer GSD means more pixels per km² (×4 from 0.2 m to 0.1 m), so more GPU
time. The polygons, the areas and everything downstream are in metres and do
not depend on the GSD.

### Surface models and reference layers

- **Surface models**: any [pypvroof](https://github.com/gabrielkasmi/pypvroof#covered-countries)
  service (`dsm.primary`, `dsm.fallback`), `auto` (the service covering the
  zone) or `none`; `default_tilt` when nothing is measured.
- **Reference layers**, per role (`buildings`, `parkings`, `solar_farms`,
  `rooftop_plants`). What a role means is common to every country; how a
  country serves it is set by the profile:
    - `wfs`: an OGC WFS 2.0 service, queried by bbox (France: BD TOPO),
      in GeoJSON or, with `output_format`, GML (North Rhine-Westphalia: ALKIS);
    - `download`: the same, on a national dataset a country only publishes
      as a file (Switzerland: swissTLM3D, a 10 GB GeoPackage). Downloaded once
      into `downloads_dir`, kept across zones and runs, then read by bbox;
    - `osm`: a tag filter on the Geofabrik extract of `osm.extract`.

  The sources of a role are combined with OR.

### Profiles

The layer-by-layer comparison of the profiles: [Country equivalences](countries.md).

| Profile | Imagery | Zone | Surface model | Layers |
|---|---|---|---|---|
| `fr` | BD ORTHO 20 cm, `ign-bdortho` | département | LiDAR HD, then MNS Correl | BD TOPO (WFS) + OSM |
| `ch` | SWISSIMAGE 10 cm, `stac` | canton (NUTS-3) | swissSURFACE3D | swissTLM3D (`download`: buildings, car parks) + OSM; PV plants from OSM |
| `nl` | Beeldmateriaal HR 5-8 cm, `grid` | COROP region (NUTS-3) | AHN | BAG (WFS, buildings); car parks and PV plants from OSM |
| `ee` | Maa- ja Ruumiamet 20 cm, `ee-maaamet` | NUTS-3 region | LOD2 building models (`lod2`, not pypvroof) | ETAK (WFS, buildings); car parks and PV plants from OSM |
| `us-nyc` | NYS orthoimagery 15 cm, `zip-index` | borough (county FIPS) | none (tilt imputed) | OSM |
| `us-ma` | MassGIS 15 cm, `tile-index` | county (FIPS) | none (tilt imputed) | OSM |
| `us-ct` | CT ECO 7.5 cm, `tile-index` | planning region (FIPS) | `us-ct`: 2023 LiDAR (pypvroof 0.4.0) | OSM |
| `pl` | GUGiK orthophotomap 25 cm, `gugik-orto` | subregion (NUTS-3) | none (tilt imputed) | OSM |
| `de-nw` | Geobasis NRW DOP10 10 cm, `file-list` | Kreis (NUTS-3) | `de-nw`: DOM1 | ALKIS (WFS in GML, buildings); car parks and PV plants from OSM |

### Outputs

The same three files as in France, named after the zone and the year:
`arrays_{zone}_{year}.geojson` (segmentation),
`arrays_characteristics_{zone}_{year}.geojson` and
`characteristics_{zone}_{year}.csv` (e.g. `characteristics_CH013_2023.csv`).

The schema does not change. Outside France, `lidar_status` and
`correl_status` are the status of the primary and fallback surface models.
Values added: `lidar_status = no_service` (no surface model) and
`tilt_method = default` (`default_tilt`).
