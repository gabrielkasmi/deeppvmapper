# Running outside France

!!! warning "Work in progress"
    
Branch `country-agnostic`. France runs as before (profile `fr`, the default). 
The models were trained on the BD ORTHO only: outside France they run zero-shot.

The branch will be merged once the detection models will also
support countries outside France.

## Quickstart

### Supported countries

| Country / region | Profile (`REGION`) | Zone (`ZONES=zone:year`) | Imagery | Surface model | Status |
|---|---|---|---|---|---|
| France | `fr` (default) | département (`013`) | BD ORTHO, 20 cm | LiDAR HD, then MNS Correl | production |
| Switzerland | `ch` | canton, NUTS-3 (`CH013` Geneva) | SWISSIMAGE, 10 cm | swissSURFACE3D | validated on five zones |
| Netherlands | `nl` | COROP region, NUTS-3 (`NL329` Groot-Amsterdam) | Beeldmateriaal HR, 5-8 cm | AHN | validated on five zones |
| Estonia | `ee` | NUTS-3 region (`EE001` Põhja-Eesti) | Maa- ja Ruumiamet, 20 cm | LOD2 building models | validated on five zones |
| Belgium, Wallonia | `be-wal` | arrondissement, NUTS-3 (`BE332` Liège) | SPW orthophotos, 25 cm | none (tilt imputed) | validated on five zones |
| Spain | `es` | province, NUTS-3 (`ES300` Madrid) | PNOA máxima actualidad, 25 / 15 cm | none (tilt imputed) | validated on five zones |
| Belgium, Flanders | `be-vlg` | arrondissement, NUTS-3 (`BE234` Gent) | Digitaal Vlaanderen winter mosaic, 15 cm | DHMV II | validated on five zones |
| United States, New York City | `us-nyc` | borough, county FIPS (`36081` Queens) | NYS orthoimagery, 15 cm | none (tilt imputed) | pipeline tested |
| United States, Massachusetts | `us-ma` | county FIPS (`25025` Suffolk, Boston) | MassGIS, 15 cm | none (tilt imputed) | pipeline tested |
| United States, Connecticut | `us-ct` | planning region FIPS (`09170` South Central) | CT ECO, 7.5 cm | CT ECO 2023 LiDAR | pipeline tested |
| Germany, Mecklenburg-Vorpommern | `de-mv` | Kreis, NUTS-3 (`DE803` Rostock) | LAiV DOP20, 20 cm | LAiV DOM1 | validated on five zones |
| Poland | `pl` | subregion, NUTS-3 (`PL911` Miasto Warszawa) | GUGiK orthophotomap, 25 cm | GUGiK NMPT | validated on five zones |
| Germany, North Rhine-Westphalia | `de-nw` | Kreis, NUTS-3 (`DEA23` Köln) | Geobasis NRW DOP10, 10 cm | DOM1 (Geobasis NRW) | validated on five zones |
| Belgium, Brussels-Capital Region | `be-bru` | commune, NIS code (`21004` Bruxelles / Brussel) | UrbIS orthophoto, 5 cm | DHMV II (Flanders, covers Brussels) | validated on five zones |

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
docker run --gpus all -v $WS:/workspace -e ZONES="013:2024" $IMAGE

# Switzerland: Geneva
docker run --gpus all -v $WS:/workspace -e REGION=ch -e ZONES="CH013:2023" $IMAGE

# Netherlands: Groot-Amsterdam
docker run --gpus all -v $WS:/workspace -e REGION=nl -e ZONES="NL329:2026" $IMAGE

# Estonia: Tallinn (the city, within Põhja-Eesti)
docker run --gpus all -v $WS:/workspace -e REGION=ee -e ZONES="EE001:2025" \
    -e BBOX=24.60,59.37,24.95,59.47 $IMAGE

# Belgium, Wallonia: Liège (the city, within the arrondissement); the first
# zone of a province downloads the province zip (up to 41 GB) once
docker run --gpus all -v $WS:/workspace -e REGION=be-wal -e ZONES="BE332:2026" \
    -e BBOX=5.50,50.58,5.68,50.68 $IMAGE

# Spain: Madrid (the city; 2023 = year of the newest PNOA flight there)
docker run --gpus all -v $WS:/workspace -e REGION=es -e ZONES="ES300:2023" \
    -e BBOX=-3.75,40.38,-3.63,40.47 $IMAGE

# Belgium, Flanders: Gent (one 1:50 000 map sheet, ~4.3 GB, downloaded whole)
docker run --gpus all -v $WS:/workspace -e REGION=be-vlg -e ZONES="BE234:2026" \
    -e BBOX=3.65,50.99,3.80,51.08 $IMAGE

# United States, New York City: Queens
docker run --gpus all -v $WS:/workspace -e REGION=us-nyc -e ZONES="36081:2024" $IMAGE

# United States, Massachusetts: Suffolk County (Boston)
docker run --gpus all -v $WS:/workspace -e REGION=us-ma -e ZONES="25025:2025" $IMAGE

# United States, Connecticut: downtown New Haven (tiles of ~300 MB each,
# ~520 MB per km²: a bbox keeps the download small)
docker run --gpus all -v $WS:/workspace -e REGION=us-ct -e ZONES="09170:2023" \
    -e BBOX=-72.94,41.295,-72.91,41.32 $IMAGE

# Germany, Mecklenburg-Vorpommern: Rostock (tiles of ~420 MB each, ~105 MB
# per km²)
docker run --gpus all -v $WS:/workspace -e REGION=de-mv -e ZONES="DE803:2024" \
    -e BBOX=12.02,54.05,12.20,54.13 $IMAGE

# Poland: central Warsaw (the GUGiK servers give ~2 MB/s: a bbox keeps the
# download short)
docker run --gpus all -v $WS:/workspace -e REGION=pl -e ZONES="PL911:2024" \
    -e BBOX=20.90,52.15,21.10,52.27 $IMAGE

# Germany, North Rhine-Westphalia: central Köln (the year caps the flight
# year, which varies by area: 2025 here)
docker run --gpus all -v $WS:/workspace -e REGION=de-nw -e ZONES="DEA23:2025" \
    -e BBOX=6.88,50.88,7.05,50.99 $IMAGE

# Belgium, Brussels-Capital Region: Schaerbeek
docker run --gpus all -v $WS:/workspace -e REGION=be-bru -e ZONES="21015:2024" $IMAGE
```

Options, as environment variables (`-e`):

- `BBOX=lon_min,lat_min,lon_max,lat_max`: a part of the zone only;
- `MAX_TILES=10`: a quick test on the first 10 tiles;
- `STEPS=3`: characterization and post-processing only, from the existing
  `arrays_{zone}_{year}.geojson` (no download, CPU is enough);
- several zones: `ZONES="CH013:2023 CH011:2023"`, run one after the other.

Without `ZONES`, the container stays idle (on RunPod: connect over SSH and run
`REGION=ch ZONES="CH013:2023" python3 /opt/deeppvmapper/run.py` by hand, in `tmux`).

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

### Configuration precedence

Settings are resolved in three levels, from highest to lowest priority:

1. **`config.yml`** — the run configuration. Any key set here wins over the
   profile. This is where you override a profile default for a specific run
   (e.g. `dsm_service: none` to skip the surface model, `region: ch` to
   select a profile, `crs: 32631` to force a working CRS).
2. **Region profile** (`regions/{name}.yml`) — the country defaults. Used
   when `config.yml` does not set the key. This is where the country's normal
   configuration lives (its CRS, imagery source, surface models, layers).
3. **Built-in defaults** — hardcoded fallbacks in the code (e.g.
   `dsm_workers: 8`, `kwp_min: 1.0`, `building_filter: drop`). Used when
   neither `config.yml` nor the profile set the key.

Keys that exist in both `config.yml` and the profile and are resolved with
this precedence: `crs`, `dsm_service` / `dsm.primary`, `dsm_fallback_service`
/ `dsm.fallback`, `dsm_workers` / `dsm.workers`, `default_tilt`, `tile_index`,
`downloads_dir`.

Keys that only exist in `config.yml` (run-specific, never in a profile):
model weights (`hf_repo`, `hf_revision`), batch sizes
(`cls_batch_size`, `seg_batch_size`), thresholds (`cls_threshold`,
`seg_threshold`), hardware (`device`, `amp`, `decoder`, `decode_workers`),
post-processing switches (`building_filter`, `solar_farm_filter`,
`kwp_min`, `kwp_max`, `split_rules`, `carport_merge`...), paths
(`source_images_dir`, `temp_dir`, `outputs_dir`).

Keys that only exist in the profile (country-specific, never in `config.yml`):
`zone` (label, normalize, polygons), `imagery` (gsd, bands, download),
`osm.extract`, `layers` (the reference layer sources per role), `dsm.date_column`,
`dsm.date_column`.

### Zones

The zone is the unit of a run and of its outputs.

- France: a département (`--dpt 13`, `ZONES="013:2024"`), as before.
- Switzerland: a canton, by its NUTS-3 code (`CH013` Geneva, `CH021` Bern…).
  The polygon comes from the Eurostat GISCO NUTS-3 file, downloaded once into
  `temp/zones/`; the tiles intersecting it (500 m buffer) are downloaded.
- Anywhere: a bbox (`--bbox lon_min,lat_min,lon_max,lat_max`, `BBOX=` in
  `run.py`).

NUTS-3 is the département in France and the canton in Switzerland; another
European profile can reuse it (`zone.polygons: {source: nuts3}`), or point to
its own polygon file (`{url, id}`).

### Imagery

**Acquisition** (country-specific) puts the tiles of the zone on disk
(`scripts/src/sources/`). A source is a catalogue listing the tiles of the
zone; one loop fetches them (`workers` at a time, resuming a stopped
download) and keeps each tile **as the source delivers it** (format,
compression, bands, native resolution). Only two cases are rewritten, both
losslessly: a tile in another CRS, reprojected at its native resolution into
a lossless JPEG 2000, and an uncompressed GeoTIFF, compressed with Deflate.

| `imagery.download.kind` | How | Used by |
|---|---|---|
| `files` | one downloadable file per tile (or a zip holding one), found by a `catalog`: `grid` (a URL template per cell of a regular grid of the profile CRS: `{year}`, `{x}`, `{y}` lower-left corner, `{x_km}`, `{y_km}`; a cell without a file, HTTP 404, skipped), `listing` (a folder listing naming every file, the cell and the year in the name: `pattern`, a regex), `index` (a vector layer with one link per tile, read like a reference layer: `wfs`, `arcgis` or `download`, `'{year}'` allowed in it; `url_field`, `year_field`, `pixel_field`), `stac` (the items of a STAC collection intersecting the zone) | `nl`, `de-mv` (`grid`), `de-nw` (`listing`), `pl`, `us-ma`, `us-ct` (`index`), `ch` (`stac`) |
| `service` | a grid of cells (`size_m`) cut from an OGC service, one request per cell: `protocol: wms` (GetMap `image/tiff`, each cell at the native resolution of the flight under it when a footprint layer gives it, `native`) or `protocol: wcs` (GetCoverage of the coverage of the year, `coverages`, compressed by the server, `compression`, default lossless Deflate); a cell outside the coverage skipped | `es` (`wms`), `be-bru` (`wcs`) |
| `zip-index` | tiles inside a large zip per zone or per group of zones (`urls` keyed by zone code or prefix), read with HTTP range requests, or with `whole: true` downloaded once into `downloads_dir` (servers without range requests); tiles picked with the zip's tile index, or by their extent | `us-nyc` (one zip per borough), `be-wal` (one zip per province, `whole`) |
| `custom` | a profile-local module at `regions/{module}` implementing `tiles(spec, zone)` (shared fetch loop) or `download(zone, year, output_dir, spec)` (self-managed). For access patterns that fit no generic kind: order APIs, per-sheet listings, national archives | `fr` (`fr/source.py`: BD ORTHO 7z), `ee` (`ee/source.py`: per-sheet listing), `be-vlg` (`be-vlg/source.py`: order API) |
| `none` | the tiles are already in `source_images_dir` | any |

With a flight year per tile (`listing`, `index` with `year_field`, custom
modules that set `Tile.year`), a year means: per place, the newest tile flown
that year or before (`lookback` years at most), at its own pixel size.

```
python download_images.py 017 2024                 # France
python download_images.py CH013 2023 --region ch   # Geneva
ZONES="CH013:2023" REGION=ch python3 run.py              # full run
ZONES="NL329:2026" REGION=nl python3 run.py              # Groot-Amsterdam
ZONES="EE008:2025" REGION=ee BBOX=26.60,58.33,26.85,58.42 python3 run.py   # Tartu
ZONES="36081:2024" REGION=us-nyc python3 run.py                          # Queens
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
    - `arcgis`: a layer of an ArcGIS REST MapServer / FeatureServer, queried
      by bbox, for geoportals without a WFS (Wallonia: PICC);
    - `download`: the same, on a national dataset a country only publishes
      as a file (Switzerland: swissTLM3D, a 10 GB GeoPackage). Downloaded once
      into `downloads_dir`, kept across zones and runs, then read by bbox;
    - `osm`: a tag filter on the Geofabrik extract of `osm.extract`.

  The sources of a role are combined with OR.

### Profiles

The layer-by-layer comparison of the profiles: [Country equivalences](countries.md).

| Profile | Imagery | Zone | Surface model | Layers |
|---|---|---|---|---|
| `fr` | BD ORTHO 20 cm, `custom` (`fr/source.py`) | département | LiDAR HD, then MNS Correl | BD TOPO (WFS) + OSM |
| `ch` | SWISSIMAGE 10 cm, `files` (`stac`) | canton (NUTS-3) | swissSURFACE3D | swissTLM3D (`download`: buildings, car parks) + OSM; PV plants from OSM |
| `nl` | Beeldmateriaal HR 5-8 cm, `files` (`grid`) | COROP region (NUTS-3) | AHN | BAG (WFS, buildings); car parks and PV plants from OSM |
| `ee` | Maa- ja Ruumiamet 20 cm, `custom` (`ee/source.py`) | NUTS-3 region | LOD2 building models (`lod2`, not pypvroof) | ETAK (WFS, buildings); car parks and PV plants from OSM |
| `be-wal` | SPW orthophotos 25 cm, `zip-index` (province zips, `whole`) | arrondissement (NUTS-3) | none (tilt imputed) | PICC (`arcgis`, buildings); car parks and PV plants from OSM |
| `es` | PNOA máxima actualidad 25 / 15 cm, `service` (`wms`) | province (NUTS-3) | none (tilt imputed) | Catastro (`catastro-atom`, buildings) + OSM; car parks and PV plants from OSM |
| `be-vlg` | Digitaal Vlaanderen 15 cm, `custom` (`be-vlg/source.py`) | arrondissement (NUTS-3) | DHMV II (`be-flanders`) | GRB (WFS, buildings); car parks and PV plants from OSM |
| `us-nyc` | NYS orthoimagery 15 cm, `zip-index` | borough (county FIPS) | none (tilt imputed) | OSM |
| `us-ma` | MassGIS 15 cm, `files` (`index`) | county (FIPS) | none (tilt imputed) | OSM |
| `us-ct` | CT ECO 7.5 cm, `files` (`index`) | planning region (FIPS) | `us-ct`: 2023 LiDAR (pypvroof 0.4.0) | OSM |
| `de-mv` | LAiV DOP20 20 cm, `files` (`grid`) | Kreis (NUTS-3) | `de-mv`: DOM1 | ALKIS (WFS, GML, buildings); car parks and PV plants from OSM |
| `pl` | GUGiK orthophotomap 25 cm, `files` (`index`) | subregion (NUTS-3) | `pl`: NMPT (GUGiK) | OSM |
| `de-nw` | Geobasis NRW DOP10 10 cm, `files` (`listing`) | Kreis (NUTS-3) | `de-nw`: DOM1 | ALKIS (WFS in GML, buildings); car parks and PV plants from OSM |
| `be-bru` | UrbIS orthophoto 5 cm, `service` (`wcs`) | commune (NIS code) | `be-flanders`: DHMV II DSM | UrbIS buildings (WFS); car parks and PV plants from OSM |

### Outputs

The same three files as in France, named after the zone and the year:
`arrays_{zone}_{year}.geojson` (segmentation),
`arrays_characteristics_{zone}_{year}.geojson` and
`characteristics_{zone}_{year}.csv` (e.g. `characteristics_CH013_2023.csv`).

The schema does not change. Outside France, `lidar_status` and
`correl_status` are the status of the primary and fallback surface models.
Values added: `lidar_status = no_service` (no surface model) and
`tilt_method = default` (`default_tilt`).
