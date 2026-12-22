# Adding a country

A country is a **profile**, `regions/{name}.yml`: where its imagery comes
from, what a zone is, where its reference layers come from, and which surface
model gives the roof tilt. The pipeline itself knows no country. Most
countries need nothing but the profile; a new imagery protocol needs a small
download module.

!!! tip "Pull requests welcome"
    A service moved or broke, a country publishes a newer or better source, or
    you want to add a country: open an
    [issue](https://github.com/gabrielkasmi/deeppvmapper/issues) or a pull
    request. Fixing a moved service is usually a one-line change of a URL in
    the profile.

## 1. Check the sources

| Input | Needed | Notes |
|---|---|---|
| Orthoimagery | yes | open licence; RGB; tiles downloadable, or a service that returns them; 50 cm or finer as a rule of thumb for rooftop PV ([Li et al., 2021](https://doi.org/10.1016/j.adapen.2021.100057)), the models being trained at 20 cm and finer imagery read as is |
| Zones | yes | NUTS-3 (Europe, built in), or any polygon file with an id field, or a bbox |
| Reference layers | recommended | buildings (to drop detections off roofs), car parks, PV plants; a national database (WFS or file) and/or OSM |
| Surface model | optional | a DSM (LiDAR) at 1 m or finer for the tilt and azimuth; without one, the tilt is imputed |

Start from the closest existing profile (see [Country equivalences](countries.md)):
`nl.yml` (WFS + grid of tiles), `ch.yml` (STAC + national file),
`us-ma.yml` (tile index, OSM only).

## 2. Write the profile

`regions/{name}.yml`, section by section:

| Section | What | Where it is used |
|---|---|---|
| `name`, `description` | profile name (`REGION=name`) | `scripts/src/region.py` |
| `crs` | working CRS, projected, in metres (EPSG code); every tile ends up in it | everywhere |
| `zone` | `label`, `normalize`, `polygons`: `{source: nuts3, prefix: XX}` or `{url, id, prefix}` (zipped shapefile, GeoPackage…) | `region.zone_geometry` |
| `imagery` | `gsd` (native, declared), `tile_index` (`raster-folder`), `bands`, `download` (below) | `download_images.py`, `scripts/src/sources/` |
| `dsm` | `primary`, `fallback` (pypvroof services, `lod2` or `none`), `date_column`, `default_tilt` | `scripts/pipeline_components/aggregation.py` |
| `osm` | `extract`: the Geofabrik path (`europe/netherlands`, `north-america/us/connecticut`), or a mapping zone code prefix → path (`es`: NUTS-2 → `europe/spain/madrid`…) | car parks, PV plants, buildings |
| `layers` | per role (`buildings`, `parkings`, `solar_farms`, `rooftop_plants`), a list of sources, combined with OR: `wfs`, `arcgis`, `catastro-atom`, `download`, `osm` | `scripts/src/layers.py` |

### Imagery: pick a download kind

| The country publishes | `imagery.download` | Example |
|---|---|---|
| tiles on a regular grid at a templated URL | `kind: files`, `catalog: grid` | `nl`, `de-mv` |
| a folder listing naming the tile files | `kind: files`, `catalog: listing` | `de-nw` |
| a tile index (WFS, ArcGIS layer or file) with a link per tile | `kind: files`, `catalog: index` | `pl`, `us-ma`, `us-ct` |
| a STAC API with the tiles as assets | `kind: files`, `catalog: stac` | `ch` |
| a WMS or a WCS only | `kind: service`, `protocol: wms` or `wcs` | `es`, `be-bru` |
| big zips holding the tiles (with an index, or georeferenced tiles) | `kind: zip-index` (`whole: true` if the server has no range requests) | `us-nyc`, `be-wal` |
| something else (order API, per-sheet listing, national archive...) | `kind: custom`, `module: {name}/source.py` | `fr`, `ee`, `be-vlg` |

Most countries are a profile only, without code (`de-mv`, `de-nw`, `pl`,
`be-wal`). Tiles are kept as delivered (4-band tiles keep their bands, the
pipeline reads `bands`); tiles in another CRS are reprojected to `crs`
(lossless JPEG 2000), uncompressed GeoTIFFs compressed with Deflate.

A **new imagery campaign** of a supported source is a new entry of the
profile, not code: a year in `urls` (`grid`, `zip-index`), `coverages`
(`wcs`) or `products` (custom modules); the `index` and `listing` catalogues
find the newest flights by themselves.

For **another protocol** that fits no generic kind, write a **custom source
module** at `regions/{name}/source.py`. It implements one of two entry
points:

- `tiles(spec, zone) -> [Tile, ...]` — returns the tiles of the zone; the
  shared fetch loop (`sources/fetch.py`) downloads them (resume, CRS check,
  reprojection included). Use this when each tile is a separate file/URL.
- `download(zone, year, output_dir, spec)` — manages the whole download
  itself. Use this when the source delivers one archive per zone (e.g. the
  French BD ORTHO 7z).

The profile references it:
```yaml
imagery:
  download:
    kind: custom
    module: {name}/source.py
    # ... any spec your module needs, passed as the `spec` argument
```

See `regions/ee/source.py` (per-sheet listing), `regions/be-vlg/source.py`
(order API + zip extraction) or `regions/fr/source.py` (7z archive) for
examples. Add a test in `tests/test_sources.py`.

### Reference layers

- **WFS** (`kind: wfs`, `url`, `typename`, `geometry`, `id`): check the
  service's page cap (`page_size`; PDOK caps at 1000) and that the bbox comes
  back with features (some services expect the axis order of the CRS).
- **ArcGIS layer** (`kind: arcgis`, `url` of the `.../MapServer/{layer}`,
  `id`), for a geoportal without a WFS: set `page_size` to the service's
  `maxRecordCount`.
- **National file** (`kind: download`): downloaded once into
  `downloads_dir` (`DOWNLOADS_DIR`), read by bbox.
- **OSM** (`kind: osm`, `tags`, `not_tags`): from the extract of `osm.extract`.
- **Another protocol**: a small layer module (`es`: `catastro-atom`,
  `scripts/src/layers_catastro.py`, files per municipality from an ATOM
  feed) and its branch in `layers.build()`.

A role without a source is skipped (no building check, for instance).

### Surface model

- A DSM already in [pypvroof](https://github.com/gabrielkasmi/pypvroof#covered-countries):
  set `dsm.primary` to its name.
- A DSM not in pypvroof (WCS, STAC + COG, ArcGIS ImageServer): add it to
  pypvroof first (usually one catalogue entry, see its CONTRIBUTING), then use
  its name here.
- Another source of roof planes (Estonia: LOD2 building models): handled in
  DeepPVMapper (`scripts/src/lod2.py`), as `dsm.primary: lod2`.
- Nothing: `primary: none` and a `default_tilt` (or `null`: median of the run).

## 3. Test

```bash
python -m pytest tests                              # add the profile to the list of test_region.py
REGION=xx DEPTS="XX123:2025" BBOX=... MAX_TILES=10 ./run.sh   # a few tiles
```

Check in the log: the tiles downloaded and indexed, the number of buildings
per tile, the share of detections off buildings (a high share often means a
reference layer is incomplete or the WFS paging is cut), the tilt sources.
Then run a few full zones.

## 4. Document and open the pull request

- Add a row to each table of [Country equivalences](countries.md), and a line
  under its Notes if the country has a particularity.
- Add the country to the Quickstart of [Outside France](country-agnostic.md)
  (supported countries, one `docker run` example).
- Open the pull request with the zones tested and what the log showed.
