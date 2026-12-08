# Running outside France (country-agnostic pipeline)

!!! warning "Feasibility study, branch `country-agnostic`"
    Code refactored and unit-tested (84 tests, no network, no GPU). Nothing has
    been run end to end outside France yet, and the GDAL / GPU paths (tile
    index, decoding, resampling, WMS download) have not been run on real tiles.

## In short

- **The plumbing can be made country-agnostic, and it is in this branch.** The
  steps no longer contain any URL, CRS, layer name or zone code. All of that
  lives in a *region profile* (`regions/{name}.yml`), chosen with `region:` in
  `config.yml`. The default `fr` profile reproduces the IGN behaviour
  (BD ORTHO, LiDAR HD, MNS Correl, BD TOPO, OSM).
- **The blocker is not the code: it is the imagery and the models.** No free
  20 cm orthophoto covers the whole world. The classification and segmentation
  models were trained on BD ORTHO only, so another country's imagery (sensor,
  season, sun angle, building lean, compression) is a *domain shift*. It has to
  be measured on labelled samples before any run is published. This is the v3
  topic (new model, multi-country).
- **Generic services cover the post-processing well** (OSM for car parks and PV
  plants; OSM / Overture / Microsoft / Google footprints for buildings).
  **Surface models are the weak link**: open LiDAR DSMs exist only in some
  countries (pypvroof already has NL, BE-Flanders, England, two German Länder,
  PL, NO, CH). Elsewhere, tilt falls back to imputation, then to a default
  tilt.

## 1. Where the code was France-specific, and the abstraction now

| Step | Before (hard-coded) | Abstraction in the branch |
|---|---|---|
| Download | `download_images.py`: BD ORTHO archive of a department | `scripts/src/sources.py`: `ign-bdortho` (unchanged code, `sources_ign.py`), `stac`, `wms`, `none`. The CLI stays the same for France |
| Tile list | `dalles.shp` (field `NOM`) + `.jp2` | `imagery.TileIndex`: `ign-dalles` or `raster-folder` (any GDAL raster; footprint read from the file). Built once, cached in `temp_dir` |
| Decoding | JP2 at native resolution, 3 bands | `imagery.read_tile`: chosen bands, **resampled (average) to the model's GSD** (0.2 m). The nvJPEG2000 GPU path is kept for native-resolution JP2 |
| Input checks | none | CRS of the tiles = working CRS (tolerant: Lambert 93 v1 / v2b accepted), 8-bit, enough bands. Explicit error message with the `gdal` command to fix it |
| Patch georeferencing | `EPSG:2154` | the region's CRS |
| Geometries, merge, buffers | Lambert 93 | the region's working CRS (projected, metres) |
| Surface models | `fr-lidar` → `fr-correl` | `dsm.primary` / `dsm.fallback` of the profile: any pypvroof service, `auto` (catalogue entry covering the zone) or `none` |
| DSM date (outdated LiDAR check) | `meta_date_fin_acquisition` | `dsm.date_column`. The check is skipped when the DSM or the buildings layer has no date |
| Tilt imputation | size-class median of the LiDAR tilts | unchanged, plus `default_tilt` when nothing was measured (country without a DSM) |
| Buildings, car parks, PV plants | BD TOPO WFS + OSM car parks (special code) | `layers.py`: one `fetch(bbox)` contract with three kinds (`wfs`, `osm`, `file`). Each role (`buildings`, `parkings`, `solar_farms`, `rooftop_plants`) is a list of sources combined with OR |
| OSM | car parks only, France regions | any tag filter, any Geofabrik extract or URL. All the OSM layers come out of **one pass** over the extract, cached as GeoParquet |
| Zone | department (`normalize_dpt`, Corsica) | `--zone` (alias of `--dpt`). Normalization comes from the profile (`strip_zeros` for France) |

What has **not** changed: the models and their hyper-parameters, the
characterization logic (splits, too_steep, carports, kWp window) and the
output schema.

## 2. Generic services that can replace the IGN

| Need | IGN (France) | Generic replacement | Notes |
|---|---|---|---|
| Orthophoto | BD ORTHO 20 cm | none worldwide at ≤ 25 cm and open. National orthos (often 8–25 cm) via WMS / STAC / download | Mapbox, Esri, Google, Maxar, Nearmap and similar sources are **not** open and their terms forbid this use. NAIP (US, 60 cm) and Sentinel-2 are too coarse for rooftop PV |
| Surface model | LiDAR HD, MNS Correl | pypvroof catalogue (national LiDAR DSMs); otherwise `none` + imputation | Global DSMs (Copernicus GLO-30, ALOS) at 30 m are useless for a roof plane |
| Buildings | BD TOPO | OSM (`building=*`), **Overture Maps buildings** (OSM + Microsoft + Google, global, GeoParquet), Google Open Buildings (Global South), INSPIRE BU (EU) | OSM completeness varies a lot by country. Overture is the best generic default: export the zone, then use `kind: file` |
| Car parks | OSM + BD TOPO | OSM (`amenity=parking`) | Already the main source in France |
| Ground-mounted PV | BD TOPO "centrale PV sol" | OSM `power=plant` + `plant:source=solar` (not on a roof) | Coverage is good in Europe. A drop error here lets ground-mounted plants through, which inflates the kWp |
| Building date | BD TOPO `date_creation` | national cadastres (BAG `bouwjaar` in NL). OSM `start_date` is too rarely filled | Without it, the "outdated LiDAR" check is switched off |
| Communes (downstream) | admin layer | OSM `admin_level`, GADM, geoBoundaries | Out of the DPVM scope (attached downstream) |

**My answer on BD TOPO vs OSM**: yes, go through a generic layer by default
(OSM, or Overture for buildings) and keep the national database as a bonus
source in the profile. This is how the roles are built: a list of sources
combined with OR, so France = OSM + BD TOPO for car parks, and the rest of the
world = OSM alone. One caveat: with OSM alone, `building_filter: 'drop'` loses
the installations on unmapped buildings. Where OSM buildings are known to be
incomplete, use Overture or switch to `building_filter: 'flag'`.

## 3. Standardization needed upstream (the input contract)

### Imagery (the one that matters)

1. **GDAL-readable georeferenced rasters**, one file per tile (GeoTIFF / COG,
   JP2, VRT). Tiles must not overlap much: detections are merged across
   borders, but overlaps create duplicates.
2. **A projected CRS in metres**, the working CRS of the region (checked). A
   mosaic in EPSG:4326 or 3857 must be reprojected (`gdalwarp -t_srs`).
3. **8-bit RGB** (checked); bands chosen with `bands`. 16-bit or 4-band
   imagery must be converted, and the radiometric stretch matters for the model.
4. **Resolution**: any GSD is accepted and resampled to 0.2 m. Above ~0.3 m,
   small residential installations disappear: the useful limit is around
   0.25–0.3 m.
5. **Year of the imagery** in the folder name (`D{zone}_{year}`), as today.
6. **Quality that cannot be checked automatically**: true ortho or not
   (building lean shifts the roofs off their footprints, which hurts the
   building check), season, shadows, JPEG compression of WMS (visible
   artefacts at quality < 85). **These have to be validated per country on a
   labelled sample** (precision / recall of detection, IoU of segmentation).

### Surface models
A WCS or STAC/COG serving **elevations in metres (float)**, ≤ 1 m (0.5 m is
better), in a known CRS. Ideally **acquisition dates** in the metadata. Adding
a country is one entry in the pypvroof catalogue (that project's job, not
DPVM's).

### Vector layers
- WFS 2.0 with `application/json` output, paging (`STARTINDEX` / `COUNT` /
  `SORTBY`), BBOX in the request CRS. A server-side attribute filter is
  CQL / GeoServer flavour: other servers (deegree, MapServer, ArcGIS) do not
  always support `CQL_FILTER`. In that case, filter client-side with `where`.
- Or a file (GeoPackage, FlatGeobuf, GeoParquet), loaded once per zone into
  memory: fine for a city or a region. For a country-wide building layer,
  prefer one file per zone.

## 4. Supporting the "IGN-like" services of a country

Yes, and it costs **a YAML file, no code**, as long as the services follow
the standards above. Two profiles show it (endpoints checked on 2026-12-08,
not run end to end):

- **`nl`** (PDOK): orthophoto WMS `{year}_orthoHR` (8 cm, read at 20 cm,
  JPEG only), AHN DSM (pypvroof `nl-ahn`), BAG buildings WFS with
  `bouwjaar`, OSM for the rest.
- **`ch`** (swisstopo): SWISSIMAGE 10 cm as **downloadable COG tiles on
  STAC** (the closest to the BD ORTHO model), swissSURFACE3D DSM with dates,
  OSM layers.

Other good candidates: Flanders (orthos + GRB buildings WFS + DHMV), Spain
(PNOA orthos 15–25 cm + Catastro INSPIRE buildings + PNOA LiDAR), German
Länder (DOP 10–20 cm, ALKIS buildings, DOM: one profile per Land), England
(EA LiDAR; the orthos are less open), Norway, Poland. In the EU, **INSPIRE**
(theme Buildings) means most countries publish their buildings in a harmonized
WFS or download. A generic `inspire-bu` preset is worth doing, though access
and quality vary by country.

## 5. Architecture choice: country profile vs imagery support only

The choice is between two options:

**A. Country profile + connections** (what the branch does). Each country
declares its services, and the pipeline uses them all: DSM, buildings with
dates, PV plants.

- \+ Best quality where national data exists (LiDAR tilt, BD TOPO dates,
  national PV plants). France keeps everything it has.
- \+ No code per country: one YAML file, readable and reviewable.
- − Every profile has to be maintained: endpoints change, layers are renamed.
  It needs a network test per profile (like pypvroof's `test_point`).
- − Results are not homogeneous across countries (LiDAR here, imputation
  there). The traceability columns (`tilt_method`, statuses) have to say so.

**B. Imagery support only**. The pipeline takes a folder of tiles that
meets the contract, uses generic services only (OSM / Overture, pypvroof
`auto` DSM, else imputation), and has no notion of country.

- \+ Simple, one code path, homogeneous results, nothing to maintain per
  country.
- \+ Fits the open-data story: "bring your orthophoto".
- − Loses what makes the French dataset good (LiDAR tilt and splits, BD TOPO
  ground-mounted plants, outdated LiDAR). Characterization becomes mostly
  imputed.

**My recommendation: B as the base, A as an optional layer.** That is how the
branch is built:

- the generic `osm` profile *is* option B. It needs only `crs` and an OSM
  extract, plus the imagery that meets the contract;
- a country profile only *adds* connections (DSM, national layers,
  download). Any missing section falls back to generic behaviour (no
  layer → check skipped; no DSM → imputation and `default_tilt`).

Imagery acquisition (STAC / WMS) is optional too: the core only reads local
tiles, as you asked. For v3, I suggest limiting official profiles to the
countries where we validate the model (France + 1 or 2), and keeping `osm`
as the community path.

## 6. Open points

- **Output schema**: `lidar_status`, `correl_status` and `tilt_method`
  (`lidar`, `correl`, `dpt_size_median`) keep their French names. Elsewhere
  they mean "primary DSM", "secondary DSM" and "run median". Renaming them is
  a schema change (v3), so it is not done here. New values in this branch:
  `lidar_status = 'no_service'` and `tilt_method = 'default'`.
- **Capacity**: `kwp_per_m2 = 0.1319` was fitted on BDAPPV (France). It is
  plausible elsewhere (similar module efficiency), but should be checked
  against a national registry when one exists (e.g. MaStR in Germany).
- **Downstream** (rnb_id, communes, OpenPVMapper release) remains
  France-only and is out of the DPVM scope.
- **Not run**: tile index and GDAL decoding on real tiles, the GPU path with
  the new index, WMS and STAC downloads, OSM extraction (osmium) on a whole
  country. To do before merging: a France run with `--max-tiles 10` compared
  to `main` (outputs must be identical), then a CH test zone.
