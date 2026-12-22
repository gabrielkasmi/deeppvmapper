# Country equivalences

The inputs of each supported country, one row per country profile
(`regions/{name}.yml`). How the profiles work:
[Outside France](country-agnostic.md).

!!! tip "A service broke, moved or was updated? A country to add?"
    Open an [issue](https://github.com/gabrielkasmi/deeppvmapper/issues) or a
    pull request: a moved service is usually one URL to change in the
    profile. How to add a country, and what to plug where:
    [Adding a country](adding-a-country.md). Each new profile adds a row to
    each table below, and a line under [Notes](#notes) if needed.

## Overview

| Country (profile) | Provider | Working CRS | Status |
|---|---|---|---|
| France (`fr`) | IGN (Géoplateforme) | EPSG:2154, Lambert 93 | production |
| Switzerland (`ch`) | swisstopo (geo.admin.ch) | EPSG:2056, CH1903+ / LV95 | validated on five zones |
| Netherlands (`nl`) | Kadaster, Beeldmateriaal Nederland, PDOK | EPSG:28992, Amersfoort / RD New | validated on five zones |
| Estonia (`ee`) | Maa- ja Ruumiamet (geoportaal.maaruum.ee), Estonian Environment Agency (ETAK) | EPSG:3301, L-EST97 | validated on five zones |
| Belgium, Wallonia (`be-wal`) | Service public de Wallonie (SPW), Géoportail de la Wallonie | EPSG:31370, Belgian Lambert 72 | validated on five zones |
| Spain (`es`) | IGN / CNIG (PNOA) | EPSG:25830, ETRS89 / UTM 30N | validated on five zones |
| Belgium, Flanders (`be-vlg`) | Digitaal Vlaanderen (download.vlaanderen.be, geo.api.vlaanderen.be) | EPSG:3812, ETRS89 / Belgian Lambert 2008 | validated on five zones |
| United States, New York City (`us-nyc`) | NYS ITS GIS | EPSG:6347, UTM 18N | pipeline tested (Queens) |
| United States, Massachusetts (`us-ma`) | MassGIS | EPSG:6348, UTM 19N | pipeline tested (Boston) |
| United States, Connecticut (`us-ct`) | CT ECO (UConn, CT DEEP) | EPSG:6347, UTM 18N | pipeline tested (New Haven) |
| Germany, Mecklenburg-Vorpommern (`de-mv`) | LAiV-MV (GeoBasis-DE/M-V, geodaten-mv.de) | EPSG:25833, ETRS89 / UTM 33N | validated on five zones |
| Poland (`pl`) | GUGiK (geoportal.gov.pl) | EPSG:2180, ETRF2000-PL / CS92 (PL-1992) | validated on five zones |
| Germany, North Rhine-Westphalia (`de-nw`) | Geobasis NRW (opengeodata.nrw.de) | EPSG:25832, ETRS89 / UTM 32N | validated on five zones |
| Belgium, Brussels-Capital Region (`be-bru`) | urban.brussels / Paradigm (UrbIS, geoservices.irisnet.be) | EPSG:31370, Belgian Lambert 72 | validated on five zones |

## Imagery

All are read at their native GSD, without resampling, and kept as the
source delivers them (only the tiles in another CRS are reprojected, and
uncompressed GeoTIFFs compressed with Deflate, both losslessly).

| Country | Product | Native GSD (`imagery.gsd`) | Tiles | Access (`imagery.download.kind`) | Licence |
|---|---|---|---|---|---|
| France | BD ORTHO | 0.20 m | 5 km JP2 (25 000 px), GPU decoding (nvJPEG2000) | `custom` (`fr/source.py`): one 7z archive per département; index `ign-dalles` | Etalab Open Licence 2.0 |
| Switzerland | SWISSIMAGE 10 | 0.10 m | 1 km Cloud Optimized GeoTIFF (10 000 px) | `files` (`stac`): items of `ch.swisstopo.swissimage-dop10` intersecting the canton | swisstopo OGD (attribution) |
| Netherlands | Beeldmateriaal HR orthophoto (winter, leafless) | 0.08 m (5 cm in part of the country) | 1 km GeoTIFF, YCbCr JPEG (~90 MB) | `files` (`grid`): 1 km cells intersecting the zone, templated URL | CC BY 4.0 |
| Estonia | Maa- ja Ruumiamet orthophoto (spring, leafless) | 0.20 m (16 cm in towns, 25-40 cm in some rural sheets) | 5 km map sheets, zipped GeoTIFF (~200 MB) | `custom` (`ee/source.py`): per sheet, the file read from its listing page | Maa- ja Ruumiamet open data (attribution, data date) |
| Spain | PNOA máxima actualidad (IGN mosaic, newest flight of each area) | 0.25 m (0.15 m in the areas flown since 2024-2025) | 600 m GeoTIFF cells cut from the WMS (deflate, ~25 MB at 15 cm) | `service` (`wms`): GetMap per cell of the zone, at the native resolution of the flight under it, 4 at a time | CC BY 4.0 (IGN) |
| Flanders | Orthofotomozaïek, middenschalig, winteropnamen (winter, leafless), Flanders and Brussels | 0.15 m (0.25 m before 2022) | one zip per NGI 1:50 000 sheet (up to ~4.3 GB) of JP2 per 1:10 000 sheet (8 x 5 km), the JP2 kept as tiles | `custom` (`be-vlg/source.py`): one order per sheet in the download application, the sheets of the zone downloaded whole | Modellicentie Gratis Hergebruik (open data) |
| Wallonia | SPW orthophotos (yearly campaigns), 4 bands | 0.25 m | GeoTIFF tiles with world files, one zip per province (13 to 41 GB) | `zip-index` with `whole: true`: the province zip downloaded once (no range requests), then the tiles of each zone taken by their extent | CC BY 4.0 (SPW) |
| New York City | NYS orthoimagery, 4 bands | 0.15 m | JP2 tiles of 2,500 ft, one zip per borough (Queens: 667 tiles, 6.7 GB) | `zip-index`: tiles of the zone read from the remote zip (range requests), reprojected from State Plane (US feet, lossless JP2) | public (NYS) |
| Massachusetts | MassGIS orthoimagery (leaf-off) | 0.15 m (7.5 cm on Cape Cod) | 12,345 zipped JP2 tiles, UTM 18N / 19N | `files` (`index`): index with one link per tile; 18N tiles reprojected (lossless JP2) | free, attribution to MassGIS |
| Connecticut | CT ECO orthoimagery (leaf-off), 4 bands | 0.075 m | 23,381 tiles of 2,500 ft (~760 m), zipped uncompressed GeoTIFF (~300 MB), CT State Plane (US feet) | `files` (`index`): CT ECO download grid (ArcGIS layer, one link per tile), 8 tiles at a time, reprojected (lossless JP2) | public |
| Mecklenburg-Vorpommern | LAiV DOP20 (RGBI, true orthophotos), 4 bands | 0.20 m | 2 km GeoTIFF, uncompressed (~420 MB; kept with Deflate, ~200 MB) | `files` (`grid`): 2 km cells intersecting the zone, from the INSPIRE ATOM download (`dop20_download?file=...`) | CC BY 4.0 |
| Poland | GUGiK orthophotomap (ortofotomapa) | 0.25 m (the national coverage); 5-10 cm in the cities flown so | 1:5000 map sheets (~2.3 x 2.2 km), GeoTIFF, YCbCr JPEG (~45 MB) | `files` (`index`): sheet index WFS (one layer per year), per place the newest RGB sheet of the year or before, 4 at a time | open data (GUGiK) |
| North Rhine-Westphalia | Geobasis NRW DOP10, 4 bands (RGBI) | 0.10 m | 1 km JP2 (10 000 px, ~30 MB), flight year in the file name, varying by area | `files` (`listing`): the cells of the zone read from the folder listing, the newest flight of the year or before, 3 tiles at a time | dl-de/zero-2-0 |
| Brussels | UrbIS orthophoto (true ortho, September) | 0.05 m | 250 m tiles cut from the coverage, Deflate GeoTIFF (lossless, ~48 MB) | `service` (`wcs`): one GetCoverage per 250 m cell of the urbisgrid WCS (RGB), 6 at a time | CC0 |

## Zone

| Country | Unit | Code | Polygon | Example |
|---|---|---|---|---|
| France | département | INSEE code (`013` → `13`) | not needed (the archive is per département) | `DEPTS="013:2024"` |
| Switzerland | canton | NUTS-3 (`CH011` … `CH070`, 26 cantons) | Eurostat GISCO NUTS-3 2021, 1:1M, 500 m buffer | `DEPTS="CH013:2023" REGION=ch` |
| Netherlands | COROP region | NUTS-3 (`NL111` … `NL423`, 40 regions) | same | `DEPTS="NL329:2026" REGION=nl` |
| Estonia | NUTS-3 region | NUTS-3 (`EE001` … `EE00A`, 5 regions) | same | `DEPTS="EE008:2025" REGION=ee` |
| Wallonia | arrondissement | NUTS-3 (`BE310` … `BE353`, 20 arrondissements) | Eurostat GISCO NUTS-3 2021 | `DEPTS="BE332:2026" REGION=be-wal` |
| Spain | province | NUTS-3 (`ES111` … `ES707`; peninsula and Balearics) | Eurostat GISCO NUTS-3 2021, 1:1M, 500 m buffer | `DEPTS="ES300:2023" REGION=es` |
| Flanders | arrondissement | NUTS-3 (`BE211` … `BE258`, 22 arrondissements) | same | `DEPTS="BE234:2026" REGION=be-vlg` |
| New York City | borough | county FIPS (`36005`, `36047`, `36061`, `36081`, `36085`) | US Census cartographic boundaries 2023 | `DEPTS="36081:2024" REGION=us-nyc` |
| Massachusetts | county | FIPS (`25025` Suffolk = Boston) | same | `DEPTS="25025:2025" REGION=us-ma` |
| Connecticut | planning region | FIPS (`09170` South Central = New Haven) | same | `DEPTS="09170:2023" REGION=us-ct` |
| Mecklenburg-Vorpommern | Kreis | NUTS-3 (`DE803` … `DE80O`, 8 Kreise) | Eurostat GISCO NUTS-3 2021, 1:1M, 500 m buffer | `DEPTS="DE803:2024" REGION=de-mv` |
| Poland | subregion (podregion) | NUTS-3 (`PL213` … `PL926`, 73 subregions) | Eurostat GISCO NUTS-3 2021, 1:1M, 500 m buffer | `DEPTS="PL911:2024" REGION=pl` |
| North Rhine-Westphalia | Kreis / kreisfreie Stadt | NUTS-3 (`DEA11` … `DEA5C`, 53 units) | Eurostat GISCO NUTS-3 2021, 1:1M, 500 m buffer | `DEPTS="DEA23:2025" REGION=de-nw` |
| Brussels | commune (19) | NIS code (`21001` … `21019`; `21004` Bruxelles / Brussel) | UrbIS municipalities (WFS, CC0) | `DEPTS="21004:2024" REGION=be-bru` |

Any zone can be narrowed with `BBOX=lon_min,lat_min,lon_max,lat_max`.

## Surface models

| Country | Primary (`dsm.primary`) | Coverage | Fallback (`dsm.fallback`) | Acquisition date (`dsm.date_column`) | Without a measure |
|---|---|---|---|---|---|
| France | `fr-lidar`: IGN LiDAR HD MNS, 0.5 m | partial (still being published) | `fr-correl`: MNS Correl (from the BD ORTHO), whole polygon | `meta_date_fin_acquisition` | tilt imputed (median of the run) |
| Switzerland | `ch-swisssurface3d`: swissSURFACE3D Raster, 0.5 m | whole country | none | `meta_datetime` (STAC item) | tilt imputed (median of the run) |
| Netherlands | `nl-ahn`: AHN DSM (PDOK WCS), 0.5 m | whole country | none | none | tilt imputed (median of the run) |
| Estonia | `lod2`: LOD2 building models (from the national LiDAR), roof faces under each polygon, in DeepPVMapper (`lod2.py`) | whole country (buildings in the models) | none | `lod2_date` (`als_aasta`) | `default_tilt`: 20° |
| Wallonia | none | — | none | none | `default_tilt`: 30° |
| Spain | none | — | none | none | `default_tilt`: 20° |
| Flanders | `be-flanders`: DHMV II DSM (WCS), 1 m, 2013-2015 | whole region | none | none | tilt imputed (median of the run) |
| New York City | none | — | none | none | `default_tilt`: 10° (flat roofs dominate) |
| Massachusetts | none | — | none | none | `default_tilt`: 25° |
| Connecticut | `us-ct` (pypvroof ≥ 0.4.0): CT ECO 2023 LiDAR, maximum surface height, 1 m (US feet converted) | whole state | none | none (one flight, spring 2023) | tilt imputed (median of the run) |
| Mecklenburg-Vorpommern | `de-mv`: LAiV DOM1 (WCS), 1 m | whole Land | none | none | tilt imputed (median of the run) |
| Poland | `pl`: NMPT of GUGiK (WCS, ASCII grid), 0.5 m | whole country | none | none | tilt imputed (median of the run) |
| North Rhine-Westphalia | `de-nw`: DOM1 of Geobasis NRW (WCS), 1 m | whole Land | none | none | tilt imputed (median of the run) |
| Brussels | `be-flanders`: DHMV II DSM (Digitaal Vlaanderen WCS), 1 m, 2013-2015 | whole region (DHMV II covers Brussels) | none | none | tilt imputed (median of the run) |

Every surface model is split into roof planes.

## Reference layers

A role means the same thing in every country; the profile says where each
country gets it. The sources of a role are combined with OR.

| Role | Used for |
|---|---|
| **Buildings** | `on_building`; buildings more recent than the surface model (`updated`) |
| **Car parks** | `on_parking`, `is_carport`, carport merge |
| **Ground-mounted PV plants** | `in_solar_farm` (dropped) |
| **Rooftop PV plants** | keep the polygons at the plane cap (`review`) |

| Country | Buildings | Car parks | Ground-mounted PV plants | Rooftop PV plants | National database: access, licence |
|---|---|---|---|---|---|
| France | BD TOPO `batiment` (WFS), with `date_creation` | OSM `amenity=parking` OR BD TOPO `equipement_de_transport` (`nature = 'Parking'`) | BD TOPO `zone_d_activite_ou_d_interet` (ground, agrivoltaic, floating) | BD TOPO `zone_d_activite_ou_d_interet` (on buildings) | BD TOPO: WFS per tile; Etalab 2.0 |
| Switzerland | swissTLM3D `tlm_bauten_gebaeude_footprint` OR OSM `building=*`; no date | swissTLM3D `tlm_areale_verkehrsareal` OR OSM | OSM `power=plant`, `plant:source=solar`, not on a roof | OSM `power=plant`, `plant:source=solar`, `location=roof` | swissTLM3D: national GeoPackage (4.6 GB zip), downloaded once, read per tile; swisstopo OGD |
| Netherlands | BAG `bag:pand` (PDOK WFS), alone; no date | OSM | OSM | OSM | BAG: WFS per tile (pages of 1000); CC0 |
| Estonia | ETAK `etak:e_401_hoone_ka` (WFS), alone; no date | OSM | OSM | OSM | ETAK: WFS per tile; Estonian Environment Agency open data |
| Wallonia | PICC `Construction - Bâtiment - Emprise` (ArcGIS REST, `arcgis`), alone; no date | OSM | OSM | OSM | PICC: ArcGIS MapServer query per tile (pages of 2000); CC BY 4.0 |
| Spain | Catastro INSPIRE buildings (`catastro-atom`) OR OSM `building=*`; no date | OSM | OSM | OSM | Catastro: ATOM service, one GML zip per municipality (10-35 MB), downloaded once, read by bbox; free, attribution to the Dirección General del Catastro |
| Flanders | GRB `GRB:GBG` (buildings on the ground, WFS), alone; no date | OSM | OSM | OSM | GRB: WFS per tile (pages of 10 000); Modellicentie Gratis Hergebruik |
| New York City | OSM `building=*` | OSM | OSM | OSM | none |
| Massachusetts | OSM `building=*` | OSM | OSM | OSM | none |
| Connecticut | OSM `building=*` | OSM | OSM | OSM | none |
| Mecklenburg-Vorpommern | ALKIS `adv:AX_Gebaeude` (LAiV WFS, NAS GML), alone; no date | OSM | OSM | OSM | ALKIS: WFS per tile (GML only, up to 30000 features, no paging); CC BY 4.0 |
| Poland | OSM `building=*` | OSM | OSM | OSM | none used (BDOT10k and the cadastre are served per county, no national WFS) |
| North Rhine-Westphalia | ALKIS `ave:GebaeudeBauwerk` (ALKIS vereinfacht WFS, GML), alone; no date | OSM | OSM | OSM | ALKIS: WFS per tile (GML, pages of 5000); dl-de/zero-2-0 |
| Brussels | UrbIS `urbisvector:Buildings` (WFS), alone; no date | OSM | OSM | OSM | UrbIS: WFS per tile (no page cap); CC0 |

OSM comes from the Geofabrik extract of the country (French regions,
`europe/switzerland`, `europe/netherlands`, `europe/estonia`, `europe/belgium`,
`north-america/us/new-york`, `.../massachusetts`, `.../connecticut`,
`europe/germany/mecklenburg-vorpommern`, `europe/poland`,
`europe/germany/nordrhein-westfalen`); in Spain, of the autonomous
community of the zone (`europe/spain/madrid`…: `osm.extract` maps NUTS-2
codes to extracts).

## Notes

- **France**: the models were trained on the BD ORTHO (20 cm); every other
  country is run as is, whatever its GSD.
- **Switzerland**: buildings from swissTLM3D OR OSM, so a detection counts
  as on a building when either source has one (more permissive than in
  France). No construction date (the building register GWR is left aside):
  the `updated` check is skipped. swissTLM3D has power plant areas but does
  not say which are solar, so PV plants come from OSM, where rooftop plants
  are rarely tagged: more polygons at the plane cap are dropped than in
  France.
- **Netherlands**: the BAG covers every building, so it is used alone, as
  the BD TOPO in France. PDOK caps WFS pages at 1000 features.
- **Estonia**: tilt and azimuth come from the LOD2 building models, not a
  raster surface model, so they are measured in DeepPVMapper rather than in
  pypvroof. The ETAK WFS expects the BBOX in the axis order of EPSG:3301
  (northing first).
- **Wallonia**: the orthophotos come as one zip per province, served
  without range requests: the first zone of a province downloads the whole
  zip (up to 41 GB) into `downloads_dir`, the next zones of the province
  reuse it. Meant for large runs; keep `DOWNLOADS_DIR` on a persistent
  volume. The PICC buildings come from an ArcGIS REST layer query (no WFS). The SPW LiDAR surface model (MNS 2021-2022, 50 cm, CC BY 4.0) is
  only downloadable as one zip per province (17 to 67 GB, Lambert 2008), not
  served per area: not in pypvroof, tilt imputed.

- **Spain**: the CNIG distributes the PNOA sheets as ECW only, so the tiles
  are cut from the IGN WMS (`wms-inspire/pnoa-ma`, GeoTIFF GetMap, 4096 px
  at most), each cell at the resolution of the flight under its centre
  (`OI.MosaicElement`: `RESOLUCION`, `FECHA`, printed per zone). The mosaic
  holds the newest flight of each area, so the year of `DEPTS` is a label:
  take the flight year printed in the log (2023 for Madrid, 2025 for
  Sevilla). One working CRS (UTM 30N): the WMS resamples the zones of UTM 29
  and 31 (Galicia, Catalonia, Balearics); Canary Islands not covered.
  Buildings come from the Catastro ATOM files (the municipalities whose
  bbox meets the tile) OR OSM: OSM alone misses whole neighbourhoods (57 %
  of the detections off buildings south of Sevilla). The Catastro WFS
  answers GML only, without paging, refuses boxes over 4 km² and takes over
  a minute for 0.5 km²; the Catastro servers also refuse some networks.
  The Basque Country and Navarre (own cadastres) rely on OSM. No open DSM at
  1 m or finer behind a web service (PNOA-LiDAR point clouds; MDS05 at
  5 m only).

- **Flanders**: the download application gives no direct link: a file is
  ordered (anonymous for open data, ready at once) then downloaded, and the
  zips cannot be read by range, so a zone downloads its 1:50 000 sheets whole
  (~4.3 GB each, ~5 MB/s): keep a zone inside one sheet when possible. The
  DHMV II (2013-2015) predates many buildings: their tilt is imputed. The
  mosaic also covers Brussels.
- **United States**: the city and state building footprints were imported
  into OSM, so all reference layers come from OSM. No open high-resolution
  imagery was found on the West Coast (Los Angeles LARIAC: licensed to the
  consortium; San Francisco: coastal NOAA mosaics only; Washington, Oregon:
  licensed or commercial).
- **Connecticut**: the tiles are heavy (~300 MB each, 4 bands uncompressed,
  ~520 MB per km²) and the CT ECO server gives ~1 MB/s per connection from
  Europe, hence 8 downloads at a time; prefer a bbox to a whole planning
  region. CT ECO also publishes
  the 2023 state building footprints (2D) and 3D buildings, not used yet
  (buildings come from OSM).
- **Mecklenburg-Vorpommern**: one DOP20 state, each tile from the latest
  flight of its area (a ~3-year cycle; flight years in the WMS
  `adv_bfue_dop`). The RGBI tiles are used (the RGB ones are
  palette-reduced), ~420 MB per 2 km tile (~105 MB per km²). The ALKIS WFS
  serves NAS GML only (`output_format`), read with GDAL.

- **Poland**: the GUGiK download server gives ~0.7 MB/s per connection
  (~2 MB/s in all) and did not answer from every network (it did from a
  European data centre). Each place takes its newest sheet as is: where a
  city was flown at 5-10 cm (Warsaw, Kraków 2025), the sheets are ~1.2 GB
  each, several hours of download for a city; an earlier year in `DEPTS`
  takes the 25 cm flight. A zone can mix flights of two or three years.
  The NMPT (pypvroof `pl`, 0.4.1 or later) is read as an ESRI ASCII grid:
  the `image/tiff` of this WCS is a rendered 8-bit picture. About 20 s per
  request: the surface model step is the slow one in Poland.

- **North Rhine-Westphalia**: only the current flight of each 1 km cell is
  published, flown by parts of the Land over several years, so the year of
  the tiles varies from one area to the next; the year asked is a cap (the
  newest tile of that year or before). The ALKIS WFS serves GML only
  (`output_format`), read with GDAL; buildings include building parts and
  structures (roofs over car parks, for instance).

- **Brussels**: the orthophoto is published as a WCS coverage, not as
  tiles: the tiles are cut on the fly (250 m, a 1 km tile times out at the
  server), ~6 s per tile with 6 at a time. At 5 cm, the finest imagery of the
  supported countries, a km² holds 16 times the pixels of the BD ORTHO. The
  DSM (DHMV II, Flanders) predates recent buildings. The whole region is one
  NUTS-3 unit (BE100), hence the communes as zones.
