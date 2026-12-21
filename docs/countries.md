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
| United States, New York City (`us-nyc`) | NYS ITS GIS | EPSG:6347, UTM 18N | pipeline tested (Queens) |
| United States, Massachusetts (`us-ma`) | MassGIS | EPSG:6348, UTM 19N | pipeline tested (Boston) |
| United States, Connecticut (`us-ct`) | CT ECO (UConn, CT DEEP) | EPSG:6347, UTM 18N | pipeline tested (New Haven) |
| Poland (`pl`) | GUGiK (geoportal.gov.pl) | EPSG:2180, ETRF2000-PL / CS92 (PL-1992) | validated on five zones |
| Germany, North Rhine-Westphalia (`de-nw`) | Geobasis NRW (opengeodata.nrw.de) | EPSG:25832, ETRS89 / UTM 32N | validated on five zones |

## Imagery

All are read at their native GSD, without resampling.

| Country | Product | Native GSD (`imagery.gsd`) | Tiles | Access (`imagery.download.kind`) | Licence |
|---|---|---|---|---|---|
| France | BD ORTHO | 0.20 m | 5 km JP2 (25 000 px), GPU decoding (nvJPEG2000) | `ign-bdortho`: one 7z archive per département; index `ign-dalles` | Etalab Open Licence 2.0 |
| Switzerland | SWISSIMAGE 10 | 0.10 m | 1 km Cloud Optimized GeoTIFF (10 000 px) | `stac`: items of `ch.swisstopo.swissimage-dop10` intersecting the canton | swisstopo OGD (attribution) |
| Netherlands | Beeldmateriaal HR orthophoto (winter, leafless) | 0.08 m (5 cm in part of the country) | 1 km GeoTIFF, YCbCr JPEG (~90 MB) | `grid`: 1 km cells intersecting the zone, templated URL | CC BY 4.0 |
| Estonia | Maa- ja Ruumiamet orthophoto (spring, leafless) | 0.20 m (16 cm in towns, 25-40 cm in some rural sheets) | 5 km map sheets, zipped GeoTIFF (~200 MB) | `ee-maaamet`: per sheet, the file read from its listing page | Maa- ja Ruumiamet open data (attribution, data date) |
| New York City | NYS orthoimagery, 4 bands | 0.15 m | JP2 tiles of 2,500 ft, one zip per borough (Queens: 667 tiles, 6.7 GB) | `zip-index`: tiles of the zone read from the remote zip (range requests), reprojected from State Plane (US feet) | public (NYS) |
| Massachusetts | MassGIS orthoimagery (leaf-off) | 0.15 m (7.5 cm on Cape Cod) | 12,345 zipped JP2 tiles, UTM 18N / 19N | `tile-index`: index with one link per tile; 18N tiles reprojected | free, attribution to MassGIS |
| Connecticut | CT ECO orthoimagery (leaf-off), 4 bands | 0.075 m | 23,381 tiles of 2,500 ft (~760 m), zipped uncompressed GeoTIFF (~300 MB), CT State Plane (US feet) | `tile-index`: CT ECO download grid (ArcGIS layer, one link per tile), 8 tiles at a time, reprojected | public |
| Poland | GUGiK orthophotomap (ortofotomapa) | 0.25 m (the national coverage); 5-10 cm in the cities flown so | 1:5000 map sheets (~2.3 x 2.2 km), GeoTIFF, YCbCr JPEG (~45 MB) | `gugik-orto`: sheet index WFS (one layer per year), per place the newest RGB sheet of the year or before, 4 at a time | open data (GUGiK) |
| North Rhine-Westphalia | Geobasis NRW DOP10, 4 bands (RGBI) | 0.10 m | 1 km JP2 (10 000 px, ~30 MB), flight year in the file name, varying by area | `file-list`: the cells of the zone read from the folder listing, the newest flight of the year or before, 3 tiles at a time | dl-de/zero-2-0 |

## Zone

| Country | Unit | Code | Polygon | Example |
|---|---|---|---|---|
| France | département | INSEE code (`013` → `13`) | not needed (the archive is per département) | `DEPTS="013:2024"` |
| Switzerland | canton | NUTS-3 (`CH011` … `CH070`, 26 cantons) | Eurostat GISCO NUTS-3 2021, 1:1M, 500 m buffer | `DEPTS="CH013:2023" REGION=ch` |
| Netherlands | COROP region | NUTS-3 (`NL111` … `NL423`, 40 regions) | same | `DEPTS="NL329:2026" REGION=nl` |
| Estonia | NUTS-3 region | NUTS-3 (`EE001` … `EE00A`, 5 regions) | same | `DEPTS="EE008:2025" REGION=ee` |
| New York City | borough | county FIPS (`36005`, `36047`, `36061`, `36081`, `36085`) | US Census cartographic boundaries 2023 | `DEPTS="36081:2024" REGION=us-nyc` |
| Massachusetts | county | FIPS (`25025` Suffolk = Boston) | same | `DEPTS="25025:2025" REGION=us-ma` |
| Connecticut | planning region | FIPS (`09170` South Central = New Haven) | same | `DEPTS="09170:2023" REGION=us-ct` |
| Poland | subregion (podregion) | NUTS-3 (`PL213` … `PL926`, 73 subregions) | Eurostat GISCO NUTS-3 2021, 1:1M, 500 m buffer | `DEPTS="PL911:2024" REGION=pl` |
| North Rhine-Westphalia | Kreis / kreisfreie Stadt | NUTS-3 (`DEA11` … `DEA5C`, 53 units) | Eurostat GISCO NUTS-3 2021, 1:1M, 500 m buffer | `DEPTS="DEA23:2025" REGION=de-nw` |

Any zone can be narrowed with `BBOX=lon_min,lat_min,lon_max,lat_max`.

## Surface models

| Country | Primary (`dsm.primary`) | Coverage | Fallback (`dsm.fallback`) | Acquisition date (`dsm.date_column`) | Without a measure |
|---|---|---|---|---|---|
| France | `fr-lidar`: IGN LiDAR HD MNS, 0.5 m | partial (still being published) | `fr-correl`: MNS Correl (from the BD ORTHO), whole polygon | `meta_date_fin_acquisition` | tilt imputed (median of the run) |
| Switzerland | `ch-swisssurface3d`: swissSURFACE3D Raster, 0.5 m | whole country | none | `meta_datetime` (STAC item) | tilt imputed (median of the run) |
| Netherlands | `nl-ahn`: AHN DSM (PDOK WCS), 0.5 m | whole country | none | none | tilt imputed (median of the run) |
| Estonia | `lod2`: LOD2 building models (from the national LiDAR), roof faces under each polygon, in DeepPVMapper (`lod2.py`) | whole country (buildings in the models) | none | `lod2_date` (`als_aasta`) | `default_tilt`: 20° |
| New York City | none | — | none | none | `default_tilt`: 10° (flat roofs dominate) |
| Massachusetts | none | — | none | none | `default_tilt`: 25° |
| Connecticut | `us-ct` (pypvroof ≥ 0.4.0): CT ECO 2023 LiDAR, maximum surface height, 1 m (US feet converted) | whole state | none | none (one flight, spring 2023) | tilt imputed (median of the run) |
| Poland | none (GUGiK NMPT in pypvroof as `pl`, not usable yet: see Notes) | — | none | none | `default_tilt`: 30° |
| North Rhine-Westphalia | `de-nw`: DOM1 of Geobasis NRW (WCS), 1 m | whole Land | none | none | tilt imputed (median of the run) |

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
| New York City | OSM `building=*` | OSM | OSM | OSM | none |
| Massachusetts | OSM `building=*` | OSM | OSM | OSM | none |
| Connecticut | OSM `building=*` | OSM | OSM | OSM | none |
| Poland | OSM `building=*` | OSM | OSM | OSM | none used (BDOT10k and the cadastre are served per county, no national WFS) |
| North Rhine-Westphalia | ALKIS `ave:GebaeudeBauwerk` (ALKIS vereinfacht WFS, GML), alone; no date | OSM | OSM | OSM | ALKIS: WFS per tile (GML, pages of 5000); dl-de/zero-2-0 |

OSM comes from the Geofabrik extract of the country (French regions,
`europe/switzerland`, `europe/netherlands`, `europe/estonia`,
`north-america/us/new-york`, `.../massachusetts`, `.../connecticut`,
`europe/poland`, `europe/germany/nordrhein-westfalen`).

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
- **Poland**: the GUGiK download server gives ~0.7 MB/s per connection
  (~2 MB/s in all) and did not answer from every network (it did from a
  European data centre). Each place takes its newest sheet as is: where a
  city was flown at 5-10 cm (Warsaw, Kraków 2025), the sheets are ~1.2 GB
  each, several hours of download for a city; an earlier year in `DEPTS`
  takes the 25 cm flight. A zone can mix flights of two or three years.
  GUGiK's national DSM (NMPT, 0.5 m, WCS) is in pypvroof as `pl`, but the
  WCS gives float heights only as `image/x-aaigrid`; the `image/tiff` the
  preset asks for is a rendered 8-bit image (whole metres, 0-255 m), on
  which most roofs come out flat. The profile uses no surface model until
  the preset is fixed.

- **North Rhine-Westphalia**: only the current flight of each 1 km cell is
  published, flown by parts of the Land over several years, so the year of
  the tiles varies from one area to the next; the year asked is a cap (the
  newest tile of that year or before). The ALKIS WFS serves GML only
  (`output_format`), read with GDAL; buildings include building parts and
  structures (roofs over car parks, for instance).
