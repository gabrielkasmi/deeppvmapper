# Country equivalences

The equivalent input of each country, side by side, as set in the country
profiles (`regions/fr.yml`, `regions/ch.yml`, `regions/nl.yml`, `regions/ee.yml`). How the profiles work:
[Outside France](country-agnostic.md).

!!! note "One column per country"
    Switzerland and the Netherlands were each validated by runs on five
    zones (December 2026), Estonia on five zones too. Add a column with each new
    profile.

## Overview

| | France (`fr`) | Switzerland (`ch`) | Netherlands (`nl`) | Estonia (`ee`) |
|---|---|---|---|---|
| Provider | IGN (Géoplateforme) | swisstopo (geo.admin.ch) | Kadaster, Beeldmateriaal Nederland, PDOK | Maa- ja Ruumiamet (geoportaal.maaruum.ee), Estonian Environment Agency (ETAK WFS) |
| Working CRS | EPSG:2154, Lambert 93 | EPSG:2056, CH1903+ / LV95 | EPSG:28992, Amersfoort / RD New | EPSG:3301, L-EST97 |
| Zone | département (`13`, `2A`) | canton, NUTS-3 code (`CH013` Geneva) | COROP region, NUTS-3 code (`NL329` Groot-Amsterdam) | NUTS-3 region (`EE001` Põhja-Eesti, Tallinn) |
| Imagery | BD ORTHO, 20 cm | SWISSIMAGE 10, 10 cm | Beeldmateriaal HR orthophoto, 5-8 cm | national orthophoto, 20 cm |
| Surface model | LiDAR HD MNS, then MNS Correl | swissSURFACE3D Raster | AHN DSM | LOD2 building models (roof faces) |
| Reference layers | BD TOPO (WFS) + OSM | swissTLM3D (download) + OSM | BAG (WFS) + OSM | ETAK (WFS) + OSM |
| OSM extract | Geofabrik, French regions | Geofabrik, `europe/switzerland` | Geofabrik, `europe/netherlands` | Geofabrik, `europe/estonia` |
| Status | production | validated on five zones | validated on five zones | validated on five zones |

## Imagery

| | France | Switzerland | Netherlands | Estonia |
|---|---|---|---|---|
| Product | BD ORTHO | SWISSIMAGE 10 | Beeldmateriaal HR orthophoto mosaic (winter, leafless) | Maa- ja Ruumiamet orthophoto (spring, leafless) |
| Native GSD (`imagery.gsd`) | 0.20 m | 0.10 m | 0.08 m (5 cm in part of the country) | 0.20 m (16 cm in towns, 25-40 cm in some rural sheets) |
| Tiles | 5 km JP2 tiles (25 000 px) | 1 km Cloud Optimized GeoTIFF (10 000 px) | 1 km GeoTIFF, YCbCr JPEG (16 000-20 000 px, ~90 MB) | 5 km map sheets of the Basic Map, zipped GeoTIFF, YCbCr JPEG (25 000 px, ~200 MB) |
| Access (`imagery.download.kind`) | `ign-bdortho`: one 7z archive per département | `stac`: the items of `ch.swisstopo.swissimage-dop10` intersecting the canton | `grid`: the 1 km cells intersecting the zone, at a templated URL (2026 only) | `ee-maaamet`: per sheet, the file read from its listing page (the name carries the flight dates) |
| Tile index | `ign-dalles` (`dalles.shp`) | `raster-folder` | `raster-folder` | `raster-folder` |
| Vintage | one per département, revisited every ~3 years | one per area, revisited every ~3 years (Geneva: 2020, 2023) | whole country every year | per sheet, flown every 2-4 years (towns more often): the newest flight of the year or before |
| GPU decoding | yes (nvJPEG2000) | no (GeoTIFF, GDAL) | no (GeoTIFF, GDAL) | no (GeoTIFF, GDAL) |
| Licence | Etalab Open Licence 2.0 | swisstopo OGD (free, attribution) | CC BY 4.0 | Maa- ja Ruumiamet open data licence (attribution, data date) |

All are read at their native GSD. The models were trained on the BD ORTHO
(20 cm) and run as they are on the 10 cm Swiss and 5-8 cm Dutch imagery; the
Estonian imagery is at 20 cm, as in training.

## Zone

| | France | Switzerland | Netherlands | Estonia |
|---|---|---|---|---|
| Unit | département | canton | COROP region | NUTS-3 region |
| Code | INSEE code (`013` → `13`) | NUTS-3 (`CH011` Vaud … `CH070` Ticino, 26 cantons) | NUTS-3 (`NL111` … `NL423`, 40 regions) | NUTS-3 (`EE001` … `EE00A`, 5 regions) |
| Polygon | not needed (the archive is per département) | Eurostat GISCO NUTS-3 2021, 1:1M, 500 m buffer | same | same |
| Example | `DEPTS="013:2024"` | `DEPTS="CH013:2023" REGION=ch` | `DEPTS="NL329:2026" REGION=nl` | `DEPTS="EE008:2025" REGION=ee` (+ `BBOX`) |

The NUTS-3 units are the départements in France, the cantons in
Switzerland and the COROP regions in the Netherlands: the same file serves
all.

## Surface models

| | France | Switzerland | Netherlands | Estonia |
|---|---|---|---|---|
| Primary (`dsm.primary`) | `fr-lidar`: IGN LiDAR HD MNS, 0.5 m, split into roof planes | `ch-swisssurface3d`: swissSURFACE3D Raster, 0.5 m, split into roof planes | `nl-ahn`: AHN DSM (PDOK WCS), 0.5 m | `lod2`: LOD2 building models of Maa- ja Ruumiamet (from the national LiDAR), roof faces under each polygon, in DeepPVMapper (`lod2.py`), not pypvroof |
| Coverage | partial (LiDAR HD still being published) | whole country | whole country | whole country (buildings in the models) |
| Fallback (`dsm.fallback`) | `fr-correl`: MNS Correl (from the BD ORTHO images), whole polygon | none | none | none |
| Acquisition date (`dsm.date_column`) | `meta_date_fin_acquisition` | `meta_datetime` (STAC item) | none | `lod2_date`: LiDAR year of the model (`als_aasta`) |
| Without a measure | tilt imputed (median of the run) | tilt imputed (median of the run) | tilt imputed (median of the run) | tilt `default_tilt` (20°, rough: buildings newer than the models) |

## Reference layers

A role means the same thing in every country; the profile says where each
country gets it. The sources of a role are combined with OR.

| Role | Used for | France | Switzerland | Netherlands | Estonia |
|---|---|---|---|---|---|
| **Buildings** | `on_building`; buildings more recent than the surface model (`updated`) | BD TOPO `batiment` (WFS), with `date_creation` | swissTLM3D `tlm_bauten_gebaeude_footprint` (download) OR OSM `building=*`; no date | BAG `bag:pand` (PDOK WFS), alone; no date (`bouwjaar` not used yet) | ETAK `etak:e_401_hoone_ka` (WFS), alone; no date |
| **Car parks** | `on_parking`, `is_carport`, carport merge | OSM `amenity=parking` OR BD TOPO `equipement_de_transport`, `nature = 'Parking'` (WFS) | swissTLM3D `tlm_areale_verkehrsareal`, public and private car parks (download) OR OSM `amenity=parking` | OSM `amenity=parking` | OSM `amenity=parking` |
| **Ground-mounted PV plants** (dropped) | `in_solar_farm` | BD TOPO `zone_d_activite_ou_d_interet`: ground-mounted, agrivoltaic and floating PV plants (WFS) | OSM `power=plant`, `plant:source=solar`, not on a roof | same as Switzerland | same as Switzerland |
| **Rooftop PV plants** | keep the polygons at the plane cap (`review`) | BD TOPO `zone_d_activite_ou_d_interet`: PV plants on buildings (WFS) | OSM `power=plant`, `plant:source=solar`, `location=roof` | same as Switzerland | same as Switzerland |

| | France | Switzerland | Netherlands | Estonia |
|---|---|---|---|---|
| National reference database | BD TOPO | swissTLM3D | BAG (buildings only) | ETAK (buildings only) |
| Access | WFS, queried per tile | national GeoPackage (4.6 GB zip, 10 GB unzipped), downloaded once into `downloads_dir`, read per tile | WFS, queried per tile | WFS, queried per tile |
| Licence | Etalab Open Licence 2.0 | swisstopo OGD (free, attribution) | CC0 | Estonian Environment Agency open data (attribution) |

## United States (out-of-distribution test sites)

Three sites, run with the same pipeline but **no training data drawn from
them**: they compare the current and the final models on imagery, buildings
and roofs unlike the European ones. Zones are counties (5-digit FIPS, US
Census cartographic boundaries) or a bbox. All reference layers come from OSM
(the city and state building footprints were imported into OSM).

| | New York City (`us-nyc`) | Massachusetts (`us-ma`) | Connecticut (`us-ct`) |
|---|---|---|---|
| Imagery | NYS orthoimagery, 15 cm (2024, 2022), 4 bands | MassGIS, 15 cm (7.5 cm on Cape Cod), 2025, leaf-off | CT ECO, 7.5 cm, 2023, leaf-off, 4 bands |
| Access | `zip-index`: one zip per borough (Queens 2024: 667 JP2 tiles, 6.7 GB), tiles of the zone read from the remote zip | `tile-index`: index of 12,345 tiles with a link each (one zipped JP2) | `arcgis-image`: ImageServer, 150 m cells, ~30 s each |
| Source CRS | State Plane Long Island, US feet (reprojected) | UTM 18N / 19N (18N reprojected) | Web Mercator (the server reprojects) |
| Working CRS | EPSG:6347, UTM 18N | EPSG:6348, UTM 19N | EPSG:6347, UTM 18N |
| Zone | borough (`36005`, `36047`, `36061`, `36081`, `36085`) | county (`25025` Suffolk = Boston) | planning region (`09170` South Central = New Haven) |
| Surface model | none: tilt imputed (10 deg, flat roofs dominate) | none: tilt imputed (25 deg) | `us-ct` (pypvroof 0.4.0): CT ECO 2023 LiDAR, maximum surface height, 1 m |
| Licence | public (NYS) | free, attribution to MassGIS | public, no restrictions (USGS acknowledgement) |

No open high-resolution imagery was found on the West Coast (Los Angeles
LARIAC: licensed to the consortium; San Francisco: coastal NOAA mosaics only;
Washington, Oregon: licensed or commercial).

## Validation sources

Not used by the pipeline: for checking a run.

| What | France | Switzerland |
|---|---|---|
| Installations (location, capacity) | BDAPPV (training and test set) | register of the electricity production plants, Swiss Federal Office of Energy (`ch.bfe.elektrizitaetsproduktionsanlagen`): power (kW), commissioning date, building id (`egid`) |
| Roof planes (tilt, azimuth) | — | Sonnendach (`ch.bfe.solarenergie-eignung-daecher`) |

## Differences to keep in mind

- **Buildings**: France uses the BD TOPO alone, Switzerland swissTLM3D OR
  OSM. With OR, a detection counts as on a building when either source has
  one: the check is more permissive than in France.
- **Building dates**: no construction date in Switzerland (the building
  register GWR is left aside), so the `updated` check is skipped.
  swissTLM3D only has capture dates, like the `date_creation` of the
  BD TOPO.
- **PV plants**: in France both roles come from the BD TOPO; in Switzerland
  from OSM only. swissTLM3D has power plant areas (`Kraftwerkareal`) but does
  not say which are solar. Rooftop plants are rarely tagged in OSM: more
  polygons at the plane cap are dropped than in France.
- **Surface model fallback**: none in Switzerland, where swissSURFACE3D
  covers the whole country.
- **Model**: trained on the BD ORTHO at 20 cm; run zero-shot on SWISSIMAGE
  at 10 cm and on the Dutch orthophoto at 5-8 cm.
- **Netherlands**: the BAG covers every building, so it is used alone, as
  the BD TOPO in France; car parks come from OSM only.
