# Country equivalences

The equivalent input of each country, side by side, as set in the country
profiles (`regions/fr.yml`, `regions/ch.yml`, `regions/nl.yml`). How the profiles work:
[Outside France](country-agnostic.md).

!!! note "One column per country"
    Switzerland was validated by runs on five zones (December 2026); the
    Netherlands profile is written, not yet run. Add a column with each new
    profile.

## Overview

| | France (`fr`) | Switzerland (`ch`) | Netherlands (`nl`) |
|---|---|---|---|
| Provider | IGN (Géoplateforme) | swisstopo (geo.admin.ch) | Kadaster, Beeldmateriaal Nederland, PDOK |
| Working CRS | EPSG:2154, Lambert 93 | EPSG:2056, CH1903+ / LV95 | EPSG:28992, Amersfoort / RD New |
| Zone | département (`13`, `2A`) | canton, NUTS-3 code (`CH013` Geneva) | COROP region, NUTS-3 code (`NL329` Groot-Amsterdam) |
| Imagery | BD ORTHO, 20 cm | SWISSIMAGE 10, 10 cm | Beeldmateriaal HR orthophoto, 5-8 cm |
| Surface model | LiDAR HD MNS, then MNS Correl | swissSURFACE3D Raster | AHN DSM |
| Reference layers | BD TOPO (WFS) + OSM | swissTLM3D (download) + OSM | BAG (WFS) + OSM |
| OSM extract | Geofabrik, French regions | Geofabrik, `europe/switzerland` | Geofabrik, `europe/netherlands` |
| Status | production | validated on five zones | profile written, not yet run |

## Imagery

| | France | Switzerland | Netherlands |
|---|---|---|---|
| Product | BD ORTHO | SWISSIMAGE 10 | Beeldmateriaal HR orthophoto mosaic (winter, leafless) |
| Native GSD (`imagery.gsd`) | 0.20 m | 0.10 m | 0.08 m (5 cm in part of the country) |
| Tiles | 5 km JP2 tiles (25 000 px) | 1 km Cloud Optimized GeoTIFF (10 000 px) | 1 km GeoTIFF, YCbCr JPEG (16 000-20 000 px, ~90 MB) |
| Access (`imagery.download.kind`) | `ign-bdortho`: one 7z archive per département | `stac`: the items of `ch.swisstopo.swissimage-dop10` intersecting the canton | `grid`: the 1 km cells intersecting the zone, at a templated URL (2026 only) |
| Tile index | `ign-dalles` (`dalles.shp`) | `raster-folder` | `raster-folder` |
| Vintage | one per département, revisited every ~3 years | one per area, revisited every ~3 years (Geneva: 2020, 2023) | whole country every year |
| GPU decoding | yes (nvJPEG2000) | no (GeoTIFF, GDAL) | no (GeoTIFF, GDAL) |
| Licence | Etalab Open Licence 2.0 | swisstopo OGD (free, attribution) | CC BY 4.0 |

All are read at their native GSD. The models were trained on the BD ORTHO
(20 cm) and run as they are on the 10 cm Swiss and 5-8 cm Dutch imagery.

## Zone

| | France | Switzerland | Netherlands |
|---|---|---|---|
| Unit | département | canton | COROP region |
| Code | INSEE code (`013` → `13`) | NUTS-3 (`CH011` Vaud … `CH070` Ticino, 26 cantons) | NUTS-3 (`NL111` … `NL423`, 40 regions) |
| Polygon | not needed (the archive is per département) | Eurostat GISCO NUTS-3 2021, 1:1M, 500 m buffer | same |
| Example | `DEPTS="013:2024"` | `DEPTS="CH013:2023" REGION=ch` | `DEPTS="NL329:2026" REGION=nl` |

The NUTS-3 units are the départements in France, the cantons in
Switzerland and the COROP regions in the Netherlands: the same file serves
all.

## Surface models (pypvroof)

| | France | Switzerland | Netherlands |
|---|---|---|---|
| Primary (`dsm.primary`) | `fr-lidar`: IGN LiDAR HD MNS, 0.5 m, split into roof planes | `ch-swisssurface3d`: swissSURFACE3D Raster, 0.5 m, split into roof planes | `nl-ahn`: AHN DSM (PDOK WCS), 0.5 m |
| Coverage | partial (LiDAR HD still being published) | whole country | whole country |
| Fallback (`dsm.fallback`) | `fr-correl`: MNS Correl (from the BD ORTHO images), whole polygon | none | none |
| Acquisition date (`dsm.date_column`) | `meta_date_fin_acquisition` | `meta_datetime` (STAC item) | none |
| Without a measure | tilt imputed (median of the run) | tilt imputed (median of the run) | tilt imputed (median of the run) |

## Reference layers

A role means the same thing in every country; the profile says where each
country gets it. The sources of a role are combined with OR.

| Role | Used for | France | Switzerland | Netherlands |
|---|---|---|---|---|
| **Buildings** | `on_building`; buildings more recent than the surface model (`updated`) | BD TOPO `batiment` (WFS), with `date_creation` | swissTLM3D `tlm_bauten_gebaeude_footprint` (download) OR OSM `building=*`; no date | BAG `bag:pand` (PDOK WFS), alone; no date (`bouwjaar` not used yet) |
| **Car parks** | `on_parking`, `is_carport`, carport merge | OSM `amenity=parking` OR BD TOPO `equipement_de_transport`, `nature = 'Parking'` (WFS) | swissTLM3D `tlm_areale_verkehrsareal`, public and private car parks (download) OR OSM `amenity=parking` | OSM `amenity=parking` |
| **Ground-mounted PV plants** (dropped) | `in_solar_farm` | BD TOPO `zone_d_activite_ou_d_interet`: ground-mounted, agrivoltaic and floating PV plants (WFS) | OSM `power=plant`, `plant:source=solar`, not on a roof | same as Switzerland |
| **Rooftop PV plants** | keep the polygons at the plane cap (`review`) | BD TOPO `zone_d_activite_ou_d_interet`: PV plants on buildings (WFS) | OSM `power=plant`, `plant:source=solar`, `location=roof` | same as Switzerland |

| | France | Switzerland | Netherlands |
|---|---|---|---|
| National reference database | BD TOPO | swissTLM3D | BAG (buildings only) |
| Access | WFS, queried per tile | national GeoPackage (4.6 GB zip, 10 GB unzipped), downloaded once into `downloads_dir`, read per tile | WFS, queried per tile |
| Licence | Etalab Open Licence 2.0 | swisstopo OGD (free, attribution) | CC0 |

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
