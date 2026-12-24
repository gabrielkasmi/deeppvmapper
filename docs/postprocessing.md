# Characterization chain and post-processing

> **Note**: the detailed examples below (BD TOPO, LiDAR HD, départements) are
> from the **France profile** (`fr`). The mechanisms are generic — each region
> profile defines its own surface models (`dsm.primary`/`dsm.fallback`) and
> reference layers (`layers.buildings`, `layers.parkings`, `layers.solar_farms`,
> `layers.rooftop_plants`). See [Country equivalences](countries/countries.md)
> for per-country sources.

What happens to the polygons of `arrays_{tag}.geojson` once they are
segmented: every polygon gets a tilt, an azimuth (unless flat), a surface and
a kWp, then the installations are filtered on their kWp and on what they
stand on.

```text
arrays_{tag}.geojson   one polygon per array, merged across patches and tiles
  │
  │  CHARACTERIZATION
  │
  ├─ 1 LiDAR HD ───────── tilt + azimuth, split per roof plane
  │                       split rules: keep the split or merge the planes back
  ├─ 2 MNS Correl ─────── polygons with no LiDAR estimate: original polygon, no split
  ├─ 3 imputation ─────── what is left: dpt × size median tilt, bounding-box azimuth
  │                       surface = projected area / cos(tilt), kWp = 0.1319 × surface
  │
  │  FILTERING
  │
  ├─ 4 kWp window ─────── kWp > 1.0, no upper bound
  ├─ 5 solar farms ────── drop the rows in a BD TOPO ground-mounted / floating PV plant
  ├─ 6 building check ─── keep the rows on a BD TOPO building OR on a car park
  │                       (OSM or BD TOPO); plane-cap polygons: also in a rooftop plant
  ├─ 7 carports ───────── merge the carports of a car park into one MultiPolygon row
  │
  ▼
characteristics_{tag}.csv, arrays_characteristics_{tag}.geojson
```

Each characterization step only handles what the previous one left empty,
and works on the **input polygons**: a polygon the LiDAR measured is never
sent to the Correl, even if one of its planes has no value. The filters
(4–6) work on the **output rows** (one per roof plane).

## 1. LiDAR HD

`pypvroof.bulk.characterize_roofs` on the LiDAR HD surface model (0.5 m MNS):
Theil-Sen plane fit under the polygon eroded by 0.5 m.

| status | meaning | result |
|---|---|---|
| `ok` | one plane, tilt ≥ 5° | tilt + azimuth |
| `flat` | one plane, tilt < 5° | tilt; azimuth **empty** (undefined, not needed for the kWp) |
| split | several planes and `enable_split` | one row per plane (`part`, `n_parts`), each `ok` or `flat` |
| `multimodal` | several planes, split off | → step 2 |
| `too_few_points` | < 12 valid pixels under the eroded polygon (mostly fragments < 4 m²), or a split plane without a value (below) | → step 2 |
| `fit_failed` | no plane emerges: LiDAR offset from the image, building missing or changed since the survey, vegetation | → step 2 |
| `no_coverage` | no LiDAR HD published here | → step 2 |
| `service_error` | service unreachable after the HTTP retries | queried again (`dsm_retries`), then → step 2 |
| `too_steep` | tilt above `max_lidar_tilt` (60°) | → step 2 |

**Max tilt.** Beyond 60°, a LiDAR plane is almost always a facade, a parapet
or a fitting artefact on a small polygon (the final least-squares refit of
the Theil-Sen plane can drift to ~90° on ~100 LiDAR points mixing roof,
wall and ground; the surface `projected area / cos(tilt)` then explodes).
On the December 2026 rerun (91 départements), 5,185 LiDAR planes of
927,136 were above 60° (29.8 MWc); the Correl gave a usable tilt for 73 %
of them (median 23°), the rest is imputed: −19 MWc. A polygon whose only
planes are too steep goes to the Correl like the others; a too-steep plane
of a polygon with other measured planes keeps `too_steep` and goes to
imputation.

A split plane left without a value while other planes of the same polygon
are measured is set to `too_few_points` and goes to imputation (step 3),
not to the Correl (with the split rules on, such a polygon is merged back:
category `other`).

### Split rules

Decided from a visual review of split polygons on the IGN orthophoto, by category:

| category | planes | share of the split polygons | decision |
|---|---|---|---|
| `opposite` | 2, azimuths ≥ 150° apart (both faces of a gable roof) | 50 % | **split kept** |
| `flat` | 2, both flat | 5 % | **split kept** |
| `same` | 2, azimuths < 30° apart | 10 % | merged back (over-split) |
| `other` | 2, anything else: one flat, one without a value, azimuths 30–150° apart | 20 % | merged back, `review` |
| `multi` | 3 to 15 | 15 % | merged back, `review` |
| `max` | 16, the pypvroof cap | 0.8 % | merged back, **to be dropped** (step 6); kept only on a building, a car park or in a BD TOPO rooftop plant, then flagged `review` |

*(shares over the 45,644 split polygons of the released base.)*

- A merged polygon is the original polygon, one row, with the tilt, azimuth
  and statuses of its **largest measured plane**. Its surface sums the
  planes (each plane's projected area / cos(its tilt), rescaled to the area
  of the original polygon), so the kWp still uses the measured slopes.
- `other` is sometimes clean, sometimes not, and `multi` is the least
  reliable on roofs: `review = True` puts them first in the manual review.
- `max` polygons are nearly all ground-mounted plants (apart from a few large
  roofs): removing them is the safer side, so they are not reviewed but
  dropped. They are kept (merged, flagged `review`) only on a BD TOPO
  building, on a car park (carports) or in a BD TOPO *Centrale
  photovoltaïque sur bâti* (58 in France), even when `building_filter` is
  `flag` or `off`. A few rooftop plants are lost; that minimizes the error
  overall. On the released base, of the 382 `max` polygons, 333 lie in a BD
  TOPO ground-mounted plant (dropped in step 5), 44 are on a BD TOPO building
  (kept) and ~5 are dropped.
- `fit_failed` polygons (no plane at all, often in plants) are not split and
  follow the chain (Correl, imputation): they are kept.
- On the released base, the 45,644 split polygons give 109,220 rows without
  the rules and ~70,700 with them (~70,300 after the `max` drop), ~15,800 of
  which are flagged for review (`other`, `multi`, `max` kept on a roof).

The category is a working column (`split_category`), used by the
post-processing and removed at export: in the outputs, `n_parts > 1` marks a
kept split and `review = True` the merged-back rows to check first.
`split_rules: False` keeps every plane as its own row.

## 2. MNS Correl

For the polygons with no LiDAR estimate and at least `fallback_min_area`
(4 m², projected): the same fit on the IGN MNS Correl, a surface model
computed by stereo correlation of the BD ORTHO images, available wherever
the images are. Same 5° flat threshold, same outputs, on the **original
polygon, without split**: the Correl is coarser and noisier, and splits 3×
more often than the LiDAR (12.9 % of the polygons vs 4.3 %), mostly
spuriously.

The Correl tilt is used as is. Its distribution is wider than the LiDAR one
on the same roofs, but setting its low tilts (< 5°) to 0 makes the error
worse (RMSE 9.8° → 10.2° against the LiDAR).

Its outcome is in `correl_status` (same values as `lidar_status`);
`lidar_date` is empty on these rows. A Correl tilt above `max_lidar_tilt` is
not kept either (`correl_status = too_steep`, then imputation). In practice, the Correl rarely rescues 
a `fit_failed` polygon.

## 3. Imputation

What neither surface model measured. `tilt_method` / `azimuth_method` say
which value was imputed.

### Tilt: `dpt_size_median`

The **median LiDAR tilt of the same run (département) in the same class of
projected area**. Classes (m²): `[0, 11)`, `[11, 20)`, `[20, 35)`, `[35, 60)`,
`[60, 150)`, `[150, ∞)`. A class with fewer than `fallback_min_group` (30)
LiDAR tilts falls back to the département median (`dpt_median`).

The tilt depends on size more than on place: large installations sit more
often on flat roofs.

| projected area | median tilt | share flat (< 5°) |
|---|---|---|
| 11–20 m² | 18° | 8 % |
| 20–35 m² | 17° | 13 % |
| 35–60 m² | 16° | 26 % |
| 60–150 m² | 14.5° | 27 % |
| > 150 m² | 14° | 24 % |

Accuracy, leave-one-out on 164,024 LiDAR tilts (10 départements):

| method | MAE | RMSE | P90 |
|---|---|---|---|
| constant 30° | 14.2° | 16.2° | 27.9° |
| département median | 7.4° | 11.1° | 18.1° |
| local median, 2 km, area × 2 | 6.7° | 10.7° | 17.1° |
| **département × size class** | **6.8°** | **10.3°** | **16.3°** |

- The local (spatial) median brings little, and cannot apply where it is
  needed: `no_coverage` zones have no LiDAR neighbours.
- Most of the remaining error is flat vs pitched, which no look-up can guess.
- **Effect on kWp**: surface = area / cos(tilt) varies little below 30°, so
  the surface (thus kWp) error is **1.9 % median, 11.8 % P90**.

### Azimuth: `bbox`

Normal to the long side of the polygon's minimum rotated rectangle, on the
side facing south. Only when long side / short side ≥ `bbox_min_elongation`
(1.3); otherwise left empty. Never on flat roofs.

Accuracy on 141,379 LiDAR azimuths (status `ok`):

| subset | share | median error | ≤ 20° | ≤ 45° |
|---|---|---|---|---|
| constant 180° (south) | 100 % | 33° | 34 % | 60 % |
| bbox, all | 100 % | 6.5° | 70 % | 75 % |
| **bbox, elongation ≥ 1.3** | 82 % | **5.1°** | **76 %** | **79 %** |
| bbox, elongation < 1.3 | 18 % | 28° | 44 % | 57 % |

The ~20 % of large errors are mostly north-facing planes: the bounding box
gives the axis, not the side.

### kWp

surface = projected area / cos(tilt); **kWp = k × surface**
(`capacity_method: linear`), with **k = 0.1319 kWp/m²** (`kwp_per_m2` in
`config.yml`).

The coefficient was chosen from a least-squares slope of the capacity on the surface
**through the origin** (no intercept), over the 17,365 BDAPPV installations
whose metadata is bundled with pypvroof (`pypvroof/data/bdappv-metadata.csv`,
columns `surface`, `kWp`, rows with both > 0):

```python
import pandas as pd
d = pd.read_csv("bdappv-metadata.csv").query("surface > 0 and kWp > 0")
k = (d.surface * d.kWp).sum() / (d.surface ** 2).sum()     # 0.1319
```

Our conversion factor is lower than the literature values (0.17–0.20 kWp/m²) since  our surface detects the modules, but also the footprint of the array (gaps between modules, segmentation margins). A coefficient of 0.2 would inflate our estimated capacity.

## 4. kWp window

Rows with kWp ≤ `kwp_min` (**1.0**) are dropped: fragments and partially
detected installations below any real system. There is **no upper bound**
(`kwp_max: null`): large roofs and pieces of carports are kept (they are
data for the larger capacities). Ground-mounted plants, which a kWp bound
would not catch reliably anyway, are removed by step 5. The window applies
per row, i.e. per roof plane.

## 5. Solar farms

BD TOPO zones `nature = 'Centrale électrique'` (layer
`zone_d_activite_ou_d_interet`, WFS, queried per tile and cached in
`temp_dir`), by `nature_detaillee`:

| `nature_detaillee` | |
|---|---|
| Centrale photovoltaïque sol ou agrivoltaïque | **dropped** |
| Centrale photovoltaïque flottante | **dropped** |
| Centrale photovoltaïque sur bâti | kept |

A row is in a solar farm when ≥ 50 % of its area lies in such a zone
(`in_solar_farm`). IGN does not separate ground-mounted from agrivoltaic
plants; detecting them is left to downstream products.
`solar_farm_filter: flag` keeps the rows and only fills the column.

## 6. Building check

A row is kept when it lies on a building **or** on a car park:

- `on_building`: ≥ `building_min_overlap` (50 %) of its area on BD TOPO
  buildings (`BDTOPO_V3:batiment`) grown by `building_buffer_m` (1 m,
  orthophoto misregistration);
- `on_parking`: the same rule on the car parks, to keep the **solar
  carports**, which BD TOPO does not map as buildings. A row is on a car
  park when it lies on an **OSM** car park (`amenity=parking`, areas) **or**
  on a **BD TOPO** car park (`equipement_de_transport`, `nature =
  'Parking'`, WFS per tile, cached in `temp_dir`). The two complement each
  other: OSM maps ~3.5× more car parks, BD TOPO larger ones. The OSM car
  parks come from the Geofabrik regional extract ([Inputs](inputs.md#openstreetmap)).

  Calvados (2,392 rows off buildings): OSM keeps 27 (1.1 MWc, median
  13 kWp), BD TOPO 101 (5.6 MWc, median 35 kWp), 23 by both: 105 rows kept
  as carports with the two sources.

| `building_filter` | |
|---|---|
| `drop` (default) | rows off buildings **and** off car parks removed |
| `flag` | every row kept, columns filled |
| `off` | no check, columns empty |

Polygons at the plane cap (category `max`) are also kept when ≥ 50 % of
their area lies in a BD TOPO *Centrale photovoltaïque sur bâti*, and are
checked even when `building_filter` is `flag` or `off`: off buildings, off
car parks and outside a rooftop plant, they are dropped
(`max_split_filter: drop`; `flag` leaves them to the usual check). A failed
rooftop-plant check keeps them. Every `max` polygon kept is flagged
`review = True`.

If the OSM extract is unavailable (download or extraction failed), the BD
TOPO car parks are used alone, with a warning in the log.

Fail-soft: a row whose check failed (WFS down for its tile; for the car
parks, both sources unavailable) has an empty flag and is **kept**.

The check runs on the characterized rows, not on the input polygons: each
plane of a split polygon is judged on its own.

### LiDAR older than the building

The LiDAR HD was acquired from 2021 to 2025 and will not be flown again
soon: a building built since then is not in it (or the LiDAR sees the trees
or the ground that were there). With `lidar_outdated_check` (default True),
the building query also returns the BD TOPO `date_creation` of the building
each row overlaps most (no extra WFS call). A row measured with the LiDAR
whose building was created **after** the LiDAR acquisition (`lidar_date`)
is characterized again:

- its whole polygon goes to the Correl (no split; the Correl is computed
  from the BD ORTHO images, the ones the detection was made on), then to
  imputation when the Correl gives nothing or a tilt above `max_lidar_tilt`
  (`tilt_method` tells: these rows are not flagged `review`);
- one row per polygon, `lidar_status = updated`; `lidar_date` keeps the
  date of the outdated LiDAR;
- the kWp window (step 4) is applied again to these rows.

`date_creation` is the date the object entered the BD TOPO, not the
construction date (`date_d_apparition`, filled for ~40 % of the buildings
but never after 2016). It is filled for 99 % of the buildings, but whole
départements were loaded on single days: **bulk days**, on which more than
`bulk_date_share` (0.5 %) of the fetched buildings were created, are ignored.

Ille-et-Vilaine (2026 vintage, LiDAR 2023-11 to 2025-04): 597 of the 9,523
LiDAR rows have a building created after the LiDAR, 455 of them on a single
day (2024-07-17, 11,388 buildings of the département: a load). Without the
bulk days: 142 rows (1.5 %); the LiDAR sees no building under 42 % of them
(LiDAR height above ground < 2.5 m, vs 2 % in a control sample), the others
are mostly vegetation before the construction, extensions or rebuilds.

Skipped when the building check is off, when the Correl is off, or for the
tiles where BD TOPO did not answer.

## 7. Carports

A carport field is detected as many rows, one per canopy row. The rows on a
car park and off buildings (`on_parking = True`, `on_building != True`) are
merged into **one row per car park** (`carport_merge: True`):

| attribute | merged value |
|---|---|
| car park | OSM and BD TOPO car parks that overlap are one car park; each row goes to the car park holding most of its area |
| geometry | **MultiPolygon of the detected polygons** (no hull, no gap filling) |
| surface | sum of the member surfaces (each projected area / cos(its tilt)) |
| tilt | area-weighted **median** of the member tilts (robust to flat edge fragments and outliers) |
| azimuth | area-weighted **circular mean** of the pitched members (tilt ≥ 5°); empty when the merged tilt is < 5° |
| kWp | recomputed from the merged surface |
| `n_parts` | number of merged rows |
| `polygon_id`, statuses, methods, tile | of the largest member |
| `review` | True if any member had it |
| lat / lon | centroid of the MultiPolygon |

A row alone on its car park is unchanged.

**Counting the carports.** Column `is_carport`: `on_parking = True` and
`on_building != True`, the rule the merge uses. It covers the merged rows
(MultiPolygon, `n_parts` > 1) and the rows alone on their car park
(`n_parts` = 1). Do not use `n_parts` > 1 alone: split roof planes kept as
separate rows have it too, on a building.

```python
g.groupby("is_carport").kWp.sum() / 1e3     # MWc carports vs roofs
```

Why it holds: within a car park the canopies are nearly uniform. On the
Calvados and the Bouches-du-Rhône (51 car parks with several rows, 360
rows), 99–100 % of the area lies within 5° of the median tilt and 98–100 %
within 20° of the mean azimuth. The 3 mixed car parks (two canopies at 90°,
one gable carport, one 23 m² fragment) are merged all the same: their kWp
stays right (it comes from the surface), only their azimuth is a compromise.
Recomputing the kWp on the merged surface or summing the members' kWp gives
the same total (5,605 vs 5,607 kWp in the Calvados).

## Settings and code

Parameters: [Configuration › Characterization](configuration.md#characterization) and
[Post-processing](configuration.md#post-processing).

Code: `scripts/pipeline_components/characterization.py` (`measure`, `combine`,
`Characterizer`), `scripts/pipeline_components/postprocessing.py`
(`PostProcessor`), `scripts/src/splits.py`, `scripts/src/carports.py`,
`scripts/src/fallback.py`, `scripts/src/buildings.py`, `scripts/src/osm.py`.
