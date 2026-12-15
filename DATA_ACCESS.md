# OpenPVMapper Public Data Contract

**Contract version:** 0.2 (data release 2027.01)

**Registry:** OpenPVMapper, open database of photovoltaic installations on buildings and car-park canopies

**Access:** Public, read-only

**Format:** JSON / GeoJSON

**Coordinate reference system:** WGS 84 (EPSG:4326)

**Geographical coverage:** Metropolitan France (mainland and Corsica, 96 départements)

## 1. Scope

This contract defines the public programmatic interface to the **OpenPVMapper** database: available resources,
parameters, response shapes, recommended filtering and licensing terms.

The meaning of every column (how it is computed, fill rates, caveats) is documented once, in the
[data documentation](https://deeppvmapper.fr/content/data-documentation.html). This contract refers to it rather than
repeating it.

The live API serves the **current release** (2027.01). Previous releases remain available as versioned bulk files
(section 15).

The API is meant for queries at the scale of a **département or smaller** (a commune, a bounding box, a building, a
point). For national-scale work, download the bulk release.

## 2. Access

### 2.1 Base URL

```text
https://zelhliylrlktnasircwp.supabase.co
```

The API follows the [PostgREST](https://postgrest.org/en/stable/references/api/tables_views.html) conventions: tables
under `/rest/v1/<table>`, functions under `POST /rest/v1/rpc/<function>` with a JSON body.

### 2.2 Authentication

No account or registration is required. Every request carries the project's **publishable key**, the same one the
website uses:

```http
apikey: sb_publishable_rKz4rtTA3hpRxPgN3C3yAg_bbT5iTBi
Authorization: Bearer sb_publishable_rKz4rtTA3hpRxPgN3C3yAg_bbT5iTBi
```

The publishable key is meant for public client-side use. It grants read access to the public resources listed here
and nothing else.

```bash
curl "https://zelhliylrlktnasircwp.supabase.co/rest/v1/rpc/release_info" -X POST \
  -H "apikey: sb_publishable_rKz4rtTA3hpRxPgN3C3yAg_bbT5iTBi" \
  -H "Authorization: Bearer sb_publishable_rKz4rtTA3hpRxPgN3C3yAg_bbT5iTBi"
```

### 2.3 Limits

Each request is limited to 10 seconds of database time. Functions cap the number of returned rows (see each
function). Paginate with `offset_n` (functions) or `Range` / `offset` (table).

## 3. Default view

The database holds **every row** produced for the release, including the ones that were removed (false positives,
ground-mounted plants, duplicates…), with `validated = false` and `confidence = 0`. The **default view** is
`validated is not false`: 1,333,544 installations, 13.69 GWp. Every figure on the website uses it.

- All functions (sections 5–6) apply the default view unless `include_removed: true` is passed.
- The `detections` table (section 4) returns every row: add `validated=not.is.false` yourself.

## 4. Resources

| Resource | Method | Purpose |
| --- | --- | --- |
| `detections` | `GET` | The table itself, with PostgREST filtering |
| `search_detections` | `POST` | Filtered, paginated list of installations |
| `detection_stats` | `POST` | Totals, or totals grouped by a dimension, for any filtered subset |
| `yearly_cumulative` | `POST` | Deployment curve: installations and capacity by year of first sighting |
| `get_detection` | `POST` | One or more installations by `array_id` (removed ones included) |
| `get_detections_near` | `POST` | Installations around a point |
| `get_detections_by_rnb` | `POST` | Installations on given RNB buildings |
| `get_detections_bbox` | `POST` | GeoJSON features in a bounding box (map viewport) |
| `get_detections_in_zone` | `POST` | GeoJSON features inside an arbitrary geometry |
| `dept_capacity_stats`, `dept_yearly_stats`, `dept_source_stats` | `POST` | Pre-computed département aggregates |
| `release_info` | `POST` | Release version, counts, source codes, measured precision, licence |

### 4.1 `GET /rest/v1/detections`

Standard PostgREST filtering, column selection, ordering and pagination. Always select columns explicitly and filter
on `dpt`, `insee` or `array_id`: unfiltered scans of the whole table will time out.

Installations above 9 kWp in Gironde, default view:

```bash
curl "https://zelhliylrlktnasircwp.supabase.co/rest/v1/detections?dpt=eq.33&kwp=gt.9&validated=not.is.false&select=array_id,kwp,first_seen,confidence,sources_list" \
  -H "apikey: sb_publishable_rKz4rtTA3hpRxPgN3C3yAg_bbT5iTBi" \
  -H "Authorization: Bearer sb_publishable_rKz4rtTA3hpRxPgN3C3yAg_bbT5iTBi"
```

Useful filters: `confidence=gte.0.9`, `first_seen=gte.2020`, `sources_list=cs.{osm}` (array contains),
`power_class=in.(P4,P5)`, `rnb_id=eq.<id>`. Add `geom` to the selection to get the geometry as GeoJSON.

## 5. Query functions

All functions take a JSON body and return JSON. Unless stated otherwise they share the **common filters** below; all
are optional and combine with AND.

| Parameter | Type | Description |
| --- | --- | --- |
| `dept_codes` | text[] | Département codes, e.g. `["33"]`, `["2A","2B"]` |
| `insee_codes` | text[] | INSEE commune codes |
| `min_lon`, `min_lat`, `max_lon`, `max_lat` | number | Bounding box (all four together) |
| `first_seen_min`, `first_seen_max` | integer | Year of first sighting, inclusive. Rows without a date are excluded when either is set |
| `kwp_min`, `kwp_max` | number | Estimated capacity (kWp), inclusive |
| `confidence_min` | number | Minimum `confidence`, in [0, 1] |
| `sources` | text[] | Rows seen by **all** of these sources, e.g. `["dpvm","osm"]` (names in section 11) |
| `power_classes` | text[] | Any of `P1`…`P5` |
| `validated_only` | boolean | Only rows confirmed by a person or OpenStreetMap (`validated = true`) |
| `include_removed` | boolean | Also return removed rows (`validated = false`). Default `false` |

At least one place filter (département, commune or bounding box) keeps queries fast.

### 5.1 `search_detections`

Filtered list of installations, one JSON object per row with every public column (section 7) plus `lon` / `lat`.

| Extra parameter | Default | Description |
| --- | --- | --- |
| `with_geometry` | `false` | Add `geometry` (GeoJSON) to each row |
| `order_by` | `array_id` | `array_id`, `kwp_desc`, `confidence_asc`, `confidence_desc`, `first_seen` |
| `max_count` | 1,000 | At most 50,000 |
| `offset_n` | 0 | Pagination offset |

Largest installations of Charente seen since 2020:

```bash
curl "https://zelhliylrlktnasircwp.supabase.co/rest/v1/rpc/search_detections" \
  -H "apikey: sb_publishable_rKz4rtTA3hpRxPgN3C3yAg_bbT5iTBi" \
  -H "Authorization: Bearer sb_publishable_rKz4rtTA3hpRxPgN3C3yAg_bbT5iTBi" \
  -H "Content-Type: application/json" \
  -d '{"dept_codes":["16"], "first_seen_min":2020, "order_by":"kwp_desc", "max_count":10}'
```

### 5.2 `detection_stats`

Aggregates over the filtered subset: an array with one entry per group, or a single `all` entry without `group_by`.

`group_by`: `dpt`, `insee`, `first_seen`, `power_class`, `source` (a row counts once for each of its sources),
`validated`, `confidence_band` (`0-0.2`, `0.2-0.5`, `0.5-0.9`, `0.9-1`), `tilt_method`, `on_building`, `is_canopy`.

Each entry:

| Field | Description |
| --- | --- |
| `key` | Group value (`all` for a total) |
| `n`, `kwp`, `mwp` | Number of rows and summed capacity |
| `n_validated` | Rows with `validated = true` |
| `mean_confidence` | Mean `confidence` |
| `expected_true`, `expected_true_mwp` | Sum of `confidence` (and of `confidence × kWp`): expected number of real installations and their capacity |
| `first_seen_median` | Median year of first sighting |

```bash
curl "https://zelhliylrlktnasircwp.supabase.co/rest/v1/rpc/detection_stats" \
  -H "apikey: sb_publishable_rKz4rtTA3hpRxPgN3C3yAg_bbT5iTBi" \
  -H "Authorization: Bearer sb_publishable_rKz4rtTA3hpRxPgN3C3yAg_bbT5iTBi" \
  -H "Content-Type: application/json" \
  -d '{"group_by":"power_class", "dept_codes":["16"]}'
```

### 5.3 `yearly_cumulative`

Parameters: `dept_codes`, `insee_codes`, `confidence_min`. Returns one row per year of first sighting:
`year`, `n`, `mwp`, `cum_n`, `cum_mwp`. Rows without a date are left out.

### 5.4 `get_detection`

`{"array_ids": ["81828.0", "gen_dacf8174da697cef"]}`: GeoJSON features with every public column in `properties`, **removed rows
included**, so a reported or removed installation can still be looked up.

### 5.5 `get_detections_near`

`{"lat": 45.65, "lon": 0.156, "radius_m": 300, "max_count": 20}`: installations whose geometry lies within
`radius_m` metres (at most 5,000) of the point, closest first, each with `distance_m`. `max_count` at most 200.

### 5.6 `get_detections_by_rnb`

`{"rnb_ids": ["2CPMC12EFREQ"]}`: installations whose `rnb_id` is one of the given
[RNB](https://rnb.beta.gouv.fr) building identifiers.

## 6. Map and aggregate functions

### 6.1 `get_detections_bbox`

Parameters: `min_lon`, `min_lat`, `max_lon`, `max_lat` (required), `max_count` (default 2,000). Returns a
GeoJSON `Feature` array for the map viewport, default view only.

```bash
curl "https://zelhliylrlktnasircwp.supabase.co/rest/v1/rpc/get_detections_bbox" \
  -H "apikey: sb_publishable_rKz4rtTA3hpRxPgN3C3yAg_bbT5iTBi" \
  -H "Authorization: Bearer sb_publishable_rKz4rtTA3hpRxPgN3C3yAg_bbT5iTBi" \
  -H "Content-Type: application/json" \
  -d '{"min_lon":-0.6, "min_lat":44.8, "max_lon":-0.5, "max_lat":44.9}'
```

Each feature carries the public columns in `properties`, plus:

- `year`: same as `first_seen` (kept for compatibility);
- `sources`: source codes as a comma-separated string (section 11), kept for compatibility.

### 6.2 `get_detections_in_zone`

Parameters: `zone_geometry` (GeoJSON geometry, required), `max_count` (default 300,000). Same response as 6.1, with
exact spatial filtering on the supplied geometry (a commune outline, a study area…).

### 6.3 Département aggregates

Pre-computed on the default view, about 96 rows each, no parameters.

| Function | Columns |
| --- | --- |
| `dept_capacity_stats` | `dpt`, `n_systems`, `total_kwp`, `rank_by_capacity` |
| `dept_yearly_stats` | `dpt`, `year` (first sighting), `n_systems`, `total_kwp` |
| `dept_source_stats` | `dpt`, `source_id` (section 11), `n_systems` |

### 6.4 `release_info`

No parameters. Version, row counts (total, default view, validated, removed), capacity of the default view, source
codes, measured precision and licence.

## 7. Columns

Every public column of the release file is served, except `bbox`; the geometry column is called `geom` in the table
and `geometry` in function responses. Definitions are in the
[attribute reference](https://deeppvmapper.fr/content/data-documentation.html#schema).

| Group | Columns |
| --- | --- |
| Identification & location | `array_id`, `insee`, `dpt`, `rnb_id`, `geom`, `centroid_lon`, `centroid_lat` |
| Characteristics (estimated) | `surface` (m²), `kwp`, `power_class`, `tilt`, `azimuth`, `tilt_method`, `azimuth_method`, `on_building`, `is_canopy` |
| Dating | `first_seen`, `date_comment` |
| Sources & confidence | `sources_list`, `n_sources`, `frpv_proba`, `validated`, `confidence`, `pvcheck_score` |

`array_id` is the persistent identifier: quote it when reporting an installation. To follow an installation from
2026.07, use `id_table.parquet` in the bulk release.

### 7.1 Compatibility columns

Kept so that clients written for contract 0.1 (release 2026.07) keep working. Do not use them in new code.

| Column | Value |
| --- | --- |
| `id` | Same as `array_id` (was an integer row number in 2026.07) |
| `sources` | `sources_list` as comma-separated codes (section 11) |
| `false_positive` | `validated is false` |

Removed in 0.2: `last_seen`, `n_vintages`, `false_positive_source`.

## 8. Geometry

Geometries are in **WGS 84 / EPSG:4326**, as `Polygon` or `MultiPolygon`. They outline the panels, not the building.
Car-park canopies are grouped as one row per car park, with a `MultiPolygon`.

## 9. Data semantics

- `surface`, `kwp`, `tilt`, `azimuth` are **estimates**, not surveyed or declared values.
- `first_seen` is the first year the installation is **seen present** (IGN imagery, or an energy performance
  certificate when earlier). It is not an installation or commissioning date.
- `validated`: `true` confirmed by a person or OpenStreetMap, `false` removed, empty never reviewed.
- `confidence`: probability that the row is a real PV installation, 1 validated, 0 removed, a calibrated model
  estimate otherwise.

## 10. Recommended filtering

The default view (section 3) is the reference. Its precision, measured on 1,600 installations annotated blind, is 77%
of installations and 87% of the capacity. For higher precision, filter on `confidence`:

| Filter | Measured precision |
| --- | --- |
| default view | 77% |
| `confidence >= 0.5` | 87% |
| `confidence >= 0.9` | 95% |
| `n_sources >= 2` | 95% |
| `validated = true` | 97% |

To estimate a count or a capacity without choosing a threshold, sum `confidence` rather than counting rows
(`expected_true` in `detection_stats`).

## 11. Source codes

`sources_list` holds source names. The compatibility column `sources` and `dept_source_stats` use numeric codes.

| Code | Name | Definition |
| ---: | --- | --- |
| `0` | `dpvm` | DeepPVMapper detection on IGN aerial imagery |
| `1` | `frpv` | FRPV dataset |
| `2` | `osm` | OpenStreetMap |
| `3` | `correction` | Manual correction submitted on the map |
| `4` | `annotation_recall` | Recall annotation campaigns |
| `6` | `pvcheck` | PV Check community votes |
| `7` | `verif_mr` | Expert verification |
| `8` | `dpe` | Energy performance certificate (DPE) declaring PV |

Code `5` is reserved and unused.

## 12. Completeness

The database is **not an exhaustive inventory**. Installations missed by every source are absent, so the absence of
a row is not evidence that no PV exists at a location, and counts are counts of known installations. Coverage depends
on the imagery date of each département (2023 to 2026). See the
[data documentation](https://deeppvmapper.fr/content/data-documentation.html) for the known limits.

## 13. Data Quality & Disclaimer

OpenPVMapper is an **open research and collaborative data project** providing publicly accessible PV detection data and tools.

The registry is provided as an open-data and research resource. It is **not a certified, exhaustive, or authoritative inventory of photovoltaic installations**, and no guarantee is made that the registry accurately or completely represents the photovoltaic installations existing at any given location or date.

### 13.1 Data provided "as is"

The data and API are provided **"as is" and "as available"**, without warranties or representations regarding:

* accuracy;
* completeness;
* correctness;
* temporal currency;
* availability;
* continuity of service;
* fitness for a particular purpose;
* suitability for any specific technical, commercial, regulatory, financial, operational, or other use.

The information contained in the registry may include missing detections, false positives, inaccurate estimated attributes, outdated observations, classification errors, or other data-quality issues.

### 13.2 User responsibility

Users are responsible for independently assessing and validating the suitability of the data for their intended use.

In particular, users should independently verify data whenever accuracy, completeness, spatial precision, or recency is material to a decision or application.

This applies in particular to commercial, regulatory, financial, operational, planning, or other consequential uses.

### 13.3 No liability for downstream use

To the maximum extent permitted by applicable law, **DeepPVMapper, its contributors, and the project maintainers shall not be held responsible for decisions, losses, damages, costs, or other consequences arising from the use of, reliance on, or inability to use the registry or API**, including consequences resulting from incomplete, inaccurate, outdated, or missing data.

Users remain responsible for their own analyses, applications, products, services, and decisions based on the data.

### 13.4 No service-level commitment

The public API is provided on a best-effort basis.

No guarantee is made regarding uninterrupted availability, response times, retention of live data, backward compatibility of infrastructure, or continued operation of the public API.

For applications requiring stable, reproducible, or large-scale access, users should rely on the versioned bulk releases whenever possible.

### 13.5 Commercial use

Commercial use of the data is permitted under the **ODbL 1.0** licence (section 18).

Commercial use does not imply that DeepPVMapper provides data validation, certification, technical support, service-level commitments, warranties, or guarantees concerning the resulting application or service.

Users incorporating DeepPVMapper data into commercial products or services remain responsible for determining whether the data is sufficiently accurate and complete for their intended purpose.

### 13.6 Acceptable use

The registry and the public API are provided to support research, planning, open mapping and other lawful uses. Users are asked not to use the API or the data in any way that is unlawful or harmful, in particular:

* to identify, locate, profile or target individuals or households, including by combining the data with other sources for that purpose;
* for fraud, scams, harassment or intimidation;
* in violation of applicable law, including data protection and privacy law.

Users are also asked not to degrade the shared public API, for example through abusive request volumes. For large-scale processing, the versioned bulk releases should be used.

The maintainers may take appropriate measures against misuse, including changing access conditions and reporting it to the relevant platforms or authorities. This section concerns the use of the API and of the project's services, and does not restrict the rights granted by the ODbL licence on the data. Removal of a detection can be requested at [gabriel.kasmi@deeppvmapper.fr](mailto:gabriel.kasmi@deeppvmapper.fr).

## 14. Reporting Issues & Discussions

DeepPVMapper welcomes public feedback, questions, and contributions concerning the API and registry.

### GitHub Issues

Use [GitHub Issues](https://github.com/gabrielkasmi/deeppvmapper/issues) for **concrete problems or actionable reports**, including:

* API errors or broken endpoints;
* incorrect response formats;
* missing or incorrectly typed fields;
* suspected incorrect detections;
* erroneous attribute values;
* documentation errors;
* other reproducible technical problems.

When reporting an issue concerning a specific detection, include its `array_id` whenever possible, together with the relevant endpoint, request, error message, location, or supporting information.

### GitHub Discussions

Use the [**🔌 API & Data Discussion**](https://github.com/gabrielkasmi/deeppvmapper/discussions/19) for:

* questions about using the API;
* questions about the meaning or interpretation of the data;
* discussion of possible use cases;
* suggestions for future improvements;
* methodological or data-related discussions;
* broader feedback that does not correspond to a specific bug or error.

Public feedback may be reviewed and, where appropriate, incorporated into subsequent registry updates and contract revisions.

## 15. Live API vs. bulk releases

The live API serves the current release only. For national-scale processing, offline analysis or reproducible work,
use the versioned bulk files: `full.parquet` (every row), plus one GeoParquet per region and per département.

- [Zenodo](https://doi.org/10.5281/zenodo.21534856): versioned releases with a permanent DOI.
- [Hugging Face](https://huggingface.co/datasets/gabrielkasmi/openpvmapper): the same files, ML-friendly.

## 16. Versioning

**Current contract version:** `0.2`, data release `2027.01`.

| Contract | Release | Main changes |
| --- | --- | --- |
| 0.1 | 2026.07 | Initial contract |
| 0.2 | 2027.01 | `array_id` identifier; `validated`, `confidence`, dating and characterisation columns; default view; query functions of section 5; `last_seen`, `n_vintages`, `false_positive_source` removed; licence ODbL |

Changes to field names, types, semantics, parameters or response formats produce a new contract version. Record-level
updates (corrections, new annotations) do not.

## 17. Usage

The API runs on shared infrastructure. Prefer aggregate functions when individual rows are not needed, filter by
place, paginate, cache repeated requests, and use the bulk release for anything national.

## 18. Licence

### Data

Since release 2027.01, the database is published under the
**[Open Database License (ODbL 1.0)](https://opendatacommons.org/licenses/odbl/1-0/)**, because it includes
OpenStreetMap data. Release 2026.07 remains under CC BY 4.0.

You may use, share and adapt the data, including commercially, provided that you:

- **attribute**: "OpenPVMapper — deeppvmapper.fr", and "© OpenStreetMap contributors";
- **share alike**: a database derived from it and made public must be under ODbL too;
- **keep it open**: do not add technical restrictions to a public derived database.

Maps, figures and statistics produced from the data ("produced works") can be under any licence, with the
attribution above.

The data also contains information from IGN (BD ORTHO, LiDAR HD, BD TOPO), ADEME (DPE), the Référentiel National des
Bâtiments and FRPV.

### Code

The code, including the API and the map, is under the **MIT License**. See the repository
[LICENSE](https://github.com/gabrielkasmi/deeppvmapper/blob/main/LICENSE).

## 19. Contact

**Gabriel Kasmi**, [gabriel.kasmi@deeppvmapper.fr](mailto:gabriel.kasmi@deeppvmapper.fr)

Questions and discussion: GitHub Discussions. Bugs, API failures and data-quality reports: GitHub Issues.
