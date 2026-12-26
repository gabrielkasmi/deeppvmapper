# Countries

DeepPVMapper is country-agnostic: what is specific to a country lives in a
**profile** (`regions/{name}.yml`), not in the code.

## Covered countries

| Profile | Country / region | Zone | Imagery | Surface model | Status |
|---|---|---|---|---|---|
| `fr` | France | département | BD ORTHO 20 cm (IGN) | LiDAR HD + MNS Correl | production |
| `ch` | Switzerland | canton (NUTS-3) | SWISSIMAGE 10 cm | swissSURFACE3D | validated |
| `nl` | Netherlands | COROP (NUTS-3) | Beeldmateriaal HR 5-8 cm | AHN | validated |
| `ee` | Estonia | NUTS-3 | Maa- ja Ruumiamet 20 cm | LOD2 building models | validated |
| `be-wal` | Belgium (Wallonia) | arrondissement (NUTS-3) | SPW orthophotos 25 cm | none (imputed) | validated |
| `be-vlg` | Belgium (Flanders) | arrondissement (NUTS-3) | Digitaal Vlaanderen 15 cm | DHMV II | validated |
| `be-bru` | Belgium (Brussels) | commune (NIS) | UrbIS 5 cm | DHMV II | validated |
| `es` | Spain | province (NUTS-3) | PNOA 15-25 cm | none (imputed) | validated |
| `de-mv` | Germany (Mecklenburg-Vorpommern) | Kreis (NUTS-3) | LAiV DOP20 20 cm | DOM1 | validated |
| `de-nw` | Germany (North Rhine-Westphalia) | Kreis (NUTS-3) | Geobasis NRW DOP10 10 cm | DOM1 | validated |
| `pl` | Poland | subregion (NUTS-3) | GUGiK orthophotomap 25 cm | NMPT | validated |
| `us-nyc` | USA (New York City) | borough (FIPS) | NYS orthoimagery 15 cm | none (imputed) | validated |
| `us-ma` | USA (Massachusetts) | county (FIPS) | MassGIS 15 cm | none (imputed) | validated |
| `us-ct` | USA (Connecticut) | planning region (FIPS) | CT ECO 7.5 cm | CT ECO 2023 LiDAR | validated |

The 11 non-French profiles above were validated end-to-end on 2026-12-26
(campaign `c20261226`: 14 zones run in parallel on Modal, 12 successes).
`be-bru` and `pl` failed that day on degraded external services (irisnet.be
answering HTTP 503, the GUGiK WCS trickling data) — service-side, not
profile-side; both are suspended and will be rerun when the services recover
(the resume contract redoes only what is missing).

The models were trained on French BD ORTHO (20 cm); outside France they run
zero-shot.

## Pages

| Page | Content |
|---|---|
| [Running outside France](country-agnostic.md) | Quick start, detailed principle, imagery sources, profiles |
| [Country equivalences](countries.md) | Layer-by-layer comparison of all profiles, sources and licences |
| [Adding a country](adding-a-country.md) | Step-by-step guide: profile, custom source module, tests, PR |
