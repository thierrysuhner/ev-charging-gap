# REST API

The FastAPI backend (`app/backend/main.py`) serves JSON under `/api/` and, in production, the static frontend on the
same origin. Locally it runs on <http://localhost:8000>. FastAPI's interactive documentation of every endpoint and
model is at <http://localhost:8000/docs>. Frontend types for all responses: `app/frontend/lib/api.ts`.

The contract of these endpoints is fixed (see [architecture.md](architecture.md)).

## Common request fields

| Field | Values | Default | Meaning |
|---|---|---|---|
| `charger` | `ac_22`, `dc_50`, `dc_150`, `dc_350` | depends on the endpoint | charger type |
| `params` | `{name: number}` | `{}` | overrides of the business-case defaults (names as in `DEFAULTS`, e.g. `capex_chf`, `occupancy_growth`, `discount_rate`, `grant_chf`) |
| `filters.kanton` | canton code, e.g. `ZH` | none | only cells in this canton |
| `filters.min_chance` | 0–1 | 0.6 | minimum chance to break even for a gap |
| `energy_prices` | `municipal`, `uniform` | `municipal` | ElCom tariff of the cell's municipality, or one price for all |

## Endpoints

### Status and metadata

| Endpoint | Returns |
|---|---|
| `GET /api/health` | liveness check (used by Docker and the deploy) |
| `GET /api/meta` | data source (real or test data), business module (real or stub), model version, `DEFAULTS` with sources and slider ranges, charger types, cantons, contract check results (`schema`); `gap` (minimum-chance options, source of the model errors, largest minimum spacing of a plan), `live` (available, reason if not, model version, training points, maximum sites), `coverage` (available, walking distances, hub radius, solutions, minimum EVs, largest contribution, EVs in total) |
| `GET /api/sources` | data sources and licences from [SOURCES.md](SOURCES.md), plus fixed attributions |

### Map and cells

| Endpoint | Request | Returns |
|---|---|---|
| `GET /api/cells/geometry` | – | `cell_id` and polygon corners (WGS84) for every cell; load once and cache |
| `POST /api/cells/evaluate` | `charger`, `params`, `filters`, `energy_prices` | per cell `pred_occupancy`, `npv_chf`, `break_even_occupancy`, `break_even_chance`, `nearest_same_kind_km`, `gap`; key figures (gap cells, NPV of the top 50, share of residents in gap cells) |
| `GET /api/cells/{cell_id}` | – | `features`: the location inputs of the model at the cell's new point (`features_source: "model"`, from the live bundle; jobs, residents, roads, competition, parking), each with the canton and Swiss median over all cells; without the live bundle the columns of the cells table (`"cells"`). Charging points nearby |
| `POST /api/cells/{cell_id}/business` | `params`, `energy_prices` | business case for all four charger types: occupancy with band, NPV with band, payback, kWh per day, electricity price with source and ElCom category, chance to break even, distance to the nearest point of the same kind, `tipping_points` (per assumption: value, range, tipping value, status) and `crash_test` (share of 5,000 scenarios with NPV > 0, NPV P10/P50/P90) |

### Ranking and joint planning

| Endpoint | Request | Returns |
|---|---|---|
| `GET /api/ranking` | query: `charger`, `sort` (`npv`, `gap`, `chance`), `kanton`, `min_chance`, `gap_only`, `limit` (default 200), `format` (`json` or `csv`), `energy_prices` | top cells with municipality, occupancy, NPV, chance, electricity price, distance to the nearest point of the same kind |
| `POST /api/plan` | `charger` (default `dc_150`), `n` (1–15), `min_spacing_km` (0 = off), `params`, `filters`, `energy_prices` | `picks` in order of choice (occupancy, NPV and chance together and alone, `competes_with`: planned neighbours within 1 km), `ranking_top` (the first n of the ranking, built together), `summary` (NPV sums, pairs within 1 km), `competition` (kind, loss, radius, source) |

### Coverage

| Endpoint | Request | Returns |
|---|---|---|
| `POST /api/coverage` | `solution` (`ac_22`, `dc_50`, `dc_150`), `radius_m` (300, 500, 750, 1000), `contribution_share` (0–0.5), `params`, `filters`, `energy_prices` | per cell `unserved` (EVs that can charge neither at home nor at work), `unserved_upper` (all EVs without home charging), `newly_served`, `stage` (0 pays for itself, 1 with contribution, 2 needs support, −1 no prediction), `npv_chf`, `funding_gap_chf`, `break_even_chance`, `visible`; key figures and the largest contribution |
| `POST /api/coverage/plan` | as above plus `n` (1–30) | `picks` in order (municipality, stage, EVs newly served, occupancy, NPV, chance, funding gap, contribution paid, `competes_with`, CHF per EV served), `summary` (served before and after, contributions, gaps, NPV, stages), `competition` |
| `POST /api/cells/{cell_id}/coverage` | as `/api/coverage` | one cell: unserved EVs (main figure and upper bound) and the three solutions side by side |

Without `data/app/coverage_hectares.parquet`, or with test data, the coverage endpoints answer
`503 {"code": "coverage_unavailable"}`.

### Own sites (live model)

`POST /api/sites/predict`

| Field | Meaning |
|---|---|
| `csv` | text of an uploaded file (at most 1 MB): comma or semicolon, decimal comma allowed, German or English column names; coordinates as lat/lon, LV95 or LV03; optional per row: charger type, power, number of points, access, own investment, selling and electricity price |
| `sites` | alternatively a list of site records (e.g. `input` of an earlier answer with changed values) |
| `charger` | type for rows without one; `all` for every type (default `dc_150`) |
| `params`, `energy_prices` | as above |

Returns `rows` per site and charger type: `row`, `line` (line in the file, header = 1), `pred_occupancy`, `pred_low`,
`pred_high`, `map_occupancy` (the map's value for that cell), `break_even_occupancy`, `break_even_chance`, `npv_chf`
with `npv_low` / `npv_high`, `payback_years`, `kwh_per_day`, `capex_chf`, electricity price and source,
`nearest_same_kind_km`, `own` (values taken from the file), `input`. Skipped rows come in `errors` with `row`, `line`
and a code (`no_coordinates`, `outside_switzerland`, `outside_cells`, `bad_charger`, `bad_points`, `bad_access`,
`bad_number`). At most 1,000 rows. The file is not stored. Errors of the whole file: `422` with `detail.code`. Without
a live model: `503 live_unavailable`.

## Examples

```bash
curl -s localhost:8000/api/health
curl -s -X POST localhost:8000/api/cells/evaluate -H 'content-type: application/json' \
     -d '{"charger": "dc_150", "filters": {"kanton": "ZH", "min_chance": 0.7}}'
curl -s "localhost:8000/api/ranking?charger=dc_150&sort=chance&limit=20&format=csv"
curl -s -X POST localhost:8000/api/sites/predict -H 'content-type: application/json' \
     -d '{"csv": "lat,lon\n47.3769,8.5417", "charger": "all"}'
```
