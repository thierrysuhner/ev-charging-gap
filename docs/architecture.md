# Architecture

This page shows how the parts fit together and which interfaces they share. Different people in the team built the
pipeline, the model, the business case and the app, so the parts talk to each other through fixed data contracts.

## Components

```mermaid
flowchart LR
  subgraph Offline["Offline: scripts/ (Python, run by hand)"]
    DL[Downloads and preparation] --> TB[Tables<br/>cells, points, candidates]
    TB --> MD[Model B-v2.3<br/>predict_v2.py]
    MD --> EX[export_app_data.py]
    TB --> EX
  end
  EX -->|data/app/, in git| BE
  BC[scripts/business_case.py] -->|imported at runtime| BE
  LM[scripts/live_model.py<br/>scripts/site_features.py] -->|imported at runtime| BE
  subgraph Online["Online: one Docker container"]
    BE[FastAPI backend<br/>app/backend] -->|JSON /api/*| FE[Next.js static export<br/>app/frontend/out]
    BE -->|serves| FE
  end
  FE --> U[Browser]
```

| Component | Where | Technology | Role |
|---|---|---|---|
| Data pipeline | `scripts/` | Python, pandas, geopandas, scikit-learn | downloads, tables, model, analyses; writes `data/` |
| Business case | `scripts/business_case.py` | numpy, vectorised | NPV, break-even, tipping points, crash test; used by the pipeline and live by the app |
| Live model | `scripts/live_model.py`, `scripts/site_features.py`, `data/app/live/` | joblib, scikit-learn | features and prediction for any coordinates |
| Backend | `app/backend/` | FastAPI, pandas | loads the data once, computes gaps, business case, coverage, plans and live predictions per request |
| Frontend | `app/frontend/` | Next.js static export, TypeScript, Tailwind, MapLibre + deck.gl, Liquid Glass UI | map, site detail, ranking, own sites, method page |
| Deployment | `Dockerfile`, `deploy/`, `.github/workflows/deploy.yml` | Docker, GitHub Actions, Azure VM, Caddy | builds and ships one container on every push to `main` |

## Data flow at runtime

1. At start-up (`app/backend/data.py`) the backend loads the cells and predictions, the charging points, the
   electricity prices, the out-of-fold errors for the chance to break even, the coverage hectares and the live
   bundle. It checks each file against its contract (`app/backend/schema.py`) and lists any problem on the
   *Method & data* page.
2. A map request (`POST /api/cells/evaluate`) evaluates the business case for all ~23,000 cells at once, for the
   chosen charger type and sliders. The backend computes the chance to break even and the gap flag and returns one
   row per cell, in less than 300 ms if all goes well. The cell polygons come once from `GET /api/cells/geometry` and
   stay cached in the browser.
3. The site page (`GET /api/cells/{id}`, `POST /api/cells/{id}/business`) gets the model's features at the new point,
   compared with the canton and Switzerland, and the business case for all four charger types with tipping points
   and crash test.
4. For own sites (`POST /api/sites/predict`) the backend parses the CSV, computes the features at each location,
   predicts with the live model and then runs the same business case and chance.

The backend imports the business case live from `scripts/business_case.py`. New assumptions there apply after the
next deploy, without a new export.

## Data contracts

The names below are fixed.

- `cells.parquet`: one row per 1 km cell, written by `build_cells.py` and slimmed by the export. Contract
  `CELL_COLUMNS` in `app/backend/config.py`; columns in [cells_schema.md](cells_schema.md).
- `predictions.parquet`: one row per cell and charger type (`ac_22`, `dc_50`, `dc_150`, `dc_350`) with
  `pred_occupancy`, the 80 % band `pred_low` / `pred_high` and `model_version`, written by `predict_v2.py`. Contract
  `PRED_COLUMNS` in `app/backend/config.py`; how it is computed in [model_v2.md](model_v2.md) (German).
- `scripts/business_case.py`: the business case, imported by the backend at runtime. Formulas and assumptions are
  in [business_case.md](business_case.md) (German). The interface:

  ```python
  CHARGERS = ["ac_22", "dc_50", "dc_150", "dc_350"]
  DEFAULTS: dict          # every parameter per charger type, with value, source and date
  evaluate(occupancy, charger, energy_price_chf_kwh=None, **overrides) -> dict
      # vectorised; keys: kwh_per_day, revenue_chf_y, energy_cost_chf_y, opex_chf_y, capex_chf,
      # annuity_chf_y, profit_chf_y, payback_years, npv_chf, break_even_occupancy
  break_even_occupancy(charger, energy_price_chf_kwh=None, **overrides) -> float
  RANGES: dict            # plausible range of every uncertain assumption, with source
  tipping_points(occupancy, charger, energy_price_chf_kwh=None, occupancy_range=None, **overrides) -> DataFrame
  crash_test(occupancy, charger, energy_price_chf_kwh=None, occupancy_ratios=None, n_draws=5000, seed=0, **overrides) -> dict
  sensitivity(occupancy, charger, **overrides) -> DataFrame   # analyses only; the app does not use it
  ```

  The app needs the first four names. It shows tipping points and the crash test when those functions exist.
  Importing the module has no side effects.
- The REST API: endpoints and payloads are in [api.md](api.md).

### Files the app reads (`data/app/`)

| File | Written by | Used for |
|---|---|---|
| `cells.parquet`, `predictions.parquet` | `export_app_data.py` | map, ranking, site page |
| `charging_points.parquet` | `export_app_data.py` | charging points near a cell on the site page |
| `energy_prices.parquet` | `export_app_data.py` (from ElCom) | electricity price per municipality and category |
| `prediction_errors.parquet` | `export_app_data.py` (from `v2_band_oof.parquet`) | chance to break even |
| `coverage_hectares.parquet` | `coverage_data.py` | Coverage view |
| `meta.json` | `export_app_data.py` | real or test data, export time, row counts, model version |
| `live/` | `export_app_data.py` | fitted model (`model.joblib`, `model.json` with library versions) and feature inputs (cells, hectares, charging points, POIs, roads, jobs) |

## Fallbacks

| Missing | Behaviour |
|---|---|
| `data/cells/` and `data/model/` | the backend uses `data/app/` |
| `data/app/` as well | generated test data in the contract schema, amber "Demo mode" banner |
| `scripts/business_case.py` or a required name in it | `business_stub.py`, banner |
| live bundle, or a different scikit-learn version than at training | the app runs without "Your sites"; `/api/meta` → `live.available = false` with the reason |
| `coverage_hectares.parquet` or test data active | the Coverage view is unavailable (`503 coverage_unavailable`) |
| `docs/SOURCES.md` | the method page shows only the fixed attributions |
