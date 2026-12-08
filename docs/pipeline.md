# Data pipeline

This page goes from the public downloads to the slim data copy the app reads. All scripts are in `scripts/`. You run
them from the project folder, they read and write only `data/` (not in git), and you can rerun them at any time. The
methods behind the steps are in [methodology.md](methodology.md), the columns of each table in the `*_schema.md` files
in this folder (German).

## Contents

1. [Overview](#overview)
2. [Conventions](#conventions)
3. [Stage 1: download and prepare](#stage-1-download-and-prepare)
4. [Stage 2: tables for the model](#stage-2-tables-for-the-model)
5. [Stage 3: model and predictions](#stage-3-model-and-predictions)
6. [Stage 4: inputs for the business case and coverage](#stage-4-inputs-for-the-business-case-and-coverage)
7. [Stage 5: export for the app](#stage-5-export-for-the-app)
8. [Analyses](#analyses)
9. [Shared modules](#shared-modules)
10. [Frozen inputs](#frozen-inputs)
11. [Pitfalls](#pitfalls)

## Overview

```mermaid
flowchart TD
  D[download_ev_data.py<br/>extract_osm.py] --> L[to_lv95.py]
  L --> C[build_cells.py<br/>cells.parquet]
  H[bfe_status_history.py<br/>status archive 2022–2026] --> P
  C --> P[build_points.py<br/>training table]
  P --> K[build_candidates.py<br/>candidates table]
  P --> M[model_v2.py<br/>cross-validation]
  K --> PR[predict_v2.py<br/>predictions + live model]
  H --> BL[bfe_locations.py<br/>historical positions]
  BL --> G[occupancy_growth.py<br/>ramp_up.py]
  C --> CV[coverage_data.py]
  PR --> E[export_app_data.py<br/>data/app/]
  CV --> E
  G -. defaults in business_case.py .-> E
```

The growth and ramp-up results are entered by hand as defaults in `scripts/business_case.py`, with source and date.
The app runs the business case live from that module.

## Conventions

- Every script finds `data/` the same way, whether it is started from the project folder or from `scripts/`:
  ```python
  _HERE = Path(__file__).resolve().parent
  ROOT = (_HERE.parent if _HERE.name == "scripts" else _HERE) / "data"
  ```
- Raw data is never changed. Each step writes to its own subfolder.
- Downloads are foreign data, so scripts that read them run with `python3 -I` (isolated mode). Never run scripts from
  inside `data/`.
- A download is skipped when the file is already there (`--force` fetches it again). Every attempt is logged in
  `data/_manifest.csv` (file, URL, size, status, licence).
- Coordinates are LV95 (EPSG:2056) throughout. The 1 km cell is `f"{floor(E/1000)}_{floor(N/1000)}"`. Tables for the
  map also carry `lat`/`lon` (WGS84).
- Computations are vectorised with pandas/numpy, without loops over cells.
- You need Python 3.11+, the packages in `requirements.txt` and about 1.5 GB of disk space for downloads and
  outputs.

## Stage 1: download and prepare

| Step | Command | Reads | Writes | Notes |
|---|---|---|---|---|
| 1 | `python3 scripts/download_ev_data.py` | internet | `data/bfe_charging/`, `bfe_demand_scenarios/`, `traffic_npvm/`, `population_statpop/`, `boundaries/`, `costs/`, `business/` (ElCom tariffs) | standard library only; NPVM traffic file 345 MB; `--only <source>` for single sources |
| 1b | `python3 scripts/download_ev_data.py --only extra` | internet | `data/statent/`, `data/oev_gueteklassen/` | STATENT jobs are a model feature since B-v2.3 |
| 2 | `python3 scripts/extract_osm.py` | Geofabrik Switzerland extract (downloads ~550 MB once) | `data/osm/*.csv` | parking, supermarkets, fuel and charging stations; replaces the overloaded Overpass servers |
| 2b | `python3 scripts/extract_osm_poi.py` | same extract | `data/lv95/osm_poi_food_and_beverage_services.csv` | optional, only for the feature test |
| 3 | `python3 scripts/to_lv95.py` | SFOE points, OSM layers | `data/lv95/` | WGS84 → LV95 with `cell_id`; flattens the SFOE JSON to one row per point; fixes 8 swapped coordinates |
| 4 | `python3 scripts/check_data.py > check_output.txt` | everything downloaded | text report | size, rows, columns, time span |

## Stage 2: tables for the model

| Step | Command | Reads | Writes | Notes |
|---|---|---|---|---|
| 5 | `python3 scripts/build_cells.py` | `lv95/`, STATPOP, SFOE demand, NPVM, boundaries, OSM | `data/cells/cells.parquet` (23,414 cells, app contract), `municipalities.parquet`, `hectares.parquet` | columns: [cells_schema.md](cells_schema.md) |
| 6 | `python3 scripts/bfe_status_history.py` | EBP archive on GitHub (~130 MB monthly files) | `data/bfe_history/point_month.parquet`, `months.csv`, `points.parquet` | occupancy per point and month since June 2022; independent of the other steps; [bfe_history_schema.md](bfe_history_schema.md) |
| 7 | `python3 -I scripts/build_points.py` | cells, status archive, wattradar (optional), NPVM, STATENT | `data/points/points.parquet` | training table, one row per measured point; needs steps 1b, 5, 6; [points_schema.md](points_schema.md) |
| 8 | `python3 -I scripts/build_candidates.py` | cells, points, NPVM, STATENT | `data/candidates/candidates.parquet` (93,656 rows) | a new point per cell and charger type, same features; [candidates_schema.md](candidates_schema.md) |
| 9 | `python3 scripts/bfe_locations.py` | Internet Archive captures, archive git history | `data/bfe_locations/` (270 MB) | historical positions and opening month per site; [bfe_locations_schema.md](bfe_locations_schema.md) |

## Stage 3: model and predictions

| Step | Command | Writes | Notes |
|---|---|---|---|
| 10 | `python3 -I scripts/model_v2.py` | `data/model/v2_cv_metrics.csv`, `v2_oof.parquet`, `v2_importance.csv` | baselines and gradient boosting in spatial cross-validation, permutation importance of the app model per group; [model_v2.md](model_v2.md) |
| 11 | `python3 -I scripts/predict_v2.py` | `data/model/predictions.parquet` (contract), `v2_band_oof.parquet`, `v2_band_offsets.csv`, `live_model.joblib`, `live_model.json` | final model `B-v2.3`, 80 % band, out-of-fold errors for the chance to break even, fitted model for the live prediction; about 7 minutes |

## Stage 4: inputs for the business case and coverage

| Step | Command | Writes | Notes |
|---|---|---|---|
| 12 | `python3 scripts/occupancy_growth.py` | `data/model/occupancy_growth.csv` | yearly growth AC/DC from clean 15-minute months only; default +6 % in `business_case.py` |
| 13 | `python3 -I scripts/ramp_up.py` | `data/model/ramp_up.csv` | occupancy of new sites relative to the network by year; defaults `ramp_up_year1/2` |
| 14 | `python3 -I scripts/coverage_data.py` | `data/app/coverage_hectares.parquet` (in git, 2.5 MB) | EVs without home (and work) charging per inhabited hectare; a few seconds |

Electricity tariffs: step 1 also fetches the ElCom 2026 tariffs per municipality (alone: `--only elcom`) into
`data/business/energy_price_municipality.csv`, which the export copies to the app.

## Stage 5: export for the app

| Step | Command | Writes | Notes |
|---|---|---|---|
| 15 | `python3 scripts/export_app_data.py` | `data/app/` (17 MB, in git) | contract columns only, float32, zstd; checks every file against the contract; writes the live bundle `data/app/live/` and checks that it reproduces `predictions.parquet` exactly |

Variants: `--mock` writes test data in the contract schema (no live model, removes the coverage file).
`--cells data/app/cells.parquet` keeps the exported cells when only the model changed. A local app picks up a new
export after a restart, the published app after the next push to `main`.

## Analyses

These scripts do not feed the app directly. They back the decisions and figures in the docs.

| Command | Writes | Purpose |
|---|---|---|
| `python3 -I scripts/competition_effect.py` | `data/model/competition_effect.csv` | cannibalisation by a new site (difference-in-differences, ~15 s); used in "Plan together" |
| `python3 -I scripts/backtest_new_sites.py` | `data/model/backtest_new_sites*.csv` | would the model have picked the good sites opened 2023–2025? (after steps 11 and 15) |
| `python3 -I scripts/model_choice.py` | `data/model/model_choice_cv_metrics.csv`, `model_choice_gain.csv`, `model_choice_tuning.csv` | the app model against linear regression, Poisson regression and a random forest, and its hyperparameters made smaller and larger (~10 min) |
| `python3 -I scripts/model_variants.py` | `data/model/variants_cv_metrics.csv` | separate AC/DC models and road features (~3 min) |
| `python3 -I scripts/extra_features.py` | `data/features_extra/`, `data/model/extra_features_cv_*.csv` | jobs, hotels, food places, public transport class (~6 min; needs step 1b and the OSM extract) |
| `python3 scripts/critical_evaluation.py` | `evaluation/critical_evaluation/<timestamp>/` | critical evaluation of data, model, band, business case and decision rule (Immanuel; `--skip-refit` without retraining); see [evaluation/README.md](../evaluation/README.md) |

## Shared modules

The scripts above import these modules, and the backend uses some of them. They are not run on their own.

| Module | Content |
|---|---|
| `site_features.py` | features at the exact location (sites, neighbours, demand within 1 km, POIs within 300 m, competition, roads, jobs) for training, candidates and the live prediction |
| `charging_data.py` | readers for charging points and wattradar that need only pandas |
| `municipalities.py` | municipality mergers, SFOE scenario names, path of the boundaries |
| `business_case.py` | ten-year business case, defaults with sources, tipping points and crash test; loaded by the app at runtime (contract in [architecture.md](architecture.md#data-contracts)) |
| `live_model.py` | saving and loading the live bundle, features for any coordinates |

## Frozen inputs

All published figures (model `B-v2.3`, the app, the evaluation) use the SFOE charging-point export of 17 November
2026 (18,004 EvseIDs). The file changes daily: on 3 December it had 19,173 EvseIDs, 724 of the old ones were gone
and 1,893 new. A new download changes the training points, the competition features and every figure. To work on the
model without changing it:

- do not run `download_ev_data.py --force` for the SFOE files, or
- start from the data package of the submission (`ev-gap_data_package_2026-12-08.zip`, link in the
  submission): the raw downloads in this frozen state plus all tables and results of `B-v2.3`. Unzip it at the root
  of the repository. Its `data/README_data_package.md` lists the contents and `data/SHA256SUMS.txt` the checksums.

We checked the package on a fresh clone of `main` on 8 December 2026. All checksums match, the notebooks run with
unchanged outputs, and the local steps from `to_lv95.py` to `export_app_data.py`, plus the backtest, rebuild every
table and result byte for byte from the raw data, with one exception. The stored `occupancy_growth.csv` was
computed when the status archive ended in October 2026; the archive in the package also holds November 2026, so a
rerun gives a national growth of +5.3 % (AC), +11.3 % (DC) and +6.1 % (all) instead of +5.2 %, +11.0 % and +6.0 %. The default in `business_case.py` stays at +6 %.

## Pitfalls

- The SFOE servers answer with gzip. The scripts unpack it themselves.
- 32 SFOE points have wrong coordinates (Malta, 0/0, Italy): filter with `in_switzerland_box`. 6 EvseIDs appear twice
  (two operators): count charging points only through `charging_data.charging_points()`.
- wattradar counts an **unknown** status as free. `build_points.py` drops points with at least 30 % unknown status in
  the archive (`no_status`, e.g. Tesla) and stops without the archive.
- Neighbour features must leave out the whole own **site** (`site_id`), and in the "new region" cross-validation they
  are recomputed per fold from training points only. The stored `nb_*` columns are for the final model only.
- In the archive, EvseIDs change over time, so `first_seen` is not an opening date. Monthly comparisons should use the
  clean months in `months.csv` (October–December 2025 has a break, February–July 2026 only 20–53-minute snapshots).
- After retraining (`predict_v2.py`) always run `export_app_data.py`, so `data/app/live/` matches `predictions.parquet`.
  If scikit-learn changes, update the pin in `app/backend/requirements.txt` (a test compares it with `model.json`).
- Features of a new point are defined only in `build_candidates.location_features` / `new_point_attributes` and
  `site_features.py`, never separately for the live prediction.
- The backend runs with pandas 3 in CI and Docker, the pipeline often with pandas 2. Run the backend tests with
  pandas 3 before pushing.
