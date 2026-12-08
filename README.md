# EV Charging Gap Switzerland

**Where in Switzerland are public charging points for electric cars missing, and would a new one pay off there?**

We built a web app that answers this for every 1 km cell of Switzerland. It predicts how busy a new charging point
would be, turns that into a ten-year business case and shows where a new point is likely to break even. The model
learns from the measured occupancy of about 14,000 Swiss charging points over twelve months.

- **Live app:** <https://ev-gap.tsuhner.com>
- **Course:** Business Analytics & Data Science Applications, University of St. Gallen, autumn 2026, group 4
- **Status:** model `B-v2.3`, data as of November 2026

> This is the public copy of our code for the course submission, a snapshot of 8 December 2026. The live app is
> deployed from the team's private repository. Left out here: the per-point data from wattradar.ch (licensed to
> the project only) and our own recording of the live status.

---

## Contents

1. [What the app does](#what-the-app-does)
2. [How it works](#how-it-works)
3. [Key results](#key-results)
4. [Repository layout](#repository-layout)
5. [Quick start: run the app](#quick-start-run-the-app)
6. [Rebuild the data and the model](#rebuild-the-data-and-the-model)
7. [Tests and checks](#tests-and-checks)
8. [Deployment](#deployment)
9. [Documentation](#documentation)
10. [Data sources and licences](#data-sources-and-licences)
11. [Limitations](#limitations)
12. [Team](#team)

---

## What the app does

Building public charging is expensive: a 150 kW fast charger with two points cost the town of Nidau about
CHF 198,000, almost half of it for the grid connection. At the same time, occupancy differs widely between sites.
Operators, municipalities and investors often decide by gut feeling or by rough ratios such as "EVs per charging
point". The app supports one decision: **where to build the next charging point, and whether it will pay off.**

The map has two views for two kinds of users:

| View | For | Question | What it shows per 1 km cell |
|---|---|---|---|
| **Fast charging** | Operators, investors | Does a new fast charger (50, 150 or 350 kW) pay off here? | Expected occupancy with an 80 % band, net present value (NPV), break-even occupancy and the **chance to break even**. A cell is a *gap* if that chance is at least 60 % (adjustable). |
| **Coverage** | Municipalities, cantons | Where do EV owners lack a place to charge, and what would it cost to change that? | EVs that cannot charge at home or at work and have no public AC point within walking distance; for an AC point or a fast-charging hub: EVs newly served, NPV, funding gap and funding stage. |

The app has five pages:

| Page | Purpose |
|---|---|
| **Map** | The two views above, coloured by gap, chance, occupancy or NPV, with a canton filter, the minimum chance, three business-case sliders (electricity price, growth, discount rate) and planning of up to 30 coverage sites. |
| **Site detail** | One cell: first the chance to break even, NPV and payback for all four charger types, then occupancy with band, the crash test (5,000 scenarios) and the tipping point of every assumption, the full business case, and the location features the model uses compared with the canton and Switzerland. |
| **Ranking** | Top cells by NPV, chance or gap, as a table or CSV. "Plan together" picks up to 15 sites jointly; planned sites of the same kind within 1 km lower each other's occupancy by the displacement estimated from past openings (DC 20 %, AC 7 %). |
| **Your sites** | Upload a CSV of your own locations (or type an address or coordinates): the model predicts each site live with your own investment, prices and charger type. |
| **Method & data** | How it works in three steps, three numbers on accuracy, the main limitations, and all sources and licences. |

## How it works

```mermaid
flowchart LR
  subgraph Data["Public data (scripts/download_ev_data.py and others)"]
    A[SFOE charging points<br/>and status archive 2022–2026]
    B[Population, jobs, traffic,<br/>OpenStreetMap, EV stock]
    C[ElCom tariffs,<br/>operator prices, cost sources]
  end
  A & B --> T[Training table<br/>one row per measured point]
  A & B --> K[Candidates table<br/>a new point per cell and charger type]
  T --> M[Model B-v2.3<br/>gradient boosting, AC and DC separately]
  M --> P[Predictions with 80 % band]
  K --> P
  P --> BC[Business case<br/>NPV, break-even, chance]
  C --> BC
  BC --> APP[Web app<br/>FastAPI + Next.js]
  M -. live model .-> APP
```

1. We measure how busy a charging point is: the share of time it was occupied over twelve months (November 2025 –
   October 2026). The data come from a public archive of the SFOE status feed, with a snapshot about every 15 minutes.
2. We describe every place the same way. For each measured point, and for an imagined new point in every cell, the
   same functions compute 42 features: residents, EVs without home charging and jobs nearby, traffic and distance to
   the motorway, parking and shops within 300 m, competition within 500 m and 1 km, and the point's own attributes.
3. Gradient boosting learns occupancy from these features, with one model for AC and one for DC, weighted so that
   every site counts once. We checked it with spatial cross-validation on the measured points (holding out whole
   sites and whole 10 km blocks) and with a backtest of sites opened 2023–2025. Each prediction for a new point
   comes with an 80 % band calibrated on out-of-fold errors.
4. A ten-year business case turns the prediction into an NPV and the occupancy needed to break even. It uses the
   investment, operating cost, the municipality's electricity price, operator selling prices, and the measured
   ramp-up and growth. The **chance to break even** is the share of comparable measured points whose occupancy
   reached that level.

Details: [docs/methodology.md](docs/methodology.md).

## Key results

For model `B-v2.3`: Spearman rank correlations between predicted and measured occupancy in spatial cross-validation
(mean over folds), and checks of the decision rule.

| Check | Result | Comparison |
|---|---|---|
| Measured site held out, measured sites nearby (folds by site) | **0.31** | neighbour rule 0.18, EVs per charging point −0.04 |
| New region (whole 10 km blocks held out) | **0.24** | neighbour rule 0.14 |
| Fast chargers (DC + HPC), by site / new region | 0.45 / 0.45 | |
| Top 10 % of predictions (folds by site) | 1.74 × the average occupancy | |
| 80 % band, model refitted without whole regions | contains 81 % of the measured values there | target 80 % |
| Backtest: DC sites opened 2023–2025, competition as at opening, other features from today | rank correlation **0.38** | neighbour rule 0.11 |
| Backtest: the 41 of those DC sites the rule flags as gaps (chance ≥ 60 %) | 63 % on course to break-even after their first year | 33 % of the others |
| Displacement: new DC site within 1 km | existing DC sites about −20 % occupancy in the following year | 10–90 %: −26 to −9 %; placebo a year earlier −5 % |

All of these checks look backwards: they test the model on points and sites that already exist or opened in the
past. None is prospective, since nobody has yet chosen a site with the app and watched how it did. "Break-even" means that the measured occupancy reaches the occupancy the business case needs; no
operator revenues were available, so no check measures profit. "On course" projects the first year's occupancy with
the measured ramp-up. In the backtest only the competition is set back to the opening date; residents, jobs and
traffic are today's values.

The displacement estimate compares existing sites near an opening with sites without one, 12 months before and after
(difference-in-differences). It is causal only if both groups would have developed alike without the opening. For DC
that is plausible but not proven: the placebo one year earlier is close to zero (−5 %, 10–90 %: −16 to +7 %), and
sites built later as controls give the same estimate (−23 %); openings may still follow local demand. For AC it is
not identified: the placebo is +9 %, so new AC sites open where occupancy was already rising, and the −7 % is only an
indication. Joint planning uses 19.9 % (DC) and 7.3 % (AC) as a planning assumption; the NPV of a single site leaves
it out. The final evaluation recomputes the DC estimate at −22 % (−30 to −13 %).

With the default assumptions, **1,330 cells** are gaps for a 150 kW fast charger (chance ≥ 60 %). Public AC charging
almost never pays off on its own (2 gaps); in the Coverage view a fast-charging hub serves far more EVs without home
charging than AC points at the doorstep. The gaps depend on the assumptions: without occupancy growth, 21 % remain.
More in [docs/methodology.md](docs/methodology.md) and the critical evaluation in
[evaluation/](evaluation/README.md).

Immanuel's [final evaluation](evaluation/critical_evaluation/20261208_003521_324539/REPORT.md) checks the
published model in five stages. A few of its results:

- The published model's out-of-fold errors, pooled, average 6.9 percentage points (R² 0.09, Spearman 0.31).
- With the model refitted without whole regions, the band contains 81 % of the measured values there (target 80 %)
  and is 20 percentage points wide. In 10 of 26 groups by region and charger type it falls below 80 %.
- On the same split, 72 % of the fast chargers the rule flags for DC 150 kW at 60 % reach break-even occupancy, and
  40 % of those that reach it are flagged.
- Planning and coverage came out consistent in every case it tested.

The evaluation cannot show realised returns or how sites chosen today will do. A single prediction stays uncertain and the gaps
depend on the assumptions: use the app to screen sites, not as proof that a site pays off.

## Repository layout

```
.
├── README.md               this file
├── requirements.txt        Python packages for the pipeline (includes the backend's)
├── Makefile                app commands: install, dev, test, check, serve, export, docker, notebooks
├── Dockerfile              one image: FastAPI serves the API and the static frontend
├── app/
│   ├── backend/            FastAPI: data loading, gap rule, business case, coverage, planning, live model
│   └── frontend/           Next.js (TypeScript, Tailwind, MapLibre + deck.gl, Liquid Glass UI)
├── scripts/                data pipeline, model and analyses (Python, run in the order of docs/pipeline.md)
├── tests/                  tests of the pipeline (pytest, small mock data)
├── notebooks/              guided tour: data and target, features and model, evaluation, decision (Jupyter)
├── evaluation/             critical evaluation of the model and the decision rule (one folder per run)
├── deploy/                 Azure VM: Docker Compose, Caddy, setup and deploy scripts
├── .github/workflows/      CI: tests on every push to main (image build and deploy only in the private repository)
├── docs/                   documentation (index in docs/README.md)
└── data/                   not in git, except the folder below
    └── app/                slim copy the app reads (17 MB, from scripts/export_app_data.py)
```

## Quick start: run the app

The app runs from `data/app/`, which is in git, so you do not need to rebuild any data.

**Requirements:** Python 3.11 or newer (3.12 in production), Node.js 24, `make`.

```bash
make install    # Python packages (requirements.txt) and Node packages (app/frontend)
make dev        # backend on http://localhost:8000, frontend on http://localhost:3000; Ctrl+C stops both
```

Open <http://localhost:3000>. The backend loads its data at start-up, in this order:

1. `data/cells/cells.parquet` and `data/model/predictions.parquet`, if you have built the pipeline locally;
2. otherwise the slim copy in `data/app/`;
3. otherwise generated test data in the contract schema (the app then shows a "Demo mode" banner).

**One service, as in production:**

```bash
make serve                                   # static frontend build + API on http://localhost:8000
docker build -t ev-charging-gap . && docker run -p 8000:8000 ev-charging-gap
```

Environment variables, the backend modules and where to change texts, colours or parameter ranges:
[docs/app.md](docs/app.md).

## Rebuild the data and the model

Only needed to change the data or the model. All downloads are public; they need about 1.5 GB of disk space and
write only to `data/`, which is not in git. Run from the project folder:

```bash
pip install -r requirements.txt
python3 scripts/download_ev_data.py                # SFOE, traffic, population, boundaries, cost PDFs, ElCom
python3 scripts/download_ev_data.py --only extra   # STATENT jobs (model feature) and public transport classes
python3 scripts/extract_osm.py                     # OpenStreetMap layers from the Geofabrik extract
python3 scripts/to_lv95.py                         # everything to LV95 with its 1 km cell
python3 scripts/build_cells.py                     # one row per 1 km cell (app contract)
python3 scripts/bfe_status_history.py              # SFOE status archive 2022–2026 -> occupancy per point and month
python3 -I scripts/build_points.py                 # training table (one row per measured point)
python3 -I scripts/build_candidates.py             # candidates table (a new point per cell and charger type)
python3 scripts/bfe_locations.py                   # historical positions (growth, ramp-up, backtest)
python3 -I scripts/model_v2.py                     # spatial cross-validation and baselines
python3 -I scripts/predict_v2.py                   # predictions and the live model for the app (B-v2.3, ~7 min)
python3 scripts/occupancy_growth.py                # growth of occupancy per year (business case)
python3 -I scripts/ramp_up.py                      # ramp-up of new sites (business case)
python3 -I scripts/coverage_data.py                # EVs without home charging per hectare (Coverage)
python3 scripts/export_app_data.py                 # slim copy for the app -> data/app/
```

`-I` runs Python in isolated mode for scripts that read downloaded files. The analyses (cannibalisation, backtest,
model variants, feature tests, critical evaluation) and every script's inputs, outputs and run time are listed in
[docs/pipeline.md](docs/pipeline.md).

`build_points.py` also reads the per-point data from wattradar.ch in `data/wattradar/`. They are licensed to the
project only, so the public copy of the repository does not have them. Without them the script still runs, but
`charges_per_day` stays empty and the training table differs slightly: 13,790 instead of 13,725 training points,
because the filter for long-term parkers falls back to the archive. The cross-validation stays within the spread
over the folds (Spearman by site 0.308 instead of 0.313, in new regions 0.248 instead of 0.242); the exact
published figures need the data package. Details in [docs/points_schema.md](docs/points_schema.md#ohne-wattradar).

> **Frozen inputs.** All published numbers use the SFOE charging-point export of 17 November 2026. The file changes
> every day, and a new download changes the training points and every figure. To reproduce `B-v2.3` exactly, use the
> team's data package with the finished tables (link in the course submission) instead of downloading again ([docs/pipeline.md](docs/pipeline.md#frozen-inputs)).

## Tests and checks

```bash
python3 -m pytest tests            # pipeline: tables, features, model, business case (small mock data)
make test                          # backend: API, gap rule, coverage, planning, live model, data contracts
make check                         # backend tests + frontend typecheck, lint and static build
```

CI runs the backend tests and the frontend typecheck and lint on every push to `main`. In this public copy it stops
there; the image build and the deploy run only in the team's private repository.

## Deployment

In the team's private repository, every push to `main` runs [.github/workflows/deploy.yml](.github/workflows/deploy.yml): tests → Docker image to the
GitHub Container Registry → SSH to an Azure VM → `docker compose pull && up -d`, with Caddy in front for HTTPS.
The app reads only `data/app/`, never raw data. Setup, secrets, custom domain and rollback:
[docs/deployment.md](docs/deployment.md).

## Documentation

| Document | Content |
|---|---|
| [Final evaluation](evaluation/critical_evaluation/20261208_003521_324539/REPORT.md) | Five-stage check of the published model (8 Dec 2026) |
| [docs/README.md](docs/README.md) | Index of all documentation |
| [notebooks/](notebooks/README.md) | Four notebooks that walk through data, features and model, evaluation and the decision, with figures; also as HTML in `notebooks/html/` |
| [docs/architecture.md](docs/architecture.md) | Components, data flow and the data contracts between pipeline, model, business case and app |
| [docs/pipeline.md](docs/pipeline.md) | Every script in order: purpose, inputs, outputs, run time, pitfalls |
| [docs/methodology.md](docs/methodology.md) | Target, features, model, validation, business case, gap rule, coverage, planning, limitations |
| [docs/app.md](docs/app.md) | Backend and frontend structure, configuration, design system, accessibility |
| [docs/api.md](docs/api.md) | REST endpoints of the backend |
| [docs/deployment.md](docs/deployment.md) | Docker, Azure VM, CI workflow, domain, rollback |
| [docs/SOURCES.md](docs/SOURCES.md) | All data sources with use, links and terms |
| [docs/model_v2.md](docs/model_v2.md), [docs/business_case.md](docs/business_case.md) | Model and business case in full detail (German) |

## Data sources and licences

The project uses only Swiss public data plus per-point data from wattradar.ch, which we received with usage rights
for this project and which are not part of this public copy. The main sources are the SFOE charging-point data and its status archive (EBP), the SFOE charging
demand scenarios, FSO population and jobs per hectare, the ARE traffic model, OpenStreetMap, ElCom electricity
tariffs and Swiss cost benchmarks. The full list is in [docs/SOURCES.md](docs/SOURCES.md).

SFOE data may be used non-commercially with the source named; commercial use needs permission. Map data
© OpenStreetMap contributors (ODbL), basemap and boundaries © swisstopo. wattradar data are cited as
«www.wattradar.ch eigene Messung».

## Limitations

- "Occupied" means a car is plugged in, not that it is charging; the conversion to kWh is an assumption with a range.
- The model explains only part of what makes a site busy (rank correlation about 0.3; the same points a year
  earlier reach 0.68). It ranks fast-charger sites well, single AC sites hardly.
- All checks are retrospective, on existing sites and past openings; break-even is checked against modelled costs,
  not measured profit. The displacement between sites is causal only under the difference-in-differences assumption
  (plausible for DC, not identified for AC).
- The number of gaps depends on assumptions, above all occupancy growth (+6 % per year, the trend 2022–2026),
  investment and prices. The crash test on the site page shows how robust a single cell is.
- A cell is a grid square, not a site: grid connection and land still need to be checked on the spot.

All limitations: [docs/methodology.md](docs/methodology.md#limitations).

## Team

Group 4: Thierry, Nela, Lukas, Immanuel.
