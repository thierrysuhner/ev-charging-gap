# Methodology

This is how the app gets from public data to "build here, it will likely pay off", in short and in English. The
full derivations and the intermediate results are in [model_v2.md](model_v2.md) and
[business_case.md](business_case.md) (in German). Unless stated otherwise, figures refer to model `B-v2.3` and the default assumptions.

## Contents

1. [Question and unit of analysis](#1-question-and-unit-of-analysis)
2. [Target: measured occupancy](#2-target-measured-occupancy)
3. [Features](#3-features)
4. [Model](#4-model)
5. [Validation](#5-validation)
6. [Uncertainty band and chance to break even](#6-uncertainty-band-and-chance-to-break-even)
7. [Business case](#7-business-case)
8. [Gap rule](#8-gap-rule)
9. [Robustness: tipping points and crash test](#9-robustness-tipping-points-and-crash-test)
10. [Planning several sites: cannibalisation](#10-planning-several-sites-cannibalisation)
11. [Coverage for municipalities](#11-coverage-for-municipalities)
12. [Live prediction for your own sites](#12-live-prediction-for-your-own-sites)
13. [Limitations](#limitations)

## 1. Question and unit of analysis

The app supports one decision: where should the next public charging point be built, and will it pay off?

We work on the 1 km cells of the Swiss LV95 grid (EPSG:2056). A point with coordinates `E`, `N` lies in cell
`cell_id = f"{floor(E/1000)}_{floor(N/1000)}"`, for example `2612_1266` in Basel. 23,414 cells touch Swiss
municipal land and have residents, traffic, charging points or parking.

There are four charger types: `ac_22` (AC 22 kW), `dc_50` (DC 50 kW), and `dc_150` and `dc_350` (high-power
charging, HPC). The model itself knows three kinds (`ladeart`): AC, DC below 150 kW, and HPC.

Demand is estimated from the bottom up. The model learns from measured occupancy and local data, not from
scenarios.

## 2. Target: measured occupancy

The target, `occupied_share_12m`, is the share of its time in operation that a charging point was occupied from
November 2025 to October 2026: Σ occupied hours / Σ hours with a known status.

It comes from a public git-scraper archive of the SFOE status feed, kept by EBP, with a snapshot about every 15
minutes since June 2022. For October 2026 it agrees with wattradar.ch's 3-minute measurement (Spearman 0.99).

We train on points with at least 6 months of data. Long-term parkers are dropped, and so are points whose status is
unknown at least 30 % of the time (Tesla, for example, reports no status). That leaves 13,725 points at 4,786 sites
(AC 10,684, DC 2,083, HPC 958).

We use twelve months because the business case needs a yearly value. Five autumn weeks rank the sites only at
Spearman 0.77 against the full year, since some sites, such as tourist resorts, are strongly seasonal.

"Occupied" means plugged in, not necessarily charging. The kWh per day therefore rest on an assumed charging share
and average power (section 7). A second target, charges per day from wattradar.ch, is in the training table, but the
app does not use it.

## 3. Features

The same functions (`scripts/site_features.py`, `scripts/build_candidates.py`) describe a measured point in the
training table and an imagined new point in each cell (the candidates table, 93,656 rows = cells × 4 charger types).
The live prediction for uploaded sites uses them too, so training, map and upload compute the same way.

| Group | Features (42 in total) |
|---|---|
| Cell | residents, battery-electric and plug-in hybrid cars, share without home charging (SFOE scenario «Flexibel»), car km per weekday, highest traffic, public and customer parking (count and capacity), supermarkets, fuel stations |
| Within 1 km of the site | residents, EVs, EVs without home charging, EVs without home charging per public charging point |
| Within 300 m | public and customer parking, supermarkets, fuel stations (OpenStreetMap) |
| Competition | other charging points within 500 m and 1 km (all and DC), in the cell and the 3 × 3 cells, distance to the nearest other DC point, EVs per charging point in the 3 × 3 cells |
| Roads (since B-v2.3) | distance to the motorway, distance to the nearest ramp or junction, highest traffic within 300 m (NPVM) |
| Jobs (since B-v2.3) | employees within 300 m and 1 km, retail employees within 1 km (STATENT 2023) |
| The point itself | kind (AC, DC, HPC), power, points in the station, DC points in the station, open 24 h, access |

A new point stands at the population-weighted centre of its cell. It gets the median station size of its kind (AC 1,
DC 2, HPC 2 points) and is open 24 hours and public.

One trap cost us a model version. An SFOE "station" is often just one pillar of a site, so a neighbour feature that
leaves out only the own station still sees the pillar next door. With that pillar left in, the model reached 0.46
instead of 0.30. Neighbour features now always leave out the whole own site (points chained within 50 m).

We also tested the occupancy of measured neighbours (no gain once the leak was gone), hotels and food places, and the
public transport quality class (no gain either). None of them is in the model.

## 4. Model

The estimator is scikit-learn's `HistGradientBoostingRegressor`, one model for AC and one for DC + HPC
(`model_v2.GROUPS`). Each point is weighted by its known hours × 1 / the number of training points at its site.
Points with little data thus count less, and every site counts about once, which matches the app's question about
one new site.

The model has to beat four baselines: the overall mean, the mean per kind, comparison value D (EVs without home
charging per public charging point nearby, the idea from our proposal) and the neighbour rule (mean occupancy of
measured sites of the same kind within 1 km).

To check the choice of model, `scripts/model_choice.py` keeps features, folds, weights and metrics fixed and swaps
the estimator:

- Linear regression (ridge) and Poisson regression rank clearly worse: by site 0.22 against 0.31, fast chargers 0.35
  against 0.45, and worse in all 5 folds.
- Squared error instead of Poisson loss is slightly worse for fast chargers and in new regions.
- A random forest is about as good: +0.02 per site, −0.02 per point in new regions, and a weaker top tenth.
- We set the hyperparameters once and never tuned them. Changing one at a time moves Spearman by at most ±0.01 (by
  site 0.30–0.32, new regions 0.23–0.25), less than the spread over the folds.

Permutation importance (folds by site) shows what drives `B-v2.3`. For AC it is station size, jobs within 300 m, the
share of EVs without home charging, EVs within 1 km, opening 24 hours and retail jobs. For fast chargers power leads
by far, because it separates DC 50 kW from 150 kW and more; then come jobs and traffic within 300 m, retail jobs and
opening 24 hours.

The versions so far: `B-v2.0` (25 Nov), `B-v2.1` (29 Nov, leak removed), `B-v2.2` (2 Dec, weighted) and `B-v2.3`
(7 Dec, separate AC and DC models, roads and jobs). The code is in `scripts/model_v2.py` (cross-validation) and
`scripts/predict_v2.py` (final model, predictions, band, live model).

## 5. Validation

We use spatial cross-validation with 5 folds. Spearman rank correlation is the main metric because the app ranks
cells; MAE, R² and lift (occupancy of the top 10 % of predictions relative to the average) come on top. There are two
ways to split:

- By site: whole sites are held out, and a test point's neighbours come from all other sites. This is a new site
  among measured ones.
- New region: whole 10 km blocks are held out, with whole cantons as a control. Neighbour features are recomputed in
  each fold from the training points only; otherwise the test region would see itself.

| Spearman (mean over folds) | B-v2.3 | B-v2.2 | Neighbour rule |
|---|---|---|---|
| By site, all points | **0.313** | 0.285 | 0.184 |
| By site, per site | 0.331 | 0.310 | |
| By site, AC / DC + HPC | 0.272 / 0.451 | 0.245 / 0.412 | |
| New region (10 km), all points | **0.242** | 0.217 | 0.136 |
| New region, AC / DC + HPC | 0.178 / 0.454 | 0.156 / 0.396 | |
| Cantons held out | 0.223 | 0.198 | |

The top 10 % reach 1.74 × the average occupancy; R² is 0.09 and the mean absolute error 6.9 percentage points.
Comparison value D does not work (−0.04 to −0.06): many EVs per charging point mark rural places where little is
charged in public. As an upper bound, the same points one year earlier rank the twelve months at 0.68. Much of what
is stable at a site is not in the features.

Three more checks look at other angles. The critical evaluation is in [evaluation/](../evaluation/README.md); the
backtest and the displacement estimate are in `scripts/backtest_new_sites.py` and `scripts/competition_effect.py`.

- Over time, against our own recording of 18–25 Nov 2026 (12,759 points, outside training): Spearman 0.26 (AC 0.27,
  DC 0.36, HPC 0.26). The predictions are 2.5 percentage points lower on average, partly because occupancy is higher
  in winter.
- In the backtest we took the sites opened from January 2023 to September 2025, retrained the model without them
  and set the competition back to their opening date. For DC (336 sites) the rank correlation with first-year
  occupancy is 0.38, against 0.11 for the neighbour rule. Of the DC sites the rule would have flagged as gaps, 63 %
  were on course to break even, against 33 % of the others. For AC (1,496 sites) it is 0.18, no better than the
  neighbour rule.
- By distance to measured sites, the accuracy for DC/HPC does not drop (0.45 below 1 km, 0.42 beyond 5 km). For AC
  it does (0.32 → 0.17).

Immanuel's final evaluation of `B-v2.3` ([report](../evaluation/critical_evaluation/20261208_003521_324539/REPORT.md))
adds these results:

- The pooled out-of-fold errors of the published model: MAE 6.89 percentage points, RMSE 10.19, R² 0.09, Spearman
  0.31.
- With whole 10 km regions left out, the band contains 81 % of the measured values (target 80 %) and is 20
  percentage points wide on average. In 10 of 26 groups by region and type it stays below 80 %.
- For DC 150 kW at a minimum chance of 60 %, 72 % of the flagged points reach break-even, and 40 % of the points that
  reach it are flagged. Break-even here is modelled from measured occupancy, not a measured profit.
- 5 of the 1,410 gaps (all types) hold in every scenario.

## 6. Uncertainty band and chance to break even

The band comes from quantile gradient boosting at 10 % and 90 %, widened per kind until 80 % of the out-of-fold
measurements lie inside (conformalized quantile regression). In held-out regions it contains 81 % of the measured
values (AC 82 %, DC 80 %, HPC 80 %), with a mean width of 20 percentage points.

The chance to break even (`app/backend/gaps.py`) is the share of comparable measured points whose occupancy reached
the cell's break-even occupancy. Comparable means the same kind and a similar predicted value: we use the
out-of-fold errors from the folds by site, in up to 5 bins of at least 300 points. The app recomputes the chance
whenever a slider moves.

The chance errs on the cautious side. For DC 150 kW, cells with a predicted chance of about 68 % reached break-even
in 72 % of held-out cases (n = 100).

## 7. Business case

`scripts/business_case.py` computes ten years for one charging point, vectorised over all cells:

1. Occupied hours per day = occupancy × 24. Years 1 and 2 use the measured ramp-up of new sites (AC 0.64 and 0.87,
   DC 0.79 and 0.97 of the network level). After that, occupancy grows by 6 % per year, capped at 60 %.
2. kWh per day = occupied hours × charging share × average power.
3. Revenue = kWh × selling price without VAT × (1 − payment fee).
4. Energy cost = kWh × electricity price of the municipality. This is the ElCom 2026 tariff, as the median over the
   municipality's grid operators, or the canton median where a tariff is missing. The category follows the
   connection: AC C2, DC 50 kW C3, DC 150/350 kW C4.
5. Operating cost per year, and the investment net of any grant, discounted at 6 %.
6. The results are the NPV, the payback period, the profit per year and the break-even occupancy, at which the NPV is
   zero.

| Default | AC 22 kW | DC 50 kW | DC 150 kW | DC 350 kW |
|---|---|---|---|---|
| Investment per point incl. grid connection (CHF, excl. VAT) | 12,000 | 45,740 | 91,470 | 217,250 |
| Operating cost per year (CHF) | 300 | 700 | 1,300 | 2,500 |
| Average power × charging share | 7.4 kW × 0.5 | 35 kW × 0.7 | 75 kW × 0.7 | 100 kW × 0.7 |
| Selling price (CHF/kWh incl. VAT, OCPI medians) | 0.53 | 0.60 | 0.67 | 0.67 |
| Break-even occupancy at 0.24 CHF/kWh electricity | 20.7 % | 8.6 % | 6.6 % | 11.6 % |

For comparison, measured occupancy averages 11.2 % for AC, 6.7 % for DC and 9.7 % for HPC points. The costs come
from the SFOE/EnergieSchweiz benchmarks, the pilots in Basel and St. Gallen, Wangen an der Aare, Agora Verkehrswende
scaled to Swiss prices with the Nidau fast charger, and Lanz et al. 2022 for operating cost. We calibrated DC 150
and 350 kW on Nidau's 2024 energy and on wattradar session lengths. The Nidau test (`tests/test_business_case.py`)
checks that the model reproduces Nidau's slightly negative plan. Details and all ranges are in
[business_case.md](business_case.md).

## 8. Gap rule

A cell is a gap for a charger type if an additional charging point there breaks even with a chance of at least 60 %
(adjustable to 50, 70 or 80 %). Competition is already in the prediction, so the rule needs no separate threshold
for nearby charging points.

We chose 60 % because operators already pick their sites well: among the tested existing fast chargers, 66 % reach
break-even as DC 150 kW. With `B-v2.2`, flagging from 50 % barely beat that base rate (hit rate 67 %), while from 60 %
it clearly did (75 %). With `B-v2.3` the hit rate from 60 % is 72 %. A higher threshold finds fewer of the good
sites.

With the defaults there are 1,330 gaps for DC 150 kW, home to 39 % of residents, 26 for DC 50 kW, 52 for DC 350 kW
and 2 for AC 22 kW.

## 9. Robustness: tipping points and crash test

The chance to break even reflects only the model error. Two further checks on the site page treat the assumptions as
uncertain too (`business_case.tipping_points`, `business_case.crash_test`, ranges in `business_case.RANGES`).

The tipping points take every uncertain assumption in turn (selling and electricity price, investment, operating
cost, charging share, growth, ramp-up) and find the value at which the NPV turns zero. Compared with the plausible
range from the sources, each one is robust, at risk, reachable or out of reach.

The crash test draws all assumptions at once in 5,000 scenarios (triangular distributions over the ranges) and adds
the model error. It reports the share of scenarios with a positive NPV and the NPV percentiles 10, 50 and 90.

The gaps depend a lot on the assumptions. For DC 150 kW from 60 %, 21 % remain without growth, 51 % with electricity
+20 %, 43 % with investment +20 % and 44 % with occupancy −20 %. With all of these at once, none remain.

## 10. Planning several sites: cannibalisation

The model learns from a cross-section, where more competition tends to go with higher occupancy, so it cannot say
what a new site takes away from its neighbours. `scripts/competition_effect.py` estimates that with a
difference-in-differences around openings: 12 months before against 12 after, compared with sites without a new
neighbour, with bootstrap ranges and a placebo test.

- DC: existing DC sites within 1 km of a new DC site lose about 20 % of their occupancy (10–90 %: 9–26 %). With sites
  built later as controls it is 23 %; the placebo one year earlier is −5 %, and its range includes zero.
- AC: about 7 %, but not identified. The placebo is +9 %, so new AC sites open where occupancy was already rising.
- Beyond 1 km there is no clear effect.

The estimate is causal only if sites with and without a new neighbour would have developed alike (parallel trends).
For DC the placebo and the later controls make that plausible, not proven, since openings may still follow local
demand. The final evaluation recomputes DC at 22 % (10–90 %: 13–30 %). Planning therefore treats the shares as an
assumption.

"Plan together" (`app/backend/plan.py`) picks sites one by one by NPV, lowers the occupancy of planned neighbours
within 1 km by these shares, and recomputes NPV and chance. In the canton of Zurich, for example, a plan of 15 × DC
150 kW reaches CHF 2.27 million NPV. The top 15 of the ranking reach 2.30 million on their own, but only 2.11
million when they are built together.

## 11. Coverage for municipalities

The Coverage view (`app/backend/coverage.py`, data from `scripts/coverage_data.py`) asks who lacks a place to charge.
Per inhabited hectare it counts the EVs that can charge neither at home nor at work, in hectares without a public AC
point within walking distance (300–1,000 m, default 500 m). The SFOE share per municipality is spread over its
hectares by residents, and all EVs without home charging serve as an upper bound. With the defaults, 17,258 of 38,067
such EVs are potentially unserved.

Each cell offers two ways to serve them. An AC 22 kW point serves the unserved EVs within walking distance, a
fast-charging hub (DC 50 or 150 kW) those within 2 km. A cell only counts if it newly serves at least 10 EVs.

The funding gap is the smallest one-off contribution that lifts the chance to break even to the minimum chance; a
contribution lowers the investment franc for franc. This sorts sites into three stages: *pays for itself* (no gap),
*pays with a contribution* (gap within the contribution slider, 0–50 % of the investment) and *needs ongoing
support*.

The planner (up to 30 sites) takes the self-financing sites first, then those with a contribution, then the rest,
by EVs newly served per franc. Served hectares count once, and nearby planned sites compete as in section 10.

With the defaults, AC points almost never pay for themselves: 357 cells would serve at least 10 EVs, none of them
without a contribution. 1,047 DC 150 kW hubs pay for themselves, and 10 planned hubs raise the share of served EVs
from 55 % to 59 %.

## 12. Live prediction for your own sites

`scripts/predict_v2.py` saves the fitted model with joblib. `scripts/export_app_data.py` bundles it with the feature
inputs into `data/app/live/` (11 MB) and checks that the bundle reproduces `predictions.parquet` exactly. The backend
(`app/backend/live.py`, `scripts/live_model.py`) computes the features of any coordinates with the same functions and
predicts 11 sites in about 0.2 s (1,000 sites × 4 types in about 0.4 s). Uploaded files are not stored.

## Limitations

- Plugged in is not charging. The kWh per day rest on an assumed charging share and average power, with ranges.
- The features explain only part of the occupancy: rank correlation about 0.3 by site and 0.24 in new regions. Fast
  chargers are ranked well, single AC sites hardly.
- The features describe today, the occupancy the past year. Competition that appeared during the year is not
  modelled. Points with less than 6 months of data are not in training, so new sites in their ramp-up are
  under-represented.
- Since `B-v2.3` the prediction for fast chargers depends strongly on jobs within 1 km. Where there are few jobs and no
  motorway nearby (about half of the cells), hardly any fast chargers are measured, and the low prediction there is
  carried over from elsewhere.
- The assumptions drive the gaps. Occupancy growth (+6 % per year, the 2022–2026 trend carried forward for ten
  years), investment and prices change the number of gaps a lot. No Swiss cost source exists per 350 kW point.
- The ElCom standard categories assume more consumption than a new point has. With demand charges spread over fewer
  kWh, the real electricity price is likely higher.
- Cannibalisation enters joint planning, not the NPV of a single site.
- Coverage uses SFOE model values per municipality, spread by residents. Charging points outside the SFOE data
  (company and customer car parks) are missing, so the unserved count is likely too high. A hub is assumed to serve
  all EVs within 2 km, without a capacity limit.
- The data are the SFOE export of 17 Nov 2026. About 2,200 points of one large network have been missing from the
  status feed since 13/14 Nov 2026 (switch to OCPI). 32 points with wrong coordinates are filtered out.
- The analytical break-even formula omits the occupancy ceiling of 60 %. See [business_case.md](business_case.md)
  and the final evaluation.
- When `data/cells/` and `data/model/` exist, the backend reads them before `data/app/`, so a local run can mix
  stages. The published app has only `data/app/`.
- In Coverage and planning, EVs per hectare are modelled and reach is a straight line. The planner picks one site
  after the other, so its plan is not guaranteed to be the best one.
- A cell is not a site. Grid connection and land still need checking on the spot.
