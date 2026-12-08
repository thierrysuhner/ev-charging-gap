# Critical Evaluation — EV Charging Network

**From data validity to investment decision quality**

Model B-v2.3 · Switzerland · Evaluation run: 8 December 2026 (CET)

## Executive summary

The EV Charging Network application addresses two related but distinct investment objectives: commercially viable charging infrastructure and improved charging access for potentially underserved electric vehicles (EVs). Its analytical pipeline combines spatial data, occupancy predictions, uncertainty estimates, financial modelling and investment planning. The purpose of this critical evaluation is to establish where that pipeline provides decision-relevant evidence, where results are sensitive to assumptions, and where further validation is necessary before capital is committed.

The updated evaluation retains the original five-stage framework and extends it to the current model specification and two-product architecture. It uses the B-v2.3 app snapshot and its 60% default minimum modelled break-even chance. Additional experiments address new-site ranking, historical competition, numerical break-even calculations, funding classifications, joint investment planning and coverage. These experiments assess different dimensions of reliability; they are not interchangeable measures of investment success.

| Stage | Key empirical finding | Critical assessment |
| --- | --- | --- |
| **01 — Data & Features** | 23,414 cells; 93,656 predictions; no flagged integrity checks; maximum KS distance **0.743** | Structurally consistent snapshot, but substantial feature distribution differences and incomplete training-run provenance. |
| **02 — Predictive Model** | Exported OOF MAE **6.89 pp**, RMSE **10.19 pp**, R² **0.089**, Spearman **0.312**. Retrospective DC top-20% lift **1.50**. | Limited individual accuracy, positive ranking signal. Spatial and historical proxy results do not establish fully prospective performance. |
| **03 — Prediction Uncertainty** | Separate geographic experiment: **81.3%** coverage against an 80% target; mean width **20.4 pp**. Ten of 26 sufficiently populated regional/type groups fall below target. | Pooled calibration is close to nominal, but conditional coverage varies; deployed intervals are not independently validated. |
| **04 — Business Case** | **5,199** analytical break-even residuals above CHF 1; **73** analytically feasible but numerically impossible cases; **zero** changed gap classifications in tested scenarios. DC historical competition main estimate **−22.3%**. | Numerical inconsistency persists, although no binary decision impact was detected under tested settings. Competition and funding estimates remain conditional on modelling assumptions. |
| **05 — Management Decision** | **1,410** base cell/type gaps; **5** satisfy every scenario rule. DC150 proxy precision **72.0%**, recall **40.2%**. No recorded violations in 32 joint-plan, 24 coverage-sensitivity and 15 coverage-plan cases. | Useful for selective screening; recommendations are scenario-sensitive. Internal consistency is not evidence of realised returns or actual access improvements. |

**Overall assessment.** The application should be used as a risk-aware investment screening and decision-support tool, not as an autonomous investment decision system. The strongest evidence is that it can structure a large search space, identify candidates with positive ranking signal, expose the consequences of different economic assumptions, and combine coverage and financial constraints in a consistent planning workflow. Its limitations are material: the forecast of an individual point is imprecise, the original model-training lineage is not fully verified, historic validation remains retrospective, local backend overrides can mix model generations, and actual operator cashflows and prospective deployment outcomes are unavailable.

The relevant business question is not whether every predicted gap is profitable, but whether the system helps operators decide **which opportunities warrant further investigation, which assumptions require verification and which investments depend on financial support**.

## Evaluation framework, scope and evidence hierarchy

**Data & Features → Predictive Model → Prediction Uncertainty → Business Case → Management Decision**

![Evaluation coverage across the five stages](00_evaluation_coverage.png)

*Figure 1. Number of evaluation checks by evidence status. Coverage of the evaluation framework does not measure model quality or the proportion of correct predictions.*

| Status | Meaning |
| --- | --- |
| EVALUATED | Empirically investigated; does not necessarily mean the check passed or the result is satisfactory. |
| PARTIAL | Proxy analysis, limited provenance or incomplete evidence. |
| ISSUE | Detected inconsistency requiring investigation or correction. |
| NOT EVALUATED | Evidence necessary to establish the claim is unavailable. |
| ERROR | Execution failed. |

Three evidence sources must remain distinct throughout the report:

- **App snapshot and exported errors:** the current B-v2.3 application inputs and predictions support checks of deployed data structure, exported pooled errors, financial sensitivity and planning consistency. The export is not a fully traceable original training run.
- **Evaluation-only refits:** missing road and job features and spatial out-of-fold (OOF) predictions were reconstructed for the evaluation using current model functions and locally available data. These experiments assess the model specification, not a verified reproduction of the original deployment's training results.
- **Historical and decision proxies:** historical first appearances, retrospectively reconstructed competition, observed occupancy combined with modelled cashflows, and modelled coverage weights provide useful but incomplete evidence. They do not establish causal effects, actual profitability or prospective impact.

The default gap threshold is 60% modelled break-even chance, obtained from the current application. In this report a *cell/type combination* refers to one raster cell evaluated for one of the four charging technologies (AC22, DC50, DC150, DC350). It does not necessarily correspond to a unique site, an available plot or an installed charger. Percentage points (pp) denote absolute differences on the occupancy percentage scale.

Run: 2026-12-07T23:41:36.354777+00:00

App metadata: `{"source": "real", "created": "2026-12-07T15:08:17+00:00", "cells": 23414, "predictions": 93656, "model_version": ["B-v2.3"], "schema_problems": []}`

Scope: deployed app snapshot (model version in the app metadata above); optional local pipeline evidence. Method sources: scripts/model_v2.py, scripts/predict_v2.py, scripts/business_case.py, app/backend/gaps.py, app/backend/energy.py and docs/model_v2.md. The snapshot is deliberately selected instead of mixing potentially different local full exports. Optional OOF and training files are not version-hash verified; missing features and OOF may be reconstructed for evaluation only. Preserves the original five-stage cell/type tests and adds retrospective opening/competition checks, exact-root comparisons, coverage/funding and portfolio tests. New tests use the coherent app snapshot where possible, not the local HTTP server. Default chance threshold: 60%. Status EVALUATED means tested, not passed; PARTIAL means proxy or incomplete evidence; ISSUE means a detected inconsistency; NOT EVALUATED means evidence unavailable; ERROR means execution failed. No production files changed.

---

## Stage 01 — Data & Features

*Are the input data valid and representative?*

### Evaluation objective and methodology

The first stage asks whether the model has a structurally valid input base and whether relationships learned at existing charging points can reasonably be transferred to new locations. It checks snapshot keys and ranges, the selection of eligible observed points, differences in feature distributions and the reproducibility of evaluation inputs. It does not independently verify each original source or establish that current variables were available at historical opening dates.

### Key findings and interpretation

| Indicator | Result | Interpretation |
| --- | ---: | --- |
| Raster cells | 23,414 | Spatial units evaluated by the app. |
| Cell/type predictions | 93,656 | Four technology options per cell. |
| Flagged integrity checks/rows | 0 | No issues detected by the implemented snapshot checks. |
| Eligible observed points | 13,725 / 17,860 (76.8%) | Around 23.2% of the source points were not eligible for the measurement sample. |
| Physical sites in eligible data | 4,786 | Multiple EVSEs can share one location. |
| Largest feature KS distance | 0.743 | Jobs within 300 m, DC50 comparison. |
| Cells with no existing point | 20,139 / 23,414 (86.0%) | Infrastructure absence proxy, not demonstrated unmet demand. |
| Listed inputs fingerprinted | 33 / 33 | Input files used in the audit are identifiable. |

![Feature distribution shift](01_distribution_shift.png)

*Figure 2. Differences in empirical feature distributions. The maximum is a feature/type-specific result rather than an average across the network.*

**Distribution shift.** The Kolmogorov–Smirnov (KS) distance is the maximum absolute gap between two empirical cumulative distribution functions. A value of 0.743 means that at some threshold for jobs within 300 m the cumulative proportions of the two compared samples differ by 74.3 percentage points. It is not an occupancy prediction error or a statement that 74.3% of predictions are incorrect. The training sample contains observed EVSEs; the application evaluates cell/type combinations. Differences may reflect historical operator location selection, the different unit of observation or genuine environmental differences. New features are included in this audit, so the maximum alone is not a controlled measure of deterioration between versions.

A location with no current charging point is not necessarily a commercially attractive investment or a location with unmet demand. It may lack infrastructure for economically rational reasons. The separate coverage product addresses a different question about access, using modelled EV weights rather than simply counting empty cells.

**Provenance.** Fingerprints of 33 listed files make the evaluation inputs identifiable and facilitate reproducing the audit. They cannot prove that the original training job produced those exact deployment artifacts. The original feature and OOF manifests would be needed for that stronger claim. Local override files are evaluated separately in Stage 02.

### Remaining limitations and business implications

| Limitation | Business implication | Recommended mitigation |
| --- | --- | --- |
| Non-random measurement eligibility and historical site selection | Predictions may favour well-reported, established locations. | Inspect exclusions and support by charger type; collect pilot measurements at atypical sites. |
| Covariate shift | Unfamiliar locations require additional scrutiny. | Compare candidates with observed feature ranges and investigate extrapolation. |
| Current/reconstructed features | Historical information availability remains unverified. | Retain dated feature snapshots and the original training manifest. |
| Infrastructure proxy | Empty cells do not demonstrate demand or access needs. | Assess actual access and local commercial demand separately. |

### Detailed audit record

The following entries preserve the individual findings, evidence status, limitations and business implications from the original run.

### Snapshot integrity — EVALUATED
**Finding:** 23,414 cells; 93,656 predictions; 0 flagged checks/rows (not disjoint).
**Remaining limitation:** Schema/range checks do not establish source correctness or historical feature availability.
**Business implication:** Invalid or missing predictions should not be used to recommend investments.

### Selection and measurement quality — EVALUATED
**Finding:** 13,725/17,860 eligible points; 4,786 sites; 0 duplicate EVSE IDs.
**Remaining limitation:** Availability of known-status hours and selection of existing sites can introduce non-random selection; excluded sites lack usable ground truth.
**Business implication:** Screening conclusions may favour mature, well-reported stations.

### Distribution shift — EVALUATED
**Finding:** Largest KS distance: jobs_300m, dc_50 = 0.743.
**Remaining limitation:** Univariate shift is not an error estimate; training unit is EVSE, application unit cell/type. Current features may differ from historical conditions. Missing road/job features were reconstructed in memory using the current live bundle; older local tables are not version-hash verified.
**Business implication:** High-shift candidates require additional site-level diligence.

### Infrastructure coverage proxy — PARTIAL
**Finding:** 3,275 cells with existing points vs 20,139 without.
**Remaining limitation:** These are infrastructure groups, not actual training vs candidate feature distributions.
**Business implication:** Shows whether underserved areas differ systematically from served areas.

### Version provenance — PARTIAL
**Finding:** 33/33 listed inputs fingerprinted; production threshold 60%.
**Remaining limitation:** Fingerprints identify the inputs used for this run; no original training-run manifest or independently verified data lineage. Missing optional inputs are explicitly recorded.
**Business implication:** Keep a reproducible evidence package; do not treat hashes as proof that training data generated the deployment.

---

## Stage 02 — Predictive Model

*How accurate and transferable are point predictions?*

### Evaluation objective and methodology

This stage distinguishes three questions: accuracy of occupancy estimates, generalisation to unfamiliar locations, and reproducibility of the app's predictions. Out-of-fold (OOF) predictions are generated for observations held out of model fitting in the relevant fold. Site-held-out, spatial-block-held-out and canton-held-out comparisons test different levels of geographic transfer. The retrospective opening experiment adds evidence for previously unseen sites but does not recreate the complete information set at the opening date.

The original application export and the evaluation-only refit are separate sources. The absence of the original `gbm_app_w_hs` column in local OOF data led to reconstruction with current model functions. The paired prediction/observed values do not match the app's exported site-fold error data. The two sources must therefore not be merged, substituted for one another or presented as an exact reproduction of the deployed model's validation.

### Point prediction performance

| Metric (exported OOF, pooled) | Result | Meaning |
| --- | ---: | --- |
| MAE | 6.89 pp | Average absolute difference between predicted and observed occupancy. |
| RMSE | 10.19 pp | Square-root mean squared error; relatively sensitive to large errors. |
| R² | 0.089 | Limited reduction of squared error relative to the pooled observed-mean reference. |
| Spearman rank correlation | 0.312 | Positive but modest ability to order observations by occupancy. |

![Observed versus predicted occupancy](02_actual_vs_predicted.png)

*Figure 3. Pooled exported OOF point predictions against observed occupancy.*

![MAE by charging class](02_mae_by_type.png)

*Figure 4. Exported OOF prediction errors by charger class.*

The relatively low R² and the absolute error scale are substantive limitations. For example, an error of 6.89 percentage points is economically material if the expected occupancy is close to the break-even threshold. It must not be read as a relative 6.89% forecasting error or as an error bound for an individual site. RMSE exceeding MAE indicates that larger deviations receive greater weight under squared-error loss. A positive rank correlation supports investigating the model as a screening tool; it is not evidence that every highly ranked location is attractive. Performance comparisons with alternative models should use the fold-specific baseline results in [02_spatial_summary.csv](02_spatial_summary.csv), not an assumed improvement over a baseline for which no value is reported here.

### Geographic generalisation (evaluation-only refit)

| Held-out grouping | Mean fold Spearman | What is tested |
| --- | ---: | --- |
| Site | 0.328 | Transfer to held-out physical sites. |
| 10 km spatial block | 0.240 | Transfer across larger spatial groupings. |
| Canton | 0.223 | Transfer across administrative regions. |

![Spatial generalisation across held-out groupings](02_spatial_generalisation.png)

*Figure 5. Reconstructed fold-based ranking performance. These results do not reproduce the original deployed OOF export.*

The declining rank correlation under larger geographic holdouts indicates a weaker signal when transferring across broader regions under this experimental design. The splits do not guarantee that all spatial dependence has been removed or that all feature construction is leakage-free. The site-fold values also cannot be compared directly with the pooled Spearman 0.312 without accounting for fold aggregation and evidence source. The later-period proxy covers 12,759 matched points between 18 and 25 November 2026. Its short observation window does not establish annual forecasting accuracy or a fully forward-looking validation; numerical performance details are retained in [02_temporal_proxy.csv](02_temporal_proxy.csv).

### Retrospective new-site opening experiment

| Charger segment | Observations | Spearman | Top-20% lift |
| --- | ---: | ---: | ---: |
| AC | 1,509 | 0.177 | 1.18× |
| DC | 337 | 0.389 | 1.50× |
| DC 150+ | 146 | 0.263 | 1.26× |

DC 150+ is a subset of DC, so the rows must not be added as mutually exclusive observations. The network identified by the retrospective experiment matches the live coordinates according to the reported check. The experiment excludes the held-out sites from fitting and removes later competition in the reconstruction. It uses current non-competition features and may use other sites' targets observed after the historical opening. First appearance in an archive is a proxy, not a verified construction or commissioning date.

**What does a lift of 1.50 mean?** The observations ranked in the top 20% of the DC sample have average observed occupancy 1.50 times the sample mean, i.e. 50% higher relative occupancy. This is not a 50-percentage-point difference, a 50% increase caused by the model, or a 50% higher return on investment. It is direct evidence of some ranking utility in the retrospective DC sample. The weaker AC and DC150+ values indicate that this utility varies by segment. The results support prioritisation rather than precise point estimates or guaranteed greenfield performance.

The historical experiment is more relevant to new-site screening than same-period site-fold OOF alone, but still falls short of a strict historical as-of test. A strict test requires dated feature values, verified opening dates, a training and calibration cutoff preceding each investment decision, and outcomes observed after that cutoff. In addition, the deployed chance calibration may include held-out sites; historical financial decision metrics are consequently exploratory.

### Deployment consistency: two different findings

| Check | Result | Interpretation |
| --- | --- | --- |
| scikit-learn compatibility | Bundle and installed version both 1.7.2 | Version metadata compatible. |
| Direct live bundle vs app snapshot | 160/160 matched cell, point prediction and interval bounds; maximum point difference 0.0000 pp | Direct inference and coherent snapshot agree at tested canonical locations. |
| Local backend data source consistency | Different local overrides for cells, predictions and break-even error calibration | The local backend can select data that differ from the app snapshot. |

These findings are not contradictory. The direct bundle test establishes agreement at the sampled locations when a coherent app snapshot is used. It is not an HTTP API test and does not certify a remote deployment or all arbitrary coordinates. The backend source-precedence audit detects a separate operational risk: stale local full exports can override current app files. The issue remains open; the evaluation does not modify the backend or its data sources. Before the demonstration or production use, configure the app to consume a coherent versioned bundle and rerun the actual backend integration tests.

### Remaining limitations and business implications

| Limitation | Business implication | Recommended mitigation |
| --- | --- | --- |
| Low point accuracy and modest ranking signal | Do not interpret a point forecast as precise demand. | Use a shortlist, intervals and measured local evidence. |
| Weaker regional transfer | Ranking quality may decrease in unfamiliar areas. | Evaluate geography-specific baselines and collect regional pilot data. |
| Nonmatching OOF exports | Original training-run reproducibility is unconfirmed. | Archive the full original EVSE/site/fold-labelled OOF and feature artifacts. |
| Local override mismatch | Local API output may not represent B-v2.3. | Verify backend data paths and run integration tests using a coherent bundle. |
| Retrospective rather than prospective opening test | Historical lift does not guarantee new-site success. | Establish as-of cutoffs and monitor actual new deployments. |

### Detailed audit record

### OOF evidence provenance — PARTIAL
**Finding:** 13,725 valid exported site-fold OOF rows; three columns (type, prediction, observed).
**Remaining limitation:** Export has no site IDs, fold IDs, timestamps or interval bounds; model metadata and export cannot independently prove matching training runs.
**Business implication:** Useful for pooled predictive errors, not independent geographic or financial validation.

### Point accuracy and failure modes — EVALUATED
**Finding:** Pooled MAE 6.89 pp; RMSE 10.19 pp; R² 0.089; Spearman 0.312.
**Remaining limitation:** Pooled OOF metrics differ from fold-averaged metrics; same-period existing locations only; actual-occupancy bins mechanically reveal regression to the mean and are descriptive.
**Business implication:** Use rankings and segment errors, not an assumption of precise individual occupancy.

### Spatial validation and baselines — PARTIAL
**Finding:** block_10km: Spearman 0.240; kanton: Spearman 0.223; site: Spearman 0.328; site-fold pairs match app error export: False.
**Remaining limitation:** Evaluation-only refit on local points using current model functions; no guaranteed model-run hash. Refit features: ['dist_motorway_km', 'dist_ramp_km', 'dwv_max_300m', 'jobs_1km', 'jobs_300m', 'retail_jobs_1km']. Nonmatching pairs mean this is evidence for the current model specification, not verified deployed-model OOF. Fold grouping check does not audit all feature-generation code. Spatial blocks may share nearby conditions.
**Business implication:** Compare weighted model with simple baselines and inspect regional performance degradation.

### Later-period robustness proxy — PARTIAL
**Finding:** 12,759 matched points; 2026-11-18 to 2026-11-25.
**Remaining limitation:** Short-window November occupancy is not annual occupancy; features and model selection may contain later information; no true as-of backtest. OOF source: evaluation-only refit on local points; not independently version-hash verified.
**Business implication:** Seasonality and temporal drift can affect the investment estimate.

### Live model version compatibility — EVALUATED
**Finding:** Bundle sklearn 1.7.2; installed 1.7.2; version match=True.
**Remaining limitation:** This metadata check alone is not a live prediction smoke test; see the separate live snapshot consistency check.
**Business implication:** Custom-site inference may be unavailable while snapshot evaluation still works.

### Local backend data source consistency — ISSUE
**Finding:** Local overrides differing from app snapshot: ['cells', 'predictions', 'break-even error calibration'].
**Remaining limitation:** Checks backend file precedence and schema-normalised values; does not alter source files or certify a remote deployment.
**Business implication:** Run the app with one coherent data bundle; old full exports can override newer deployed files.

### Live prediction vs app snapshot — EVALUATED
**Finding:** 160/160 combinations agree on cell, prediction and bounds; 160/160 map rows present; maximum point difference 0.0000 pp.
**Remaining limitation:** Deterministic sample of up to 40 inhabited app cells at the canonical candidate locations; direct live bundle inference, not the HTTP API or a nationwide exhaustive test. The local-source consistency check separately detects stale overrides.
**Business implication:** Use only a coherent map/live model for comparing candidate locations.

### OOF source comparison — PARTIAL
**Finding:** Site-fold paired values match exported OOF: False. Segment-level metrics exported for both sources.
**Remaining limitation:** Matching values are not an identity proof; differing values cannot be resolved without original versioned OOF and feature tables. No arbitrary row matching or replacement of exported errors.
**Business implication:** Keep deployed-error metrics distinct from evaluation-only refit results.

### Retrospective new-site opening proxy — PARTIAL
**Finding:** AC: n=1509, Spearman 0.177, top20 lift 1.18; DC: n=337, Spearman 0.389, top20 lift 1.50; DC 150+: n=146, Spearman 0.263, top20 lift 1.26; identified network matches live coordinates: True.
**Remaining limitation:** Uses repository backtest methodology: excludes held-out sites from model fit, removes later competition, but current non-competition features and other sites’ later targets remain; first-seen is an opening proxy. Deployed chance calibration may include test sites, so decision metrics are exploratory. If the identified network differs, historical reconstruction also differs from deployment.
**Business implication:** Assess ranking of newly opened sites, not strictly prospective performance or independently calibrated profitability.

### Strict historical as-of validation — NOT EVALUATED
**Finding:** Historical opening proxies and present-day non-competition features do not reconstruct the original information set; training targets may postdate openings.
**Remaining limitation:** Cannot establish a strictly prospective historical backtest.
**Business implication:** Treat historical results as a site-held-out retrospective proxy, not causal or prospective proof.

---

## Stage 03 — Prediction Uncertainty

*Are uncertainty estimates calibrated and useful?*

### Evaluation objective and methodology

A point prediction expresses expected occupancy; a prediction interval expresses a range intended to contain the observed outcome at a specified frequency under the applicable data-generating and validation conditions. The quality of a point estimate and the calibration of its interval are separate questions. We evaluate the width of the published app intervals, then conduct a separate geographic train/calibration/test experiment with evaluation-only fitted models and inspect subgroup coverage.

### Empirical findings

| Charger | Mean deployed interval width |
| --- | ---: |
| AC22 | 19.6 pp |
| DC50 | 6.4 pp |
| DC150 | 9.1 pp |
| DC350 | 10.5 pp |

The deployed prediction table has no observed outcomes at all candidate cell/type combinations; its interval widths therefore measure the size of the reported uncertainty bands, not their empirical coverage. Narrow intervals can be attractive to a user but may be overconfident. Wider intervals can be appropriate when uncertainty is greater.

| Separate geographic validation metric | Result |
| --- | ---: |
| Nominal coverage | 80.0% |
| Observed pooled coverage | 81.3% |
| Mean interval width | 20.4 pp |
| Canton/type groups | 67 |
| Groups with at least 30 observations | 26 |
| Of those, groups below nominal coverage | 10 (38.5%) |

![Coverage in separate geographic calibration and test](03_holdout_coverage.png)

*Figure 6. Empirical interval coverage for the refitted evaluation model, not the published app intervals.*

Observed aggregate coverage is 1.3 percentage points above the nominal target. This is encouraging evidence for the calibration methodology on the particular held-out sample. It is not proof of an 80% probability that the deployed interval contains the occupancy of any future location. The reported width of 20.4 percentage points also shows that useful calibration can coexist with broad uncertainty. It should not be compared mechanically with deployed mean widths, because the models and samples differ.

Regional coverage matters for investment decisions. An apparently satisfactory pooled result can hide groups where actual occupancy falls outside the interval more often than intended. Ten of the 26 canton/type groups with at least 30 observations have below-target coverage. This is descriptive, not a significance test: sample sizes, spatial dependence and multiple comparisons can affect the observed pattern. No precise region-specific confidence claim follows from these counts alone.

### Remaining limitations and business implications

| Limitation | Business implication | Recommended mitigation |
| --- | --- | --- |
| No observed outcomes for published candidate intervals | Production calibration is not independently established. | Retain prediction-time intervals and compare against subsequently measured occupancy. |
| Broad refitted intervals | Individual-site economics may change materially across plausible occupancy levels. | Propagate occupancy uncertainty through the business case. |
| Regional undercoverage | Pooled calibration is insufficient for region-specific decisions. | Inspect subgroup results and recalibrate if supported by sufficient independent data. |
| No prospective greenfield calibration | Uncertainty at genuinely new sites is unverified. | Use pilot data and independent geographical/time-based tests. |

### Detailed audit record

### Deployed interval width — PARTIAL
**Finding:** ac_22: mean 19.6 pp; dc_150: mean 9.1 pp; dc_350: mean 10.5 pp; dc_50: mean 6.4 pp
**Remaining limitation:** The published predictions have no observed outcomes; width is not coverage.
**Business implication:** Large intervals should temper confidence in individual locations.

### Geographic train/calibration/test — EVALUATED
**Finding:** Coverage 81.3%; width 20.4 pp (nominal 80%).
**Remaining limitation:** Re-fitted evaluation model, not the deployed full-fit model; development already saw the dataset; site-block split is approximate and not a prospective greenfield test. Reconstructed features: ['dist_motorway_km', 'dist_ramp_km', 'dwv_max_300m', 'jobs_1km', 'jobs_300m', 'retail_jobs_1km']; local training table is not version-hash verified.
**Business implication:** Coverage and width quantify risk of under- or over-confidence on held-out regions.

### Regional interval calibration — PARTIAL
**Finding:** 67 canton/type groups; 26 with at least 30 observations; 10 of these below nominal 80%.
**Remaining limitation:** Descriptive subgroup coverage, not independent confidence intervals; spatial correlation, multiple comparisons and small samples. Uses refitted, not deployed bands.
**Business implication:** Inspect regions and charger classes with undercoverage rather than relying on pooled calibration.

---

## Stage 04 — Business Case

*Are economic results internally consistent and robust?*

### Evaluation objective and methodology

The fourth stage converts modelled occupancy into investment economics and tests whether financial calculations are internally consistent and robust under changing assumptions. Its tests cover municipality-level electricity tariff inputs and fallbacks, six controlled stress scenarios, break-even and rounding consistency, Monte Carlo simulation, numerical break-even roots, retrospective competition estimates and funding classifications. None of these tests replaces independent evidence on realised operator revenues, energy volumes, installation costs or operating cashflows.

### Economic scenario design

The six scenario definitions below are taken from the extended evaluation script. The base case uses repository financial defaults and the snapshot tariff inputs; the downside cases alter those inputs, not the fitted occupancy model. The stress values are illustrative, not probabilistic forecasts.

| Scenario | Override relative to base case | Risk examined |
| --- | --- | --- |
| Base | No override | Reference assumptions |
| Zero growth | Occupancy growth set to zero | Stagnating utilisation over time |
| Energy +20% | Electricity price multiplied by 1.20 | Electricity cost exposure |
| CAPEX +20% | Investment cost multiplied by 1.20 | Installation/capital cost exposure |
| Demand −20% | Predicted occupancy multiplied by 0.80 | Demand overestimation |
| Combined downside | All four preceding stresses together; discount rate set to 8% | Joint exposure to multiple adverse assumptions |

There are 23,414 cells × four charger types × six scenarios = 561,936 cell/type/scenario evaluations. Each applies the financial model to the scenario assumptions and computes modelled NPV, break-even occupancy and the chance-based gap label. The gap threshold is the current app default of 60%; the distance filter is off for this particular stress test. Distances are investigated separately. The main scenario audit records how many base gaps remain and how much the top-50 NPV-ranked gap sets overlap. A top-50 Jaccard similarity compares the intersection with the union of two sets, not a probability of investment success.

![Economic scenario sensitivity](04_gap_sensitivity.png)

*Figure 7. Cell counts meeting the 60% modelled break-even chance threshold under the six economic scenarios, without a distance restriction.*

The main question is whether a candidate continues to meet the decision rule after a change in economic conditions. A gap is a model-based screening label, not an independently established supply shortage. Even a candidate with a high point-estimate NPV may fail the chance threshold. Conversely, failing the threshold does not mean actual negative NPV is known. The empirical occupancy ratio bins used for estimating chance are also applied to stressed occupancy; their transferability across demand shocks is an assumption.

### Break-even calculation and decision materiality

Break-even occupancy is the occupancy at which modelled NPV is zero, if a feasible root exists within the occupancy bounds. The analytical shortcut ignores the occupancy ceiling in the full cashflow model. We therefore check its output against the full NPV function and calculate a numerical root under the same financial assumptions. Numerical feasibility and economic relevance are distinct.

| Audit result | Finding |
| --- | ---: |
| Feasible analytical scenario break-even values with absolute NPV residual above CHF 1 | 5,199 |
| Analytically feasible but numerically impossible cases | 73 |
| Base classifications changed by rounding chance to three decimals | 0 |
| Base classifications changed by numerical root | 0 |
| Total scenario classifications changed by numerical root | 0 |

The CHF 1 residual criterion is a numerical check, not a threshold for economic materiality. The analytical inconsistency is real. Nevertheless, the exact-root experiment found no changes to binary gap labels in the scenarios evaluated at the current default decision threshold. This narrows the demonstrated consequence of the issue: it did not change those tested classification results. It does not certify the reported break-even values, other thresholds, all funding amounts, rankings or live HTTP responses. The 73 numerically impossible cases should remain explicitly flagged. The appropriate production fix is a bounded exact root or an analytically equivalent calculation, with tests at occupancy ceilings and decision boundaries. No production formulas have been modified by this audit.

### Sensitivity of screening preferences and broader financial uncertainty

Four chance thresholds and five minimum same-kind distance thresholds are applied to each of the four charger types. A distance threshold is a configurable screening preference based on straight-line distance, not measured unmet demand or accessibility. The detailed output [04_gap_rule_sensitivity.csv](04_gap_rule_sensitivity.csv) enables decision-makers to choose a stricter or looser filter transparently.

The Monte Carlo audit draws 3,000 parameter realisations for each of 35 deliberately selected cell/type examples, i.e. 105,000 draws in one set of runs. All 35 same-seed repetitions reproduce their results. The sample targets attractive and near-threshold candidates rather than a representative random sample of the Swiss network. The simulation uses independent triangular parameter assumptions and empirical occupancy ratios. Reproducibility establishes deterministic execution under fixed inputs, not the accuracy of the assumed distributions or real-world loss frequencies. Occupancy-only break-even chance should therefore be distinguished from broader financial scenario risk.

### Historical competition and cannibalisation

| Segment / specification | Point estimate | 10th–90th bootstrap percentiles |
| --- | ---: | --- |
| DC — main | −22.3% | −30.2% to −13.1% |
| DC — later controls | −21.9% | −30.7% to −12.4% |
| DC — placebo | −5.0% | −16.0% to +7.8% |
| AC — main | −7.7% | −14.0% to −1.1% |
| AC — later controls | −12.6% | −19.2% to −5.4% |
| AC — placebo | +9.0% | +0.2% to +18.5% |

The retrospective difference-in-differences-like design provides evidence on how existing charging utilisation changes around the arrival of competition. The DC main and later-control estimates are similar, and the DC placebo bootstrap range includes zero. This supports the plausibility of a negative competition effect in the studied data but does not identify a causal effect conclusively. The AC placebo range is positive and excludes zero at the reported percentiles; together with the sensitivity of the AC estimate to the controls, this weakens confidence in a simple fixed causal interpretation. Event selection, local trends, correlated observations and incomplete historical information may affect the estimates. The bootstrap percentiles are not a causal guarantee or a conventional 95% interval.

The commercial implication is that evaluating each new site in isolation may overstate portfolio value. Nearby deployments can compete for the same charging demand. Use competition estimates as a planning heuristic and stress-test their magnitude rather than treating −22.3% or −7.7% as universal losses for all sites.

### Funding stages and grant adequacy

The funding heuristic separates projects that can self-finance, those requiring a one-off contribution within the assumed limit, and those requiring further support. Across the tested contribution shares the funding stages show zero discrepancies against the NPV-based classification and zero invalid reachable occupancies. The audit identifies 4,171 cell/type combinations whose quantile NPV deficit cannot be closed even by granting the full remaining CAPEX. A one-off capital grant may therefore be insufficient under the modelled assumptions; this does not establish the amount of actual operating subsidies needed or eligibility for any public programme. The stage comparison uses the same NPV model and a CHF 0.5 classification tolerance. Candidate combinations overlap, so aggregating all candidate deficits does not yield a feasible public funding budget.

### Remaining limitations and business implications

| Limitation | Business implication | Recommended mitigation |
| --- | --- | --- |
| Illustrative financial assumptions and tariff proxies | Financial outputs are conditional, not verified long-term profitability. | Obtain operator prices, metered energy, installation quotes and operating costs. |
| Analytical break-even inconsistency | Reported thresholds can be mathematically incorrect even when tested labels remain unchanged. | Correct the production formula and retest other thresholds and downstream financial outputs. |
| Non-calibrated scenario/Monte Carlo assumptions | Scenario retention and simulated probabilities are not real-world frequencies. | Validate ranges, dependencies and downside cases with operator evidence. |
| Observational competition estimates | Cannibalisation may differ by location and technology. | Stress-test losses and collect site-specific competition data. |
| Hypothetical grant heuristic | Funding labels are not actual funding approvals. | Verify programme rules, full capital needs and ongoing support. |

### Detailed audit record

### Financial scenario and tariff robustness — EVALUATED
**Finding:** 6 scenarios × 4 charger types; app default chance 60%; modelled NPV, gap retention and top-50 overlap computed.
**Remaining limitation:** Scenario multipliers are deliberately illustrative; demand-shock ratio-bin transportability, tariff proxy and future financial inputs are unverified; no operator cashflows.
**Business implication:** Prefer recommendations stable under explicit downside assumptions; scenario shares are not probabilities.

### Break-even and API consistency — ISSUE
**Finding:** 0 base classifications differ after rounding chance to 3 decimals; 5199 feasible scenario break-even values have absolute NPV residual > CHF 1.
**Remaining limitation:** Tests snapshot calculations, not live HTTP response; local full data may differ. Analytic break-even ignores occupancy ceiling.
**Business implication:** Near-threshold labels and break-even probabilities may be misleading; use unrounded comparisons and exact roots if affected.

### Gap rule and distance sensitivity — EVALUATED
**Finding:** All four charger types evaluated at four chance and five distance thresholds.
**Remaining limitation:** Nearest-point distances are straight-line approximations; thresholds express screening preferences rather than demonstrated unmet demand.
**Business implication:** Quantifies how gap counts depend on the user-selected thresholds.

### Existing Monte Carlo crash test — EVALUATED
**Finding:** 35 deliberately selected cell/type examples; 3,000 draws each; reproducible same-seed runs: 35/35.
**Remaining limitation:** The repository assumes independent triangular parameter draws and empirical occupancy ratios; selected sites are not representative, and simulated probabilities are not validated real-world frequencies.
**Business implication:** Compare occupancy-only chance with broader financial stress; review parameter ranges and correlations before relying on results.

### Exact break-even decision impact — EVALUATED
**Finding:** 0 base and 0 total scenario classification changes; 73 analytically feasible but numerically impossible cases.
**Remaining limitation:** Exact root is conditional on the same business-case assumptions, using monotonic NPV with current nonnegative costs and bounded occupancy. No production formulas changed. Chance model is empirical, not a validated probability of financial success.
**Business implication:** Quantifies whether the analytic shortcut changes actual screening decisions; prioritise fixing consequential discrepancies.

### Historical competition estimates — PARTIAL
**Finding:** DC/main: -22.3% (10–90% bootstrap -30.2% to -13.1%); AC/main: -7.7% (10–90% bootstrap -14.0% to -1.1%); DC/later_controls: -21.9% (10–90% bootstrap -30.7% to -12.4%); AC/later_controls: -12.6% (10–90% bootstrap -19.2% to -5.4%); DC/placebo: -5.0% (10–90% bootstrap -16.0% to +7.8%); AC/placebo: +9.0% (10–90% bootstrap +0.2% to +18.5%)
**Remaining limitation:** Reuses retrospective difference-in-differences-like design and placebo/later controls; event selection, local trends, correlated units and observational confounding remain. Bootstrap range is not causal proof.
**Business implication:** Assess plausibility of fixed AC/DC loss parameters and stress-test joint deployments.

### Funding stages and grant adequacy — EVALUATED
**Finding:** 0 stage discrepancies across tested contribution shares vs NPV-based classification; 0 invalid reachable occupancies; 4171 cell/type combinations cannot close the quantile NPV deficit even with full remaining CAPEX grant.
**Remaining limitation:** Funding stages are a hypothetical one-off grant heuristic, not actual public programmes. Sum across overlapping candidates is not a funding budget. NPV quantile check uses same model and CHF 0.5 stage tolerance; empirical reachable/chance inverse may be approximate.
**Business implication:** Distinguish self-financing projects, contribution requirements and continuing operating support.

### Realised financial ground truth — NOT EVALUATED
**Finding:** Operator realised cashflows, metered energy and costs not available.
**Remaining limitation:** No independent validation of NPV or long-term financial assumptions.
**Business implication:** Use economic screening, not guaranteed return estimates.

---

## Stage 05 — Management Decision

*Do predictions support robust investment screening?*

### Evaluation objective and methodology

The final stage evaluates the decisions produced by the analytical pipeline rather than only its predictive components. It tests the chance-based recommendation rule using observed occupancy and modelled cashflows, robustness of candidate rankings, consistency of joint investment plans and the separate coverage product. Commercial viability and coverage improvement are distinct objectives: a commercially unattractive site can still be valuable for access, subject to explicit funding and feasibility constraints.

### Decision-level performance at the 60% default threshold

| Charger | Precision | Recall |
| --- | ---: | ---: |
| AC22 | Undefined (no positive recommendations) | 0.0% |
| DC50 | 53.3% | 14.9% |
| DC150 | 72.0% | 40.2% |
| DC350 | Undefined (no positive recommendations) | 0.0% |

Precision measures the share of recommended observations classified as financially positive by the proxy ground truth. Recall measures the share of financially positive proxy observations that are recommended. The AC22 and DC350 precision entries are undefined, not zero: their denominators are zero because no positive recommendations were made in the test sample. A zero recall does not imply that no commercially viable AC22 or DC350 investments exist.

DC150 offers the strongest combination of the reported precision and recall under this evaluation setting. A precision of 72.0% means 72% of the positive recommendations in the relevant test segment are positive according to the modelled financial label; a recall of 40.2% means most positive proxy cases are not recommended. Neither metric establishes realised profitability. The geographic experiment uses disjoint model training, chance calibration and testing; measured occupancy is inserted into the business-case model to construct the label. Uniform tariffs isolate occupancy effects, and HPC observations are mapped to hypothetical DC150 and DC350 equipment cases. Distance is not a filter in this decision validation. The data provenance and deployment limitations described in earlier stages remain relevant.

![Break-even chance reliability](05_chance_reliability.png)

*Figure 8. Reliability of the chance model against modelled decision labels in the evaluation split, not against actual investment returns.*

### Investment screening robustness

| Metric | Result |
| --- | ---: |
| Total cell/type combinations | 93,656 |
| Base-case gap combinations (60% threshold) | 1,410 |
| Base-case share of all evaluated combinations | 1.51% |
| Combinations meeting the gap rule in every scenario | 5 |
| Share of base gaps meeting all six scenario rules | 0.35% |

![Robustness of investment recommendations](05_robustness.png)

*Figure 9. Robustness of investment screening across illustrative economic scenarios.*

A robust candidate must meet the chance-based gap rule under the base case and each of the five downside scenarios. The low retention rate reflects how demanding this intersection rule is, particularly when costs, demand, growth and the discount rate are stressed together. It does not imply that 1,405 of the base-case candidates will lose money. It means that they do not maintain the same modelled chance threshold in every tested setting. Scenario counts are not probabilities and the scenarios are not an exhaustive set of plausible futures.

The five robust combinations are candidates for further due diligence, not necessarily five distinct physical locations or the only worthwhile investments. Multiple technology alternatives can occupy the same cell, and isolated per-point economics do not incorporate all joint deployment interactions. The detailed candidate identities and scenario results are available in [05_site_robustness.csv](05_site_robustness.csv) and [04_cell_scenario_results.csv](04_cell_scenario_results.csv). No specific locations or charger-type counts for the five robust candidates are asserted in this report because the summary does not supply them.

### Joint investment planning

The audit examines 32 strategy/scenario combinations using illustrative five-site plans per charger type. It records zero recalculation, duplicate or spacing violations and zero greedy picks falling below the minimum chance after the entire portfolio is assembled. This establishes internal consistency for the cases checked, including recomputing the final viability after assumed competition. It does not establish global optimality: a greedy algorithm makes sequential choices and may miss a better combination of locations. The ranking comparator ignores spacing by design. The loss parameters represent heuristic assumptions motivated by historical competition evidence, not a complete spatial demand model.

A portfolio-level decision should compare the sum of modelled project values after interactions rather than simply adding standalone NPVs. Site-specific grid capacity, land availability and demand displacement remain relevant. The portfolio results should be used to compare strategies, not as an automatic construction programme.

### Coverage product and funding-sensitive portfolios

The coverage product estimates potentially underserved EV weights in hectare-level geographic units using assumptions about private charging access, public AC supply and distance. It differs from the commercial gap rule: the relevant outcome is additional modelled coverage, not a high break-even chance by itself. EV weights are not observed individual drivers or measured travel accessibility.

| Test | Result | What it establishes |
| --- | --- | --- |
| Coverage sensitivity | 24 access-measure/radius/technology cases; zero numerical or logical violations | The implemented coverage calculations satisfy the checked properties across these settings. |
| Coverage portfolio/funding sensitivity | 15/15 cases completed; zero union, gain or final-financial recalculation violations | The tested plans correctly account for overlapping coverage gains and recompute funding-related outcomes under assumed competition. |

![Coverage sensitivity to walking radius and access definition](05_coverage_radius_sensitivity.png)

*Figure 10. Modelled potentially unserved EV weights vary with access definitions and distance assumptions.*

Coverage gains from nearby locations overlap. The additional gain of a second site must exclude hectare weights already covered by the first. The independent union and gain checks assess this accounting for illustrative ten-site greedy plans. Funding sensitivity varies the assumed contribution and competition parameters; it is not evidence of actual grant awards, optimally allocated subsidies or realised social benefits. The coverage model uses Euclidean distance rather than travel-network routes; the potential service radius and home/work access definitions remain assumptions. Mapped and excluded weights are disclosed in the underlying CSV outputs, not treated as complete coverage of all Swiss EV drivers.

### Managerial implications and recommended decision process

| Decision | Evidence from the evaluation | Action |
| --- | --- | --- |
| Where should commercial operators investigate? | Positive ranking signal, stronger retrospective DC lift, limited individual accuracy | Use the fast charging product to shortlist candidates, then validate local demand and financial inputs. |
| How much risk should be accepted? | Only five base combinations meet every economic scenario rule | Inspect downside sensitivity and agree a threshold appropriate to the operator's risk tolerance; do not mechanically reject all non-robust candidates. |
| How should multiple sites be deployed? | Consistent tested joint plans; historical competition estimates suggest potential demand displacement | Recalculate final portfolio viability after competition and compare alternative deployment strategies. |
| Where can coverage be improved? | Consistent tested coverage gains and overlap accounting | Assess access benefits independently of commercial viability, and validate actual demand and travel access locally. |
| When is funding justified? | Modelled grant-stage consistency, but some deficits cannot be closed by a one-off CAPEX contribution | Assess subsidy need, long-term operating viability and actual funding eligibility before proceeding. |

### Remaining limitations and business implications

| Limitation | Business implication | Recommended mitigation |
| --- | --- | --- |
| Financial labels are proxy outcomes | Precision/recall do not measure actual profitable investments. | Compare predictions with realised project cashflows. |
| Scenario-sensitive recommendations | Base-case selections can be fragile. | Investigate scenario-specific drivers and run location-specific stresses. |
| Greedy planning and competition heuristic | Internally consistent plans may not be globally optimal or reflect actual demand displacement. | Compare alternative portfolios and validate competition assumptions. |
| Modelled coverage weights and Euclidean reach | Estimated gains may not match actual driver access. | Validate routes, private charging options and user demand. |
| No prospective deployment and feasibility data | Final investment suitability remains unknown. | Obtain construction/grid approvals, commercial diligence and pilot evidence. |

### Detailed audit record

### Decision-level and break-even chance evaluation — EVALUATED
**Finding:** ac_22: precision nan%, recall 0.0%; dc_50: precision 53.3%, recall 14.9%; dc_150: precision 72.0%, recall 40.2%; dc_350: precision nan%, recall 0.0%
**Remaining limitation:** geographic split; disjoint model training, chance calibration and test. Actual labels are modelled cashflows using measured occupancy, not realised profitability. Uniform tariffs isolate occupancy effects; HPC points are evaluated as both hypothetical 150 and 350 kW scenarios, not exact equipment matches. No distance filter tested here.
**Business implication:** Quantifies potential false investments and missed opportunities under a controlled financial model; not a prospective probability of actual profit.

### Investment ranking and scenario stability — EVALUATED
**Finding:** 1,410 base cell/type gaps; 5 meet gap rule in every scenario.
**Remaining limitation:** Scenario count is not a probability; charger types and cells may overlap; independent per-point NPV ignores portfolio cannibalisation and grid/land feasibility.
**Business implication:** Prioritise robust candidates for due diligence, not automatic investment.

### Joint investment planning — EVALUATED
**Finding:** 32 strategy/scenario combinations; 0 recalculation/duplicate/spacing violations; 0 greedy picks below the minimum chance after the entire portfolio is built.
**Remaining limitation:** Five-site illustrative plans per charger type; greedy search not globally optimal. Loss is a heuristic derived from historical competition; scenarios not probability-weighted. Ranking comparator ignores spacing by design.
**Business implication:** Compare joint vs standalone NPVs and check final viability, not only viability at selection time.

### Coverage product sensitivity — EVALUATED
**Finding:** 24 measure/radius/technology cases; 0 numerical or logical violations; mapped and excluded EV weights disclosed.
**Remaining limitation:** EVs are modelled hectare weights, not observed underserved drivers. Euclidean distance, public AC inventory and assumed hub reach do not measure travel access or demand; individual gains overlap.
**Business implication:** Evaluate coverage separately from profitability and vary walking-distance and home/work-access assumptions.

### Coverage portfolio and funding sensitivity — EVALUATED
**Finding:** 15/15 plan cases completed; 0 union/gain/final-financial recalculation violations.
**Remaining limitation:** Ten-site greedy plans at default walking radius and access measure; no global optimisation, actual grant programme or observed coverage impact. Unique hectare weights are not unique observed drivers.
**Business implication:** Compare coverage delivered and funding required across technologies, grant allowances and competition assumptions.

### Prospective impact and feasibility — NOT EVALUATED
**Finding:** No prospective deployments, causal comparison, or validated construction/grid constraints.
**Remaining limitation:** Counterfactual demand, cannibalisation, local feasibility and realised investment outcome remain unknown.
**Business implication:** Shortlist sites for a pilot and engineering / commercial due diligence.

---

## Overall assessment and priorities for deployment

The evaluation establishes a traceable, multi-stage investigation of model B-v2.3 and its decision logic. It does not establish that every recommendation is reliable. The available evidence supports a qualified use case: selective location screening, comparison of charging technologies, transparent exploration of financial uncertainty and planning of access-oriented infrastructure with explicit funding assumptions.

| Priority | Action | Reason |
| --- | --- | --- |
| Immediate — deployment consistency | Eliminate stale local overrides or explicitly configure one coherent data bundle; rerun the HTTP/API integration tests. | Direct bundle consistency does not resolve the backend source issue. |
| Immediate — financial calculation correctness | Repair analytical break-even ceiling handling and validate downstream numerical and classification outputs. | 5,199 residuals and 73 infeasible cases remain, despite zero classification changes in the tested stresses. |
| High — reproducibility | Retain original training-run manifests, site/fold-labelled OOF predictions, dated features and exact calibration artifacts. | Reconstructed and exported OOF values do not match. |
| High — independent validation | Collect time-stamped greenfield observations and preserve historical information cutoffs. | Current retrospective tests are not strictly prospective. |
| High — financial and site diligence | Validate metered sales, tariff exposure, CAPEX/OPEX, site feasibility and actual funding conditions. | NPV and funding results are conditional model outputs. |
| Ongoing — pilot and monitoring | Track occupancy, coverage and competition outcomes after installation; assess ranking and interval calibration by segment. | Actual returns and incremental coverage are not yet established. |

**Final recommendation.** Move from indiscriminate network expansion towards targeted, risk-aware investment screening. Use the commercial product to prioritise plausible investment opportunities and the coverage product to assess access-oriented projects and their modelled financial requirements. Treat the results as inputs to a documented commercial and engineering decision process. A successful deployment requires not only an internally coherent model and application but also externally verified demand, costs, access and physical feasibility.

## Post-evaluation validation and final repository alignment

The subsequent repository revision `ba503d9ad07e6c806dccae51e0d618292bd10b48` was checked locally after the evaluation. The project-side verification reported 23 of 23 selected data/model artefacts unchanged against the recorded SHA-256 fingerprints and 134 passing automated tests (one warning). These checks do not constitute an independent rerun of the evaluation or verification of the live deployment.

The frontend now fixes the coverage measure to `no_home_work` (EVs without charging access at home and work) and sets the separate per-point grant (`grant_chf`) to zero for coverage requests. The percentage-based investment contribution remains distinct. The evaluated coverage sensitivity includes this measure at 300, 500, 750 and 1,000 m; the coverage portfolio experiments use the 500 m baseline. DC candidate reach remains 2 km. The alternative `no_home` measure remains historical sensitivity evidence, not a currently selectable frontend option. These experiments cover the retained settings, not every possible frontend interaction.

The original evidence, model version and findings remain unchanged. The local data-source consistency issue and analytical break-even inconsistency remain open; the successful tests do not establish that either issue has been resolved.

## Evidence files

All relative links from the original generated report are retained. The CSV files provide detailed results beyond the aggregate findings quoted here. The figures are the original evaluation outputs; this editorial revision does not recalculate, replace or independently inspect those files. Keep this report in the original evaluation run directory to preserve the links.

- [01_snapshot_checks.csv](01_snapshot_checks.csv)
- [01_cell_missingness.csv](01_cell_missingness.csv)
- [01_training_selection.csv](01_training_selection.csv)
- [01_exclusions.csv](01_exclusions.csv)
- [01_distribution_shift.csv](01_distribution_shift.csv)
- [01_distribution_shift.png](01_distribution_shift.png)
- [01_cell_coverage_proxy.csv](01_cell_coverage_proxy.csv)
- [01_input_provenance.csv](01_input_provenance.csv)
- [01_production_parameters.csv](01_production_parameters.csv)
- [02_point_metrics.csv](02_point_metrics.csv)
- [02_error_by_actual_occupancy.csv](02_error_by_actual_occupancy.csv)
- [02_actual_vs_predicted.png](02_actual_vs_predicted.png)
- [02_mae_by_type.png](02_mae_by_type.png)
- [02_reconstructed_oof.csv](02_reconstructed_oof.csv)
- [02_spatial_provenance.csv](02_spatial_provenance.csv)
- [02_spatial_fold_metrics.csv](02_spatial_fold_metrics.csv)
- [02_spatial_summary.csv](02_spatial_summary.csv)
- [02_spatial_generalisation.png](02_spatial_generalisation.png)
- [02_fold_integrity.csv](02_fold_integrity.csv)
- [02_error_slices.csv](02_error_slices.csv)
- [02_temporal_proxy.csv](02_temporal_proxy.csv)
- [02_local_source_consistency.csv](02_local_source_consistency.csv)
- [02_live_snapshot_consistency.csv](02_live_snapshot_consistency.csv)
- [02_oof_source_comparison.csv](02_oof_source_comparison.csv)
- [02_historical_opening_units.csv](02_historical_opening_units.csv)
- [02_historical_opening_summary.csv](02_historical_opening_summary.csv)
- [02_historical_opening_provenance.csv](02_historical_opening_provenance.csv)
- [03_deployed_band_width.csv](03_deployed_band_width.csv)
- [03_split_sizes.csv](03_split_sizes.csv)
- [03_holdout_coverage.csv](03_holdout_coverage.csv)
- [03_holdout_point_metrics.csv](03_holdout_point_metrics.csv)
- [03_holdout_coverage.png](03_holdout_coverage.png)
- [03_regional_interval_coverage.csv](03_regional_interval_coverage.csv)
- [04_elcom_coverage.csv](04_elcom_coverage.csv)
- [04_network_scenarios.csv](04_network_scenarios.csv)
- [04_break_even_and_api_audit.csv](04_break_even_and_api_audit.csv)
- [04_cell_scenario_results.csv](04_cell_scenario_results.csv)
- [04_default_financial_assumptions.csv](04_default_financial_assumptions.csv)
- [04_gap_sensitivity.png](04_gap_sensitivity.png)
- [04_gap_rule_sensitivity.csv](04_gap_rule_sensitivity.csv)
- [04_existing_crash_test.csv](04_existing_crash_test.csv)
- [04_exact_break_even_impact.csv](04_exact_break_even_impact.csv)
- [04_exact_break_even_affected_cells.csv](04_exact_break_even_affected_cells.csv)
- [04_competition_effect_recomputed.csv](04_competition_effect_recomputed.csv)
- [04_funding_stage_audit.csv](04_funding_stage_audit.csv)
- [04_funding_stage_cells.csv](04_funding_stage_cells.csv)
- [05_decision_metrics.csv](05_decision_metrics.csv)
- [05_chance_reliability.csv](05_chance_reliability.csv)
- [05_chance_reliability.png](05_chance_reliability.png)
- [05_site_robustness.csv](05_site_robustness.csv)
- [05_robustness_summary.csv](05_robustness_summary.csv)
- [05_robustness.png](05_robustness.png)
- [05_joint_plan_sensitivity.csv](05_joint_plan_sensitivity.csv)
- [05_joint_plan_sites.csv](05_joint_plan_sites.csv)
- [05_coverage_sensitivity.csv](05_coverage_sensitivity.csv)
- [05_coverage_checks.csv](05_coverage_checks.csv)
- [05_coverage_radius_sensitivity.png](05_coverage_radius_sensitivity.png)
- [05_coverage_plan_sensitivity.csv](05_coverage_plan_sensitivity.csv)
- [05_coverage_plan_sites.csv](05_coverage_plan_sites.csv)
- [evaluation_coverage.csv](evaluation_coverage.csv)
- [00_evaluation_coverage.png](00_evaluation_coverage.png)

## Original audit interpretation

This is a screening evaluation, not causal evidence of incremental demand, nor a validation of realised cashflows. Scenario shares and prediction coverage are not guarantees. For deployment: collect prospective measured occupancy and cashflows, verify historical information cutoffs, audit full geographic folds, and review land/grid capacity before investment.
