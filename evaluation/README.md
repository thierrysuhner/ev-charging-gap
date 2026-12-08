# Critical evaluation

Immanuel's critical evaluation of the model and the app, in five stages:

1. Data and features
2. Predictive model
3. Prediction uncertainty
4. Business case
5. Managerial decision-making, including gap identification, funding, coverage and joint investment planning

The script is `scripts/critical_evaluation.py`. It only reads: it changes neither the model nor the app. The results
are summarised in [docs/methodology.md](../docs/methodology.md).

## Runs

| Folder | Model | Date | Report |
|---|---|---|---|
| `critical_evaluation/20261208_003521_324539/` | B-v2.3 | 8 Dec 2026 | [Final Report](critical_evaluation/20261208_003521_324539/REPORT.md) |

The run of 8 December 2026 is the final one for the submission.

Each folder holds the report and its tables and figures, sorted by stage. The final run also includes the two large
result tables, `04_cell_scenario_results.csv` and `05_site_robustness.csv`.

## Run it

```bash
python3 scripts/critical_evaluation.py
python3 scripts/critical_evaluation.py --skip-refit
```

Run it after `export_app_data.py`. The first command also refits the model for the experiments that need it;
`--skip-refit` leaves them out.

The script reads `data/app/` and, if they exist, `data/points/` and `data/model/`. It writes the results to a new
folder named after the time of the run. The model version it checks is the one set in `scripts/predict_v2.py`.
