# Notebooks: how we built and checked the model

These four notebooks walk through the project for readers who want to follow our approach without reading the
code. They cover the data and the target, the features and the model, the evaluation, and the step from a prediction
to a decision.

They are a guided tour, not a second pipeline. The computation lives in the tested scripts in `scripts/` (run order
in [docs/pipeline.md](../docs/pipeline.md)). The notebooks load what those scripts saved, show it as tables and
figures, and explain why we decided as we did. Every loaded file prints which script wrote it. Where it is cheap, a
notebook calls a function from `scripts/` directly, for example to show the "pillar next door" leak in a second.

| Notebook | Question |
|---|---|
| [01_data_and_target](01_data_and_target.ipynb) | Which data, what exactly do we predict, and why over 12 months? |
| [02_features_and_model](02_features_and_model.ipynb) | Which features and which model, and which leaks did we find? |
| [03_evaluation](03_evaluation.ipynb) | How good is it in new places, how honest are band and chance, would it have picked the right sites? |
| [04_from_prediction_to_decision](04_from_prediction_to_decision.ipynb) | How does a predicted occupancy become "build here"? |

## Run them

1. `pip install -r requirements.txt` (includes JupyterLab and nbconvert).
2. Unpack the data package into `data/` (link in the submission). The notebooks need only the derived
   tables: `data/cells/`, `data/bfe_history/`, `data/points/` and `data/model/`. The evaluation tables are in git
   (`evaluation/`). The package also holds the raw downloads as of 17 November 2026, so the whole pipeline can be
   rebuilt with [docs/pipeline.md](../docs/pipeline.md).
3. `jupyter lab notebooks/` to read and edit, or `make notebooks` to run all four top to bottom and write HTML to
   `notebooks/html/` (about 10 seconds).

Each notebook starts with `RECOMPUTE = False`. Set it to `True` to rerun the scripts behind that notebook first
(from seconds to about 10 minutes; needs the raw data for the early steps).

## Files

| File | Content |
|---|---|
| `nbsetup.py` | paths, `load()` with the source of every file, `recompute()`, chart style and colours, `save()` |
| `figures/` | figures written by the notebooks (PNG, in git) |
| `html/` | the four notebooks as HTML with all outputs, readable without Jupyter (`make notebooks` rebuilds them) |
