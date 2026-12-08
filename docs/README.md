# Documentation

Start with the [project README](../README.md) for what the app does and how to run it. The documents below go into
detail. The technical guides are in English; the detailed model and business-case notes, the table schemas and the
project log were written during the project in German.

## Technical guides (English)

| Document | Read it to … |
|---|---|
| [architecture.md](architecture.md) | understand the components, the data flow and the data contracts between pipeline, model, business case and app |
| [pipeline.md](pipeline.md) | rebuild the data and the model: every script in order with inputs, outputs, run time and pitfalls |
| [methodology.md](methodology.md) | understand the target, features, model, validation, band and chance, business case, gap rule, coverage and limitations |
| [app.md](app.md) | work on the backend or frontend: structure, configuration, where to change things, design, accessibility |
| [api.md](api.md) | call the backend: every endpoint with request and response |
| [deployment.md](deployment.md) | build the image, run CI/CD, set up the VM, roll back |
| [SOURCES.md](SOURCES.md) | look up a data source, its use, link and terms (also shown in the app) |

## Detailed notes (German)

| Document | Content |
|---|---|
| [model_v2.md](model_v2.md) | model `B-v2.3`: data, features, validation, results, band, live prediction; then how it got there (leak, weighting, separate models, model choice) |
| [business_case.md](business_case.md) | business case: formulas, every default with source, ranges, tipping points, crash test, Nidau test |
| [cells_schema.md](cells_schema.md) | columns of `cells.parquet`, `municipalities.parquet`, `hectares.parquet` |
| [points_schema.md](points_schema.md) | columns of the training table `points.parquet` |
| [candidates_schema.md](candidates_schema.md) | columns and assumptions of the candidates table |
| [bfe_history_schema.md](bfe_history_schema.md) | the SFOE status archive per point and month, and its limits |
| [bfe_locations_schema.md](bfe_locations_schema.md) | historical positions and opening dates of charging sites |

## Elsewhere in the repository

| Location | Content |
|---|---|
| [../notebooks/](../notebooks/README.md) | guided tour in four Jupyter notebooks: data and target, features and model, evaluation, from prediction to decision |
| [../evaluation/](../evaluation/README.md) | critical evaluation of the published model (reports, tables, figures) |
