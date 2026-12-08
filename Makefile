# EV Charging Gap – app commands. Run from the project folder.
PY ?= python3

.PHONY: dev install test check build serve export export-mock docker notebooks

## Start backend (http://localhost:8000) and frontend (http://localhost:3000) together; Ctrl+C stops both
dev:
	@trap 'kill 0' INT TERM EXIT; \
	(cd app/backend && $(PY) -m uvicorn main:app --reload --port 8000) & \
	(cd app/frontend && npm run dev) & \
	wait

## Install Python and Node dependencies
install:
	$(PY) -m pip install -r requirements.txt
	cd app/frontend && npm install

## Backend tests
test:
	cd app/backend && $(PY) -m pytest

## Everything that must pass before a release
check: test
	cd app/frontend && npm run check

## Static frontend export (app/frontend/out)
build:
	cd app/frontend && npm run build

## Production mode locally: one service on http://localhost:8000 (API + static frontend)
serve: build
	cd app/backend && $(PY) -m uvicorn main:app --port 8000

## Slim data copy for production (data/app): real files / test data
export:
	$(PY) scripts/export_app_data.py
export-mock:
	$(PY) scripts/export_app_data.py --mock

## Docker image: one service with the API and the static frontend (docs/deployment.md)
docker:
	docker build -t ev-charging-gap .

## Documentation notebooks: run top to bottom, then HTML for the submission (needs data/, see notebooks/README.md)
notebooks:
	$(PY) -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.record_timing=False notebooks/0*.ipynb
	$(PY) -m nbconvert --to html --output-dir notebooks/html notebooks/0*.ipynb
