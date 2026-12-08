# One service: FastAPI serves the API and the static Next.js export.
# Build:  docker build -t ev-charging-gap .     Run:  docker run -p 8000:8000 ev-charging-gap

# ---- 1. frontend: static export ----
FROM node:24-slim AS frontend
WORKDIR /build
COPY app/frontend/package.json app/frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY app/frontend/ ./
# empty = the API is on the same origin
ENV NEXT_PUBLIC_API_URL="" NEXT_TELEMETRY_DISABLED=1
RUN npm run build

# ---- 2. backend + static files ----
FROM python:3.12-slim
WORKDIR /srv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    APP_PROJECT_DIR=/srv APP_DATA_DIR=/srv/data \
    APP_FRONTEND_DIR=/srv/app/frontend/out APP_CACHE_DIR=/tmp/evgap-cache
COPY app/backend/requirements.txt app/backend/requirements.txt
RUN pip install --no-cache-dir -r app/backend/requirements.txt
COPY app/backend/ app/backend/
COPY scripts/ scripts/
# data sources and licences for the Method & data page (app/backend/sources.py)
COPY docs/SOURCES.md docs/SOURCES.md
# only the slim app data (written by scripts/export_app_data.py), never the raw data
COPY data/app/ data/app/
COPY --from=frontend /build/out app/frontend/out
RUN useradd --create-home app && chown -R app /srv
USER app
EXPOSE 8000
# the port can be set with $PORT (default 8000)
CMD ["sh", "-c", "uvicorn main:app --app-dir app/backend --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers"]
