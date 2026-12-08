"""Paths, data contracts and parameter ranges in one place."""
from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = Path(os.environ.get("APP_PROJECT_DIR", BACKEND_DIR.parent.parent)).resolve()


def data_dir() -> Path:
    """Data folder; switch with the environment variable APP_DATA_DIR (default: <project>/data)."""
    return Path(os.environ.get("APP_DATA_DIR", PROJECT_DIR / "data")).resolve()


def frontend_dir() -> Path:
    """Static frontend export served in production (APP_FRONTEND_DIR or app/frontend/out)."""
    return Path(os.environ.get("APP_FRONTEND_DIR", PROJECT_DIR / "app" / "frontend" / "out")).resolve()


CACHE_DIR = Path(os.environ.get("APP_CACHE_DIR", BACKEND_DIR / ".cache"))

# ---------------------------------------------------------------- data contracts
# 1. data/cells/cells.parquet, one row per 1 km cell
CELL_COLUMNS: dict[str, str] = {
    "cell_id": "str", "cell_e": "int", "cell_n": "int",
    "x_center": "float", "y_center": "float", "lat": "float", "lon": "float",
    "bfs_nummer": "int", "gemeinde": "str", "kanton": "str",
    "pop": "float", "ev_bev": "float", "ev_phev": "float", "share_no_home_charging": "float",
    "car_km_weekday": "float", "max_dwv_pw": "float",
    "parking_public": "float", "parking_customers": "float", "supermarkets": "float", "fuel_stations": "float",
    "cp_total": "float", "cp_ac": "float", "cp_dc": "float", "cp_kw_sum": "float",
    "cp_total_3x3": "float", "cp_dc_3x3": "float", "dist_nearest_dc_km": "float",
}
CELL_KEY_COLUMNS = ("cell_id", "cell_e", "cell_n")  # without these the file cannot be used

# 2. data/model/predictions.parquet, one row per cell and charger type
PRED_COLUMNS: dict[str, str] = {
    "cell_id": "str", "charger": "str", "pred_occupancy": "float",
    "pred_low": "float", "pred_high": "float", "model_version": "str",
}
PRED_KEY_COLUMNS = ("cell_id", "charger", "pred_occupancy")

CHARGER_TYPES = ("ac_22", "dc_50", "dc_150", "dc_350")

# Features shown on the site page (compared with canton and Swiss median)
# Site page: location inputs of the prediction model at the cell's new point (live bundle, scripts/live_model.py),
# grouped as jobs, residents, roads, competition and parking. Without the bundle the page shows FEATURES.
MODEL_FEATURES = [
    "jobs_300m", "jobs_1km", "retail_jobs_1km",
    "pop_1km", "ev_bev_1km", "share_no_home_charging",
    "dwv_max_300m", "dist_ramp_km", "dist_motorway_km",
    "cp_other_500m", "cp_other_cell", "cp_dc_other_cell", "dist_nearest_other_dc_km",
    "poi_parking_public_300m",
]
FEATURES = [
    "pop", "ev_bev", "ev_phev", "share_no_home_charging", "car_km_weekday", "max_dwv_pw",
    "parking_public", "parking_customers", "supermarkets", "fuel_stations",
    "cp_total", "cp_ac", "cp_dc", "cp_kw_sum", "cp_total_3x3", "cp_dc_3x3",
    "dist_nearest_dc_km",
]

# Map metrics the frontend can colour by
METRICS = ["gap", "break_even_chance", "pred_occupancy", "npv_chf"]

# Slider ranges for business parameters. Keys missing here (if the real module uses other names)
# get a generic range of 0 … 2 × default.
PARAM_SPECS: dict[str, dict] = {
    "sale_price_chf_kwh": {"min": 0.20, "max": 1.00, "step": 0.01, "unit": "CHF/kWh"},
    "energy_price_chf_kwh": {"min": 0.05, "max": 0.60, "step": 0.01, "unit": "CHF/kWh"},
    "capex_factor": {"min": 0.5, "max": 2.0, "step": 0.05, "unit": "×"},
    "charging_share": {"min": 0.30, "max": 1.00, "step": 0.05, "unit": "share"},
    "interest_rate": {"min": 0.0, "max": 0.12, "step": 0.005, "unit": "share"},
    "lifetime_years": {"min": 5, "max": 20, "step": 1, "unit": "years"},
    # scripts/business_case.py
    "discount_rate": {"min": 0.0, "max": 0.12, "step": 0.005, "unit": "share"},
    "grant_chf": {"min": 0, "max": 30000, "step": 500, "unit": "CHF"},
    "occupancy_growth": {"min": -0.05, "max": 0.20, "step": 0.01, "unit": "share"},
    "ramp_up_scale": {"min": 0.0, "max": 2.0, "step": 0.1, "unit": "×"},
}

# Fixed assumptions that are not offered as sliders (keeps the controls simple); their values from
# DEFAULTS still apply in every calculation.
HIDDEN_PARAMS = {"vat_rate", "eur_chf", "payment_fee_share"}

KANTONE = ["ZH", "BE", "LU", "UR", "SZ", "OW", "NW", "GL", "ZG", "FR", "SO", "BS", "BL", "SH",
           "AR", "AI", "SG", "GR", "AG", "TG", "TI", "VD", "VS", "NE", "GE", "JU"]  # BFS order 1–26
