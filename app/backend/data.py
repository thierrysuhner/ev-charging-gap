"""
Load cells and predictions once at start-up.

Search order inside the data folder (APP_DATA_DIR, default <project>/data):
  cells:        cells/cells.parquet  ->  app/cells.parquet  ->  test data (mock_data.py)
  predictions:  model/predictions.parquet  ->  app/predictions.parquet  ->  test data
data/app/ is the slim copy written by scripts/export_app_data.py; its meta.json says whether it holds
real or test data. Every file is checked against the contract (schema.py); problems are logged and
shown in /api/meta.
"""
from __future__ import annotations

import json
import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

import mock_data
from config import (CELL_COLUMNS, CELL_KEY_COLUMNS, CHARGER_TYPES, FEATURES, PRED_COLUMNS,
                    PRED_KEY_COLUMNS, PROJECT_DIR, data_dir)
from schema import check

log = logging.getLogger("app.data")


@dataclass
class Store:
    cells: pd.DataFrame
    pred: pd.DataFrame                       # long format as delivered
    occ: dict[str, np.ndarray]               # charger -> pred_occupancy aligned with cells
    occ_low: dict[str, np.ndarray]
    occ_high: dict[str, np.ndarray]
    polygons: list[list[float]]              # per cell: 4 corners as [lon, lat, ...] (8 numbers)
    index: dict[str, int]                    # cell_id -> row
    sources: dict = field(default_factory=dict)   # cells/predictions -> {kind, path}
    reports: list[dict] = field(default_factory=list)
    model_version: str = ""
    medians_ch: dict = field(default_factory=dict)
    medians_kanton: dict = field(default_factory=dict)
    points: pd.DataFrame | None = None       # single charging points (optional)
    version: str = ""                        # changes when the data changes (browser cache key)

    @property
    def is_mock(self) -> bool:
        return any(s["kind"] == "mock" for s in self.sources.values())


def _rel(path: Path) -> str:
    """Path for logs and /api/meta without the local folder structure (no user names in public)."""
    for base in (data_dir().parent, PROJECT_DIR):
        try:
            return str(Path(path).resolve().relative_to(base.resolve()))
        except ValueError:
            continue
    return Path(path).name


def _app_meta(folder: Path) -> dict:
    f = folder / "meta.json"
    try:
        return json.loads(f.read_text()) if f.exists() else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _read(paths: list[tuple[Path, str]], columns, keys, label, reports):
    """First usable file of `paths` (path, kind) -> (frame, source) or (None, None)."""
    for path, kind in paths:
        if not path.exists():
            continue
        try:
            raw = pd.read_parquet(path)
        except Exception as e:  # noqa: BLE001
            reports.append({"file": _rel(path), "ok": False, "fatal": True, "error": str(e)[:300],
                            "missing": [], "renamed": {}, "extra": [], "type_errors": {}})
            log.error("%s: cannot read %s (%s)", label, path, e)
            continue
        df, rep = check(raw, columns, keys, _rel(path))
        reports.append(rep)
        if rep["fatal"]:
            continue
        return df, {"kind": kind, "path": _rel(path)}
    return None, None


def cell_polygons(cell_e: np.ndarray, cell_n: np.ndarray) -> np.ndarray:
    """Corners SW, SE, NE, NW of each 1 km cell, LV95 -> WGS84. Shape (n, 8): lon, lat pairs."""
    t = Transformer.from_crs("EPSG:2056", "EPSG:4326", always_xy=True)
    e = cell_e.astype(float) * 1000
    n = cell_n.astype(float) * 1000
    xs = np.stack([e, e + 1000, e + 1000, e], axis=1)
    ys = np.stack([n, n, n + 1000, n + 1000], axis=1)
    lon, lat = t.transform(xs.ravel(), ys.ravel())
    out = np.empty((len(e), 8))
    out[:, 0::2] = np.asarray(lon).reshape(-1, 4)
    out[:, 1::2] = np.asarray(lat).reshape(-1, 4)
    return np.round(out, 5)


def _load_points(folder: Path, cells_real: bool) -> pd.DataFrame | None:
    """Single charging points for the site page (only with real cells)."""
    if not cells_real:
        return None
    for f in (folder / "app" / "charging_points.parquet", folder / "lv95" / "charging_points.csv"):
        if f.exists():
            try:
                df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f, low_memory=False)
            except Exception as e:  # noqa: BLE001
                log.warning("charging points: cannot read %s (%s)", f, e)
                continue
            if "in_switzerland_box" in df:
                df = df[df["in_switzerland_box"].astype(bool)]
            keep = [c for c in ("cell_id", "operator", "name", "street", "city", "max_power_kw", "dc", "lat", "lon")
                    if c in df]
            return df[keep].reset_index(drop=True)
    return None


def load() -> Store:
    root = data_dir()
    app = root / "app"
    meta = _app_meta(app)
    app_kind = meta.get("source", "real") if meta else "real"
    reports: list[dict] = []

    cells, src_cells = _read([(root / "cells" / "cells.parquet", "real"), (app / "cells.parquet", app_kind)],
                             CELL_COLUMNS, CELL_KEY_COLUMNS, "cells", reports)
    pred, src_pred = _read([(root / "model" / "predictions.parquet", "real"), (app / "predictions.parquet", app_kind)],
                           PRED_COLUMNS, PRED_KEY_COLUMNS, "predictions", reports)
    if cells is None or pred is None:
        m_cells, m_pred = mock_data.load_mock()
        if cells is None:
            cells, src_cells = check(m_cells, CELL_COLUMNS, CELL_KEY_COLUMNS, "mock cells")[0], \
                {"kind": "mock", "path": "app/backend/mock_data.py"}
            log.warning("cells: no real file found, using TEST DATA")
        if pred is None:
            if src_cells["kind"] == "mock":
                m = m_pred
            else:  # real cells without a model yet: synthetic predictions for those cells
                m = mock_data.make_predictions(cells)
            pred, src_pred = check(m, PRED_COLUMNS, PRED_KEY_COLUMNS, "mock predictions")[0], \
                {"kind": "mock", "path": "app/backend/mock_data.py"}
            log.warning("predictions: no real file found, using TEST DATA")

    cells = cells.drop_duplicates("cell_id").reset_index(drop=True)
    # cell_id must equal "<cell_e>_<cell_n>"
    expect = cells["cell_e"].astype(str) + "_" + cells["cell_n"].astype(str)
    bad_id = int((expect != cells["cell_id"]).sum())
    if bad_id:
        log.warning("cells: %d cell_id values differ from '<cell_e>_<cell_n>'", bad_id)
        reports.append({"file": "cells", "ok": False, "fatal": False,
                        "warning": f"{bad_id} cell_id values differ from '<cell_e>_<cell_n>'",
                        "missing": [], "renamed": {}, "extra": [], "type_errors": {}})
    cells = cells.dropna(subset=["cell_e", "cell_n"]).reset_index(drop=True)
    index = {cid: i for i, cid in enumerate(cells["cell_id"])}

    # predictions aligned with cell order
    occ, lo, hi = {}, {}, {}
    unknown = sorted(set(pred["charger"]) - set(CHARGER_TYPES))
    if unknown:
        log.warning("predictions: unknown charger values %s (expected %s)", unknown, CHARGER_TYPES)
        reports.append({"file": "predictions", "ok": False, "fatal": False,
                        "warning": f"unknown charger values {unknown}", "missing": [], "renamed": {},
                        "extra": [], "type_errors": {}})
    n_out = int(((pred["pred_occupancy"] < 0) | (pred["pred_occupancy"] > 1)).sum())
    if n_out:
        log.warning("predictions: %d pred_occupancy values outside 0–1 (clipped)", n_out)
    for ch in CHARGER_TYPES:
        p = pred[pred["charger"] == ch].drop_duplicates("cell_id").set_index("cell_id")
        def aligned(col):
            return p[col].reindex(cells["cell_id"]).to_numpy(dtype=float)
        occ[ch] = np.clip(aligned("pred_occupancy"), 0, 1)
        lo[ch] = np.clip(aligned("pred_low"), 0, 1)
        hi[ch] = np.clip(aligned("pred_high"), 0, 1)
        missing = int(np.isnan(occ[ch]).sum())
        if missing:
            log.info("predictions: %s missing for %d cells", ch, missing)

    model_version = ",".join(sorted(set(pred["model_version"].replace("", np.nan).dropna().astype(str)))) or "unknown"
    polygons = cell_polygons(cells["cell_e"].to_numpy(), cells["cell_n"].to_numpy()).tolist()

    feats = [f for f in FEATURES if f in cells]
    with warnings.catch_warnings():  # all-NaN columns (missing in the file) give no median
        warnings.simplefilter("ignore", RuntimeWarning)
        medians_ch = {f: _num(cells[f].median()) for f in feats}
        medians_kanton = {k: {f: _num(v) for f, v in row.items()}
                          for k, row in cells.groupby("kanton")[feats].median().iterrows()}

    sources = {"cells": src_cells, "predictions": src_pred}
    version = f"{src_cells['kind']}-{src_pred['kind']}-{len(cells)}-{model_version}-{mock_data.MOCK_VERSION}"
    store = Store(cells=cells, pred=pred, occ=occ, occ_low=lo, occ_high=hi, polygons=polygons, index=index,
                  sources=sources, reports=reports, model_version=model_version, medians_ch=medians_ch,
                  medians_kanton=medians_kanton, points=_load_points(root, src_cells["kind"] == "real"),
                  version=version)
    log.info("data: %d cells (%s), predictions (%s), model %s", len(cells), src_cells["kind"], src_pred["kind"],
             model_version)
    return store


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else f
