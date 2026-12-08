#!/usr/bin/env python3
"""
Live prediction for any location: the fitted model of scripts/predict_v2.py and the inputs for the features of
a new charging point in one folder (the "bundle"), so the app can predict a site the user names (coordinates,
charger type, station size) instead of only reading the precomputed cells of predictions.parquet.

Bundle (data/app/live/, written by scripts/export_app_data.py, read by app/backend/live.py)
  model.joblib             per group of charger types: point model, 10 %/90 % quantile models; band offsets
                           (predict_v2.save_live_model)
  model.json               model version, features, groups, library versions, assumptions of a new point
  cell_features.parquet    cell features of the model per 1 km cell (build_points.CELL_FEATURES, gemeinde, kanton)
  hectares.parquet         residents, BEV and BEV without home charging per hectare (demand within 1 km)
  pois.parquet             OpenStreetMap points of interest of the model (layer, E, N)
  roads.parquet            motorways, ramps and car traffic of the NPVM (site_features.read_roads: kind, E, N, dwv)
  jobs.parquet             employees and retail employees per hectare (FSO STATENT, site_features.read_jobs)
  charging_points.parquet  today's public charging points (E, N, dc): competition of the new point

The features are computed with the same functions as the candidates table (build_candidates.location_features,
new_point_attributes, site_features.site_features), so a site at the location the candidates table assumes
for a cell gets exactly the prediction of predictions.parquet (check_against_snapshot, run by
export_app_data.py). Not in the bundle: the occupancy of measured neighbours. The model of the app does not use
it (predict_v2.FEATURES), and it stays out of the published data.

A site the user names is treated like the new point of the candidates table: no own station, so every
existing charging point counts as competition (also points at the same place, e.g. when a site is extended).

Needs pandas, numpy, scipy, scikit-learn (the version that wrote model.joblib), joblib, pyarrow.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from build_candidates import location_features, new_point_attributes, site_locations  # noqa: E402
from build_points import CELL_FEATURES  # noqa: E402
from model_v2 import typed  # noqa: E402
from predict_v2 import predict  # noqa: E402
from site_features import site_features  # noqa: E402

CELL_COLUMNS = ["cell_id"] + CELL_FEATURES + ["gemeinde", "kanton"]
FILES = {"model": "model.joblib", "meta": "model.json", "cells": "cell_features.parquet",
         "hectares": "hectares.parquet", "pois": "pois.parquet", "roads": "roads.parquet", "jobs": "jobs.parquet",
         "charging_points": "charging_points.parquet"}
# roads sorted along 1 km rows and delta-encoded: about half the size of plain zstd, the same values
ROAD_ENCODING = {"E": "DELTA_BINARY_PACKED", "N": "DELTA_BINARY_PACKED", "dwv": "DELTA_BINARY_PACKED"}
OUTPUT = ["cell_id", "gemeinde", "kanton", "bfs_nummer", "ladeart", "station_points", "in_cells",
          "pred_occupancy", "pred_low", "pred_high"]


class VersionMismatch(RuntimeError):
    """model.joblib was written with another scikit-learn version than the one installed."""


def cell_ids(e: np.ndarray | pd.Series, n: np.ndarray | pd.Series) -> np.ndarray:
    """1 km cell of LV95 coordinates: f"{floor(E/1000)}_{floor(N/1000)}" (docs/methodology.md)."""
    ce = np.floor(np.asarray(e, float) / 1000).astype(np.int64).astype(str)
    cn = np.floor(np.asarray(n, float) / 1000).astype(np.int64).astype(str)
    return np.char.add(np.char.add(ce, "_"), cn)


# ------------------------------------------------------------------ writing the bundle
def _write_roads(roads: pd.DataFrame, path: Path) -> None:
    """Road inputs as whole numbers (as site_features.read_roads returns them), delta-encoded."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    r = pd.DataFrame({"kind": roads["kind"].astype(str), "E": roads["E"].astype("int32"),
                      "N": roads["N"].astype("int32"), "dwv": roads["dwv"].astype("int32")})
    r = r.assign(row=r["N"] // 1000).sort_values(["kind", "row", "E", "N"]).drop(columns="row")
    pq.write_table(pa.Table.from_pandas(r, preserve_index=False), path, compression="zstd",
                   use_dictionary=["kind"], column_encoding=ROAD_ENCODING)


def export_bundle(out_dir: Path, model_path: Path, cells: pd.DataFrame, cp: pd.DataFrame,
                  hectares: pd.DataFrame, pois: dict[str, np.ndarray], roads: pd.DataFrame,
                  jobs: pd.DataFrame) -> list[Path]:
    """
    Write the bundle to out_dir: the model files of predict_v2.save_live_model (model_path and its .json) and
    the feature inputs, in the precision the pipeline uses (so the live features equal the candidates table).
    Only the POI layers the model uses are kept. roads and jobs as site_features.read_roads / read_jobs return them.
    """
    meta = json.loads(model_path.with_suffix(".json").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model_path, out_dir / FILES["model"])
    shutil.copyfile(model_path.with_suffix(".json"), out_dir / FILES["meta"])

    cells[CELL_COLUMNS].reset_index(drop=True).to_parquet(out_dir / FILES["cells"], index=False, compression="zstd")
    h = pd.DataFrame({"E": hectares["E"].astype("int32"), "N": hectares["N"].astype("int32"),
                      "pop": hectares["pop"].astype("int32"),
                      "ev_bev": hectares["ev_bev"].astype(float), "ev_no_home": hectares["ev_no_home"].astype(float)})
    h.to_parquet(out_dir / FILES["hectares"], index=False, compression="zstd")
    layers = [name for name in pois if f"poi_{name}_300m" in meta["features"]]
    p = pd.concat([pd.DataFrame({"layer": name, "E": pois[name][:, 0], "N": pois[name][:, 1]}) for name in layers],
                  ignore_index=True)
    p["layer"] = pd.Categorical(p["layer"], categories=layers)
    p.to_parquet(out_dir / FILES["pois"], index=False, compression="zstd")
    _write_roads(roads, out_dir / FILES["roads"])
    pd.DataFrame({"E": jobs["E"].astype("int32"), "N": jobs["N"].astype("int32"), "jobs": jobs["jobs"].astype("int32"),
                  "retail_jobs": jobs["retail_jobs"].astype("int32")}).to_parquet(
        out_dir / FILES["jobs"], index=False, compression="zstd")
    pd.DataFrame({"E": cp["E"].astype(float), "N": cp["N"].astype(float), "dc": cp["dc"].astype(bool)}).to_parquet(
        out_dir / FILES["charging_points"], index=False, compression="zstd")
    return [out_dir / f for f in FILES.values()]


# ------------------------------------------------------------------ the model at runtime
class LiveModel:
    """The fitted model and its feature inputs; predict() for a table of sites."""

    def __init__(self, models: dict, offsets: dict[str, float], meta: dict, cells: pd.DataFrame,
                 cp: pd.DataFrame, hectares: pd.DataFrame, pois: dict[str, np.ndarray], roads: pd.DataFrame,
                 jobs: pd.DataFrame):
        self.models, self.offsets, self.meta = models, offsets, meta
        self.cells, self.hectares, self.pois, self.roads, self.jobs = cells, hectares, pois, roads, jobs
        # a new point has no own station: every existing point counts (station and evse ids do not matter)
        self.cp = cp.assign(station_id="existing", evse_id=np.arange(len(cp)))
        self.sizes = {k: float(v) for k, v in meta["station_sizes"].items()}
        self.cell_set = set(cells["cell_id"])

    @property
    def model_version(self) -> str:
        return str(self.meta.get("model_version", ""))

    @classmethod
    def load(cls, folder: Path, check_version: bool = True) -> "LiveModel":
        """Read the bundle; stops if the scikit-learn version differs from the one that wrote the model."""
        import joblib
        import sklearn

        meta = json.loads((folder / FILES["meta"]).read_text())
        if check_version and meta.get("sklearn") != sklearn.__version__:
            raise VersionMismatch(f"model written with scikit-learn {meta.get('sklearn')}, "
                                  f"installed {sklearn.__version__}")
        bundle = joblib.load(folder / FILES["model"])
        p = pd.read_parquet(folder / FILES["pois"])
        pois = {str(name): g[["E", "N"]].to_numpy(float) for name, g in p.groupby("layer", observed=True)}
        for f in meta["features"]:  # a layer without points still gives its column (0 everywhere)
            if f.startswith("poi_") and f.endswith("_300m"):
                pois.setdefault(f[len("poi_"):-len("_300m")], np.empty((0, 2)))
        return cls(bundle["models"], bundle["offsets"], meta, pd.read_parquet(folder / FILES["cells"]),
                   pd.read_parquet(folder / FILES["charging_points"]), pd.read_parquet(folder / FILES["hectares"]),
                   pois, pd.read_parquet(folder / FILES["roads"]), pd.read_parquet(folder / FILES["jobs"]))

    def cell_sites(self, cells: pd.DataFrame) -> pd.DataFrame:
        """
        Location of the new point of each cell as in the candidates table (build_candidates.site_locations:
        residents-weighted centre of the inhabited hectares, else the cell centre). cells: cell_id, x_center,
        y_center. A new point there gets the prediction of predictions.parquet (used by the planner of the app,
        app/backend/plan.py, for the distances between planned sites).
        """
        h = self.hectares.assign(cell_id=cell_ids(self.hectares["E"], self.hectares["N"]))
        return site_locations(cells, h)

    def features(self, sites: pd.DataFrame) -> pd.DataFrame:
        """
        Feature rows of a new point at each site, like the candidates table. sites: E, N (LV95), charger
        (ac_22 | dc_50 | dc_150 | dc_350), optional station_points, open_24h, accessibility; any index.
        """
        s = sites.assign(cell_id=cell_ids(sites["E"], sites["N"]))
        base = location_features(s[["cell_id", "E", "N"]], self.cells, self.cp)
        own = [c for c in ("charger", "station_points", "open_24h", "accessibility") if c in s]
        rows = new_point_attributes(base.join(s[own]), self.sizes)
        rows["site_id"] = None
        rows = rows.join(site_features(rows[["E", "N", "ladeart", "site_id", "cp_other_1000m"]], None,
                                       self.hectares, self.pois, self.roads, self.jobs))
        return typed(rows.drop(columns=["site_id"]))

    def predict(self, sites: pd.DataFrame) -> pd.DataFrame:
        """
        Expected 12-month occupancy of a new point at each site with the 80 % band (index of sites). Sites
        outside the 1 km cells of the data (abroad, lakes without cells) get no prediction (in_cells False).
        """
        if len(sites) == 0:
            return pd.DataFrame(columns=OUTPUT)
        X = self.features(sites)
        missing = [f for f in self.meta["features"] if f not in X]
        if missing:
            raise ValueError(f"live features lack {missing}; rebuild the bundle with scripts/export_app_data.py")
        out = X[["cell_id", "gemeinde", "kanton", "bfs_nummer", "ladeart", "station_points"]].join(
            predict(self.models, X, self.offsets).drop(columns=["model_used"]))
        out["in_cells"] = X["cell_id"].isin(self.cell_set)
        out.loc[~out["in_cells"], ["pred_occupancy", "pred_low", "pred_high"]] = np.nan
        out["ladeart"] = out["ladeart"].astype(str)
        return out[OUTPUT]


def check_against_snapshot(live: LiveModel, candidates: pd.DataFrame, predictions: pd.DataFrame,
                           tolerance: float = 1e-9) -> dict:
    """
    Live prediction at the locations of the candidates table against predictions.parquet: every row of the
    candidates table must find its row in predictions.parquet with the same values (ok), otherwise the bundle or
    the feature code differs from the pipeline. A missing value counts as equal only if both are missing.
    """
    sites = candidates[["cell_id", "charger", "E", "N", "station_points"]].reset_index(drop=True)
    got = live.predict(sites.drop(columns=["cell_id"]))
    cols = ["pred_occupancy", "pred_low", "pred_high"]
    m = sites[["cell_id", "charger"]].join(got[cols]).merge(
        predictions[["cell_id", "charger"] + cols], on=["cell_id", "charger"], suffixes=("_live", "_snapshot"))
    a = m[[f"{c}_live" for c in cols]].to_numpy(float)
    b = m[[f"{c}_snapshot" for c in cols]].to_numpy(float)
    same = np.isclose(a, b, rtol=0, atol=tolerance, equal_nan=True).all(axis=1)
    diff = np.abs(a - b)
    return {"rows": int(len(m)), "expected": int(len(sites)),
            "max_abs_diff": float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.0,
            "share_equal": float(same.mean()) if len(m) else 0.0,
            "ok": bool(len(m) > 0 and len(m) == len(sites) and same.all())}
