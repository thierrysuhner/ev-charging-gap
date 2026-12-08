"""
EV Charging Gap API.

Local:       uvicorn main:app --reload --port 8000   (from app/backend)
Production:  same app also serves the static frontend export (app/frontend/out) at "/".
"""
from __future__ import annotations

import io
import json
import logging
import math
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import business
import coverage
import data
import energy
import gaps
import live
import plan
import sources
from config import CHARGER_TYPES, FEATURES, METRICS, MODEL_FEATURES, data_dir, frontend_dir

logging.basicConfig(level=os.environ.get("APP_LOG_LEVEL", "INFO"), format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

# Gap: a new charging point breaks even with at least this chance (gaps.py)
DEFAULT_MIN_CHANCE = 0.6
MIN_CHANCE_OPTIONS = (0.5, 0.6, 0.7, 0.8)
MAX_DISTANCE_KM = 20  # largest minimum spacing of a joint plan
TOP_N = 50
# municipal: ElCom tariff of the cell's municipality (energy.py); uniform: the electricity price parameter
EnergyMode = Literal["municipal", "uniform"]


class State:
    store: data.Store
    biz = None
    biz_kind = "stub"
    geometry_json: bytes = b""
    prices: energy.CellPrices | None = None
    chance: gaps.ChanceModel = gaps.ChanceModel()
    nearest_km: dict[str, np.ndarray] = {}
    live: live.Live = live.Live()
    plan_cells: plan.Cells | None = None  # location of each cell's new point, for the joint plan
    cov: coverage.Coverage = coverage.Coverage()  # EVs without charging nearby (Coverage view)
    cov_total: dict[str, np.ndarray] = {}         # measure -> EVs per cell
    site_features: "SiteFeatures | None" = None   # model inputs at each cell's new point (site page)


S = State()


def init() -> None:
    S.store = data.load()
    S.biz, S.biz_kind = business.load()
    S.prices = energy.load(data_dir(), S.store.cells, getattr(S.biz, "ELCOM_CATEGORY", None))
    S.chance = gaps.load_chance(data_dir(), mock=S.store.is_mock)
    S.nearest_km = gaps.nearest_km(S.store.cells, S.store.points)
    S.live = live.load(data_dir(), mock=S.store.is_mock)
    c = S.store.cells
    # where each cell's new point stands: as in the candidates table if the live bundle is there, else the centre
    if S.live.available:
        sites = S.live.model.cell_sites(c[["cell_id", "x_center", "y_center"]])
        S.plan_cells = plan.Cells.from_sites(sites["E"].to_numpy(), sites["N"].to_numpy())
        S.site_features = _site_features(sites, c)
    else:
        S.plan_cells = plan.Cells.from_sites(c["x_center"].to_numpy(), c["y_center"].to_numpy())
    S.cov = coverage.load(data_dir(), c, S.store.points, S.plan_cells.E, S.plan_cells.N, mock=S.store.is_mock)
    S.cov_total = {m: S.cov.per_cell(v) for m, v in S.cov.ev.items()} if S.cov.available else {}
    S.geometry_json = json.dumps({
        "version": S.store.version,
        "n": len(c),
        "cell_id": c["cell_id"].tolist(),
        "polygons": S.store.polygons,
        "props": {
            "gemeinde": c["gemeinde"].tolist(),
            "kanton": c["kanton"].tolist(),
            "pop": _list(c["pop"], 0),
            "cp_total_3x3": _list(c["cp_total_3x3"], 0),
        },
    }, separators=(",", ":")).encode()


class SiteFeatures:
    """Location inputs of the model at each cell's new point, with Swiss and canton medians over all cells."""

    def __init__(self, values: pd.DataFrame, kanton: pd.Series):
        self.keys = list(values.columns)
        self.values = values.to_numpy(dtype=float)
        self.ch = {k: _num(v) for k, v in values.median().items()}
        self.kanton = {str(k): {f: _num(v) for f, v in row.items()}
                       for k, row in values.groupby(kanton.to_numpy()).median().iterrows()}


def _site_features(sites: pd.DataFrame, c: pd.DataFrame) -> SiteFeatures | None:
    """Model features of a new DC 150 kW point at each cell's site (the location inputs are the same for every type)."""
    try:
        t = time.perf_counter()
        if not (sites["cell_id"].to_numpy() == c["cell_id"].to_numpy()).all():
            raise ValueError("cell sites are not in the order of the cells")
        X = S.live.model.features(sites[["E", "N"]].assign(charger="dc_150"))
        keys = [f for f in MODEL_FEATURES if f in X]
        values = X[keys].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
        out = SiteFeatures(values, c["kanton"].reset_index(drop=True))
        log.info("site features: %d cells, %d features in %.1f s", len(values), len(keys), time.perf_counter() - t)
        return out
    except Exception as e:  # the site page falls back to the cells table
        log.warning("site features unavailable: %s", e)
        return None


def _list(a, decimals: int = 3) -> list:
    """numpy/pandas -> JSON list, NaN/inf -> None."""
    arr = np.asarray(a, dtype=float)
    r = np.round(arr, decimals)
    ok = np.isfinite(r)
    if decimals == 0:
        return [int(v) if k else None for v, k in zip(r.tolist(), ok.tolist())]
    return [v if k else None for v, k in zip(r.tolist(), ok.tolist())]


def _num(v, decimals: int | None = None):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, decimals) if decimals is not None else f


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init()
    yield


app = FastAPI(title="EV Charging Gap API", version="0.1.0", lifespan=lifespan)
# level 5: 10 ms instead of 180 ms for the 1.2 MB evaluate response, only 8 % larger
app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=5)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("APP_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(","),
    allow_methods=["*"], allow_headers=["*"],
)


# ------------------------------------------------------------------ models
class Filters(BaseModel):
    kanton: str | None = None
    min_chance: float = Field(DEFAULT_MIN_CHANCE, ge=0, le=1)


class EvaluateRequest(BaseModel):
    charger: str = "ac_22"
    params: dict[str, float] = Field(default_factory=dict)
    filters: Filters = Field(default_factory=Filters)
    energy_prices: EnergyMode = "municipal"


class BusinessRequest(BaseModel):
    params: dict[str, float] = Field(default_factory=dict)
    energy_prices: EnergyMode = "municipal"


class PlanRequest(BaseModel):
    """Several new sites built together (plan.py)."""
    charger: str = "dc_150"
    n: int = Field(5, ge=1, le=plan.MAX_SITES)
    min_spacing_km: float = Field(0, ge=0, le=MAX_DISTANCE_KM)
    params: dict[str, float] = Field(default_factory=dict)
    filters: Filters = Field(default_factory=Filters)
    energy_prices: EnergyMode = "municipal"


class SitesRequest(BaseModel):
    """Own sites: CSV text as uploaded, or records (e.g. the rows of an earlier answer, with changed parameters)."""
    csv: str | None = Field(None, max_length=live.MAX_CSV_CHARS)
    sites: list[dict[str, Any]] | None = Field(None, max_length=live.MAX_SITES)
    charger: str = "dc_150"   # for rows without a charger type; "all": every type
    params: dict[str, float] = Field(default_factory=dict)
    energy_prices: EnergyMode = "municipal"


# ------------------------------------------------------------------ core computation
def _check_charger(charger: str) -> None:
    if charger not in CHARGER_TYPES:
        raise HTTPException(422, f"charger must be one of {list(CHARGER_TYPES)}")


def _municipal(mode: str) -> bool:
    """True if the cells use their municipal ElCom tariff (else the uniform price parameter)."""
    return mode == "municipal" and S.prices is not None


def compute(charger: str, params: dict, filters: Filters, energy_prices: str = "municipal") -> dict:
    """Vectorised evaluation of every cell for one charger type."""
    _check_charger(charger)
    c = S.store.cells
    occ = S.store.occ[charger]
    over = business.clean_overrides(S.biz, params)
    uniform = float(over.pop("energy_price_chf_kwh", S.biz.DEFAULTS["energy_price_chf_kwh"]))
    price = S.prices.price[charger] if _municipal(energy_prices) else np.full(len(c), uniform)
    res = S.biz.evaluate(np.nan_to_num(occ, nan=0.0), charger, energy_price_chf_kwh=price, **over)
    npv = np.where(np.isnan(occ), np.nan, np.asarray(res["npv_chf"], dtype=float))
    be = np.broadcast_to(np.asarray(res["break_even_occupancy"], dtype=float), occ.shape)
    visible = np.ones(len(c), dtype=bool)
    if filters.kanton:
        visible &= (c["kanton"] == filters.kanton).to_numpy()
    chance = S.chance.chance(charger, occ, be)
    dist = S.nearest_km[charger]
    gap = visible & (np.nan_to_num(chance, nan=-1) >= filters.min_chance - 1e-9)
    return {"occ": occ, "npv": npv, "be": be, "chance": chance, "dist": dist, "gap": gap, "visible": visible,
            "price": price, "capex": float(np.asarray(res["capex_chf"], dtype=float).ravel()[0]),
            "energy_prices": "municipal" if _municipal(energy_prices) else "uniform"}


def kpis(r: dict) -> dict:
    c = S.store.cells
    pop = c["pop"].fillna(0).to_numpy()
    gap_npv = np.where(r["gap"], r["npv"], -np.inf)
    top = np.sort(gap_npv[np.isfinite(gap_npv)])[::-1][:TOP_N]
    pop_vis = pop[r["visible"]].sum()
    return {
        "gap_cells": int(r["gap"].sum()),
        "top50_npv_chf": _num(top.sum(), 0) if len(top) else 0,
        "top_n": int(len(top)),
        "pop_in_gap": int(pop[r["gap"]].sum()),
        "pop_share_gap": _num(pop[r["gap"]].sum() / pop_vis, 4) if pop_vis else 0,
        "visible_cells": int(r["visible"].sum()),
    }


# ------------------------------------------------------------------ endpoints
@app.get("/api/health")
def health():
    return {"status": "ok", "cells": len(S.store.cells), "mock": S.store.is_mock, "business": S.biz_kind}


@app.get("/api/meta")
def meta():
    st = S.store
    biz_path = "scripts/business_case.py" if S.biz_kind == "real" else "app/backend/business_stub.py"
    chargers = []
    for ch in CHARGER_TYPES:
        info = business.charger_info(S.biz, ch)
        chargers.append({"key": ch, "label": info.get("label", ch), "power_kw": _num(info.get("power_kw"))})
    return {
        "data": {
            "cells": {**st.sources["cells"], "rows": len(st.cells)},
            "predictions": {**st.sources["predictions"], "rows": len(st.pred)},
        },
        "is_mock": st.is_mock,
        "business": {"kind": S.biz_kind, "path": biz_path},
        "model_version": st.model_version,
        "defaults": {k: v for k, v in S.biz.DEFAULTS.items() if isinstance(v, (int, float))},
        "params": business.param_specs(S.biz),
        "chargers": chargers,
        "kantone": sorted(st.cells["kanton"].replace("", np.nan).dropna().unique().tolist()),
        "metrics": METRICS,
        "features": [f for f in FEATURES if f in st.cells],
        "gap": {"min_chance_default": DEFAULT_MIN_CHANCE, "min_chance_options": list(MIN_CHANCE_OPTIONS),
                "max_distance_km": MAX_DISTANCE_KM, "chance": S.chance.summary()},
        "energy_prices": S.prices.summary() if S.prices is not None else {"available": False},
        "live": S.live.summary(),
        "coverage": S.cov.summary(),
        "schema": st.reports,
        "schema_ok": all(r.get("ok", False) for r in st.reports) if st.reports else None,
        "data_version": st.version,
    }


@app.get("/api/cells/geometry")
def geometry(request: Request):
    etag = f'"{S.store.version}"'
    headers = {"ETag": etag, "Cache-Control": "public, max-age=86400"}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    return Response(S.geometry_json, media_type="application/json", headers=headers)


@app.post("/api/cells/evaluate")
def evaluate(req: EvaluateRequest):
    t0 = time.perf_counter()
    r = compute(req.charger, req.params, req.filters, req.energy_prices)
    out = {
        "charger": req.charger,
        "energy_prices": r["energy_prices"],
        "n": len(r["occ"]),
        "pred_occupancy": _list(r["occ"], 3),
        "npv_chf": _list(r["npv"], 0),
        "break_even_occupancy": _list(r["be"], 4),
        "break_even_chance": _list(r["chance"], 3),
        "nearest_same_kind_km": _list(r["dist"], 2),
        "gap": r["gap"].tolist(),
        "visible": r["visible"].tolist(),
        "kpis": kpis(r),
    }
    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    # json.dumps directly: FastAPI's generic encoder is ~50x slower for 160k numbers
    return Response(json.dumps(out, separators=(",", ":")), media_type="application/json")


def _row(i: int) -> pd.Series:
    return S.store.cells.iloc[i]


@app.get("/api/cells/{cell_id}")
def cell_detail(cell_id: str):
    st = S.store
    i = st.index.get(cell_id)
    if i is None:
        raise HTTPException(404, f"cell {cell_id} not found")
    row = _row(i)
    sf = S.site_features
    if sf is not None:  # what the model sees at the cell's new point
        kmed = sf.kanton.get(str(row["kanton"]), {})
        features = [{"key": f, "value": _num(sf.values[i, k]), "kanton_median": kmed.get(f), "ch_median": sf.ch.get(f)}
                    for k, f in enumerate(sf.keys)]
    else:
        kmed = st.medians_kanton.get(row["kanton"], {})
        features = [{"key": f, "value": _num(row[f]), "kanton_median": kmed.get(f), "ch_median": st.medians_ch.get(f)}
                    for f in FEATURES if f in row]
    preds = [{"charger": ch, "pred_occupancy": _num(st.occ[ch][i], 4), "pred_low": _num(st.occ_low[ch][i], 4),
              "pred_high": _num(st.occ_high[ch][i], 4)} for ch in CHARGER_TYPES]
    e, n = int(row["cell_e"]), int(row["cell_n"])
    neighbours = []
    for dn in (1, 0, -1):
        for de in (-1, 0, 1):
            cid = f"{e + de}_{n + dn}"
            j = st.index.get(cid)
            r = _row(j) if j is not None else None
            neighbours.append({
                "cell_id": cid, "de": de, "dn": dn, "exists": j is not None,
                "cp_total": _num(r["cp_total"]) if r is not None else None,
                "cp_ac": _num(r["cp_ac"]) if r is not None else None,
                "cp_dc": _num(r["cp_dc"]) if r is not None else None,
                "cp_kw_sum": _num(r["cp_kw_sum"]) if r is not None else None,
            })
    points = None
    if st.points is not None and "cell_id" in st.points:
        ids = {nb["cell_id"] for nb in neighbours}
        p = st.points[st.points["cell_id"].isin(ids)].head(300)
        points = json.loads(p.to_json(orient="records"))
    return {
        "cell": {"cell_id": cell_id, "gemeinde": row["gemeinde"], "kanton": row["kanton"],
                 "bfs_nummer": _num(row["bfs_nummer"]), "cell_e": e, "cell_n": n,
                 "lat": _num(row["lat"]), "lon": _num(row["lon"]), "polygon": st.polygons[i]},
        "features": features,
        "features_source": "model" if sf is not None else "cells",
        "predictions": preds,
        "neighbours": neighbours,
        "points": points,
        "points_note": None if points is not None else "Single charging points are listed once real cell data is loaded.",
        "model_version": st.model_version,
        "is_mock": st.is_mock,
    }


def _clean_result(res: dict) -> dict:
    return {k: _num(np.asarray(v).ravel()[0], 2) for k, v in res.items()}


def _tipping_points(ch: str, occ: float, low: float, high: float, over: dict) -> list[dict] | None:
    """Value of each assumption at which the NPV changes sign, next to its plausible range (None: stub)."""
    f = getattr(S.biz, "tipping_points", None)
    if f is None:
        return None
    band = (float(low), float(high)) if np.isfinite(low) and np.isfinite(high) else None
    df = f(np.array([occ]), ch, occupancy_range=band, **over)
    return [{"parameter": str(r.parameter), "value": _num(r.value, 6), "low": _num(r.low, 6),
             "high": _num(r.high, 6), "tipping_value": _num(r.tipping_value, 6),
             "status": r.status if isinstance(r.status, str) else None, "source": str(r.source)}
            for r in df.itertuples(index=False)]


def _crash_test(ch: str, occ: float, over: dict) -> dict | None:
    """Monte Carlo over all assumptions and the model error (None: stub)."""
    f = getattr(S.biz, "crash_test", None)
    if f is None:
        return None
    r = f(np.array([occ]), ch, occupancy_ratios=S.chance.ratios_for(ch, occ), **over)
    return {"chance": _num(r["chance"], 3), **{k: _num(r[k], 0) for k in ("npv_p10", "npv_p50", "npv_p90")},
            "n_draws": int(r["n_draws"]), "model_error": bool(r["model_error"])}


@app.post("/api/cells/{cell_id}/business")
def cell_business(cell_id: str, req: BusinessRequest = Body(default_factory=BusinessRequest)):
    st = S.store
    i = st.index.get(cell_id)
    if i is None:
        raise HTTPException(404, f"cell {cell_id} not found")
    over_all = business.clean_overrides(S.biz, req.params)
    municipal = _municipal(req.energy_prices)
    out = []
    for ch in CHARGER_TYPES:
        occ = st.occ[ch][i]
        if np.isnan(occ):
            out.append({"charger": ch, "available": False})
            continue
        over = dict(over_all)
        if municipal:
            over["energy_price_chf_kwh"] = float(S.prices.price[ch][i])
            price_info = {"energy_price_chf_kwh": _num(S.prices.price[ch][i], 4),
                          "energy_price_source": energy.SOURCES[int(S.prices.source[ch][i])],
                          "energy_price_category": S.prices.category[ch], "energy_price_year": S.prices.year}
        else:
            price_info = {"energy_price_chf_kwh": _num(over.get("energy_price_chf_kwh",
                                                                S.biz.DEFAULTS["energy_price_chf_kwh"]), 4),
                          "energy_price_source": "uniform", "energy_price_category": None,
                          "energy_price_year": None}
        res = _clean_result(S.biz.evaluate(np.array([occ]), ch, **over))
        lo = _clean_result(S.biz.evaluate(np.array([st.occ_low[ch][i]]), ch, **over)) \
            if not np.isnan(st.occ_low[ch][i]) else None
        hi = _clean_result(S.biz.evaluate(np.array([st.occ_high[ch][i]]), ch, **over)) \
            if not np.isnan(st.occ_high[ch][i]) else None
        info = business.charger_info(S.biz, ch)
        be = S.biz.break_even_occupancy(ch, **over)
        out.append({
            "charger": ch, "available": True, "label": info.get("label", ch), "power_kw": _num(info.get("power_kw")),
            "break_even_chance": _num(S.chance.chance(ch, np.array([occ]), np.array([be]))[0], 3),
            "nearest_same_kind_km": _num(S.nearest_km[ch][i], 2),
            "occupancy": _num(occ, 4), "occupancy_low": _num(st.occ_low[ch][i], 4),
            "occupancy_high": _num(st.occ_high[ch][i], 4),
            "result": res, "result_low": lo, "result_high": hi,
            "break_even_occupancy": _num(be, 4),
            "tipping_points": _tipping_points(ch, occ, st.occ_low[ch][i], st.occ_high[ch][i], over),
            "crash_test": _crash_test(ch, occ, over),
            **price_info,
        })
    return {"cell_id": cell_id, "chargers": out, "business": S.biz_kind, "params": {**S.biz.DEFAULTS, **over_all},
            "energy_prices": "municipal" if municipal else "uniform"}


# ------------------------------------------------------------------ own sites (live model)
def _charger_keys(ch: str) -> set[str]:
    """Business parameters the module accepts for one charger type (the real module has per-type defaults)."""
    per = getattr(S.biz, "CHARGER_DEFAULTS", None)
    return set(per[ch]) if isinstance(per, dict) and ch in per else set(S.biz.DEFAULTS)


def _site_business(s: pd.DataFrame, params: dict, energy_prices: str) -> pd.DataFrame:
    """Business case of every site (rows of s with charger, pred_*, cell_id, lat, lon and own assumptions)."""
    over_all = business.clean_overrides(S.biz, params)
    uniform = float(over_all.pop("energy_price_chf_kwh", S.biz.DEFAULTS["energy_price_chf_kwh"]))
    municipal = _municipal(energy_prices)
    cell = s["cell_id"].map(S.store.index)
    near = gaps.nearest_km(s[["lat", "lon"]], S.store.points)
    cols = ("map_occupancy", "energy_price_chf_kwh", "break_even_occupancy", "break_even_chance", "npv_chf",
            "npv_low", "npv_high", "payback_years", "kwh_per_day", "capex_chf", "nearest_same_kind_km")
    out = pd.DataFrame(np.nan, index=s.index, columns=list(cols))
    out["energy_price_source"] = "uniform"
    out["own"] = [[] for _ in range(len(s))]
    for ch in CHARGER_TYPES:
        m = (s["charger"] == ch).to_numpy()
        if not m.any():
            continue
        g, i = s[m], cell[m]
        known = i.notna().to_numpy()
        ii = i.fillna(0).astype(int).to_numpy()
        if municipal:
            price = np.where(known, S.prices.price[ch][ii], S.prices.median[ch])
            source = np.where(known, np.asarray(energy.SOURCES)[S.prices.source[ch][ii]], "switzerland")
        else:
            price, source = np.full(len(g), uniform), np.full(len(g), "uniform", dtype=object)
        own_names = [k for k in live.OVERRIDES
                     if f"own_{k}" in g and (k == "energy_price_chf_kwh" or k in _charger_keys(ch))]
        own = (g[[f"own_{k}" for k in own_names]].notna().set_axis(own_names, axis=1) if own_names
               else pd.DataFrame(index=g.index))
        if "energy_price_chf_kwh" in own:
            price = np.where(own["energy_price_chf_kwh"], g["own_energy_price_chf_kwh"], price)
            source = np.where(own["energy_price_chf_kwh"], "own", source)
        out.loc[g.index, "energy_price_chf_kwh"] = price
        out.loc[g.index, "energy_price_source"] = source
        out.loc[g.index, "map_occupancy"] = np.where(known, S.store.occ[ch][ii], np.nan)
        out.loc[g.index, "nearest_same_kind_km"] = near[ch][m]
        out.loc[g.index, "own"] = pd.Series([[k for k in own_names if r[k]] for _, r in own.iterrows()]
                                            if own_names else [[] for _ in range(len(g))], index=g.index)
        # equal own investment and selling price -> one vectorised evaluation
        by = [k for k in own_names if k != "energy_price_chf_kwh"]
        groups = (g.groupby([f"own_{k}" for k in by], dropna=False).indices.values() if by
                  else [np.arange(len(g))])
        for pos in groups:
            ix = g.index[pos]
            over = dict(over_all)
            over.update({k: float(g.at[ix[0], f"own_{k}"]) for k in by if pd.notna(g.at[ix[0], f"own_{k}"])})
            occ = g["pred_occupancy"].to_numpy(float)[pos]
            res = S.biz.evaluate(occ, ch, energy_price_chf_kwh=price[pos], **over)
            be = np.broadcast_to(np.asarray(res["break_even_occupancy"], dtype=float), occ.shape)
            out.loc[ix, "break_even_occupancy"] = be
            out.loc[ix, "break_even_chance"] = S.chance.chance(ch, occ, be)
            for key in ("npv_chf", "payback_years", "kwh_per_day", "capex_chf"):
                out.loc[ix, key] = np.broadcast_to(np.asarray(res[key], dtype=float), occ.shape)
            for key, col in (("npv_low", "pred_low"), ("npv_high", "pred_high")):
                band = g[col].to_numpy(float)[pos]
                out.loc[ix, key] = np.asarray(S.biz.evaluate(band, ch, energy_price_chf_kwh=price[pos], **over)["npv_chf"],
                                              dtype=float)
    return out


def _site_record(r: pd.Series) -> dict:
    """One answer row; `input` holds what is needed to send the site again (with other parameters)."""
    inp = {"name": r["name"], "e": _num(r["E"], 1), "n": _num(r["N"], 1), "charger": r["charger"],
           "points": _num(r["station_points"], 0)}
    if "open_24h" in r and isinstance(r["open_24h"], (bool, np.bool_)):
        inp["open_24h"] = bool(r["open_24h"])
    if "accessibility" in r and isinstance(r["accessibility"], str):
        inp["access"] = next((k for k, v in live.ACCESS.items() if v == r["accessibility"]), r["accessibility"])
    for k in live.OVERRIDES:
        if _num(r.get(f"own_{k}")) is not None:
            inp[k] = _num(r[f"own_{k}"])
    return {
        "row": int(r["row"]), "line": int(r["line"]) if _num(r.get("line")) is not None else None, "name": r["name"], "lat": _num(r["lat"], 6), "lon": _num(r["lon"], 6),
        "cell_id": r["cell_id"], "gemeinde": r["gemeinde"], "kanton": r["kanton"], "charger": r["charger"],
        "station_points": _num(r["station_points"], 0),
        **{k: _num(r[k], 4) for k in ("pred_occupancy", "pred_low", "pred_high", "map_occupancy",
                                       "break_even_occupancy", "energy_price_chf_kwh")},
        "break_even_chance": _num(r["break_even_chance"], 3),
        **{k: _num(r[k], 0) for k in ("npv_chf", "npv_low", "npv_high", "kwh_per_day", "capex_chf")},
        "payback_years": _num(r["payback_years"], 1), "nearest_same_kind_km": _num(r["nearest_same_kind_km"], 2),
        "energy_price_source": r["energy_price_source"], "own": list(r["own"]), "input": inp,
    }


@app.post("/api/sites/predict")
def predict_sites(req: SitesRequest):
    """
    Live prediction and business case for the user's own sites (live.py, scripts/live_model.py): the model
    predicts a new point at each exact location; break-even chance and NPV as on the map.
    """
    t0 = time.perf_counter()
    if not S.live.available:
        raise HTTPException(503, {"code": "live_unavailable", "reason": S.live.reason})
    if req.csv is None and not req.sites:
        raise HTTPException(422, {"code": "no_rows"})
    try:
        sites, errors, info = live.read_sites(req.csv, req.sites, req.charger)
    except live.SitesError as e:
        raise HTTPException(422, {"code": e.code, **e.info}) from None
    records: list[dict] = []
    if len(sites):
        pred = S.live.model.predict(sites)
        sites = sites.drop(columns=["station_points"], errors="ignore").join(pred)
        outside = ~sites["in_cells"].astype(bool)
        errors += [{"row": int(r), "code": "outside_cells"} for r in sites.loc[outside, "row"].unique()]
        sites = sites[~outside]
        if len(sites):
            sites = sites.join(_site_business(sites, req.params, req.energy_prices))
            records = [_site_record(r) for _, r in sites.iterrows()]
    errors.sort(key=lambda e: e["row"])
    return {"model_version": S.live.model.model_version, "rows": records, "errors": errors,
            "columns": info["columns"], "input_rows": info["input_rows"],
            "energy_prices": "municipal" if _municipal(req.energy_prices) else "uniform",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}


@app.post("/api/plan")
def plan_sites(req: PlanRequest):
    """
    Joint plan (plan.py): up to n gap cells picked one after the other; each new station takes the measured share
    of the occupancy of the cells within 1 km; for comparison the ranking's top n built together.
    """
    t0 = time.perf_counter()
    r = compute(req.charger, req.params, req.filters, req.energy_prices)
    over = business.clean_overrides(S.biz, req.params)
    over.pop("energy_price_chf_kwh", None)
    price = r["price"]
    kind = plan.kind(req.charger)

    def score(occ: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        res = S.biz.evaluate(occ, req.charger, energy_price_chf_kwh=price[idx], **over)
        be = np.broadcast_to(np.asarray(res["break_even_occupancy"], dtype=float), occ.shape)
        return np.asarray(res["npv_chf"], dtype=float), S.chance.chance(req.charger, occ, be)

    out = plan.plan(req.n, r["visible"].copy(), r["occ"], S.plan_cells, score, plan.LOSS[kind],
                    req.filters.min_chance, req.min_spacing_km)
    c = S.store.cells

    def where(i: int) -> dict:
        return {"cell_id": c["cell_id"].iat[i], "gemeinde": c["gemeinde"].iat[i], "kanton": c["kanton"].iat[i],
                "lat": _num(c["lat"].iat[i], 6), "lon": _num(c["lon"].iat[i], 6), "pop": _num(c["pop"].iat[i], 0)}

    def values(p: dict) -> dict:
        return {k: _num(v, 4 if "occupancy" in k or "chance" in k else 0) for k, v in p.items()
                if k not in ("index", "competes_with")}

    picks = [{"order": k + 1, **where(p["index"]), **values(p), "competes_with": [j + 1 for j in p["competes_with"]]}
             for k, p in enumerate(out["picks"])]
    top = [{"rank": k + 1, **where(p["index"]), **values(p), "competes_with": [j + 1 for j in p["competes_with"]]}
           for k, p in enumerate(out["ranking_top"])]

    def total(rows: list[dict], key: str) -> float | None:
        return _num(sum(r[key] or 0 for r in rows), 0) if rows else None

    return {"charger": req.charger, "n": req.n, "min_chance": req.filters.min_chance,
            "competition": {"kind": kind, "loss": plan.LOSS[kind], "radius_km": plan.RADIUS_KM,
                            "source": plan.SOURCE},
            "min_spacing_km": req.min_spacing_km, "picks": picks, "ranking_top": top,
            "summary": {"planned": len(picks), "npv_alone": total(picks, "npv_alone"), "npv": total(picks, "npv"),
                        "ranking_npv_alone": total(top, "npv_alone"), "ranking_npv": total(top, "npv"),
                        "ranking_close_pairs": sum(len(t["competes_with"]) for t in top) // 2},
            "energy_prices": r["energy_prices"], "model_version": S.store.model_version,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}


# ------------------------------------------------------------------ coverage for municipalities (coverage.py)
class CoverageRequest(BaseModel):
    """EVs without home (and work) charging far from a public AC point, and what it costs to serve them."""
    solution: str = "ac_22"                       # ac_22: AC point in walking distance; dc_50/dc_150: hub
    radius_m: int = coverage.DEFAULT_RADIUS_M     # walking distance, one of coverage.RADII_M
    contribution_share: float = Field(0, ge=0, le=coverage.MAX_CONTRIBUTION)   # public share of the investment
    params: dict[str, float] = Field(default_factory=dict)
    filters: Filters = Field(default_factory=Filters)
    energy_prices: EnergyMode = "municipal"


class CoveragePlanRequest(CoverageRequest):
    n: int = Field(10, ge=1, le=coverage.MAX_PLAN)


def _check_coverage(solution: str | None, radius_m: int) -> None:
    if not S.cov.available:
        raise HTTPException(503, {"code": "coverage_unavailable", "reason": S.cov.reason})
    if solution is not None and solution not in coverage.SOLUTIONS:
        raise HTTPException(422, f"solution must be one of {list(coverage.SOLUTIONS)}")
    if radius_m not in coverage.RADII_M:
        raise HTTPException(422, f"radius_m must be one of {list(coverage.RADII_M)}")


def _funding(ch: str, params: dict, filters: Filters, energy_prices: str, share: float) -> tuple[dict, Any]:
    """
    Business case of a new point of `ch` in every cell (compute()), and a scorer for any occupancy: funding gap,
    stage (coverage.stages), NPV and break-even chance. The funding gap is the smallest one-off contribution with
    which the point pays off with at least the minimum chance of the gap rule: a contribution lowers the
    investment franc for franc, so it is -NPV at the occupancy the point reaches that often
    (gaps.ChanceModel.reachable). A public contribution of up to `share` of the investment closes it or not.
    """
    r = compute(ch, params, filters, energy_prices)
    over = business.clean_overrides(S.biz, params)
    over.pop("energy_price_chf_kwh", None)
    grant0 = float(over.get("grant_chf", S.biz.DEFAULTS.get("grant_chf", 0.0)) or 0.0)
    gross = r["capex"] + grant0          # investment before any grant
    allowed = share * gross
    price = r["price"]

    def score(occ: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        occ = np.asarray(occ, float)
        none = np.isnan(occ)
        res = S.biz.evaluate(np.nan_to_num(occ, nan=0.0), ch, energy_price_chf_kwh=price[idx], **over)
        be = np.broadcast_to(np.asarray(res["break_even_occupancy"], dtype=float), occ.shape)
        chance = np.where(none, np.nan, S.chance.chance(ch, occ, be))
        npv = np.where(none, np.nan, np.asarray(res["npv_chf"], dtype=float))
        reach = S.chance.reachable(ch, occ, filters.min_chance)
        res_q = S.biz.evaluate(np.nan_to_num(reach, nan=0.0), ch, energy_price_chf_kwh=price[idx], **over)
        gap = np.maximum(0.0, -np.broadcast_to(np.asarray(res_q["npv_chf"], dtype=float), occ.shape))
        gap = np.where(np.nan_to_num(chance, nan=-1) >= filters.min_chance - 1e-9, 0.0, gap)
        gap = np.where(none, np.nan, gap)
        return coverage.stages(gap, allowed), gap, npv, chance

    r["stage"], r["gap_chf"], _, _ = score(r["occ"], np.arange(len(r["occ"])))
    r["allowed"] = allowed
    r["capex_gross"] = gross
    return r, score


def _canton_mask(kanton: str | None) -> np.ndarray | None:
    return (S.store.cells["kanton"] == kanton).to_numpy() if kanton else None


@app.post("/api/coverage")
def coverage_evaluate(req: CoverageRequest):
    """
    Per cell: potentially unserved EVs (main number and the upper bound without home charging), EVs a new point
    of the chosen solution would newly serve, its stage, NPV and funding gap; KPIs over the visible cells.
    """
    t0 = time.perf_counter()
    _check_coverage(req.solution, req.radius_m)
    r, _ = _funding(req.solution, req.params, req.filters, req.energy_prices, req.contribution_share)
    cov, kmask = S.cov, _canton_mask(req.filters.kanton)
    unserved = cov.per_cell(cov.weights(coverage.DEFAULT_MEASURE, req.radius_m, kmask))
    upper = cov.per_cell(cov.weights("no_home", req.radius_m, kmask))
    reach = coverage.reach_m(req.solution, req.radius_m)
    gain = cov.gains(coverage.DEFAULT_MEASURE, req.radius_m, reach, cell_mask=kmask)
    vis = r["visible"]
    total, total_up = S.cov_total[coverage.DEFAULT_MEASURE][vis].sum(), S.cov_total["no_home"][vis].sum()
    worth = vis & (gain >= coverage.MIN_UNSERVED) & (r["stage"] >= 0)
    stage_counts = {name: int((worth & (r["stage"] == k)).sum()) for k, name in enumerate(coverage.STAGES)}
    gap_sum = {k: _num(np.nansum(np.where(worth & (r["stage"] == k), r["gap_chf"], 0.0)), 0) for k in (1, 2)}
    kpis = {
        "unserved": _num(unserved[vis].sum(), 0), "unserved_upper": _num(upper[vis].sum(), 0),
        "ev_total": _num(total, 0), "ev_total_upper": _num(total_up, 0),
        "served_share": _num(1 - unserved[vis].sum() / total, 4) if total else None,
        "served_share_upper": _num(1 - upper[vis].sum() / total_up, 4) if total_up else None,
        "cells_lacking": int((vis & (unserved >= coverage.MIN_UNSERVED)).sum()),
        "sites_worth": int(worth.sum()), "stages": stage_counts,
        "contribution_needed": gap_sum[1], "support_needed": gap_sum[2],
    }
    out = {
        "solution": req.solution, "radius_m": req.radius_m, "reach_m": reach,
        "contribution_share": req.contribution_share, "contribution_max_chf": _num(r["allowed"], 0),
        "capex_chf": _num(r["capex_gross"], 0), "min_unserved": coverage.MIN_UNSERVED,
        "energy_prices": r["energy_prices"], "n": len(unserved),
        "unserved": _list(unserved, 1), "unserved_upper": _list(upper, 1), "newly_served": _list(gain, 1),
        "stage": [int(s) for s in r["stage"]], "npv_chf": _list(r["npv"], 0), "funding_gap_chf": _list(r["gap_chf"], 0),
        "break_even_chance": _list(r["chance"], 3), "visible": vis.tolist(), "kpis": kpis,
    }
    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return Response(json.dumps(out, separators=(",", ":")), media_type="application/json")


def _where(i: int) -> dict:
    c = S.store.cells
    return {"cell_id": c["cell_id"].iat[i], "gemeinde": c["gemeinde"].iat[i], "kanton": c["kanton"].iat[i],
            "lat": _num(c["lat"].iat[i], 6), "lon": _num(c["lon"].iat[i], 6), "pop": _num(c["pop"].iat[i], 0)}


@app.post("/api/coverage/plan")
def coverage_plan(req: CoveragePlanRequest):
    """
    Up to n new points of the chosen solution: first those that pay off on their own, then those that need the
    contribution, then those that need ongoing support (coverage.plan); EVs served before and after, and what
    it costs: the contributions paid and the funding gaps of the supported sites.
    """
    t0 = time.perf_counter()
    _check_coverage(req.solution, req.radius_m)
    r, score = _funding(req.solution, req.params, req.filters, req.energy_prices, req.contribution_share)
    kmask = _canton_mask(req.filters.kanton)
    reach = coverage.reach_m(req.solution, req.radius_m)
    kind = plan.kind(req.solution)
    out = coverage.plan(S.cov, req.n, coverage.DEFAULT_MEASURE, req.radius_m, reach, r["visible"], r["occ"], score,
                        plan.LOSS[kind], cell_mask=kmask)
    picks = []
    for k, p in enumerate(out["picks"]):
        gap = p["gap"] if np.isfinite(p["gap"]) else None
        paid = gap if p["stage"] == 1 else 0.0
        picks.append({"order": k + 1, **_where(p["index"]), "stage": coverage.STAGES[p["stage"]],
                      "newly_served": _num(p["newly_served"], 1), "occupancy": _num(p["occupancy"], 4),
                      "npv_chf": _num(p["npv"], 0), "break_even_chance": _num(p["chance"], 3),
                      "funding_gap_chf": _num(gap, 0), "contribution_chf": _num(paid, 0),
                      "competes_with": p.get("competes_with", 0),
                      "cost_per_ev": _num(gap / p["newly_served"], 0) if gap and p["newly_served"] else None})
    before, after, total = out["unserved_before"], out["unserved_after"], out["ev_total"]
    summary = {
        "planned": len(picks), "newly_served": _num(before - after, 0),
        "unserved_before": _num(before, 0), "unserved_after": _num(after, 0), "ev_total": _num(total, 0),
        "served_share_before": _num(1 - before / total, 4) if total else None,
        "served_share_after": _num(1 - after / total, 4) if total else None,
        "contribution_total": _num(sum(p["contribution_chf"] or 0 for p in picks), 0),
        "support_total": _num(sum(p["funding_gap_chf"] or 0 for p in picks if p["stage"] == "support"), 0),
        "npv_total": _num(sum(p["npv_chf"] or 0 for p in picks), 0),
        "stages": {name: sum(p["stage"] == name for p in picks) for name in coverage.STAGES},
    }
    return {"solution": req.solution, "radius_m": req.radius_m, "reach_m": reach,
            "contribution_share": req.contribution_share, "contribution_max_chf": _num(r["allowed"], 0),
            "competition": {"kind": kind, "loss": plan.LOSS[kind], "radius_km": plan.RADIUS_KM},
            "picks": picks, "summary": summary, "energy_prices": r["energy_prices"],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}


@app.post("/api/cells/{cell_id}/coverage")
def cell_coverage(cell_id: str, req: CoverageRequest = Body(default_factory=CoverageRequest)):
    """One cell: potentially unserved EVs, and an AC point next to a DC 50 or DC 150 hub, side by side."""
    _check_coverage(None, req.radius_m)
    i = S.store.index.get(cell_id)
    if i is None:
        raise HTTPException(404, f"cell {cell_id} not found")
    cov = S.cov
    w_main = cov.weights(coverage.DEFAULT_MEASURE, req.radius_m)
    w_up = cov.weights("no_home", req.radius_m)
    cell_main, cell_up = cov.per_cell(w_main)[i], cov.per_cell(w_up)[i]
    rows = []
    for ch in coverage.SOLUTIONS:
        reach = coverage.reach_m(ch, req.radius_m)
        r, score = _funding(ch, req.params, Filters(min_chance=req.filters.min_chance), req.energy_prices,
                            req.contribution_share)
        g_main, g_up = (v[0] for v in cov.ball_sums(np.array([i]), reach, [w_main, w_up]))
        occ, stage, npv, chance = r["occ"][i], int(r["stage"][i]), r["npv"][i], r["chance"][i]
        gap = float(r["gap_chf"][i]) if np.isfinite(r["gap_chf"][i]) else None
        paid = gap if stage == 1 else 0.0
        rows.append({"solution": ch, "reach_m": reach, "available": bool(np.isfinite(occ)),
                     "newly_served": _num(g_main, 1), "newly_served_upper": _num(g_up, 1),
                     "occupancy": _num(occ, 4), "npv_chf": _num(npv, 0), "break_even_chance": _num(chance, 3),
                     "stage": coverage.STAGES[stage] if stage >= 0 else None, "funding_gap_chf": _num(gap, 0),
                     "contribution_chf": _num(paid, 0), "contribution_max_chf": _num(r["allowed"], 0),
                     "capex_chf": _num(r["capex_gross"], 0),
                     "cost_per_ev": _num(gap / g_main, 0) if gap and g_main >= coverage.MIN_GAIN else None})
    return {"cell_id": cell_id, **_where(i), "radius_m": req.radius_m,
            "unserved": _num(cell_main, 1), "unserved_upper": _num(cell_up, 1),
            "ev_total": _num(S.cov_total[coverage.DEFAULT_MEASURE][i], 1), "ev_total_upper": _num(S.cov_total["no_home"][i], 1),
            "contribution_share": req.contribution_share, "solutions": rows}


RANK_COLUMNS = ["rank", "cell_id", "gemeinde", "kanton", "pop", "ev_bev", "cp_total", "cp_total_3x3",
                "dist_nearest_dc_km", "nearest_same_kind_km", "pred_occupancy", "npv_chf", "break_even_occupancy",
                "break_even_chance", "gap", "lat", "lon", "energy_price_chf_kwh"]
RANK_SORTS = {"npv": ["npv_chf"], "gap": ["gap", "npv_chf"], "chance": ["break_even_chance", "npv_chf"]}


@app.get("/api/ranking")
def ranking(request: Request, charger: str = "ac_22", sort: str = "npv", kanton: str | None = None,
            min_chance: float = DEFAULT_MIN_CHANCE,
            gap_only: bool = False, limit: int = 200, format: str = "json", energy_prices: str = "municipal"):
    if sort not in RANK_SORTS:
        raise HTTPException(422, f"sort must be one of {list(RANK_SORTS)}")
    if not 0 <= min_chance <= 1:
        raise HTTPException(422, "min_chance must be 0–1")
    if energy_prices not in ("municipal", "uniform"):
        raise HTTPException(422, "energy_prices must be 'municipal' or 'uniform'")
    params = {k: float(v) for k, v in request.query_params.items() if k in S.biz.DEFAULTS}
    r = compute(charger, params, Filters(kanton=kanton or None, min_chance=min_chance), energy_prices)
    c = S.store.cells
    df = c[["cell_id", "gemeinde", "kanton", "pop", "ev_bev", "cp_total", "cp_total_3x3", "dist_nearest_dc_km",
            "lat", "lon"]].copy()
    df["pred_occupancy"] = np.round(r["occ"], 4)
    df["npv_chf"] = np.round(r["npv"], 0)
    df["break_even_occupancy"] = np.round(r["be"], 4)
    df["break_even_chance"] = np.round(r["chance"], 3)
    df["nearest_same_kind_km"] = np.round(r["dist"], 2)
    df["gap"] = r["gap"]
    df["energy_price_chf_kwh"] = np.round(r["price"], 4)
    df = df[r["visible"] & np.isfinite(r["npv"])]
    if gap_only:
        df = df[df["gap"]]
    df = df.sort_values(RANK_SORTS[sort], ascending=False).head(max(1, min(limit, 50_000)))
    df.insert(0, "rank", range(1, len(df) + 1))
    df = df[RANK_COLUMNS]
    if format == "csv":
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        name = f"ev_gap_ranking_{charger}{'_' + kanton if kanton else ''}.csv"
        return Response(buf.getvalue(), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{name}"'})
    return JSONResponse({"charger": charger, "sort": sort, "count": len(df), "is_mock": S.store.is_mock,
                         "rows": json.loads(df.to_json(orient="records"))})


@app.get("/api/sources")
def get_sources():
    return sources.load()


# ------------------------------------------------------------------ static frontend (production)
_front = frontend_dir()
if _front.exists() and (_front / "index.html").exists():
    app.mount("/", StaticFiles(directory=_front, html=True), name="frontend")
    log.info("serving frontend from %s", _front)
