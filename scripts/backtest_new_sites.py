#!/usr/bin/env python3
"""
Backtest: did new charging sites do better where the model, applied as of their opening, expected more?

The cross-validation (scripts/model_v2.py) asks how well the model ranks today's sites it did not see. Here the
question is the one of an operator: a site opened in month t0; would the app have told them in t0?

Test units  sites opened 2023-01 – 2025-09 (scripts/ramp_up.new_sites: month-exact, no bulk joins; the kind
            reports within a month of the opening), per kind (AC, DC). Charger type for the prediction: AC 22 kW,
            DC by the site's highest power (< 100 kW dc_50, < 300 kW dc_150, else dc_350).
Model       the model of the app (predict_v2.fit_models, FEATURES, weights), trained again WITHOUT the charging
            points of the test units and of every other point at the same place (points.parquet site_id).
Features    as of the opening for the competition: today's charging points minus those of sites opened in t0 or
            later (the test site included), in the radius counts, the distance to the nearest DC point and the
            cell and 3×3 counts. Residents, cars, traffic, roads, jobs and POIs are today's (they change slowly).
Actual      first-year occupancy: months 1–12 after the opening (clean months, occupancy_growth.clean_months, at
            least MIN_HOURS known hours), relative to the network of the same kind in the same months
            (as in scripts/ramp_up.py), so openings in different years compare.
Baseline    neighbour rule as of the opening: occupancy of the same-kind points within 1 km in the 12 months
            before, relative to the network (sites opened before t0 only).
Decision    chance on break-even as in the app (app/backend/gaps.py, default business case, uniform energy
            price): would the site have been a gap at the minimum chance of 60 %? On track = first-year
            occupancy, at today's network level and divided by the measured ramp-up of year 1, at least the
            break-even occupancy.

Reads   data/points/points.parquet, data/app/live/ (cells, hectares, POIs, roads, jobs), data/lv95/charging_points.csv,
        data/bfe_locations/, data/bfe_history/, data/model/v2_band_oof.parquet
Writes  data/model/backtest_new_sites.csv           one row per test unit
        data/model/backtest_new_sites_summary.csv   metrics per kind

Run:   python3 -I scripts/backtest_new_sites.py
Needs pandas, numpy, scipy, scikit-learn (the version of the live model), joblib, pyarrow.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

_HERE = Path(__file__).resolve().parent
ROOT = (_HERE.parent if _HERE.name == "scripts" else _HERE) / "data"
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "app" / "backend"))

import business_case as bc  # noqa: E402
from charging_data import charging_points  # noqa: E402
from gaps import load_chance  # noqa: E402
from live_model import LiveModel, cell_ids  # noqa: E402
from model_v2 import prepare  # noqa: E402
from occupancy_growth import clean_months  # noqa: E402
from predict_v2 import fit_models  # noqa: E402
from ramp_up import charger_kind, unit_months  # noqa: E402

HISTORY = ROOT / "bfe_history"
LOCATIONS = ROOT / "bfe_locations"
OUT = ROOT / "model"

TEST_FROM, TEST_TO = "2023-01", "2025-09"
MIN_HOURS = 1000.0          # known hours in the first year
NB_KM = 1.0
MIN_CHANCE = 0.6
TARGET_MONTHS = ("2025-11", "2026-10")   # the months of the training target (occupied_share_12m)


def month_ordinal(dates: pd.Series) -> pd.Series:
    """Month of each date as a period ordinal (same index)."""
    return pd.Series(pd.PeriodIndex(dates.dt.strftime("%Y-%m"), freq="M").asi8, index=dates.index)


def dc_charger(max_kw: float) -> str:
    if not np.isfinite(max_kw) or max_kw < 100:
        return "dc_50"
    return "dc_150" if max_kw < 300 else "dc_350"


def test_units(pm: pd.DataFrame, evse: pd.DataFrame, sites: pd.DataFrame, good: set[str]) -> pd.DataFrame:
    """site_id, kind, open, E, N, charger, rel1 (first-year occupancy relative to the network), y1, hours."""
    u = unit_months(pm, evse, sites, good)
    u = u[u["age"].between(1, 12)]
    opened = sites[["site_id", "first_seen"]].assign(open=sites["first_seen"].dt.strftime("%Y-%m"))
    g = u.groupby(["site_id", "kind"])[["hours_occupied", "hours_known", "expected"]].sum().reset_index()
    g = g[g["hours_known"] >= MIN_HOURS].merge(opened[["site_id", "open"]], on="site_id")
    g = g[g["open"].between(TEST_FROM, TEST_TO)]
    g["rel1"] = g["hours_occupied"] / g["expected"]
    g["y1"] = g["hours_occupied"] / g["hours_known"]
    ev = evse.drop_duplicates("evse_id")
    kw = ev[ev["dc"].astype(bool)].groupby("site_id")["max_power_kw"].max()
    g["charger"] = np.where(g["kind"] == "AC", "ac_22", g["site_id"].map(kw).astype(float).map(dc_charger))
    g = g.merge(sites[["site_id", "E", "N"]], on="site_id")
    return g.rename(columns={"hours_known": "hours"}).drop(columns=["hours_occupied", "expected"])


def training_points(points: pd.DataFrame, test_sites: set[str], evse: pd.DataFrame) -> pd.DataFrame:
    """Training rows of the app's model without the test sites and the points at the same place."""
    p, _ = prepare(points)
    site_of = evse.drop_duplicates("evse_id").set_index("evse_id")["site_id"]
    hit = p["evse_id"].map(site_of).isin(test_sites)
    return p[~p["site_id"].isin(set(p.loc[hit, "site_id"]))]


def opening_month(cp: pd.DataFrame, evse: pd.DataFrame, sites: pd.DataFrame) -> np.ndarray:
    """Opening month (period ordinal) of the site of each of today's charging points; very early if unknown."""
    site_of = evse.drop_duplicates("evse_id").set_index("evse_id")["site_id"]
    first = month_ordinal(sites.set_index("site_id")["first_seen"])
    return cp["evse_id"].map(site_of).map(first).fillna(np.iinfo(np.int64).min).astype(np.int64).to_numpy()


def as_of(live: LiveModel, models: dict, cp: pd.DataFrame, opened: np.ndarray, t0: str) -> LiveModel:
    """The live model with the charging points of t0: today's minus those of sites opened in t0 or later."""
    gone = opened >= pd.Period(t0, freq="M").ordinal
    if not gone.any():
        return LiveModel(models, {}, live.meta, live.cells, cp[["E", "N", "dc"]], live.hectares, live.pois,
                         live.roads, live.jobs)
    rm = cp[gone].assign(cell_id=cell_ids(cp.loc[gone, "E"], cp.loc[gone, "N"]), dc_points=cp.loc[gone, "dc"].astype(int))
    per_cell = rm.groupby("cell_id").agg(total=("dc_points", "size"), dc=("dc_points", "sum"))
    cells = live.cells.copy()
    en = cells["cell_id"].str.split("_", expand=True).astype(np.int64)
    rm_en = per_cell.index.to_series().str.split("_", expand=True).astype(np.int64)
    per_en = per_cell.set_axis(pd.MultiIndex.from_arrays([rm_en[0], rm_en[1]]))

    def at(de: int, dn: int) -> np.ndarray:
        return per_en.reindex(pd.MultiIndex.from_arrays([en[0] + de, en[1] + dn])).fillna(0).to_numpy(float)

    own = at(0, 0)
    ring = sum(at(de, dn) for de in (-1, 0, 1) for dn in (-1, 0, 1))
    for col, values in (("cp_total", own[:, 0]), ("cp_dc", own[:, 1]),
                        ("cp_total_3x3", ring[:, 0]), ("cp_dc_3x3", ring[:, 1])):
        cells[col] = (cells[col].astype(float) - values).clip(lower=0).astype(cells[col].dtype)
    return LiveModel(models, {}, live.meta, cells, cp.loc[~gone, ["E", "N", "dc"]].reset_index(drop=True),
                     live.hectares, live.pois, live.roads, live.jobs)


def neighbour_rule(units: pd.DataFrame, pm: pd.DataFrame, evse: pd.DataFrame, sites: pd.DataFrame,
                   good: set[str]) -> pd.Series:
    """Occupancy of the same-kind points within NB_KM in the 12 months before the opening, relative to the
    network; NaN without such points."""
    ev = evse.drop_duplicates("evse_id").assign(kind=charger_kind)[["evse_id", "site_id", "kind", "E", "N"]]
    p = pm[(pm["hours_known"] > 0) & pm["month"].isin(good)].merge(ev, on="evse_id")
    nat = p.groupby(["month", "kind"])[["hours_occupied", "hours_known"]].sum()
    p = p.join((nat["hours_occupied"] / nat["hours_known"]).rename("network"), on=["month", "kind"])
    p["expected"] = p["hours_known"] * p["network"]
    p["t"] = pd.PeriodIndex(p["month"], freq="M").asi8
    opened = month_ordinal(sites.set_index("site_id")["first_seen"])
    p["site_open"] = p["site_id"].map(opened)
    out = pd.Series(np.nan, index=units.index)
    for (t0, kind), g in units.groupby(["open", "kind"]):
        t = pd.Period(t0, freq="M").ordinal
        q = p[(p["kind"] == kind) & p["t"].between(t - 12, t - 1) & (p["site_open"] < t)]
        per = q.groupby("evse_id").agg(E=("E", "first"), N=("N", "first"), occ=("hours_occupied", "sum"),
                                       exp=("expected", "sum"), known=("hours_known", "sum"),
                                       site_id=("site_id", "first"))
        if per.empty:
            continue
        tree = cKDTree(per[["E", "N"]].to_numpy(float))
        hits = tree.query_ball_point(g[["E", "N"]].to_numpy(float), NB_KM * 1000)
        occ, exp, known = per["occ"].to_numpy(), per["exp"].to_numpy(), per["known"].to_numpy()
        sid = per["site_id"].to_numpy()
        for i, h in zip(g.index, hits):
            h = [j for j in h if sid[j] != units.at[i, "site_id"]]
            if h and known[h].sum() >= 500:
                out[i] = occ[h].sum() / exp[h].sum()
    return out


def target_network(pm: pd.DataFrame, evse: pd.DataFrame) -> dict[str, float]:
    """Network occupancy per kind in the months of the training target."""
    ev = evse.drop_duplicates("evse_id").assign(kind=charger_kind)[["evse_id", "kind"]]
    p = pm[pm["month"].between(*TARGET_MONTHS) & (pm["hours_known"] > 0)].merge(ev, on="evse_id")
    s = p.groupby("kind")[["hours_occupied", "hours_known"]].sum()
    return (s["hours_occupied"] / s["hours_known"]).to_dict()


def metrics(u: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, g in [("AC", u[u["kind"] == "AC"]), ("DC", u[u["kind"] == "DC"]),
                    ("DC 150+", u[u["charger"].isin(["dc_150", "dc_350"])])]:
        if len(g) < 10:
            continue
        top = g["pred_occupancy"] >= g["pred_occupancy"].quantile(0.8)
        nb = g.dropna(subset=["nb_rel"])
        gap = g["chance"] >= MIN_CHANCE
        rows.append({
            "kind": name, "units": len(g),
            "spearman_model": g["pred_occupancy"].corr(g["rel1"], method="spearman"),
            "lift_top20": g.loc[top, "rel1"].mean() / g["rel1"].mean(),
            "units_with_neighbours": len(nb),
            "spearman_model_same_units": nb["pred_occupancy"].corr(nb["rel1"], method="spearman"),
            "spearman_neighbour_rule": nb["nb_rel"].corr(nb["rel1"], method="spearman"),
            "on_track_all": g["on_track"].mean(),
            "gap_units": int(gap.sum()),
            "on_track_gap": g.loc[gap, "on_track"].mean() if gap.any() else np.nan,
            "on_track_no_gap": g.loc[~gap, "on_track"].mean() if (~gap).any() else np.nan,
            "found": (g["on_track"] & gap).sum() / max(g["on_track"].sum(), 1),
        })
    return pd.DataFrame(rows)


def main() -> None:
    t_start = time.time()
    for f, script in ((ROOT / "points" / "points.parquet", "build_points.py"),
                      (LOCATIONS / "sites.parquet", "bfe_locations.py"),
                      (HISTORY / "point_month.parquet", "bfe_status_history.py"),
                      (ROOT / "app" / "live" / "model.json", "export_app_data.py")):
        if not f.exists():
            sys.exit(f"missing {f}; run scripts/{script} first")
    good = clean_months(pd.read_csv(HISTORY / "months.csv"))
    pm = pd.read_parquet(HISTORY / "point_month.parquet", columns=["month", "evse_id", "hours_occupied", "hours_known"])
    evse = pd.read_parquet(LOCATIONS / "evse_locations.parquet")
    sites = pd.read_parquet(LOCATIONS / "sites.parquet")

    units = test_units(pm, evse, sites, good)
    print(f"test units {len(units):,}: {units.groupby('charger').size().to_dict()}")

    p = training_points(pd.read_parquet(ROOT / "points" / "points.parquet"), set(units["site_id"]), evse)
    models = fit_models(p)
    print(f"training points without the test sites {len(p):,}")

    live = LiveModel.load(ROOT / "app" / "live")
    cp = charging_points()[["evse_id", "E", "N", "dc"]].reset_index(drop=True)
    check = cp.assign(cell_id=cell_ids(cp["E"], cp["N"])).groupby("cell_id").size()
    same = live.cells.set_index("cell_id")["cp_total"].reindex(check.index).fillna(0).eq(check).mean()
    print(f"today's points {len(cp):,} (bundle {len(live.cp):,}); cells with the same count {same:.1%}")
    opened = opening_month(cp, evse, sites)

    preds = []
    for t0, g in units.groupby("open"):
        m = as_of(live, models, cp, opened, t0)
        preds.append(m.predict(g[["E", "N", "charger"]])[["pred_occupancy"]])
    units = units.join(pd.concat(preds))
    units["nb_rel"] = neighbour_rule(units, pm, evse, sites, good)

    level = target_network(pm, evse)
    chance = load_chance(ROOT)
    units["break_even"] = [bc.break_even_occupancy(c) for c in units["charger"]]
    ramp = units["charger"].map(lambda c: float(bc.DEFAULTS[c]["ramp_up_year1"]))
    units["y1_today"] = units["rel1"] * units["kind"].map(level)
    units["on_track"] = units["y1_today"] / ramp >= units["break_even"]
    units["chance"] = np.nan
    for c, g in units.groupby("charger"):
        units.loc[g.index, "chance"] = chance.chance(c, g["pred_occupancy"].to_numpy(), g["break_even"].to_numpy())
    units = units.dropna(subset=["pred_occupancy"])

    OUT.mkdir(parents=True, exist_ok=True)
    units.to_csv(OUT / "backtest_new_sites.csv", index=False)
    summary = metrics(units)
    summary.to_csv(OUT / "backtest_new_sites_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print("\nfirst-year occupancy relative to the network by fifth of the prediction:")
    for kind, g in units.groupby("kind"):
        q = pd.qcut(g["pred_occupancy"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
        print(kind, g.groupby(q, observed=True)["rel1"].agg(["mean", "median", "size"]).round(2).T.to_string())
    print(f"\nruntime {time.time() - t_start:.0f} s | {(OUT / 'backtest_new_sites_summary.csv').relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()
