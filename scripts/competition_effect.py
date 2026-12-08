#!/usr/bin/env python3
"""
What does a new charging site take away from the existing sites nearby? Measured from the SFOE status archive
2022–2026 (scripts/bfe_status_history.py) and the historical locations (scripts/bfe_locations.py).

The model (scripts/predict_v2.py) cannot say this: it learned from where chargers stand today, and more chargers
stand where more people charge. Here the question is asked over time, before and after an opening.

Units     an existing site (charging points within 25 m) and charger kind (AC or DC), measured in the 12 months
          before and the 12 months after an event month (the event month itself is left out). Relative
          occupancy as in scripts/ramp_up.py: occupied hours / hours expected at the network occupancy of the
          same kind and month (removes season and network trend). Only months with normal ~15-min snapshots
          (occupancy_growth.clean_months); at least MIN_HOURS known hours in each window.
Events    a new site of the same kind (ramp_up.new_sites: opened in the archive, month exact, no bulk joins;
          the kind present at the opening) within a distance band of the unit. The unit must have data at
          least 12 months before the event and no other event within MAX_KM in the 12 months before.
Treated   units with their first event within a band (0–1 km, 1–3 km; 0–0.5 km as a detail).
Control   units of the same kind without any new site of that kind within MAX_KM in the 25 months around the
          same event month (difference in differences, one comparison per event month). Check "later_controls":
          only control units that do get a new site nearby 13–36 months later (more similar places).
Effect    exp(mean log(after / before) of the treated − mean log(after / before) of the controls of the same
          month) − 1; 10–90 % range over BOOTSTRAP samples of the treated units. A value of −0.10 means: an
          existing site of that kind loses about 10 % of its occupancy when a new site opens in the band.
Placebo   the same comparison 13 months before the opening (check "placebo"): no new site yet, so a real effect
          shows about zero here. Where it does not, the places of new sites were already on another trend.

Result (6.12.2026): DC within 1 km −20 % (10–90 %: −26 to −9 %; later controls −23 %; placebo −5 % and 0 %),
DC 1–3 km not different from its placebo. AC within 1 km −7 % (later controls −15 %), but the placebo is +9 %:
new AC sites open where occupancy was rising, so the AC value is uncertain. app/backend/plan.py uses the main
estimates within 1 km.

Reads   data/bfe_history/point_month.parquet, months.csv
        data/bfe_locations/evse_locations.parquet, sites.parquet
Writes  data/model/competition_effect.csv     one row per check, kind and distance band

Run:   python3 -I scripts/competition_effect.py
Needs pandas, numpy, scipy, pyarrow.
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

from occupancy_growth import clean_months  # noqa: E402
from ramp_up import charger_kind, new_sites  # noqa: E402

HISTORY = ROOT / "bfe_history"
LOCATIONS = ROOT / "bfe_locations"
OUT = ROOT / "model" / "competition_effect.csv"

WINDOW = 12            # months before and after the event
MIN_HOURS = 500.0      # known hours a unit needs in each window
MAX_KM = 3.0           # an event farther away does not count; controls have none within this distance
BANDS = [(0.0, 1.0), (1.0, 3.0), (0.0, 0.5)]
BOOTSTRAP = 300
MAX_KIND_DELAY = 1     # months after the site opening in which the kind must report


def months_between(a: pd.Series | np.ndarray, b: pd.Series | np.ndarray) -> np.ndarray:
    """b − a in months for YYYY-MM strings."""
    return pd.PeriodIndex(np.asarray(b), freq="M").asi8 - pd.PeriodIndex(np.asarray(a), freq="M").asi8


def unit_month(pm: pd.DataFrame, evse: pd.DataFrame, good: set[str]) -> pd.DataFrame:
    """Occupied and expected hours per site, kind and clean month (expected = known hours × network occupancy)."""
    ev = evse.drop_duplicates("evse_id").assign(kind=charger_kind)
    p = pm[(pm["hours_known"] > 0) & pm["month"].isin(good)].merge(ev[["evse_id", "site_id", "kind"]], on="evse_id")
    nat = p.groupby(["month", "kind"])[["hours_occupied", "hours_known"]].sum()
    p = p.join((nat["hours_occupied"] / nat["hours_known"]).rename("network"), on=["month", "kind"])
    p["expected"] = p["hours_known"] * p["network"]
    return p.groupby(["site_id", "kind", "month"])[["hours_occupied", "hours_known", "expected"]].sum().reset_index()


def events(sites: pd.DataFrame, evse: pd.DataFrame, pm: pd.DataFrame) -> pd.DataFrame:
    """
    New sites per kind with their opening month and location: site_id, kind, open, E, N, points.
    A kind counts only if it reports within MAX_KIND_DELAY months of the opening (as in scripts/ramp_up.py),
    so an AC site that adds DC years later is not a DC opening.
    """
    ns = new_sites(sites)
    ev = evse.drop_duplicates("evse_id").assign(kind=charger_kind)
    seen = pm[pm["hours_known"] > 0].merge(ev[["evse_id", "site_id", "kind"]], on="evse_id")
    first = seen.groupby(["site_id", "kind"])["month"].min().rename("first").reset_index()
    per = ev.groupby(["site_id", "kind"]).size().rename("points").reset_index()
    out = per.merge(first, on=["site_id", "kind"]).merge(ns, on="site_id")
    out = out[months_between(out["open"], out["first"]) <= MAX_KIND_DELAY]
    out = out.merge(sites[["site_id", "E", "N"]], on="site_id")
    return out[["site_id", "kind", "open", "E", "N", "points"]].reset_index(drop=True)


def windows(um: pd.DataFrame, unit_ids: pd.DataFrame, t0: str) -> pd.DataFrame:
    """log(after / before) of the relative occupancy around month t0 for the given units (site_id, kind)."""
    m = um.merge(unit_ids, on=["site_id", "kind"])
    rel = months_between(np.full(len(m), t0), m["month"].to_numpy())
    m = m.assign(side=np.where((rel >= -WINDOW) & (rel <= -1), "before",
                               np.where((rel >= 1) & (rel <= WINDOW), "after", "")))
    m = m[m["side"] != ""]
    g = m.groupby(["site_id", "kind", "side"])[["hours_occupied", "hours_known", "expected"]].sum().unstack("side")
    if g.empty or "before" not in g["hours_known"] or "after" not in g["hours_known"]:
        return pd.DataFrame(columns=["site_id", "kind", "log_ratio"])
    ok = (g["hours_known"]["before"] >= MIN_HOURS) & (g["hours_known"]["after"] >= MIN_HOURS)
    ok &= (g["hours_occupied"]["before"] > 0) & (g["hours_occupied"]["after"] > 0)
    g = g[ok]
    level = g["hours_occupied"] / g["expected"]
    return pd.DataFrame({"log_ratio": np.log(level["after"] / level["before"])}).reset_index()


def study(um: pd.DataFrame, ev: pd.DataFrame, sites: pd.DataFrame, kind: str,
          shift: int = 0, controls: str = "never") -> pd.DataFrame:
    """
    Per treated unit: distance to the new site, event month, log ratio and the mean log ratio of its controls.
    shift   compare around (event month − shift) instead of the event month: a placebo test with shift > WINDOW
            (no opening yet in either window, so the result should be about zero).
    controls  "never": units without a new site of the kind within MAX_KM in the 25 months around the month;
              "later": the same, but only units that do get one later (13–36 months after; similar places).
    """
    units = um[um["kind"] == kind].groupby("site_id")["month"].min().rename("first").reset_index()
    units = units.merge(sites[["site_id", "E", "N"]], on="site_id")
    e = ev[ev["kind"] == kind].reset_index(drop=True)
    if e.empty or units.empty:
        return pd.DataFrame()
    tree = cKDTree(e[["E", "N"]].to_numpy(float))
    hits = tree.query_ball_point(units[["E", "N"]].to_numpy(float), MAX_KM * 1000)
    # every (unit, new site) pair within MAX_KM, without the unit's own site
    pairs = pd.DataFrame([(u, j) for u, hs in enumerate(hits) for j in hs], columns=["u", "e"])
    pairs = pairs.assign(site_id=units["site_id"].to_numpy()[pairs["u"]], open=e["open"].to_numpy()[pairs["e"]],
                         new_site=e["site_id"].to_numpy()[pairs["e"]])
    pairs = pairs[pairs["site_id"] != pairs["new_site"]]
    d = np.hypot(units["E"].to_numpy()[pairs["u"]] - e["E"].to_numpy()[pairs["e"]],
                 units["N"].to_numpy()[pairs["u"]] - e["N"].to_numpy()[pairs["e"]]) / 1000
    pairs = pairs.assign(km=d).sort_values(["site_id", "open", "km"])
    pairs["t"] = pd.PeriodIndex(pairs["open"], freq="M").asi8
    unit_first = pd.PeriodIndex(units["first"], freq="M").asi8
    # new sites near each unit per month, cumulated, to count them in any range of months without a loop
    t_min = int(min(unit_first.min(), pairs["t"].min())) - 3 * WINDOW
    t_max = int(max(unit_first.max(), pairs["t"].max())) + 3 * WINDOW
    counts = np.zeros((len(units), t_max - t_min + 2), dtype=np.int32)
    np.add.at(counts, (pairs["u"].to_numpy(), pairs["t"].to_numpy() - t_min + 1), 1)
    cum = counts.cumsum(axis=1)

    def near(a: int, b: int) -> np.ndarray:
        """Number of new sites near each unit in the months a..b."""
        a, b = max(a, t_min), min(b, t_max)
        return cum[:, b - t_min + 1] - cum[:, a - t_min] if a <= b else np.zeros(len(units), dtype=np.int32)

    # first new site per unit; the unit has data WINDOW months before the compared month
    first = pairs.groupby("site_id").head(1).copy()
    first["t0"] = first["t"] - shift
    first = first[first["t0"] - unit_first[first["u"].to_numpy()] >= WINDOW]
    rows = []
    for t0, grp in first.groupby("t0"):
        t0 = int(t0)
        month = str(pd.Period(ordinal=t0, freq="M"))
        tr = windows(um, grp[["site_id"]].assign(kind=kind), month).merge(grp[["site_id", "km", "new_site"]],
                                                                          on="site_id")
        if tr.empty:
            continue
        quiet = (t0 - unit_first >= WINDOW) & (near(t0 - WINDOW, t0 + max(WINDOW, shift)) == 0)
        if controls == "later":
            quiet &= near(t0 + max(WINDOW, shift) + 1, t0 + 3 * WINDOW) > 0
        ok = units["site_id"].to_numpy()[quiet]
        co = windows(um, pd.DataFrame({"site_id": ok, "kind": kind}), month)
        if len(co) < 20:
            continue
        rows.append(tr.assign(open=month, control=co["log_ratio"].mean(), n_control=len(co)))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def summarise(res: dict[str, pd.DataFrame], seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for kind, r in res.items():
        if r.empty:
            continue
        r = r.assign(did=r["log_ratio"] - r["control"])
        for lo, hi in BANDS:
            g = r[(r["km"] >= lo) & (r["km"] < hi)]
            if len(g) < 10:
                continue
            boot = [g["did"].to_numpy()[rng.integers(0, len(g), len(g))].mean() for _ in range(BOOTSTRAP)]
            rows.append({"kind": kind, "km_from": lo, "km_to": hi, "effect": float(np.expm1(g["did"].mean())),
                         "low": float(np.expm1(np.quantile(boot, 0.1))), "high": float(np.expm1(np.quantile(boot, 0.9))),
                         "treated_change": float(np.expm1(g["log_ratio"].mean())),
                         "control_change": float(np.expm1(g["control"].mean())),
                         "n_units": int(len(g)), "n_events": int(g["new_site"].nunique()),
                         "median_controls": int(g["n_control"].median())})
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    needed = {HISTORY / "point_month.parquet": "bfe_status_history.py",
              LOCATIONS / "sites.parquet": "bfe_locations.py"}
    for f, script in needed.items():
        if not f.exists():
            sys.exit(f"missing {f}; run scripts/{script} first")
    good = clean_months(pd.read_csv(HISTORY / "months.csv"))
    pm = pd.read_parquet(HISTORY / "point_month.parquet", columns=["month", "evse_id", "hours_occupied", "hours_known"])
    evse = pd.read_parquet(LOCATIONS / "evse_locations.parquet", columns=["evse_id", "site_id", "dc"])
    sites = pd.read_parquet(LOCATIONS / "sites.parquet")

    um = unit_month(pm, evse, good)
    ev = events(sites, evse, pm)
    checks = {"main": {}, "later_controls": {"controls": "later"}, "placebo": {"shift": WINDOW + 1}}
    out = pd.concat([summarise({k: study(um, ev, sites, k, **kw) for k in ("DC", "AC")}).assign(check=name)
                     for name, kw in checks.items()], ignore_index=True)
    out = out[["check"] + [c for c in out.columns if c != "check"]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"clean months {len(good)} | new sites: {ev.groupby('kind')['site_id'].nunique().to_dict()} "
          f"| median points of a new site: {ev.groupby('kind')['points'].median().to_dict()}")
    print(out.round(3).to_string(index=False))
    print(f"\nruntime {time.time() - t0:.0f} s | {OUT.relative_to(ROOT.parent)}")

if __name__ == "__main__":
    main()
