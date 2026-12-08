#!/usr/bin/env python3
"""
Growth of charging-point occupancy over time, for the 10-year business case (scripts/business_case.py).

Two measures from the SFOE status archive 2022–2026 (scripts/bfe_status_history.py):
  matched    the same charging point (same EvseID) in the same calendar month one year later, pooled over
             all such pairs (occupied / known hours) and averaged over the start months (geometric mean).
             No seasonality, no ID changes. Shows how existing points gain; includes their ramp-up.
  national   pooled occupancy of all points per month, log-linear trend with month-of-year dummies.
             New stations (low occupancy, more competition) are included, so this is the growth of the
             average point in the network: the cautious value for a new point over its lifetime.
Only months with the normal ~15-minute snapshots and without the restart break after the archive gap
(Oct–Dec 2025: a quarter of the points suddenly out of service) are used; coarser snapshots
(Feb–Jul 2026, 20–53 min) inflate the occupancy of short DC sessions. The first two archive months are
left out as well. AC/DC from the historical locations (scripts/bfe_locations.py).

Reads   data/bfe_history/point_month.parquet, months.csv
        data/bfe_locations/evse_locations.parquet   charger type of historical EvseIDs
Writes  data/model/occupancy_growth.csv             one row per measure and charger kind

Run:   python3 scripts/occupancy_growth.py
Needs pandas, numpy, pyarrow.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
ROOT = (_HERE.parent if _HERE.name == "scripts" else _HERE) / "data"
HISTORY = ROOT / "bfe_history"
LOCATIONS = ROOT / "bfe_locations" / "evse_locations.parquet"
OUT = ROOT / "model" / "occupancy_growth.csv"

MAX_SNAPSHOT_GAP_MIN = 17          # normal archive interval is ~15 min
MAX_OUT_OF_SERVICE = 0.12          # Oct–Dec 2025: 0.13–0.26 after the restart of the archive
SKIP_MONTHS = {"2022-06", "2022-07"}  # first archive months, different level
ESTABLISHED_MONTHS = 12            # "established": in the archive at least this long before the start month


def clean_months(months: pd.DataFrame) -> set[str]:
    """Months with normal snapshots, no restart break and not at the very start of the archive."""
    ok = (months["median_snapshot_gap_min"] <= MAX_SNAPSHOT_GAP_MIN) & (
        months["mean_out_of_service_share"] < MAX_OUT_OF_SERVICE)
    return set(months.loc[ok, "month"]) - SKIP_MONTHS


def matched_ratios(pm: pd.DataFrame) -> pd.DataFrame:
    """
    Year-on-year ratio of pooled occupancy for the same points, per start month and kind.
    pm: month (YYYY-MM), evse_id, kind, hours_occupied, hours_known (one row per point and month).
    """
    p = pm.assign(m=pd.PeriodIndex(pm["month"], freq="M"))
    later = p.assign(m=p["m"] - 12)[["evse_id", "m", "hours_occupied", "hours_known"]]
    j = p.merge(later, on=["evse_id", "m"], suffixes=("", "_1y"))
    g = j.groupby(["m", "kind"])[["hours_occupied", "hours_known", "hours_occupied_1y", "hours_known_1y"]].sum()
    out = g.assign(n=j.groupby(["m", "kind"]).size())
    out["ratio"] = (out["hours_occupied_1y"] / out["hours_known_1y"]) / (out["hours_occupied"] / out["hours_known"])
    return out.reset_index()[["m", "kind", "n", "ratio"]]


def summarise_ratios(r: pd.DataFrame, measure: str) -> pd.DataFrame:
    """Geometric mean of the yearly ratios per kind (and overall), with the 10–90 % range over start months."""
    rows = []
    for kind, g in [*r.groupby("kind"), ("all", r)]:
        rows.append({"measure": measure, "kind": kind, "growth_per_year": float(np.exp(np.log(g["ratio"]).mean()) - 1),
                     "low": float(g["ratio"].quantile(0.1) - 1), "high": float(g["ratio"].quantile(0.9) - 1),
                     "start_months": int(g["m"].nunique()), "median_points": int(g["n"].median()),
                     "period": f"{g['m'].min()}…{g['m'].max()}"})
    return pd.DataFrame(rows)


def seasonal_trend(monthly: pd.DataFrame) -> float:
    """Yearly growth from log(occupancy) ~ time + month of year. monthly: month (YYYY-MM), occ."""
    t = (pd.PeriodIndex(monthly["month"], freq="M").asi8 - pd.Period(monthly["month"].min(), "M").ordinal) / 12
    moy = pd.get_dummies(monthly["month"].str[5:7], drop_first=True).astype(float).to_numpy()
    x = np.column_stack([np.ones(len(monthly)), t, moy])
    beta, *_ = np.linalg.lstsq(x, np.log(monthly["occ"].to_numpy(float)), rcond=None)
    return float(np.exp(beta[1]) - 1)


def main() -> None:
    t0 = time.time()
    for f, script in ((HISTORY / "point_month.parquet", "bfe_status_history.py"), (LOCATIONS, "bfe_locations.py")):
        if not f.exists():
            sys.exit(f"missing {f}; run scripts/{script} first")
    months = pd.read_csv(HISTORY / "months.csv")
    good = clean_months(months)
    pm = pd.read_parquet(HISTORY / "point_month.parquet",
                         columns=["month", "evse_id", "hours_occupied", "hours_known", "occupied_share"])
    first = pm.groupby("evse_id")["month"].min()
    pm = pm[pm["occupied_share"].notna() & pm["month"].isin(good)].copy()
    dc = pd.read_parquet(LOCATIONS, columns=["evse_id", "dc"]).drop_duplicates("evse_id").set_index("evse_id")["dc"]
    pm["kind"] = pm["evse_id"].map(dc).map({True: "DC", False: "AC"})
    typed = pm[pm["kind"].notna()]

    r_all = matched_ratios(typed)
    months_in_archive = (pd.PeriodIndex(typed["month"], freq="M").asi8
                         - pd.PeriodIndex(typed["evse_id"].map(first), freq="M").asi8)
    r_est = matched_ratios(typed[months_in_archive >= ESTABLISHED_MONTHS])

    nat = []
    for kind, part in [*typed.groupby("kind"), ("all", pm)]:
        s = part.groupby("month")[["hours_occupied", "hours_known"]].sum()
        monthly = pd.DataFrame({"month": s.index, "occ": (s["hours_occupied"] / s["hours_known"]).to_numpy()})
        nat.append({"measure": "national", "kind": kind, "growth_per_year": seasonal_trend(monthly),
                    "low": np.nan, "high": np.nan, "start_months": len(monthly),
                    "median_points": int(part.groupby("month").size().median()),
                    "period": f"{monthly['month'].min()}…{monthly['month'].max()}"})

    out = pd.concat([summarise_ratios(r_all, "matched"), summarise_ratios(r_est, "matched_established"),
                     pd.DataFrame(nat)], ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)

    print(f"clean months: {len(good)} of {len(months)} | point-months with charger type: "
          f"{len(typed):,} of {len(pm):,}")
    show = out.assign(**{c: out[c].map(lambda v: "" if pd.isna(v) else f"{v:+.1%}")
                         for c in ("growth_per_year", "low", "high")})
    print(show.to_string(index=False))
    print(f"\nruntime {time.time() - t0:.0f} s | {OUT.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()
