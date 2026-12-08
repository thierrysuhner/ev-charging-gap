#!/usr/bin/env python3
"""
Ramp-up of new charging sites: how full is a new site in its first years, compared with the network?

The model (scripts/predict_v2.py) predicts the occupancy of a typical measured point; most of them have
been open for years. A new site starts lower. This script measures by how much, from the SFOE status
archive 2022–2026 (scripts/bfe_status_history.py) and the historical locations (scripts/bfe_locations.py).

Units     a site (charging points within 25 m) and charger kind (AC, or DC = all DC points), opened in the
          archive (first_seen_source = archive, month exact) from 2022-08 on; the kind must be there from
          the opening (at most one month later). Left out: openings in 2025-10 (first month after the
          archive gap, the true month is unknown) and "bulk joins", where an operator suddenly appears with
          many sites in one month (it joined the feed; the sites are not new).
Relative  occupancy of the unit in a month divided by the pooled occupancy of all points of the same kind
          in that month (removes season and network trend; the business case adds the network growth
          separately). Pooled per age: sum occupied hours / sum expected hours (= known hours x network
          occupancy). Only months with normal ~15-min snapshots (occupancy_growth.clean_months).
Measures  cross_section  relative level by age (year 1 = months 0–11 after the opening, …), all units
          within_unit    the same units one year later: level in year y / level in year y + 1 (no cohort
                         effects, but it also contains the drift of all existing points above the network)
          Ranges: 10–90 % over 300 bootstrap samples of the units.

Reads   data/bfe_history/point_month.parquet, months.csv
        data/bfe_locations/evse_locations.parquet, sites.parquet
Writes  data/model/ramp_up.csv     one row per measure, kind and age range

Run:   python3 -I scripts/ramp_up.py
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
sys.path.insert(0, str(_HERE))

from occupancy_growth import clean_months  # noqa: E402

HISTORY = ROOT / "bfe_history"
LOCATIONS = ROOT / "bfe_locations"
OUT = ROOT / "model" / "ramp_up.csv"

FIRST_OPENING = "2022-08"            # the archive starts 2022-06; earlier sites are censored
UNKNOWN_OPENING = {"2025-10"}        # first month after the archive gap (August to mid-October 2025)
BULK_MIN_SITES = 25                  # an operator with at least this many new sites in one month …
BULK_FACTOR = 3.0                    # … and at least 3x its median monthly number joined the feed
MIN_HOURS = 500.0                    # known hours a unit needs in an age range to count there
MAX_KIND_DELAY = 1                   # months after the site opening in which the kind must appear
YEARS = 4
BOOTSTRAP = 300


def bulk_joins(sites: pd.DataFrame) -> pd.Series:
    """Boolean per site: opened in an operator-month that looks like an operator joining the feed."""
    op = sites["operators"].astype(str)
    month = sites["open"]
    n = sites.groupby([op, month])["site_id"].transform("size")
    per_month = sites.groupby([op, month]).size()
    median = per_month.groupby(level=0).median()
    return (n >= BULK_MIN_SITES) & (n >= BULK_FACTOR * op.map(median))


def new_sites(sites: pd.DataFrame) -> pd.DataFrame:
    """Sites opened in the archive with a month-exact, credible opening: site_id, open (YYYY-MM)."""
    s = sites[(sites["first_seen_source"] == "archive") & ~sites["first_seen_censored"]].copy()
    s["open"] = s["first_seen"].dt.strftime("%Y-%m")
    s = s[~bulk_joins(s)]
    return s.loc[(s["open"] >= FIRST_OPENING) & ~s["open"].isin(UNKNOWN_OPENING), ["site_id", "open"]]


def charger_kind(evse: pd.DataFrame) -> pd.Series:
    return pd.Series(np.where(evse["dc"].astype(bool), "DC", "AC"), index=evse.index)


def unit_months(pm: pd.DataFrame, evse: pd.DataFrame, sites: pd.DataFrame, good: set[str]) -> pd.DataFrame:
    """
    One row per point and clean month of the new units, with the expected hours at network occupancy.
    pm: month, evse_id, hours_occupied, hours_known. evse: evse_id, site_id, dc.
    Returns site_id, kind, month, age (months since the opening), hours_occupied, hours_known, expected.
    """
    ev = evse.drop_duplicates("evse_id").assign(kind=charger_kind)
    p = pm[pm["hours_known"] > 0].merge(ev[["evse_id", "site_id", "kind"]], on="evse_id", how="inner")
    nat = p.groupby(["month", "kind"])[["hours_occupied", "hours_known"]].sum()
    nat = (nat["hours_occupied"] / nat["hours_known"]).rename("network").reset_index()
    p = p.merge(nat, on=["month", "kind"])
    p["expected"] = p["hours_known"] * p["network"]

    u = p.merge(new_sites(sites), on="site_id", how="inner")
    first = u.groupby(["site_id", "kind"])["month"].transform("min")
    opened = pd.PeriodIndex(u["open"], freq="M").asi8
    u = u[pd.PeriodIndex(first, freq="M").asi8 - opened <= MAX_KIND_DELAY]
    u = u.assign(age=pd.PeriodIndex(u["month"], freq="M").asi8 - pd.PeriodIndex(u["open"], freq="M").asi8)
    u = u[u["month"].isin(good) & (u["age"] >= 0)]
    return u[["site_id", "kind", "month", "age", "hours_occupied", "hours_known", "expected"]]


def per_unit(u: pd.DataFrame, width: int = 12, n: int = YEARS) -> pd.DataFrame:
    """Sums per unit and age range (range 1 = months 0 .. width-1), only ranges with MIN_HOURS known hours."""
    a = u.assign(step=u["age"] // width + 1)
    a = a[a["step"] <= n]
    g = a.groupby(["site_id", "kind", "step"])[["hours_occupied", "hours_known", "expected"]].sum().reset_index()
    return g[g["hours_known"] >= MIN_HOURS]


def _level(g: pd.DataFrame) -> float:
    return float(g["hours_occupied"].sum() / g["expected"].sum())


def _band(values: list[float]) -> tuple[float, float]:
    return float(np.quantile(values, 0.1)), float(np.quantile(values, 0.9))


def cross_section(pu: pd.DataFrame, kind: str, step: int, rng: np.random.Generator) -> dict:
    """Relative level of all units of a kind in one age range, with a bootstrap band over units."""
    g = pu[pu["step"] == step]
    if kind != "all":
        g = g[g["kind"] == kind]
    if g.empty:
        return {}
    boot = [_level(g.iloc[rng.integers(0, len(g), len(g))]) for _ in range(BOOTSTRAP)]
    return {"value": _level(g), "n_units": len(g), **dict(zip(("low", "high"), _band(boot)))}


def within_unit(pu: pd.DataFrame, kind: str, step: int, rng: np.random.Generator) -> dict:
    """Level in age range `step` / level in `step` + 1 for the units seen in both."""
    g = pu if kind == "all" else pu[pu["kind"] == kind]
    a = g[g["step"] == step].set_index(["site_id", "kind"])
    b = g[g["step"] == step + 1].set_index(["site_id", "kind"])
    j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
    if len(j) < 20:
        return {}

    def ratio(d: pd.DataFrame) -> float:
        return float((d["hours_occupied_a"].sum() / d["expected_a"].sum())
                     / (d["hours_occupied_b"].sum() / d["expected_b"].sum()))

    boot = [ratio(j.iloc[rng.integers(0, len(j), len(j))]) for _ in range(BOOTSTRAP)]
    return {"value": ratio(j), "n_units": len(j), **dict(zip(("low", "high"), _band(boot)))}


def summarise(u: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """All measures as rows: measure, kind, age_from, age_to (months), value, low, high, n_units."""
    rng = np.random.default_rng(seed)
    rows = []
    for width, n, measure in ((12, YEARS, "cross_section"), (6, 4, "cross_section_half_year")):
        pu = per_unit(u, width, n)
        for kind in ("AC", "DC", "all"):
            for step in range(1, n + 1):
                r = cross_section(pu, kind, step, rng)
                if r:
                    rows.append({"measure": measure, "kind": kind, "age_from": (step - 1) * width,
                                 "age_to": step * width - 1, **r})
    pu = per_unit(u)
    for kind in ("AC", "DC", "all"):
        for step in range(1, YEARS):
            r = within_unit(pu, kind, step, rng)
            if r:
                rows.append({"measure": "within_unit", "kind": kind, "age_from": (step - 1) * 12,
                             "age_to": step * 12 - 1, **r})
    cols = ["measure", "kind", "age_from", "age_to", "value", "low", "high", "n_units"]
    return pd.DataFrame(rows)[cols]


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

    u = unit_months(pm, evse, sites, good)
    out = summarise(u)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)

    units = u.groupby("kind")["site_id"].nunique()
    print(f"clean months {len(good)} | new units: AC {units.get('AC', 0):,}, DC {units.get('DC', 0):,} "
          f"| unit-months {len(u):,}")
    show = out.assign(age=out["age_from"].astype(str) + "–" + out["age_to"].astype(str),
                      band=out["low"].map("{:.2f}".format) + "–" + out["high"].map("{:.2f}".format))
    print(show[["measure", "kind", "age", "value", "band", "n_units"]].round(3).to_string(index=False))
    print(f"\nruntime {time.time() - t0:.0f} s | {OUT.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()
