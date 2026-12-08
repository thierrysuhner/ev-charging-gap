#!/usr/bin/env python3
"""
Training table for the Swiss occupancy model: one row per measured charging point (SFOE status
archive Nov 2025 – Oct 2026 and/or wattradar KW41–45 2026) with its targets, its own attributes, the
features of its 1 km cell and competition counts that leave out the point's own station. Column
documentation: docs/points_schema.md.

Targets: occupied_share_12m (main target, archive, 12 months) and charges_per_day (wattradar,
3-minute polling). Each has its own filter: use_for_training / exclude_reason for the main target,
use_for_charges / exclude_reason_charges for charges_per_day.

Reads   data/wattradar/wattradar_ladepunkte_je_woche_kw*.zip   targets per point and week (optional, see main)
        data/lv95/charging_points.csv                          location and attributes (SFOE)
        data/cells/cells.parquet, municipalities.parquet       cell features (scripts/build_cells.py)
        data/bfe_history/point_month.parquet                   status archive (scripts/bfe_status_history.py)
        data/traffic_npvm/, data/statent/                      roads and jobs (site_features.py)
Writes  data/points/points.parquet

Rows that should not be used for training are kept and marked (use_for_training = False,
exclude_reason says why), so the filter stays visible and can be changed in the model.

Run:   python3 scripts/build_cells.py          (once, writes data/cells/)
       python3 scripts/bfe_status_history.py   (once, writes data/bfe_history/)
       python3 scripts/build_points.py
Needs pandas, numpy, pyarrow, scipy, pyogrio and shapely (the road network; the other readers come from
charging_data.py, the location features from site_features.py).
"""
from __future__ import annotations

import sys
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from charging_data import ROOT, charging_points, read_wattradar, wattradar_rates  # noqa: E402
from site_features import read_hectares, read_jobs, read_pois, read_roads, site_features, site_ids  # noqa: E402

OUT = ROOT / "points"
CELLS = ROOT / "cells" / "cells.parquet"
MUNICIPALITIES = ROOT / "cells" / "municipalities.parquet"
HISTORY = ROOT / "bfe_history" / "point_month.parquet"   # scripts/bfe_status_history.py

# filters (see docs/points_schema.md); the model may change them, the table keeps every row
WINDOW_12M = ("2025-11", "2026-10")  # months of the main target (first, last; both included)
MIN_MONTHS = 6               # of 12, months with enough known status (bfe_status_history: >= 24 h)
MIN_DAYS = 28                # of 35 days in KW41–45
MAX_OUT_OF_SERVICE = 0.5     # share of measured time
PARKER_OCCUPIED = 0.4        # «Dauerparker»: occupied most of the time ...
PARKER_CHARGES = 0.2         # ... but hardly any charges per day
NO_STATUS_UNKNOWN = 0.3      # share of time with unknown status in the archive, in the wattradar months
WATTRADAR_YEAR = 2026        # the zip only has week numbers; wattradar measures since KW41 2026
RADII_M = (500, 1000)

CELL_FEATURES = ["pop", "ev_bev", "ev_phev", "share_no_home_charging", "car_km_weekday", "max_dwv_pw",
                 "parking_public", "parking_customers", "parking_public_capacity", "parking_customers_capacity",
                 "supermarkets", "fuel_stations", "cp_total", "cp_dc", "cp_total_3x3", "cp_dc_3x3",
                 "bfs_nummer"]


def point_targets(weeks: pd.DataFrame) -> pd.DataFrame:
    """Per evse_id over all weeks: measured days, sums and the three rates."""
    g = weeks.groupby("evse_id")
    out = g[["messtage", "belegte_stunden", "ladungen", "stunden_ausser_betrieb"]].sum()
    out["weeks"] = g["kw"].nunique()
    out = out.join(wattradar_rates(g))
    return out.rename(columns={"messtage": "days_measured", "belegte_stunden": "hours_occupied",
                               "ladungen": "charges", "stunden_ausser_betrieb": "hours_out_of_service"})


def first_reason(reasons: list[tuple[str, pd.Series]], index: pd.Index) -> pd.Series:
    """Name of the first matching reason per row ('' if none)."""
    reason = pd.Series("", index=index)
    for name, mask in reversed(reasons):  # first matching reason wins
        reason = reason.mask(mask.fillna(False).astype(bool), name)
    return reason


def training_flags(p: pd.DataFrame) -> pd.DataFrame:
    """
    Two filters, one per target ('' = kept):
    use_for_training / exclude_reason          main target occupied_share_12m (archive)
    use_for_charges / exclude_reason_charges   charges_per_day (wattradar)
    """
    # charges: wattradar where measured, else the archive's sessions (lower bound, coarser polling)
    charges = p["charges_per_day"].fillna(p["sessions_per_day_12m"])
    test = p["accessibility"].eq("Test Station")
    main = first_reason([
        ("no_archive_data", p["occupied_share_12m"].isna()),
        ("too_few_months", p["months_12m"] < MIN_MONTHS),
        ("out_of_service", p["out_of_service_share_12m"] > MAX_OUT_OF_SERVICE),
        ("long_term_parker", (p["occupied_share_12m"] > PARKER_OCCUPIED) & (charges < PARKER_CHARGES)),
        ("test_station", test),
    ], p.index)
    wr = first_reason([
        ("not_in_wattradar", p["days_measured"].isna()),
        ("too_few_days", p["days_measured"] < MIN_DAYS),
        ("out_of_service", p["out_of_service_share"] > MAX_OUT_OF_SERVICE),
        ("no_status", p["archive_unknown_share"] >= NO_STATUS_UNKNOWN),
        ("long_term_parker", (p["occupied_share"] > PARKER_OCCUPIED) & (p["charges_per_day"] < PARKER_CHARGES)),
        ("test_station", test),
    ], p.index)
    return pd.DataFrame({"use_for_training": main.eq(""), "exclude_reason": main,
                         "use_for_charges": wr.eq(""), "exclude_reason_charges": wr}, index=p.index)


def read_history(path: Path = HISTORY) -> pd.DataFrame:
    """Monthly status archive per charging point; stops with a hint if it is missing."""
    if not path.exists():
        sys.exit(f"missing {path}; run scripts/bfe_status_history.py first (main target occupied_share_12m)")
    return pd.read_parquet(path, columns=["month", "evse_id", "hours_occupied", "hours_known",
                                          "hours_out_of_service", "hours_unknown", "hours_observed",
                                          "sessions", "occupied_share"])


def archive_12m(history: pd.DataFrame, window: tuple[str, str] = WINDOW_12M) -> pd.DataFrame:
    """
    Main target per evse_id over the 12-month window: occupied_share_12m = Σ occupied / Σ known hours,
    pooled over the months with enough known status (occupied_share set in the archive), so long
    months weigh more than short ones. months_12m counts those months, hours_known_12m is the weight
    for the model. Out-of-service share and sessions per known day (lower bound, depends on the
    snapshot interval) over the same months, for the filters.
    """
    w = history[history["month"].between(*window) & history["occupied_share"].notna()]
    g = w.groupby("evse_id")
    s = g[["hours_occupied", "hours_known", "hours_out_of_service", "hours_observed", "sessions"]].sum()
    return pd.DataFrame({
        "occupied_share_12m": s["hours_occupied"] / s["hours_known"],
        "months_12m": g["month"].nunique(),
        "hours_known_12m": s["hours_known"],
        "out_of_service_share_12m": s["hours_out_of_service"] / s["hours_observed"],
        "sessions_per_day_12m": s["sessions"] / (s["hours_known"] / 24),
    })


def wattradar_months(weeks: pd.Series, year: int = WATTRADAR_YEAR) -> list[str]:
    """Months 'YYYY-MM' touched by the ISO weeks of the wattradar zip (so the no_status filter follows
    a newer zip, e.g. KW46–50 after the OCPI switch on 13/14 Nov)."""
    months = set()
    for kw in sorted(pd.unique(weeks)):
        monday = date.fromisocalendar(year, int(kw), 1)
        months |= {monday.strftime("%Y-%m"), (monday + timedelta(days=6)).strftime("%Y-%m")}
    return sorted(months)


def archive_unknown_share(history: pd.DataFrame, months: list[str]) -> pd.Series:
    """
    Share of observed time with unknown status per evse_id, pooled over the wattradar months that the
    archive has. wattradar counts unknown time as free, so a point that reports its status only part
    of the time looks less used than it is, and one that never reports looks unused (0 charges,
    0 occupied hours; e.g. all Tesla points). Stops if the archive has none of the months.
    """
    have = [m for m in months if m in set(history["month"])]
    if not have:
        sys.exit(f"status archive has none of the wattradar months {months}; "
                 "rerun scripts/bfe_status_history.py")
    if len(have) < len(months):
        print(f"NOTE: no_status uses archive months {have} (archive lacks {sorted(set(months) - set(have))})")
    s = history[history["month"].isin(have)].groupby("evse_id")[["hours_unknown", "hours_observed"]].sum()
    share = s["hours_unknown"] / s["hours_observed"].where(s["hours_observed"] > 0)
    return share.rename("archive_unknown_share")


def competition(points: pd.DataFrame, cp: pd.DataFrame) -> pd.DataFrame:
    """
    Charging points of OTHER stations around each point (the point's own station is left out, so a
    point never counts itself or its neighbours on the same pole/site): within 500 m and 1 km, in the
    same cell, in the 3×3 cells, and the distance to the nearest DC point of another station.
    points needs station_id, E, N, cell_id; cp is the full SFOE table (all points, measured or not).
    """
    xy = cp[["E", "N"]].to_numpy(float)
    tree = cKDTree(xy)
    station = cp["station_id"].to_numpy()
    dc = cp["dc"].to_numpy(bool)
    pxy = points[["E", "N"]].to_numpy(float)
    pst = points["station_id"].to_numpy()
    out = pd.DataFrame(index=points.index)
    for r in RADII_M:
        hits = tree.query_ball_point(pxy, r)
        out[f"cp_other_{r}m"] = [int(np.sum(station[h] != s)) for h, s in zip(hits, pst)]
        out[f"cp_dc_other_{r}m"] = [int(np.sum((station[h] != s) & dc[h])) for h, s in zip(hits, pst)]
    own = cp.groupby("station_id").agg(own_points=("evse_id", "size"), own_dc=("dc", "sum"))
    o = points[["station_id"]].join(own, on="station_id")
    out["station_points"] = o["own_points"].to_numpy()
    out["station_dc_points"] = o["own_dc"].to_numpy()
    # nearest DC of another station: ask for more neighbours until one is found
    dtree = cKDTree(xy[dc])
    dst = station[dc]
    dist = np.full(len(points), np.nan)
    todo = np.arange(len(points))
    k = 8
    while len(todo) and len(dst):
        kk = min(k, len(dst))
        d, i = dtree.query(pxy[todo], k=kk)
        d, i = d.reshape(len(todo), kk), i.reshape(len(todo), kk)
        other = dst[i] != pst[todo][:, None]
        found = other.any(axis=1)
        first = other.argmax(axis=1)
        dist[todo[found]] = d[found, first[found]]
        todo = todo[~found]
        if kk == len(dst):  # all DC points looked at; the rest has no DC of another station
            break
        k *= 4
    out["dist_nearest_other_dc_km"] = dist / 1000
    return out


def check(p: pd.DataFrame) -> None:
    """Stop before writing if the table is inconsistent, e.g. cells.parquet built from an older
    charging_points.csv. Raises (not assert) so it also runs under python -O."""
    problems = []
    if p["evse_id"].duplicated().any():
        problems.append(f"{p['evse_id'].duplicated().sum()} duplicate evse_id")
    neg = p[(p["cp_other_cell"] < 0) | (p["cp_other_3x3"] < 0)]
    if len(neg):
        problems.append(f"{len(neg)} points whose own station is not inside its cell counts "
                        f"(rebuild data/cells with scripts/build_cells.py), e.g. {neg['evse_id'].head(3).tolist()}")
    if p["kanton"].isna().any():
        problems.append(f"{p['kanton'].isna().sum()} points without municipality/canton")
    if problems:
        raise ValueError("points table not written: " + "; ".join(problems))


def main() -> None:
    t0 = time.time()
    if not CELLS.exists():
        sys.exit(f"missing {CELLS}; run scripts/build_cells.py first")
    wr = read_wattradar()
    if wr is None:
        # wattradar is licensed to the project only and not in the public repository. Without it the
        # table is still built: charges_per_day stays empty, the kind of charger and the municipality
        # come from the SFOE data, and the long-term parker filter uses the archive's sessions. The
        # main target is the same, but a few points change, so exact figures need the data package.
        print("NOTE: no wattradar zip; charges_per_day stays empty and the table differs slightly "
              "from the published one")
        wpoints = pd.DataFrame({"evse_id": pd.Series(dtype=str), "ladeart": pd.Series(dtype=object),
                                "bfs_nr": pd.Series(dtype=float), "kanton": pd.Series(dtype=object)})
        weeks = pd.DataFrame({c: pd.Series(dtype=float) for c in
                              ["kw", "messtage", "belegte_stunden", "ladungen", "stunden_ausser_betrieb"]})
        weeks.insert(0, "evse_id", pd.Series(dtype=str))
    else:
        wpoints, weeks = wr
    cp = charging_points().drop_duplicates("evse_id")
    cells = pd.read_parquet(CELLS).set_index("cell_id")
    history = read_history()

    # every point measured by wattradar or with archive data in the 12-month window
    targets = point_targets(weeks).join(archive_12m(history), how="outer")
    attrs = cp.set_index("evse_id")[["station_id", "operator", "max_power_kw", "dc", "accessibility",
                                     "open_24h", "E", "N", "lat", "lon", "cell_id", "cell_e", "cell_n"]]
    p = targets.join(wpoints.set_index("evse_id")[["ladeart", "bfs_nr", "kanton"]]
                     .rename(columns={"kanton": "kanton_wr"}))
    measured = len(p)
    in_wr = p["days_measured"].notna()
    p = p.join(attrs, how="inner")
    p = p[p["cell_id"].isin(cells.index)]  # drops the 2 points in Liechtenstein
    guess = np.where(p["dc"], np.where(p["max_power_kw"] >= 150, "HPC", "DC"), "AC")
    p["ladeart"] = p["ladeart"].fillna(pd.Series(guess, index=p.index))
    p = p.join(cells[CELL_FEATURES], on="cell_id")
    # municipality of the point itself (wattradar, by coordinate) where known, else of the cell centre;
    # name and canton looked up for that number, so bfs_nummer, gemeinde and kanton always agree
    p["bfs_nummer"] = p["bfs_nr"].fillna(p["bfs_nummer"]).astype(int)
    p = p.drop(columns=["bfs_nr", "kanton_wr"])
    munis = pd.read_parquet(MUNICIPALITIES, columns=["bfs_nummer", "gemeinde", "kanton"]).set_index("bfs_nummer")
    p = p.join(munis, on="bfs_nummer")
    p = p.join(competition(p, cp))
    # cell and 3×3 counts without the own station (stations never span two cells)
    p["cp_other_cell"] = p["cp_total"] - p["station_points"]
    p["cp_dc_other_cell"] = p["cp_dc"] - p["station_dc_points"]
    p["cp_other_3x3"] = p["cp_total_3x3"] - p["station_points"]
    p["cp_dc_other_3x3"] = p["cp_dc_3x3"] - p["station_dc_points"]
    # proposal baseline: EVs per public charging point in the 3×3 cells (comparison value D),
    # without the own station (a new site has none)
    p["ev_per_cp_3x3"] = p["ev_bev"] / (p["cp_other_3x3"] + 1)
    p = p.drop(columns=["cp_total", "cp_dc", "cp_total_3x3", "cp_dc_3x3"])
    # groups for spatial cross-validation
    p["fold_kanton"] = p["kanton"]
    p["fold_block_10km"] = (np.floor(p["E"] / 10000).astype(int).astype(str) + "_"
                            + np.floor(p["N"] / 10000).astype(int).astype(str))
    if len(weeks):
        p = p.join(archive_unknown_share(history, wattradar_months(weeks["kw"])))
    else:
        p["archive_unknown_share"] = np.nan  # only used by the filter for charges_per_day
    p = p.join(training_flags(p))
    # location features shared with build_candidates.py (neighbours, demand and POIs around the point);
    # after the filters, because neighbour occupancy uses only usable points of other stations
    # (stored nb_* use all usable points: right for the final model and validation by site; for CV by
    # 10 km block or canton recompute them per fold with site_features.fold_neighbour_features)
    p["site_id"] = site_ids(cp.reset_index(drop=True)).set_axis(cp["evse_id"].to_numpy()).reindex(p.index)
    p = p.join(site_features(p[["E", "N", "ladeart", "site_id", "cp_other_1000m"]], p,
                             read_hectares(), read_pois(), read_roads(), read_jobs()))

    p = p.reset_index().rename(columns={"index": "evse_id"})
    first = ["evse_id", "station_id", "site_id", "cell_id", "ladeart",
             "use_for_training", "exclude_reason", "occupied_share_12m", "months_12m", "hours_known_12m",
             "use_for_charges", "exclude_reason_charges", "charges_per_day", "occupied_share",
             "out_of_service_share"]
    p = p[first + [c for c in p.columns if c not in first]]
    check(p)
    OUT.mkdir(parents=True, exist_ok=True)
    p.to_parquet(OUT / "points.parquet", index=False)

    # ---- checks
    print("\n" + "=" * 72 + "\nCHECKS\n" + "=" * 72)
    print(f"points with targets {measured:,} (wattradar {int(in_wr.sum()):,}) | with SFOE location in Swiss cells "
          f"{len(p):,} | without location (no longer in SFOE data) {measured - len(p):,}")
    print(f"main target  use_for_training {p['use_for_training'].sum():,} | excluded "
          f"{p['exclude_reason'].value_counts().drop('', errors='ignore').to_dict()}")
    print(f"charges      use_for_charges  {p['use_for_charges'].sum():,} | excluded "
          f"{p['exclude_reason_charges'].value_counts().drop('', errors='ignore').to_dict()}")
    t = p[p["use_for_training"]]
    print(t.groupby("ladeart").agg(points=("evse_id", "size"), stations=("station_id", "nunique"),
                                   occupied_12m_median=("occupied_share_12m", "median"),
                                   months_median=("months_12m", "median")).round(3).to_string())
    both = p[p["use_for_training"] & p["use_for_charges"]]
    print(f"12 months vs wattradar occupancy (both kept, n={len(both):,}): Spearman "
          f"{both['occupied_share_12m'].corr(both['occupied_share'], method='spearman'):.2f}")
    print(f"cantons {t['fold_kanton'].nunique()} | 10 km blocks {t['fold_block_10km'].nunique()} "
          f"| missing kanton {t['fold_kanton'].isna().sum()}")
    print(f"no_status (charges) by operator: "
          f"{p.loc[p['exclude_reason_charges'].eq('no_status'), 'operator'].value_counts().head(8).to_dict()}")
    print(f"site features (training points): {t.groupby('ladeart').agg(nb_1km_missing=('nb_occ_1km_same', lambda x: round(x.isna().mean(), 2)), nb_dist_knn_km=('nb_dist_knn_km', 'median'), pop_1km=('pop_1km', 'median')).round(2).to_dict('index')}")
    print(f"neighbour rule vs own target (training points with a neighbour): Spearman "
          f"{t['nb_occ_1km_same'].corr(t['occupied_share_12m'], method='spearman'):.2f} | k nearest "
          f"{t['nb_occ_knn_same'].corr(t['occupied_share_12m'], method='spearman'):.2f}")
    nan = p[["dist_nearest_other_dc_km", "max_power_kw", "share_no_home_charging"]].isna().sum()
    print(f"missing values: {nan.to_dict()}")
    print(f"\nruntime {time.time() - t0:.0f} s | data/points/points.parquet "
          f"{(OUT / 'points.parquet').stat().st_size / 1e6:.2f} MB, {p.shape[1]} columns")


if __name__ == "__main__":
    main()
