#!/usr/bin/env python3
"""
Candidates table: one imagined NEW charging point per 1 km cell and charger type, described with the
same columns and the same functions as the training table (scripts/build_points.py), so the model
can predict it row by row. Column documentation: docs/candidates_schema.md.

Reads   data/cells/cells.parquet, hectares.parquet   cell features, residents per hectare (build_cells.py)
        data/points/points.parquet                    measured points: neighbour occupancy (build_points.py)
        data/lv95/charging_points.csv, osm_*.csv      today's charging points, points of interest
        data/traffic_npvm/, data/statent/             roads and jobs (site_features.py)
Writes  data/candidates/candidates.parquet           23'414 cells × 4 chargers

Run:   python3 scripts/build_cells.py
       python3 scripts/bfe_status_history.py
       python3 scripts/build_points.py
       python3 scripts/build_candidates.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from build_points import CELL_FEATURES, competition  # noqa: E402
from charging_data import ROOT, charging_points  # noqa: E402
from site_features import read_hectares, read_jobs, read_pois, read_roads, site_features  # noqa: E402

OUT = ROOT / "candidates"
CELLS = ROOT / "cells" / "cells.parquet"
POINTS = ROOT / "points" / "points.parquet"

# charger type of the app contract (9.2) -> attributes of the imagined point
CHARGERS = {
    "ac_22": {"ladeart": "AC", "max_power_kw": 22.0, "dc": False},
    "dc_50": {"ladeart": "DC", "max_power_kw": 50.0, "dc": True},
    "dc_150": {"ladeart": "HPC", "max_power_kw": 150.0, "dc": True},
    "dc_350": {"ladeart": "HPC", "max_power_kw": 350.0, "dc": True},
}
# assumptions for a new site (most common value among the training points)
ACCESSIBILITY = "Free publicly accessible"
OPEN_24H = True
# columns of points.parquet that are not model features: ids, targets, filters, CV groups and the
# point's own measurements; every other column must also be in the candidates table
POINTS_ONLY = {
    "evse_id", "station_id", "site_id", "operator", "lat", "lon", "cell_e", "cell_n", "fold_kanton", "fold_block_10km",
    "use_for_training", "exclude_reason", "use_for_charges", "exclude_reason_charges",
    "occupied_share_12m", "months_12m", "hours_known_12m", "out_of_service_share_12m", "sessions_per_day_12m",
    "charges_per_day", "occupied_share", "out_of_service_share", "days_measured", "hours_occupied", "charges",
    "hours_out_of_service", "weeks", "archive_unknown_share",
}


def site_locations(cells: pd.DataFrame, hectares: pd.DataFrame) -> pd.DataFrame:
    """
    Where the features of a cell's new point are computed: the residents-weighted centre of the
    inhabited hectares in the cell (the cell centre may be in a lake or forest), else the cell centre.
    Computed in float: the app's bundle stores E, N and pop as int32, where E × pop overflows.
    """
    e, n, pop = (hectares[k].astype(float) for k in ("E", "N", "pop"))
    h = hectares.assign(pe=e * pop, pn=n * pop, pop=pop)
    c = h.groupby("cell_id")[["pe", "pn", "pop"]].sum()
    c = c[c["pop"] > 0]
    site = pd.DataFrame({"E": c["pe"] / c["pop"], "N": c["pn"] / c["pop"]})
    out = cells[["cell_id", "x_center", "y_center"]].join(site, on="cell_id")
    out["site_method"] = np.where(out["E"].notna(), "pop_centroid", "cell_centre")
    out["E"] = out["E"].fillna(out["x_center"])
    out["N"] = out["N"].fillna(out["y_center"])
    return out[["cell_id", "E", "N", "site_method"]]


def station_sizes(points: pd.DataFrame) -> dict[str, float]:
    """Assumed size of a new station per ladeart: median station_points over the STATIONS with training
    points (one row per station and ladeart). A median over points would count a 20-point hub 20 times
    and make every new HPC site look like a large hub."""
    t = points[points["use_for_training"]].drop_duplicates(["station_id", "ladeart"])
    return t.groupby("ladeart")["station_points"].median().to_dict()


def location_features(sites: pd.DataFrame, cells: pd.DataFrame, cp: pd.DataFrame) -> pd.DataFrame:
    """
    Cell features and competition of a new point at each location (sites: cell_id, E, N, any index).
    A new point has no station of its own, so every existing charging point counts as competition.
    Also used for a site the app user names (live_model.py).
    """
    comp = competition(sites.assign(station_id="__new__"), cp)
    comp = comp.drop(columns=["station_points", "station_dc_points"])
    base = sites.join(cells.set_index("cell_id")[CELL_FEATURES + ["gemeinde", "kanton"]], on="cell_id").join(comp)
    base["cp_other_cell"] = base.pop("cp_total")
    base["cp_dc_other_cell"] = base.pop("cp_dc")
    base["cp_other_3x3"] = base.pop("cp_total_3x3")
    base["cp_dc_other_3x3"] = base.pop("cp_dc_3x3")
    base["ev_per_cp_3x3"] = base["ev_bev"] / (base["cp_other_3x3"] + 1)
    return base


def new_point_attributes(rows: pd.DataFrame, sizes: dict[str, float]) -> pd.DataFrame:
    """
    Own attributes of a new point from its charger type (column charger, CHARGERS): ladeart, power and dc;
    station size from the column station_points where given, else the assumed size of its ladeart (sizes);
    accessibility and open_24h from their columns where given, else ACCESSIBILITY and OPEN_24H.
    """
    unknown = sorted(set(rows["charger"]) - set(CHARGERS))
    if unknown:
        raise ValueError(f"unknown charger types {unknown}; expected {list(CHARGERS)}")
    out = rows.copy()
    for key in ("ladeart", "max_power_kw", "dc"):
        out[key] = out["charger"].map({ch: attrs[key] for ch, attrs in CHARGERS.items()})
    out["dc"] = out["dc"].astype(bool)
    lacking = sorted(set(out["ladeart"]) - set(sizes))
    if lacking:
        raise ValueError(f"no training points of ladeart {lacking} for the assumed station size")
    size = out["ladeart"].map(sizes).astype(float)
    given = pd.to_numeric(out["station_points"], errors="coerce") if "station_points" in out else None
    out["station_points"] = size if given is None else given.fillna(size).astype(float)
    out["station_dc_points"] = out["station_points"].where(out["dc"], 0.0)
    out["accessibility"] = out["accessibility"].fillna(ACCESSIBILITY) if "accessibility" in out else ACCESSIBILITY
    out["open_24h"] = (np.where(pd.isna(out["open_24h"]), OPEN_24H, out["open_24h"]).astype(bool)
                       if "open_24h" in out else OPEN_24H)
    return out


def build(cells: pd.DataFrame, points: pd.DataFrame, cp: pd.DataFrame, hectares: pd.DataFrame,
          pois: dict[str, np.ndarray], roads: pd.DataFrame, jobs: pd.DataFrame) -> pd.DataFrame:
    """The candidates table (one row per cell and charger), without writing it."""
    base = location_features(site_locations(cells, hectares), cells, cp)
    rows = pd.concat([base.assign(charger=ch) for ch in CHARGERS], ignore_index=True)
    c = new_point_attributes(rows, station_sizes(points))
    c["site_id"] = None  # a new point has no site yet: every measured site counts
    c = c.join(site_features(c[["E", "N", "ladeart", "site_id", "cp_other_1000m"]], points, hectares, pois,
                             roads, jobs))
    c = c.drop(columns=["site_id"])
    first = ["cell_id", "charger", "ladeart", "E", "N", "site_method"]
    return c[first + [col for col in c.columns if col not in first]]


def check(c: pd.DataFrame, cells: pd.DataFrame, points: pd.DataFrame) -> None:
    """Stop before writing if the table does not fit the training table or the cells."""
    problems = []
    if len(c) != len(cells) * len(CHARGERS) or c.duplicated(["cell_id", "charger"]).any():
        problems.append("not exactly one row per cell and charger")
    shared = [col for col in points.columns if col in c.columns]
    model_cols = [col for col in c.columns if col not in ("charger", "site_method")]
    missing = sorted(set(model_cols) - set(points.columns))
    if missing:
        problems.append(f"columns not in points.parquet: {missing}")
    lacking = sorted(set(points.columns) - POINTS_ONLY - set(c.columns))
    if lacking:
        problems.append(f"features of points.parquet missing here: {lacking} "
                        "(e.g. a POI layer present when points.parquet was built; rebuild both)")
    bad_types = [col for col in shared if pd.api.types.is_numeric_dtype(c[col]) != pd.api.types.is_numeric_dtype(points[col])]
    if bad_types:
        problems.append(f"numeric in one table but not the other: {bad_types}")
    if (c[["cp_other_cell", "cp_other_3x3", "cp_other_1000m"]] < 0).any().any():
        problems.append("negative competition counts")
    if problems:
        raise ValueError("candidates table not written: " + "; ".join(problems))


def main() -> None:
    t0 = time.time()
    for f, script in ((CELLS, "build_cells.py"), (POINTS, "build_points.py")):
        if not f.exists():
            sys.exit(f"missing {f}; run scripts/{script} first")
    cells = pd.read_parquet(CELLS)
    points = pd.read_parquet(POINTS)
    c = build(cells, points, charging_points(), read_hectares(), read_pois(), read_roads(), read_jobs())
    check(c, cells, points)
    OUT.mkdir(parents=True, exist_ok=True)
    c.to_parquet(OUT / "candidates.parquet", index=False)

    # ---- checks
    print("\n" + "=" * 72 + "\nCHECKS\n" + "=" * 72)
    print(f"cells {len(cells):,} × chargers {len(CHARGERS)} = {len(c):,} rows | "
          f"site: {c.drop_duplicates('cell_id')['site_method'].value_counts().to_dict()}")
    print(f"assumed station size: {station_sizes(points)}")
    t = points[points["use_for_training"]]
    cmp = pd.DataFrame({
        "train_nb_1km": t.groupby("ladeart")["nb_n_1km_same"].apply(lambda x: (x > 0).mean()),
        "cand_nb_1km": c.groupby("ladeart")["nb_n_1km_same"].apply(lambda x: (x > 0).mean()),
        "train_knn_km": t.groupby("ladeart")["nb_dist_knn_km"].median(),
        "cand_knn_km": c.groupby("ladeart")["nb_dist_knn_km"].median(),
        "train_pop_1km": t.groupby("ladeart")["pop_1km"].median(),
        "cand_pop_1km": c.groupby("ladeart")["pop_1km"].median(),
    }).round(2)
    print("training points vs candidates (share with a neighbour within 1 km, median distance of the "
          f"k nearest, median residents within 1 km):\n{cmp.to_string()}")
    nan = c.isna().sum()
    print(f"missing values: {nan[nan > 0].to_dict()}")
    print(f"\nruntime {time.time() - t0:.0f} s | data/candidates/candidates.parquet "
          f"{(OUT / 'candidates.parquet').stat().st_size / 1e6:.2f} MB, {c.shape[1]} columns")


if __name__ == "__main__":
    main()
