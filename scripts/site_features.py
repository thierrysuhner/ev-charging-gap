#!/usr/bin/env python3
"""
Features of a charging site that depend on its exact location, computed the same way for the
training table (scripts/build_points.py, existing points) and the candidates table
(scripts/build_candidates.py, an imagined new point per cell and charger type). Column
documentation: docs/candidates_schema.md, section C.

- Neighbour occupancy: measured occupancy of OTHER sites nearby (the neighbour rule and a
  k-nearest version that always exists, with its distance as a measure of how far one must look).
  A site is a group of charging points at one place (site_ids): an SFOE "station" is often just one
  pillar of a larger installation, and its neighbour pillars would give away its own occupancy.
- Demand around the site: residents, BEV and BEV without home charging within a radius
  (data/cells/hectares.parquet from scripts/build_cells.py).
- Points of interest within a small radius (OpenStreetMap, data/lv95/osm_*.csv).
- Roads (since B-v2.3): distance to the nearest motorway carriageway and to the nearest motorway ramp or
  junction (a proxy for the next exit), and the highest car traffic on a road within 300 m (national passenger
  transport model NPVM 2017+, data/traffic_npvm/).
- Jobs (since B-v2.3): employees within 300 m and 1 km, retail employees within 1 km (FSO STATENT 2023 per
  hectare, data/statent/).

The features need only pandas, numpy and scipy (also in the app); reading the road network needs pyogrio and
shapely (pipeline only). Import has no side effects.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

_HERE = Path(__file__).resolve().parent
ROOT = (_HERE.parent if _HERE.name == "scripts" else _HERE) / "data"
HECTARES = ROOT / "cells" / "hectares.parquet"
LV95 = ROOT / "lv95"
NPVM = ROOT / "traffic_npvm" / "Belastungswerte_Strasse_Schweiz_NPVM_2017+.gpkg"
STATENT = ROOT / "statent" / "statent_hectare.zip"

SITE_RADIUS_M = 50           # points closer than this (chained) belong to the same site
NB_RADIUS_M = 1000           # neighbour rule
NB_K = 5                     # k nearest stations of the same ladeart
NB_MIN_DIST_M = 100          # distance floor for the inverse-distance weights
DEMAND_RADIUS_M = 1000
POI_RADIUS_M = 300
POI_LAYERS = {
    "parking_public": "osm_parking_public.csv",
    "parking_customers": "osm_parking_customers.csv",
    "supermarkets": "osm_supermarkets.csv",
    "fuel_stations": "osm_fuel_stations.csv",
    "food": "osm_poi_food_and_beverage_services.csv",  # optional (scripts/extract_osm_poi.py)
}

# roads (NPVM 2017+): link types 0–19 are the motorway network; carriageways have a capacity of at least 3500
# vehicles per hour, ramps and junctions less. Lines are cut into points every 50 m; traffic counts at the
# midpoint of a link. Whole metres and cars, so the app's bundle holds exactly the values of the pipeline.
MOTORWAY_TYPES = 20
MAIN_CAPACITY = 3500
ROAD_STEP_M = 50.0
TRAFFIC_RADIUS_M = 300
ROAD_KINDS = ["motorway", "ramp", "traffic"]
# jobs (STATENT): E_KOORD / N_KOORD are the south-west corners of the hectares; values below 4 are shown as 4
HECTARE_HALF_M = 50
JOBS_NEAR_M, JOBS_WIDE_M = 300, 1000
STATENT_COLUMNS = {"E_KOORD": "E", "N_KOORD": "N", "B08EMPT": "jobs", "B0847EMP": "retail_jobs"}

NEIGHBOUR_COLUMNS = ["nb_occ_1km_same", "nb_n_1km_same", "nb_occ_1km_all", "nb_occ_knn_same",
                     "nb_dist_knn_km", "nb_charges_1km_same"]
DEMAND_COLUMNS = ["pop_1km", "ev_bev_1km", "ev_no_home_1km"]
ROAD_COLUMNS = ["dist_motorway_km", "dist_ramp_km", "dwv_max_300m"]
JOB_COLUMNS = ["jobs_300m", "jobs_1km", "retail_jobs_1km"]


# ------------------------------------------------------------------ helpers
def _ball_sums(tree: cKDTree, values: np.ndarray, xy: np.ndarray, r: float) -> np.ndarray:
    """Σ values of the tree points within r of each query point (vectorised over the hit lists)."""
    hits = tree.query_ball_point(xy, r)
    lengths = np.fromiter((len(h) for h in hits), int, len(hits))
    if lengths.sum() == 0:
        return np.zeros(len(xy))
    idx = np.concatenate([np.asarray(h, int) for h in hits])
    owner = np.repeat(np.arange(len(xy)), lengths)
    return np.bincount(owner, weights=values[idx], minlength=len(xy))


def _ball_max(tree: cKDTree, values: np.ndarray, xy: np.ndarray, r: float) -> np.ndarray:
    """Highest value (>= 0) of the tree points within r of each query point, 0 where there is none."""
    out = np.zeros(len(xy))
    if len(xy) == 0 or tree.n == 0:
        return out
    hits = tree.query_ball_point(xy, r)
    lengths = np.fromiter((len(h) for h in hits), int, len(hits))
    if lengths.sum():
        idx = np.concatenate([np.asarray(h, int) for h in hits])
        np.maximum.at(out, np.repeat(np.arange(len(xy)), lengths), values[idx])
    return out


def site_ids(cp: pd.DataFrame, radius: float = SITE_RADIUS_M) -> pd.Series:
    """
    Site of every charging point (index of cp -> site label): points within `radius` of each other,
    chained, plus all points of the same station form one site. Label = smallest evse_id of the
    site, so it does not depend on the row order. cp needs evse_id, station_id, E, N.
    In the SFOE data (Nov 2026): 11'393 stations form 5'746 sites; the largest has 75 points.
    """
    if len(cp) == 0:
        return pd.Series(dtype=object, index=cp.index, name="site_id")
    xy = cp[["E", "N"]].to_numpy(float)
    pairs = cKDTree(xy).query_pairs(radius, output_type="ndarray").reshape(-1, 2)
    idx = np.arange(len(cp))
    first = pd.Series(idx).groupby(pd.factorize(cp["station_id"])[0]).transform("first").to_numpy()
    rows, cols = np.r_[pairs[:, 0], idx], np.r_[pairs[:, 1], first]
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(cp), len(cp)))
    label = connected_components(graph, directed=False)[1]
    name = pd.Series(cp["evse_id"].to_numpy()).groupby(label).transform("min").to_numpy()
    return pd.Series(name, index=cp.index, name="site_id")


def stations(points: pd.DataFrame, target: str, use: str) -> pd.DataFrame:
    """
    Measured sites per ladeart: mean target of the site's usable points, location = mean of their
    coordinates. One row per (site_id, ladeart). A site counts once, however many points and
    stations it has, so a hub of 20 points does not outweigh its neighbours (neighbour rule =
    mean over sites).
    """
    p = points[points[use].astype(bool) & points[target].notna()]
    return (p.groupby(["site_id", "ladeart"], as_index=False)
             .agg(E=("E", "mean"), N=("N", "mean"), value=(target, "mean")))


def _radius_mean(st: pd.DataFrame, xy: np.ndarray, own: np.ndarray, r: float) -> tuple[np.ndarray, np.ndarray]:
    """Mean value and number of sites within r, leaving out the own site."""
    mean = np.full(len(xy), np.nan)
    count = np.zeros(len(xy), int)
    if len(st) == 0 or len(xy) == 0:
        return mean, count
    tree = cKDTree(st[["E", "N"]].to_numpy(float))
    hits = tree.query_ball_point(xy, r)
    lengths = np.fromiter((len(h) for h in hits), int, len(hits))
    if lengths.sum() == 0:
        return mean, count
    idx = np.concatenate([np.asarray(h, int) for h in hits])
    owner = np.repeat(np.arange(len(xy)), lengths)
    other = st["site_id"].to_numpy()[idx] != own[owner]
    idx, owner = idx[other], owner[other]
    count = np.bincount(owner, minlength=len(xy))
    total = np.bincount(owner, weights=st["value"].to_numpy(float)[idx], minlength=len(xy))
    ok = count > 0
    mean[ok] = total[ok] / count[ok]
    return mean, count


def _knn(st: pd.DataFrame, xy: np.ndarray, own: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Inverse-distance weighted mean of the k nearest other sites and their mean distance (km)."""
    occ = np.full(len(xy), np.nan)
    dist = np.full(len(xy), np.nan)
    if len(st) == 0 or len(xy) == 0:
        return occ, dist
    kk = min(k + 1, len(st))  # one extra: the own site is at most one row per ladeart
    tree = cKDTree(st[["E", "N"]].to_numpy(float))
    d, i = tree.query(xy, k=kk)
    d, i = d.reshape(len(xy), kk), i.reshape(len(xy), kk)
    other = st["site_id"].to_numpy()[i] != own[:, None]
    # keep the first k other sites per row
    rank = np.cumsum(other, axis=1)
    keep = other & (rank <= k)
    w = np.where(keep, 1 / np.maximum(d, NB_MIN_DIST_M), 0.0)
    val = st["value"].to_numpy(float)[i]
    n = keep.sum(axis=1)
    ok = n > 0
    occ[ok] = (w * val).sum(axis=1)[ok] / w.sum(axis=1)[ok]
    dist[ok] = np.where(keep, d, 0).sum(axis=1)[ok] / n[ok] / 1000
    return occ, dist


# ------------------------------------------------------------------ the three feature groups
def neighbour_features(sites: pd.DataFrame, reference: pd.DataFrame,
                       target: str = "occupied_share_12m", use: str = "use_for_training") -> pd.DataFrame:
    """
    sites: E, N, ladeart, site_id (None/NaN for a new point). reference: the training table
    (points.parquet) with site_id, ladeart, E, N, the targets and the use_* filters. The own site is
    always left out (not only the own station: other pillars at the same place give it away).
    """
    xy = sites[["E", "N"]].to_numpy(float)
    own = sites["site_id"].astype(object).where(sites["site_id"].notna(), "__new__").to_numpy()
    lad = sites["ladeart"].to_numpy()
    occ = stations(reference, target, use)
    chg = stations(reference, "charges_per_day", "use_for_charges")
    out = pd.DataFrame(index=sites.index, columns=NEIGHBOUR_COLUMNS, dtype=float)
    for la in pd.unique(lad):
        m = lad == la
        so, sc = occ[occ["ladeart"] == la], chg[chg["ladeart"] == la]
        mean, n = _radius_mean(so, xy[m], own[m], NB_RADIUS_M)
        out.loc[m, "nb_occ_1km_same"] = mean
        out.loc[m, "nb_n_1km_same"] = n
        knn, dist = _knn(so, xy[m], own[m], NB_K)
        out.loc[m, "nb_occ_knn_same"] = knn
        out.loc[m, "nb_dist_knn_km"] = dist
        out.loc[m, "nb_charges_1km_same"] = _radius_mean(sc, xy[m], own[m], NB_RADIUS_M)[0]
    out["nb_occ_1km_all"] = _radius_mean(occ, xy, own, NB_RADIUS_M)[0]
    out["nb_n_1km_same"] = out["nb_n_1km_same"].astype(int)
    return out


def fold_neighbour_features(points: pd.DataFrame, train: pd.Series | np.ndarray) -> pd.DataFrame:
    """
    Neighbour columns for spatial cross-validation: recomputed for every point with only the
    training fold as reference, so a test point never sees the occupancy of its own test region.
    The stored nb_* columns in points.parquet use all usable points; that is right for the final
    model and for validation by site, but leaks the test region when folds are 10 km blocks or
    cantons. Call once per fold and replace the nb_* columns:

        X[NEIGHBOUR_COLUMNS] = fold_neighbour_features(points, points["fold_block_10km"] != test_block)
    """
    train = np.asarray(train, bool)
    return neighbour_features(points[["E", "N", "ladeart", "site_id"]], points[train])


def demand_features(sites: pd.DataFrame, hectares: pd.DataFrame) -> pd.DataFrame:
    """Residents, BEV and BEV without home charging within DEMAND_RADIUS_M of each site."""
    tree = cKDTree(hectares[["E", "N"]].to_numpy(float))
    xy = sites[["E", "N"]].to_numpy(float)
    return pd.DataFrame({
        "pop_1km": _ball_sums(tree, hectares["pop"].to_numpy(float), xy, DEMAND_RADIUS_M),
        "ev_bev_1km": _ball_sums(tree, hectares["ev_bev"].to_numpy(float), xy, DEMAND_RADIUS_M),
        "ev_no_home_1km": _ball_sums(tree, hectares["ev_no_home"].to_numpy(float), xy, DEMAND_RADIUS_M),
    }, index=sites.index)


def poi_features(sites: pd.DataFrame, pois: dict[str, np.ndarray]) -> pd.DataFrame:
    """Number of POIs per layer within POI_RADIUS_M (pois: layer -> array of LV95 coordinates)."""
    xy = sites[["E", "N"]].to_numpy(float)
    out = pd.DataFrame(index=sites.index)
    for name, coords in pois.items():
        col = f"poi_{name}_300m"
        out[col] = (cKDTree(coords).query_ball_point(xy, POI_RADIUS_M, return_length=True)
                    if len(coords) else 0)
    return out


def road_features(sites: pd.DataFrame, roads: pd.DataFrame) -> pd.DataFrame:
    """
    Distance (km) to the nearest motorway carriageway and to the nearest ramp or junction, and the highest car
    traffic (DWV_PW, cars per weekday) on a link whose midpoint is within TRAFFIC_RADIUS_M (0 if none).
    roads: kind (ROAD_KINDS), E, N, dwv, as read_roads() writes it.
    """
    xy = sites[["E", "N"]].to_numpy(float)
    out = pd.DataFrame(index=sites.index)
    kind = roads["kind"].astype(str).to_numpy()
    for k, col in (("motorway", "dist_motorway_km"), ("ramp", "dist_ramp_km")):
        pts = roads.loc[kind == k, ["E", "N"]].to_numpy(float)
        out[col] = cKDTree(pts).query(xy)[0] / 1000 if len(pts) and len(xy) else np.nan
    t = roads[kind == "traffic"]
    out["dwv_max_300m"] = _ball_max(cKDTree(t[["E", "N"]].to_numpy(float).reshape(-1, 2)),
                                    t["dwv"].to_numpy(float), xy, TRAFFIC_RADIUS_M)
    return out


def job_features(sites: pd.DataFrame, jobs: pd.DataFrame) -> pd.DataFrame:
    """Employees within 300 m and 1 km and retail employees within 1 km (jobs: E, N, jobs, retail_jobs per hectare)."""
    tree = cKDTree(jobs[["E", "N"]].to_numpy(float).reshape(-1, 2))
    xy = sites[["E", "N"]].to_numpy(float)
    total, retail = jobs["jobs"].to_numpy(float), jobs["retail_jobs"].to_numpy(float)
    return pd.DataFrame({"jobs_300m": _ball_sums(tree, total, xy, JOBS_NEAR_M),
                         "jobs_1km": _ball_sums(tree, total, xy, JOBS_WIDE_M),
                         "retail_jobs_1km": _ball_sums(tree, retail, xy, JOBS_WIDE_M)}, index=sites.index)


# ------------------------------------------------------------------ readers and the one entry point
def read_hectares(path: Path = HECTARES) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"missing {path}; run scripts/build_cells.py first")
    return pd.read_parquet(path)


def read_pois(folder: Path = LV95) -> dict[str, np.ndarray]:
    """OSM layers in Switzerland; the food layer only if scripts/extract_osm_poi.py has run."""
    pois = {}
    for name, file in POI_LAYERS.items():
        f = folder / file
        if not f.exists():
            if name == "food":
                continue
            raise SystemExit(f"missing {f}; run scripts/extract_osm.py and scripts/to_lv95.py")
        d = pd.read_csv(f, usecols=lambda c: c in {"E", "N", "in_switzerland_box"}, low_memory=False)
        if "in_switzerland_box" in d:
            d = d[d["in_switzerland_box"].astype(bool)]
        pois[name] = d[["E", "N"]].dropna().to_numpy(float)
    return pois


def read_roads(path: Path = NPVM) -> pd.DataFrame:
    """
    Road inputs from the NPVM file: points every 50 m along the motorway carriageways (kind motorway) and the
    ramps and junctions (ramp), and the midpoint of every link with car traffic (traffic, dwv = DWV_PW). Whole
    metres and cars; one row per kind and place (the highest traffic). Columns kind, E, N, dwv.
    """
    import pyogrio
    import shapely

    if not path.exists():
        raise SystemExit(f"missing {path}; run scripts/download_ev_data.py")
    g = pyogrio.read_dataframe(path, columns=["TYPENO", "CAPPRT", "DWV_PW"])
    geom = np.asarray(g.geometry.values)
    motorway = pd.to_numeric(g["TYPENO"]).to_numpy() < MOTORWAY_TYPES
    capacity = pd.to_numeric(g["CAPPRT"]).to_numpy(float)
    dwv = pd.to_numeric(g["DWV_PW"]).fillna(0).to_numpy(float)

    def along(mask: np.ndarray) -> np.ndarray:
        return shapely.get_coordinates(shapely.segmentize(geom[mask], ROAD_STEP_M))

    mid = shapely.line_interpolate_point(geom, 0.5, normalized=True)
    parts = [pd.DataFrame(along(motorway & (capacity >= MAIN_CAPACITY)), columns=["E", "N"]).assign(kind="motorway"),
             pd.DataFrame(along(motorway & (capacity < MAIN_CAPACITY)), columns=["E", "N"]).assign(kind="ramp"),
             pd.DataFrame({"E": shapely.get_x(mid), "N": shapely.get_y(mid), "kind": "traffic", "dwv": dwv})]
    r = pd.concat(parts, ignore_index=True).dropna(subset=["E", "N"])
    r["dwv"] = r["dwv"].fillna(0.0)
    r[["E", "N", "dwv"]] = r[["E", "N", "dwv"]].round()
    r = r[r["kind"].ne("traffic") | r["dwv"].gt(0)]
    r = r.groupby(["kind", "E", "N"], as_index=False)["dwv"].max()
    return pd.DataFrame({"kind": pd.Categorical(r["kind"], categories=ROAD_KINDS), "E": r["E"].astype("int32"),
                         "N": r["N"].astype("int32"), "dwv": r["dwv"].astype("int32")})


def read_jobs(path: Path = STATENT) -> pd.DataFrame:
    """Employees and retail employees (NOGA 47) per hectare from the STATENT zip, at the hectare centre (LV95)."""
    import zipfile

    if not path.exists():
        raise SystemExit(f"missing {path}; run scripts/download_ev_data.py --only extra")
    with zipfile.ZipFile(path) as z:
        member = next(n for n in z.namelist() if n.upper().startswith("STATENT_2") and n.endswith(".csv"))
        with z.open(member) as fh:
            d = pd.read_csv(fh, sep=";", usecols=list(STATENT_COLUMNS)).rename(columns=STATENT_COLUMNS)
    values = d[["jobs", "retail_jobs"]].apply(pd.to_numeric, errors="coerce").fillna(0).astype("int32")
    return pd.DataFrame({"E": (d["E"] + HECTARE_HALF_M).astype("int32"), "N": (d["N"] + HECTARE_HALF_M).astype("int32"),
                         "jobs": values["jobs"], "retail_jobs": values["retail_jobs"]})


def site_features(sites: pd.DataFrame, reference: pd.DataFrame | None, hectares: pd.DataFrame,
                  pois: dict[str, np.ndarray], roads: pd.DataFrame, jobs: pd.DataFrame) -> pd.DataFrame:
    """
    All location features for sites (E, N, ladeart, site_id, cp_other_1000m). The same call in
    build_points.py, build_candidates.py and the live prediction of the app (live_model.py), so
    training and prediction compute them identically. Without a reference (the app has no measured
    occupancy) the neighbour columns are left out; the model of the app does not use them.
    roads and jobs as read_roads() and read_jobs() return them.
    """
    out = neighbour_features(sites, reference) if reference is not None else pd.DataFrame(index=sites.index)
    out = (out.join(demand_features(sites, hectares)).join(poi_features(sites, pois))
           .join(road_features(sites, roads)).join(job_features(sites, jobs)))
    out["ev_no_home_per_cp_1km"] = out["ev_no_home_1km"] / (sites["cp_other_1000m"] + 1)
    return out
