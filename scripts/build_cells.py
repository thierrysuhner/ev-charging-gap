#!/usr/bin/env python3
"""
Build the 1 km cell table and the municipality table the app reads (data contract in
app/backend/config.py, CELL_COLUMNS). Column documentation: docs/cells_schema.md.

Reads   data/population_statpop/statpop_hectare.zip           residents per hectare (2022)
        data/boundaries/swissboundaries3d_*.gpkg.zip           municipalities (2026)
        data/bfe_demand_scenarios/*.zip                        BEV/PHEV stock, share without home charging
        data/traffic_npvm/Belastungswerte_*.gpkg               cars per weekday per road segment
        data/lv95/charging_points.csv, osm_*.csv
Writes  data/cells/cells.parquet, municipalities.parquet, hectares.parquet

Municipality mergers between the SFOE data (municipalities of ~2023) and the 2026 boundaries are
resolved with BFS_PREDECESSORS from municipalities.py, so model and app use the same mapping.

Run:   python3 scripts/build_cells.py
Needs pandas, numpy, geopandas, pyogrio, pyarrow, pyproj, shapely, scipy.
"""
from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

try:
    import resource
except ImportError:  # Windows: only used for the memory line at the end
    resource = None

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree

_HERE = Path(__file__).resolve().parent
PROJECT = (_HERE.parent if _HERE.name == "scripts" else _HERE)
sys.path.insert(0, str(PROJECT / "scripts"))
sys.path.insert(0, str(PROJECT / "app" / "backend"))

from municipalities import BASELINE_SCENARIO, BFS_PREDECESSORS, SCENARIO_COLUMNS, boundary_uri  # noqa: E402
from config import CELL_COLUMNS, KANTONE  # noqa: E402
from charging_data import LV95, ROOT, charging_points  # noqa: E402

OUT = ROOT / "cells"
STATPOP_ZIP = ROOT / "population_statpop" / "statpop_hectare.zip"
STATPOP_MEMBER = "ag-b-00.03-vz2022statpop/STATPOP2022.csv"
VEHICLES_ZIP = ROOT / "bfe_demand_scenarios" / "Weiterf_hrende_Informationen_Fahrzeuge.csv.zip"
AVAILABILITY_ZIP = ROOT / "bfe_demand_scenarios" / "Weiterf_hrende_Informationen_Ladeverf_gbarkeit.csv.zip"
NPVM = ROOT / "traffic_npvm" / "Belastungswerte_Strasse_Schweiz_NPVM_2017+.gpkg"
YEAR = 2025
CELL = 1000  # m
OSM_LAYERS = {"parking_public": "osm_parking_public.csv", "parking_customers": "osm_parking_customers.csv",
              "supermarkets": "osm_supermarkets.csv", "fuel_stations": "osm_fuel_stations.csv"}
CHECK_CELLS = {"Basel, Sevogelstrasse": "2612_1266", "Zürich, Bahnhofstrasse": "2683_1247"}


def cell_ids(e: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ce = np.floor(np.asarray(e, float) / CELL).astype(int)
    cn = np.floor(np.asarray(n, float) / CELL).astype(int)
    return ce, cn, np.char.add(np.char.add(ce.astype(str), "_"), cn.astype(str))


def log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


# ------------------------------------------------------------------ municipalities
def read_municipalities() -> gpd.GeoDataFrame:
    """2026 political municipalities of Switzerland (no Liechtenstein, no lake areas)."""
    gdf = gpd.read_file(boundary_uri(), layer="tlm_hoheitsgebiet",
                        columns=["bfs_nummer", "name", "kantonsnummer", "icc", "objektart"])
    gdf = gdf[gdf["icc"].eq("CH") & gdf["objektart"].eq("Gemeindegebiet")].copy()
    gdf["bfs_nummer"] = gdf["bfs_nummer"].astype(int)
    gdf["kanton"] = gdf["kantonsnummer"].astype(int).map(lambda k: KANTONE[k - 1])
    gdf = gdf.rename(columns={"name": "gemeinde"})
    gdf["geometry"] = shapely.force_2d(gdf.geometry.values)
    assert gdf["bfs_nummer"].is_unique, "BFS numbers in the boundary layer are not unique"
    return gdf[["bfs_nummer", "gemeinde", "kanton", "geometry"]].reset_index(drop=True)


def sfoe_municipal_values(current_bfs: set[int]) -> tuple[pd.DataFrame, dict]:
    """BEV, PHEV and share without home charging per current (2026) municipality."""
    with zipfile.ZipFile(VEHICLES_ZIP) as z, z.open("Fahrzeugbestand_PW_Gemeinden.csv") as f:
        veh = pd.read_csv(f)
    with zipfile.ZipFile(AVAILABILITY_ZIP) as z, z.open("Anteil_BEV_kein_Heim_Gemeinden.csv") as f:
        avail = pd.read_csv(f)
    veh = veh[veh["Jahr"].eq(YEAR) & veh["Antrieb"].isin(["BEV", "PHEV"])]
    stock = veh.pivot(index="Region_ID", columns="Antrieb", values="Anzahl_Fahrzeugbestand_Personenwagen")
    avail = avail[avail["Jahr"].eq(YEAR) & avail["Ladewelt"].isin(SCENARIO_COLUMNS)]
    shares = avail.pivot(index="Region_ID", columns="Ladewelt", values="Anteil_kein_Heim")
    src = stock.join(shares, how="outer").fillna({"BEV": 0, "PHEV": 0})
    incomplete = src[(src["BEV"] > 0) & src[list(SCENARIO_COLUMNS)].isna().any(axis=1)]
    if len(incomplete):  # a missing share must not silently become 0 (= everyone charges at home)
        raise ValueError(f"no-home shares missing for Region_IDs with BEV stock: {incomplete.index.tolist()}")

    # source Region_ID -> current BFS number (mergers), everything else maps to itself
    to_current = {s: cur for cur, srcs in BFS_PREDECESSORS.items() for s in srcs}
    src["bfs_nummer"] = [to_current.get(int(i), int(i)) for i in src.index]
    unmapped = src[~src["bfs_nummer"].isin(current_bfs)]
    for sc in SCENARIO_COLUMNS:  # BEV-weighted share over merged predecessors
        src[f"w_{sc}"] = src[sc] * src["BEV"].where(src["BEV"] > 0, 1e-9)
    src["w"] = src["BEV"].where(src["BEV"] > 0, 1e-9)
    g = src[src["bfs_nummer"].isin(current_bfs)].groupby("bfs_nummer").sum(numeric_only=True)
    out = pd.DataFrame({"ev_bev": g["BEV"], "ev_phev": g["PHEV"]})
    scen = pd.DataFrame({sc: g[f"w_{sc}"] / g["w"] for sc in SCENARIO_COLUMNS})
    # same definition as the model (municipalities.BASELINE_SCENARIO); mean and range extra
    baseline = next(k for k, v in SCENARIO_COLUMNS.items() if v == BASELINE_SCENARIO)
    out["share_no_home_charging"] = scen[baseline]
    out["share_no_home_charging_mean"] = scen.mean(axis=1)
    out["share_no_home_charging_min"] = scen.min(axis=1)
    out["share_no_home_charging_max"] = scen.max(axis=1)
    diag = {"bev_file_total": float(stock["BEV"].sum()), "phev_file_total": float(stock["PHEV"].sum()),
            "unmapped_region_ids": unmapped.index.tolist(), "unmapped_bev": float(unmapped["BEV"].sum())}
    return out.reset_index(), diag


# ------------------------------------------------------------------ population and EV allocation
def hectares(munis: gpd.GeoDataFrame) -> tuple[pd.DataFrame, dict]:
    """Inhabited hectares with their 1 km cell and municipality (hectare centre, else nearest)."""
    with zipfile.ZipFile(STATPOP_ZIP) as z, z.open(STATPOP_MEMBER) as f:
        h = pd.read_csv(f, sep=";", usecols=["E_KOORD", "N_KOORD", "B22BTOT"])
    total = int(h["B22BTOT"].sum())
    h = h[h["B22BTOT"] > 0].reset_index(drop=True)
    pts = gpd.GeoDataFrame(h, geometry=gpd.points_from_xy(h["E_KOORD"] + 50, h["N_KOORD"] + 50),
                           crs="EPSG:2056")
    j = gpd.sjoin(pts, munis[["bfs_nummer", "geometry"]], how="left", predicate="within")
    j = j[~j.index.duplicated()]
    miss = j["bfs_nummer"].isna()
    if miss.any():
        near = gpd.sjoin_nearest(pts[miss], munis[["bfs_nummer", "geometry"]], distance_col="d")
        near = near[~near.index.duplicated()]
        j.loc[miss, "bfs_nummer"] = near["bfs_nummer"]
    h["bfs_nummer"] = j["bfs_nummer"].astype(int).values
    h["cell_e"], h["cell_n"], h["cell_id"] = cell_ids(h["E_KOORD"], h["N_KOORD"])
    return h, {"statpop_total": total, "hectares_by_nearest": int(miss.sum()),
               "pop_by_nearest": int(h.loc[miss.values, "B22BTOT"].sum())}


SHARE_COLUMNS = ["share_no_home_charging", "share_no_home_charging_mean",
                 "share_no_home_charging_min", "share_no_home_charging_max"]


def hectare_values(h: pd.DataFrame, mv: pd.DataFrame) -> pd.DataFrame:
    """Municipal SFOE values per inhabited hectare: EVs split by the hectare's share of residents
    (Wert_Hektare = Wert_Gemeinde × Einwohner_Hektare / Einwohner_Gemeinde), shares as in the municipality."""
    h = h.merge(mv, on="bfs_nummer", how="left")
    w = h["B22BTOT"] / h.groupby("bfs_nummer")["B22BTOT"].transform("sum")
    h["ev_bev"] = h["ev_bev"].fillna(0) * w
    h["ev_phev"] = h["ev_phev"].fillna(0) * w
    return h


def hectare_table(h: pd.DataFrame) -> pd.DataFrame:
    """Small hectare table for radius features (scripts/site_features.py): hectare centre in LV95,
    residents, BEV and BEV without home charging (scenario Flexibel)."""
    return pd.DataFrame({
        "E": h["E_KOORD"] + 50, "N": h["N_KOORD"] + 50, "cell_id": h["cell_id"],
        "pop": h["B22BTOT"], "ev_bev": h["ev_bev"],
        "ev_no_home": h["ev_bev"] * h["share_no_home_charging"].fillna(0),
    })


def allocate(h: pd.DataFrame) -> pd.DataFrame:
    """
    Wert_Zelle = Σ_hectares Wert_Hektare (h from hectare_values).
    Shares (baseline, mean, min, max) are BEV-weighted over the hectares of the cell, all with the same
    weights, so min <= baseline <= max also holds in cells on municipality borders.
    """
    h = h.copy()
    for col in SHARE_COLUMNS:
        h[f"x_{col}"] = h[col] * h["ev_bev"]
    agg = {"pop": ("B22BTOT", "sum"), "ev_bev": ("ev_bev", "sum"), "ev_phev": ("ev_phev", "sum"),
           **{f"x_{col}": (f"x_{col}", "sum") for col in SHARE_COLUMNS}}
    c = h.groupby("cell_id").agg(**agg)
    for col in SHARE_COLUMNS:
        c[col] = (c.pop(f"x_{col}") / c["ev_bev"]).where(c["ev_bev"] > 0)
    return c


# ------------------------------------------------------------------ traffic (NPVM)
def traffic(t0: float) -> tuple[pd.DataFrame, dict]:
    """car_km_weekday (both directions) and max_dwv_pw (cross-section = both directions) per cell.
    Segments are clipped exactly to the 1 km grid."""
    df = pyogrio.read_dataframe(NPVM, columns=["NO", "LENGTH", "DWV_PW"])
    log(f"NPVM read: {len(df):,} directed segments", t0)
    pair_size = df.groupby("NO")["NO"].transform("size")
    cross = df.groupby("NO")["DWV_PW"].transform("sum").to_numpy(float)  # both directions
    g = df.geometry.values
    glen = shapely.length(g)
    b = shapely.bounds(g)
    e0, e1 = np.floor(b[:, 0] / CELL).astype(int), np.floor(b[:, 2] / CELL).astype(int)
    n0, n1 = np.floor(b[:, 1] / CELL).astype(int), np.floor(b[:, 3] / CELL).astype(int)
    single = ((e0 == e1) & (n0 == n1)) | (glen == 0)
    # crossing segments: every candidate cell of the bounding box, length share by intersection
    idx = np.flatnonzero(~single)
    nx, ny = e1[idx] - e0[idx] + 1, n1[idx] - n0[idx] + 1
    rep = np.repeat(idx, nx * ny)
    k = np.concatenate([np.arange(m) for m in nx * ny])
    ce = e0[rep] + k % np.repeat(nx, nx * ny)
    cn = n0[rep] + k // np.repeat(nx, nx * ny)
    inter = shapely.intersection(g[rep], shapely.box(ce * CELL, cn * CELL, (ce + 1) * CELL, (cn + 1) * CELL))
    frac = shapely.length(inter) / glen[rep]
    keep = frac > 0
    seg = np.concatenate([np.flatnonzero(single), rep[keep]])
    ce_all = np.concatenate([e0[single], ce[keep]])
    cn_all = np.concatenate([n0[single], cn[keep]])
    frac_all = np.concatenate([np.ones(single.sum()), frac[keep]])
    pw = df["DWV_PW"].to_numpy(float)
    ln = df["LENGTH"].to_numpy(float)
    parts = pd.DataFrame({"cell_e": ce_all, "cell_n": cn_all,
                          "car_km": pw[seg] * ln[seg] / 1000 * frac_all, "cross": cross[seg]})
    out = parts.groupby(["cell_e", "cell_n"]).agg(car_km_weekday=("car_km", "sum"), max_dwv_pw=("cross", "max"))
    out = out.reset_index()
    out["cell_id"] = out["cell_e"].astype(str) + "_" + out["cell_n"].astype(str)
    diag = {"segments": len(df), "segments_crossing_cells": int((~single).sum()),
            "segments_without_twin": int((pair_size != 2).sum()),
            "car_km_total": float((pw * ln / 1000).sum()), "car_km_in_cells": float(parts["car_km"].sum())}
    return out.set_index("cell_id")[["car_km_weekday", "max_dwv_pw"]], diag


# ------------------------------------------------------------------ points


def charging_features(cp: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    g = cp.groupby("cell_id")
    f = pd.DataFrame({"cp_total": g.size(), "cp_dc": g["dc"].sum(),
                      "cp_kw_sum": g["max_power_kw"].sum(min_count=1).fillna(0),
                      "cp_stations": g["station_id"].nunique()})
    f["cp_ac"] = f["cp_total"] - f["cp_dc"]
    out = f.reindex(cells.index).fillna(0)
    # 3×3 neighbourhood: shift the per-cell counts by -1..1 in both directions
    key = {(e, n): (t, d) for (e, n), t, d in zip(
        (tuple(map(int, c.split("_"))) for c in f.index), f["cp_total"], f["cp_dc"])}
    tot, dc = np.zeros(len(cells)), np.zeros(len(cells))
    for de in (-1, 0, 1):
        for dn in (-1, 0, 1):
            v = [key.get((e + de, n + dn), (0, 0)) for e, n in zip(cells["cell_e"], cells["cell_n"])]
            tot += [a for a, _ in v]
            dc += [b for _, b in v]
    out["cp_total_3x3"], out["cp_dc_3x3"] = tot, dc
    dcp = cp[cp["dc"]]
    d, _ = cKDTree(dcp[["E", "N"]].to_numpy()).query(cells[["x_center", "y_center"]].to_numpy())
    out["dist_nearest_dc_km"] = d / 1000
    return out


def osm_features() -> pd.DataFrame:
    cols = {}
    for name, file in OSM_LAYERS.items():
        d = pd.read_csv(LV95 / file, low_memory=False)
        d = d[d["in_switzerland_box"].astype(bool)]
        cols[name] = d.groupby("cell_id").size()
        if name.startswith("parking"):
            cap = pd.to_numeric(d["capacity"], errors="coerce")
            cap = cap.where(cap > 0)  # OSM has a few negative or zero capacities
            cols[f"{name}_capacity"] = cap.groupby(d["cell_id"]).sum(min_count=1)
    return pd.DataFrame(cols)


# ------------------------------------------------------------------ main
def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    munis = read_municipalities()
    log(f"municipalities: {len(munis):,}", t0)
    mv, sfoe_diag = sfoe_municipal_values(set(munis["bfs_nummer"]))
    log(f"SFOE values for {len(mv):,} municipalities", t0)
    h, pop_diag = hectares(munis)
    h = hectare_values(h, mv)
    by_cell_pop = allocate(h)
    hectare_table(h).to_parquet(OUT / "hectares.parquet", index=False)
    log(f"STATPOP: {len(h):,} inhabited hectares in {len(by_cell_pop):,} cells", t0)
    traf, traf_diag = traffic(t0)
    log(f"traffic in {len(traf):,} cells", t0)
    cp = charging_points()
    osm = osm_features()

    # ---- which cells: residents, traffic, charging points or parking, and touching Swiss territory
    cand = set(by_cell_pop.index) | set(traf.index[traf["car_km_weekday"] > 0]) | set(cp["cell_id"]) \
        | set(osm.index[osm[["parking_public", "parking_customers"]].fillna(0).sum(axis=1) > 0])
    cells = pd.DataFrame({"cell_id": sorted(cand)})
    en = cells["cell_id"].str.split("_", expand=True).astype(int)
    cells["cell_e"], cells["cell_n"] = en[0], en[1]
    cells["x_center"] = cells["cell_e"] * CELL + CELL / 2
    cells["y_center"] = cells["cell_n"] * CELL + CELL / 2
    boxes = gpd.GeoDataFrame(cells[["cell_id"]], crs="EPSG:2056", geometry=shapely.box(
        cells["cell_e"] * CELL, cells["cell_n"] * CELL, (cells["cell_e"] + 1) * CELL, (cells["cell_n"] + 1) * CELL))
    hit = gpd.sjoin(boxes, munis[["bfs_nummer", "geometry"]], predicate="intersects")
    cells = cells[cells["cell_id"].isin(hit["cell_id"])].reset_index(drop=True)
    dropped = len(cand) - len(cells)
    # municipality: the one containing the cell centre, else the one with the largest overlap
    centres = gpd.GeoDataFrame(cells[["cell_id"]], crs="EPSG:2056",
                               geometry=gpd.points_from_xy(cells["x_center"], cells["y_center"]))
    cj = gpd.sjoin(centres, munis[["bfs_nummer", "geometry"]], how="left", predicate="within")
    cj = cj[~cj.index.duplicated()]
    cells["bfs_nummer"] = cj["bfs_nummer"].values
    miss = cells["bfs_nummer"].isna()
    if miss.any():
        hm = hit[hit["cell_id"].isin(cells.loc[miss, "cell_id"])].copy()
        mg = munis.set_index("bfs_nummer").geometry
        hm["area"] = shapely.area(shapely.intersection(hm.geometry.values, mg.loc[hm["bfs_nummer"]].values))
        best = hm.sort_values("area").groupby("cell_id")["bfs_nummer"].last()
        cells.loc[miss, "bfs_nummer"] = cells.loc[miss, "cell_id"].map(best)
    cells["bfs_nummer"] = cells["bfs_nummer"].astype(int)
    cells = cells.merge(munis[["bfs_nummer", "gemeinde", "kanton"]], on="bfs_nummer", how="left")
    lon, lat = Transformer.from_crs(2056, 4326, always_xy=True).transform(cells["x_center"].values,
                                                                          cells["y_center"].values)
    cells["lat"], cells["lon"] = np.round(lat, 6), np.round(lon, 6)
    cells = cells.set_index("cell_id", drop=False)
    log(f"cells: {len(cells):,} ({dropped:,} candidate cells outside Switzerland dropped)", t0)

    # ---- features
    cells = cells.join(by_cell_pop)
    cells[["pop", "ev_bev", "ev_phev"]] = cells[["pop", "ev_bev", "ev_phev"]].fillna(0)
    # cells without residents or BEV: shares of the municipality of the cell centre
    for col in SHARE_COLUMNS:
        cells[col] = cells[col].fillna(cells["bfs_nummer"].map(mv.set_index("bfs_nummer")[col]))
    cells = cells.join(traf)
    cells[["car_km_weekday", "max_dwv_pw"]] = cells[["car_km_weekday", "max_dwv_pw"]].fillna(0)
    cells = cells.join(osm)
    for c in OSM_LAYERS:
        cells[c] = cells[c].fillna(0)
    cells = cells.join(charging_features(cp, cells))
    missing = [c for c in CELL_COLUMNS if c not in cells]
    assert not missing, f"contract columns missing: {missing}"
    extra = [c for c in cells.columns if c not in CELL_COLUMNS]
    cells = cells[list(CELL_COLUMNS) + extra].reset_index(drop=True)
    cells.to_parquet(OUT / "cells.parquet", index=False)

    # ---- municipality table
    # same points as the cell table (Liechtenstein left out): municipality containing the point,
    # nearest municipality only for points in Swiss cells that fall just outside every polygon
    cpi = cp[cp["cell_id"].isin(cells["cell_id"])]
    pts = gpd.GeoDataFrame(cpi[["dc"]], geometry=gpd.points_from_xy(cpi["E"], cpi["N"]), crs="EPSG:2056")
    pm = gpd.sjoin(pts, munis[["bfs_nummer", "geometry"]], how="left", predicate="within")
    pm = pm[~pm.index.duplicated()]
    out_poly = pm["bfs_nummer"].isna()
    if out_poly.any():
        near = gpd.sjoin_nearest(pts[out_poly], munis[["bfs_nummer", "geometry"]])
        pm.loc[out_poly, "bfs_nummer"] = near[~near.index.duplicated()]["bfs_nummer"]
    m = munis.drop(columns="geometry").merge(mv, on="bfs_nummer", how="left")
    m = m.merge(h.groupby("bfs_nummer")["B22BTOT"].sum().rename("pop"), on="bfs_nummer", how="left")
    m = m.merge(pm.groupby("bfs_nummer").agg(cp_total=("dc", "size"), cp_dc=("dc", "sum")),
                on="bfs_nummer", how="left")
    m[["pop", "cp_total", "cp_dc"]] = m[["pop", "cp_total", "cp_dc"]].fillna(0)
    lead = ["bfs_nummer", "gemeinde", "kanton", "pop", "ev_bev", "ev_phev", "share_no_home_charging",
            "cp_total", "cp_dc"]
    m = m[lead + [c for c in m.columns if c not in lead]].sort_values("bfs_nummer")
    m.to_parquet(OUT / "municipalities.parquet", index=False)

    # ---- checks
    print("\n" + "=" * 72 + "\nCHECKS\n" + "=" * 72)
    print(f"pop:      cells {cells['pop'].sum():,.0f} | STATPOP 2022 {pop_diag['statpop_total']:,} "
          f"| hectares assigned to nearest municipality: {pop_diag['hectares_by_nearest']} "
          f"({pop_diag['pop_by_nearest']:,} residents)")
    outside = cp[~cp["cell_id"].isin(cells["cell_id"])]
    print(f"cp_total: cells {cells['cp_total'].sum():,.0f} | municipalities {m['cp_total'].sum():,.0f} "
          f"| charging_points.csv in_switzerland_box {len(cp):,} "
          f"| in cells outside Swiss territory (e.g. Liechtenstein): {len(outside)} "
          f"{outside['evse_id'].tolist()}")
    off = ~cells["share_no_home_charging"].between(cells["share_no_home_charging_min"] - 1e-9,
                                                   cells["share_no_home_charging_max"] + 1e-9)
    print(f"share_no_home_charging ({BASELINE_SCENARIO}): cells outside their own [min, max] {int(off.sum())}")
    print(f"ev_bev:   cells {cells['ev_bev'].sum():,.0f} | municipalities {m['ev_bev'].sum():,.0f} "
          f"| BFE file {YEAR} {sfoe_diag['bev_file_total']:,.0f} | unmapped Region_IDs "
          f"{sfoe_diag['unmapped_region_ids']} ({sfoe_diag['unmapped_bev']:,.0f} BEV)")
    print(f"ev_phev:  cells {cells['ev_phev'].sum():,.0f} | BFE file {sfoe_diag['phev_file_total']:,.0f}")
    no_pop = m[(m["pop"] == 0) & (m["ev_bev"] > 0)]
    if len(no_pop):
        print(f"          municipalities with BEV but no STATPOP residents (lost in cells): "
              f"{no_pop[['gemeinde', 'ev_bev']].values.tolist()}")
    print(f"traffic:  {traf_diag['segments']:,} directed segments, {traf_diag['segments_crossing_cells']:,} "
          f"clipped at cell borders, {traf_diag['segments_without_twin']} without opposite direction; "
          f"car-km {traf_diag['car_km_in_cells']:,.0f} of {traf_diag['car_km_total']:,.0f} "
          f"({cells['car_km_weekday'].sum():,.0f} in Swiss cells)")
    print(f"cells:    {len(cells):,}")
    show = ["gemeinde", "kanton", "pop", "ev_bev", "share_no_home_charging", "car_km_weekday", "max_dwv_pw",
            "parking_public", "cp_total", "cp_dc", "cp_total_3x3", "dist_nearest_dc_km"]
    for label, cid in CHECK_CELLS.items():
        row = cells[cells["cell_id"].eq(cid)]
        print(f"\n{label} ({cid}):")
        print(row[show].T.to_string(header=False) if len(row) else "  not in table")
    mem = ""
    if resource is not None:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        mem = f", peak memory {rss / 1e6 if sys.platform == 'darwin' else rss / 1e3:,.0f} MB"
    print(f"\nruntime {time.time() - t0:.0f} s{mem}")
    for f in ("cells.parquet", "municipalities.parquet", "hectares.parquet"):
        print(f"  data/cells/{f}  {(OUT / f).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
