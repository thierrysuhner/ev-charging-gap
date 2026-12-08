"""
Test data with exactly the contract schema (cells.parquet and predictions.parquet), for all of
Switzerland, until the team's real files exist.

- Grid: 1 km cells in LV95 whose centre lies inside Switzerland. With data/boundaries
  (swissBOUNDARIES3D) and geopandas installed, the real outline, municipalities, cantons and
  municipal population totals are used; otherwise a rough bounding box with the nearest town as
  "municipality".
- Values are synthetic but plausible: cities dense, Alps empty, motorways with high traffic and more
  DC chargers. Zürich, Basel, Bern, Geneva, Lausanne and St. Gallen stand out.
- Fixed random seed: the same data on every run. Result is cached in app/backend/.cache/.

THESE NUMBERS ARE NOT REAL. They only exist so the app runs end to end.
"""
from __future__ import annotations

import logging
import zipfile

import numpy as np
import pandas as pd
from pyproj import Transformer

from config import CACHE_DIR, CHARGER_TYPES, KANTONE, data_dir

log = logging.getLogger("app.mock")

MOCK_VERSION = 4  # bump to rebuild the cache after changing this file
SEED = 42
MODEL_VERSION = "mock-0.3"
BBOX = (2_485_000, 2_834_000, 1_075_000, 1_296_000)  # E min, E max, N min, N max

# name, E, N, size (sigma in km of the density bump), weight, canton
CITIES = [
    ("Zürich", 2683000, 1248000, 4.5, 1.00, "ZH"), ("Genève", 2500000, 1118000, 4.0, 0.85, "GE"),
    ("Basel", 2611500, 1267500, 3.5, 0.80, "BS"), ("Lausanne", 2538000, 1152500, 3.5, 0.75, "VD"),
    ("Bern", 2600500, 1199500, 3.5, 0.75, "BE"), ("Winterthur", 2697000, 1262000, 2.5, 0.55, "ZH"),
    ("Luzern", 2666000, 1211500, 3.0, 0.60, "LU"), ("St. Gallen", 2746000, 1254500, 2.5, 0.55, "SG"),
    ("Lugano", 2717500, 1096000, 3.0, 0.55, "TI"), ("Biel/Bienne", 2585500, 1220500, 2.5, 0.45, "BE"),
    ("Thun", 2614000, 1178500, 2.0, 0.40, "BE"), ("Fribourg", 2578500, 1183500, 2.0, 0.40, "FR"),
    ("Schaffhausen", 2689500, 1283500, 2.0, 0.35, "SH"), ("Chur", 2759500, 1190500, 2.0, 0.35, "GR"),
    ("Neuchâtel", 2561000, 1204500, 2.0, 0.35, "NE"), ("Sion", 2594000, 1120000, 2.0, 0.30, "VS"),
    ("Zug", 2681500, 1224500, 2.0, 0.40, "ZG"), ("Aarau", 2645500, 1249000, 2.0, 0.35, "AG"),
    ("Olten", 2635000, 1244500, 1.5, 0.30, "SO"), ("Baden", 2665500, 1258500, 2.0, 0.35, "AG"),
    ("Solothurn", 2607500, 1228500, 1.5, 0.30, "SO"), ("Bellinzona", 2722500, 1116500, 1.5, 0.25, "TI"),
    ("Locarno", 2704500, 1114000, 1.5, 0.25, "TI"), ("Frauenfeld", 2709500, 1268500, 1.5, 0.25, "TG"),
    ("Wil", 2721500, 1258500, 1.5, 0.25, "SG"), ("Rapperswil-Jona", 2704500, 1231500, 1.5, 0.30, "SG"),
    ("Montreux", 2560500, 1142500, 1.5, 0.30, "VD"), ("Yverdon-les-Bains", 2539000, 1181000, 1.5, 0.25, "VD"),
    ("La Chaux-de-Fonds", 2553500, 1217500, 1.5, 0.25, "NE"), ("Uster", 2697000, 1245000, 1.5, 0.30, "ZH"),
    ("Delémont", 2593500, 1245500, 1.2, 0.20, "JU"), ("Liestal", 2622000, 1259000, 1.2, 0.25, "BL"),
    ("Herisau", 2738500, 1250500, 1.0, 0.15, "AR"), ("Appenzell", 2749000, 1244000, 0.8, 0.10, "AI"),
    ("Glarus", 2723500, 1211500, 0.8, 0.10, "GL"), ("Schwyz", 2692000, 1208500, 1.0, 0.15, "SZ"),
    ("Altdorf", 2691000, 1192500, 0.8, 0.10, "UR"), ("Sarnen", 2661500, 1194500, 0.8, 0.10, "OW"),
    ("Stans", 2670500, 1201000, 0.8, 0.10, "NW"), ("Martigny", 2571500, 1105500, 1.0, 0.15, "VS"),
]

# Motorways as polylines (LV95) with average weekday cars
MOTORWAYS = [
    (95_000, [(2500000, 1118000), (2535000, 1155000), (2539000, 1181000), (2575000, 1196000), (2602000, 1204000),
              (2610000, 1225000), (2636000, 1239000), (2656000, 1250000), (2678000, 1252000), (2697000, 1262000),
              (2746000, 1254500), (2765000, 1259000)]),  # A1
    (70_000, [(2613000, 1265000), (2622000, 1259000), (2632000, 1244000), (2665000, 1212000), (2691000, 1192000),
              (2688000, 1160000), (2722000, 1117000), (2717500, 1096000), (2722000, 1077000)]),  # A2
    (80_000, [(2613000, 1265000), (2626000, 1267000), (2656000, 1258000), (2681000, 1248000), (2700000, 1229000),
              (2742000, 1220000), (2752000, 1212000), (2759500, 1190500)]),  # A3
    (45_000, [(2538000, 1152500), (2560500, 1142500), (2571000, 1105000), (2594000, 1120000)]),  # A9
    (60_000, [(2681000, 1248000), (2681500, 1224500), (2666000, 1211500)]),  # A4
    (50_000, [(2602000, 1204000), (2614000, 1178500)]),  # A6
    (35_000, [(2752000, 1212000), (2765000, 1259000)]),  # A13 north
    (40_000, [(2585500, 1220500), (2602000, 1204000)]),  # A5/A6 Biel
    (30_000, [(2585500, 1220500), (2561000, 1204500), (2539000, 1181000)]),  # A5
]

_to_wgs = Transformer.from_crs("EPSG:2056", "EPSG:4326", always_xy=True)


# ------------------------------------------------------------------------- grid
def _grid_bbox():
    e, n = np.meshgrid(np.arange(BBOX[0] // 1000, BBOX[1] // 1000), np.arange(BBOX[2] // 1000, BBOX[3] // 1000))
    return pd.DataFrame({"cell_e": e.ravel(), "cell_n": n.ravel()})


def _grid_from_boundaries():
    """Cells whose centre lies in a Swiss municipality (lakes dropped). None if not possible."""
    z = data_dir() / "boundaries" / "swissboundaries3d_2026-01_2056_5728.gpkg.zip"
    if not z.exists():
        cands = sorted((data_dir() / "boundaries").glob("swissboundaries3d*.gpkg.zip"))
        if not cands:
            log.info("mock: no data/boundaries, using bounding box")
            return None
        z = cands[-1]
    try:
        import geopandas as gpd
    except ImportError:
        log.info("mock: geopandas not installed, using bounding box")
        return None
    inner = next(n for n in zipfile.ZipFile(z).namelist() if n.endswith(".gpkg"))
    muni = gpd.read_file(f"zip://{z}!{inner}", layer="tlm_hoheitsgebiet",
                         columns=["bfs_nummer", "name", "kantonsnummer", "icc", "einwohnerzahl"])
    muni = muni[(muni["icc"] == "CH") & (muni["bfs_nummer"] < 9000)].copy()
    muni["geometry"] = muni.geometry.force_2d()
    g = _grid_bbox()
    pts = gpd.GeoDataFrame(g, geometry=gpd.points_from_xy(g.cell_e * 1000 + 500, g.cell_n * 1000 + 500), crs=muni.crs)
    j = gpd.sjoin(pts, muni, how="inner", predicate="within").drop_duplicates(["cell_e", "cell_n"])
    out = pd.DataFrame(j[["cell_e", "cell_n", "bfs_nummer", "name", "kantonsnummer", "einwohnerzahl"]])
    out["kanton"] = out["kantonsnummer"].astype(int).map(lambda k: KANTONE[k - 1])
    out = out.rename(columns={"name": "gemeinde", "einwohnerzahl": "muni_pop"})
    log.info("mock: %d cells inside Switzerland from swissBOUNDARIES3D", len(out))
    return out.drop(columns="kantonsnummer").reset_index(drop=True)


def _seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    t = np.clip(((px - ax) * dx + (py - ay) * dy) / max(dx * dx + dy * dy, 1), 0, 1)
    return np.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _sum3x3(df, col):
    e0, n0 = df.cell_e.min() - 1, df.cell_n.min() - 1
    grid = np.zeros((df.cell_e.max() - e0 + 2, df.cell_n.max() - n0 + 2))
    ie, inn = (df.cell_e - e0).to_numpy(), (df.cell_n - n0).to_numpy()
    grid[ie, inn] = df[col].to_numpy()
    s = sum(grid[ie + a, inn + b] for a in (-1, 0, 1) for b in (-1, 0, 1))
    return s


# ------------------------------------------------------------------------- cells
def make_cells() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    geo = _grid_from_boundaries()
    df = geo if geo is not None else _grid_bbox()
    n = len(df)
    x = (df.cell_e * 1000 + 500).to_numpy(float)
    y = (df.cell_n * 1000 + 500).to_numpy(float)

    # urban intensity: sum of Gaussian bumps around towns
    urban = np.zeros(n)
    for _, ce, cn, sig, w, _k in CITIES:
        d2 = ((x - ce) ** 2 + (y - cn) ** 2) / (sig * 1000) ** 2
        urban += w * np.exp(-0.5 * d2)
    urban_n = np.clip(urban, 0, 1)

    # motorway distance and traffic
    hw_d = np.full(n, np.inf)
    hw_v = np.zeros(n)
    for vol, line in MOTORWAYS:
        for (ax, ay), (bx, by) in zip(line[:-1], line[1:]):
            d = _seg_dist(x, y, ax, ay, bx, by)
            better = d < hw_d
            hw_d = np.where(better, d, hw_d)
            hw_v = np.where(better, vol, hw_v)
    on_hw = hw_d < 800

    # population
    noise = rng.lognormal(0, 1.0, n) ** (1 - 0.6 * urban_n)
    if geo is not None:
        w = (urban * 25 + 0.3) * noise
        rural_empty = (rng.random(n) < 0.35 * (1 - urban_n)) & (urban < 0.05)
        w[rural_empty] = 0
        w_sum = pd.Series(w).groupby(df["bfs_nummer"].to_numpy()).transform("sum").to_numpy()
        pop = np.where(w_sum > 0, df["muni_pop"].to_numpy(float) * w / np.where(w_sum > 0, w_sum, 1), 0)
    else:
        w = (urban * 25 + 0.05) * noise
        w[(rng.random(n) < 0.5) & (urban < 0.05)] = 0
        pop = 8.9e6 * w / w.sum()
        names = np.array([c[0] for c in CITIES])
        kt = np.array([c[5] for c in CITIES])
        near = np.argmin([(x - c[1]) ** 2 + (y - c[2]) ** 2 for c in CITIES], axis=0)
        df["gemeinde"], df["kanton"] = names[near], kt[near]
        df["bfs_nummer"] = 9900 + near
    pop = np.round(np.minimum(pop, 28_000 * rng.uniform(0.8, 1.0, n)))

    # vehicles and charging behaviour
    car_rate = np.clip(0.55 - 0.18 * urban_n + rng.normal(0, 0.03, n), 0.25, 0.75)
    bev_share = 0.035 + 0.012 * df["kanton"].isin(["ZG", "ZH", "BS", "GE", "SZ", "NW"]).to_numpy() \
        + rng.normal(0, 0.006, n)
    ev_bev = np.round(pop * car_rate * np.clip(bev_share, 0.01, 0.08))
    ev_phev = np.round(ev_bev * np.clip(rng.normal(0.45, 0.08, n), 0.2, 0.7))
    no_home = np.clip(0.12 + 0.45 * urban_n + rng.normal(0, 0.04, n), 0.03, 0.85)
    no_home = np.where(pop > 0, no_home, np.nan)

    # traffic
    local = 250 + 22 * np.sqrt(pop) * rng.lognormal(0, 0.3, n)
    max_dwv = np.where(on_hw, hw_v * rng.lognormal(0, 0.15, n), np.minimum(local, 25_000))
    car_km = np.round(pop * 24 * rng.lognormal(0, 0.2, n) * 0.4 + max_dwv * 1.0)

    # places where cars stand
    parking_public = rng.poisson(0.15 + pop / 300 * (0.6 + urban_n))
    parking_customers = rng.poisson(0.05 + pop / 900)
    supermarkets = rng.poisson(pop / 2400 + 0.01)
    fuel = rng.poisson(pop / 4500 + 0.6 * on_hw + 0.01)

    # existing charging points
    lam_cp = pop / 410 * (0.5 + urban_n) + 0.35 * on_hw * (hw_v / 60_000) + 0.02
    cp_total = rng.poisson(lam_cp)
    cp_dc = rng.binomial(cp_total, np.clip(0.12 + 0.55 * on_hw, 0, 0.9))
    cp_ac = cp_total - cp_dc
    dc_kw = rng.choice([50, 150, 300], size=n, p=[0.3, 0.45, 0.25])
    cp_kw_sum = np.round(cp_ac * rng.choice([11, 22], size=n, p=[0.4, 0.6]) + cp_dc * dc_kw)

    out = pd.DataFrame({
        "cell_e": df.cell_e.astype(int), "cell_n": df.cell_n.astype(int),
        "bfs_nummer": df["bfs_nummer"].astype(int), "gemeinde": df["gemeinde"], "kanton": df["kanton"],
        "pop": pop, "ev_bev": ev_bev, "ev_phev": ev_phev, "share_no_home_charging": np.round(no_home, 3),
        "car_km_weekday": car_km, "max_dwv_pw": np.round(max_dwv),
        "parking_public": parking_public, "parking_customers": parking_customers,
        "supermarkets": supermarkets, "fuel_stations": fuel,
        "cp_total": cp_total, "cp_ac": cp_ac, "cp_dc": cp_dc, "cp_kw_sum": cp_kw_sum,
    })
    out["cell_id"] = out.cell_e.astype(str) + "_" + out.cell_n.astype(str)
    out["x_center"], out["y_center"] = x, y
    lon, lat = _to_wgs.transform(x, y)
    out["lat"], out["lon"] = np.round(lat, 6), np.round(lon, 6)
    out["cp_total_3x3"] = _sum3x3(out, "cp_total")
    out["cp_dc_3x3"] = _sum3x3(out, "cp_dc")

    # distance to nearest cell with a DC point (chunked to keep memory small)
    dcx, dcy = x[cp_dc > 0], y[cp_dc > 0]
    dist = np.empty(n)
    for i in range(0, n, 4000):
        d = np.hypot(x[i:i + 4000, None] - dcx[None, :], y[i:i + 4000, None] - dcy[None, :])
        dist[i:i + 4000] = d.min(axis=1) / 1000
    out["dist_nearest_dc_km"] = np.round(dist, 2)

    cols = ["cell_id", "cell_e", "cell_n", "x_center", "y_center", "lat", "lon", "bfs_nummer", "gemeinde",
            "kanton", "pop", "ev_bev", "ev_phev", "share_no_home_charging", "car_km_weekday", "max_dwv_pw",
            "parking_public", "parking_customers", "supermarkets", "fuel_stations", "cp_total", "cp_ac",
            "cp_dc", "cp_kw_sum", "cp_total_3x3", "cp_dc_3x3", "dist_nearest_dc_km"]
    return out[cols].reset_index(drop=True)


# ------------------------------------------------------------------------- predictions
def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def make_predictions(cells: pd.DataFrame) -> pd.DataFrame:
    """Plausible occupancy per cell and charger type: demand nearby vs. supply nearby."""
    rng = np.random.default_rng(SEED + 1)
    c = cells
    need = (c.ev_bev.fillna(0) + 0.5 * c.ev_phev.fillna(0)) * (0.4 + c.share_no_home_charging.fillna(0.2))
    ratio = need / (c.cp_total_3x3.fillna(0) + 2)
    traffic = np.log1p(c.max_dwv_pw.fillna(0) / 1000)
    pop_ok = np.log1p(c["pop"].fillna(0))
    n = len(c)
    frames = []
    base = {
        "ac_22": 0.02 + 0.40 * _sigmoid(-3.6 + 0.85 * np.log1p(ratio) + 0.12 * pop_ok),
        "dc_50": 0.02 + 0.35 * _sigmoid(-5.2 + 1.0 * traffic + 0.5 * np.log1p(ratio)
                                          - 0.5 * np.log1p(c.cp_dc_3x3.fillna(0))),
    }
    base["dc_150"] = base["dc_50"] * 0.88
    base["dc_350"] = base["dc_50"] * 0.70
    for ch in CHARGER_TYPES:
        occ = np.clip(base[ch] * rng.lognormal(0, 0.18, n), 0.005, 0.95)
        spread = 0.20 + 0.25 * (c["pop"].fillna(0) < 200)  # wider band where little data
        frames.append(pd.DataFrame({
            "cell_id": c.cell_id, "charger": ch, "pred_occupancy": np.round(occ, 4),
            "pred_low": np.round(occ * (1 - spread), 4), "pred_high": np.round(np.minimum(occ * (1 + spread), 1), 4),
            "model_version": MODEL_VERSION,
        }))
    return pd.concat(frames, ignore_index=True)


# ------------------------------------------------------------------------- cached access
def load_mock() -> tuple[pd.DataFrame, pd.DataFrame]:
    f_cells = CACHE_DIR / f"mock_cells_v{MOCK_VERSION}.parquet"
    f_pred = CACHE_DIR / f"mock_predictions_v{MOCK_VERSION}.parquet"
    if f_cells.exists() and f_pred.exists():
        return pd.read_parquet(f_cells), pd.read_parquet(f_pred)
    log.info("mock: building test data (once, then cached in %s)", CACHE_DIR)
    cells = make_cells()
    pred = make_predictions(cells)
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cells.to_parquet(f_cells, index=False)
        pred.to_parquet(f_pred, index=False)
    except OSError as e:  # read-only file system in production: just keep it in memory
        log.warning("mock: could not cache (%s)", e)
    return cells, pred


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cells, pred = make_cells(), None
    pred = make_predictions(cells)
    print(cells.describe().T.round(2).to_string())
    print("pop total", cells["pop"].sum(), "cp total", cells.cp_total.sum(), "cells", len(cells))
    print(pred.groupby("charger").pred_occupancy.describe().round(3))
