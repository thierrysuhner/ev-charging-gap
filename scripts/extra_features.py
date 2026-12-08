#!/usr/bin/env python3
"""
Further location features in the cross-validation of the app's model (same folds, weights and metrics as
scripts/model_variants.py and scripts/model_v2.py). All features are computed at the exact location of a point:

  jobs_300m, jobs_1km   employees within 300 m and 1 km (FSO STATENT 2023, per hectare)
  retail_jobs_1km       employees in retail (NOGA 47) within 1 km
  hospitality_300m      establishments in accommodation and food service (NOGA 55, 56) within 300 m
  hotels_300m           hotels, motels, guest houses and hostels within 300 m (OpenStreetMap, tourism=*)
  food_300m             restaurants, cafés, fast food, bars and food shops within 300 m (OpenStreetMap, the tags of
                        scripts/extract_osm_poi.py)
  oev_class             public transport quality class at the location (ARE 2026: A = 4, B = 3, C = 2, D = 1,
                        none = 0)

STATENT shows every value below 4 as 4 (data protection), so small counts are too high; a tree model only uses the
order. Hectare coordinates are south-west corners; the features use the hectare centre (+50 m).

Variants: the app's model up to B-v2.2 (one), one plus each group of features, one plus all, and split + road
from scripts/model_variants.py alone, with the jobs features and with all. Gains are paired: the same folds, the
difference in Spearman per fold, then mean, spread and the number of folds in which the variant is better.
Result (7.12.2026, docs/model_v2.md): only the jobs help; split + road + jobs became the app's model
B-v2.3 (the jobs and road columns are now computed by site_features.py and stored in points.parquet).

Reads   data/points/points.parquet, data/statent/statent_hectare.zip, data/oev_gueteklassen/*.gpkg.zip,
        data/osm/switzerland-latest.osm.pbf
Writes  data/features_extra/ (STATENT per hectare, OSM hotels and food, the features per training point),
        data/model/extra_features_cv_metrics.csv, data/model/extra_features_cv_gain.csv

Run:   python3 scripts/download_ev_data.py --only extra     (STATENT, public transport classes; about 20 MB)
       python3 -I scripts/extra_features.py                 (the OSM file comes from scripts/extract_osm.py)
Needs pandas, numpy, scipy, scikit-learn, pyogrio, shapely, osmium, pyproj, pyarrow.
"""
from __future__ import annotations

import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

_HERE = Path(__file__).resolve().parent
ROOT = (_HERE.parent if _HERE.name == "scripts" else _HERE) / "data"
sys.path.insert(0, str(_HERE))

import model_v2 as mv  # noqa: E402
import model_variants as mvar  # noqa: E402
from extract_osm_poi import is_food  # noqa: E402
from site_features import _ball_sums  # noqa: E402

STATENT_ZIP = ROOT / "statent" / "statent_hectare.zip"
OEV_DIR = ROOT / "oev_gueteklassen"
PBF = ROOT / "osm" / "switzerland-latest.osm.pbf"
OUT_DIR = ROOT / "features_extra"
HECTARES = OUT_DIR / "statent_hectares.parquet"
HOSPITALITY_CSV = OUT_DIR / "osm_hospitality.csv"
POINT_FEATURES = OUT_DIR / "points_extra.parquet"
OUT_METRICS = ROOT / "model" / "extra_features_cv_metrics.csv"
OUT_GAIN = ROOT / "model" / "extra_features_cv_gain.csv"

HECTARE_HALF_M = 50.0
NEAR_M, WIDE_M = 300.0, 1000.0
STATENT_COLUMNS = {"E_KOORD": "E", "N_KOORD": "N", "B08EMPT": "jobs", "B0847EMP": "retail_jobs",
                   "B0855AS": "accommodation", "B0856AS": "food_service"}
LODGING = {"hotel", "motel", "guest_house", "hostel"}
OEV_CLASSES = {"A": 4, "B": 3, "C": 2, "D": 1}

FEATURES = mvar.BASE   # the app's features up to B-v2.2
JOBS = list(mv.JOBS)
HOSPITALITY = ["hospitality_300m", "hotels_300m", "food_300m"]
OEV = ["oev_class"]
EXTRA = JOBS + HOSPITALITY + OEV
VARIANTS = {"one": (FEATURES, False), "one+jobs": (FEATURES + JOBS, False),
            "one+hospitality": (FEATURES + HOSPITALITY, False), "one+oev": (FEATURES + OEV, False),
            "one+extra": (FEATURES + EXTRA, False), "split+road": (FEATURES + mvar.ROAD, True),
            "split+road+jobs": (FEATURES + mvar.ROAD + JOBS, True),
            "split+road+extra": (FEATURES + mvar.ROAD + EXTRA, True)}
PAIRS = ([(m, "one") for m in VARIANTS if m != "one"]
         + [("split+road+jobs", "split+road"), ("split+road+extra", "split+road")])


# ------------------------------------------------------------------ STATENT
def read_statent(path: Path = STATENT_ZIP) -> pd.DataFrame:
    """Employees and establishments per hectare, with E, N at the hectare centre (LV95)."""
    with zipfile.ZipFile(path) as z:
        member = next(n for n in z.namelist() if n.upper().startswith("STATENT_2") and n.endswith(".csv"))
        with z.open(member) as fh:
            d = pd.read_csv(fh, sep=";", usecols=list(STATENT_COLUMNS))
    d = d.rename(columns=STATENT_COLUMNS)
    values = ["jobs", "retail_jobs", "accommodation", "food_service"]
    d[values] = d[values].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    d[["E", "N"]] = d[["E", "N"]].astype(float) + HECTARE_HALF_M
    return d


def statent_features(E: np.ndarray, N: np.ndarray, hectares: pd.DataFrame) -> pd.DataFrame:
    """Employees within 300 m and 1 km, retail employees within 1 km, hospitality establishments within 300 m."""
    tree = cKDTree(hectares[["E", "N"]].to_numpy(float))
    xy = np.c_[np.asarray(E, float), np.asarray(N, float)]
    col = lambda c: hectares[c].to_numpy(float)  # noqa: E731
    return pd.DataFrame({
        "jobs_300m": _ball_sums(tree, col("jobs"), xy, NEAR_M),
        "jobs_1km": _ball_sums(tree, col("jobs"), xy, WIDE_M),
        "retail_jobs_1km": _ball_sums(tree, col("retail_jobs"), xy, WIDE_M),
        "hospitality_300m": _ball_sums(tree, col("accommodation") + col("food_service"), xy, NEAR_M)})


# ------------------------------------------------------------------ OpenStreetMap
def hospitality_kind(tags) -> str | None:
    """'hotel' for lodging, 'food' for the food tags of extract_osm_poi.py, else None."""
    if tags.get("tourism") in LODGING:
        return "hotel"
    return "food" if is_food(tags) else None


def extract_hospitality(pbf: Path = PBF, out: Path = HOSPITALITY_CSV) -> pd.DataFrame:
    """Hotels and food places of the Geofabrik file (nodes, and ways at the mean of their nodes) in LV95."""
    import osmium
    from pyproj import Transformer

    rows: list[tuple[str, float, float]] = []

    class Handler(osmium.SimpleHandler):
        def node(self, n):
            kind = hospitality_kind(n.tags) if len(n.tags) else None
            if kind and n.location.valid():
                rows.append((kind, n.location.lon, n.location.lat))

        def way(self, w):
            kind = hospitality_kind(w.tags)
            if not kind:
                return
            pts = [(nd.lon, nd.lat) for nd in w.nodes if nd.location.valid()]
            if len(pts) > 1 and pts[0] == pts[-1]:
                pts = pts[:-1]
            if pts:
                rows.append((kind, sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)))

    Handler().apply_file(str(pbf), locations=True)
    d = pd.DataFrame(rows, columns=["kind", "lon", "lat"])
    d["E"], d["N"] = Transformer.from_crs("EPSG:4326", "EPSG:2056", always_xy=True).transform(
        d["lon"].to_numpy(), d["lat"].to_numpy())
    d = d[d["E"].between(2_480_000, 2_840_000) & d["N"].between(1_070_000, 1_300_000)]
    out.parent.mkdir(parents=True, exist_ok=True)
    d[["kind", "E", "N"]].round(1).to_csv(out, index=False)
    return d[["kind", "E", "N"]]


def osm_features(E: np.ndarray, N: np.ndarray, places: pd.DataFrame) -> pd.DataFrame:
    """Number of hotels and of food places within 300 m."""
    xy = np.c_[np.asarray(E, float), np.asarray(N, float)]
    out = {}
    for kind, col in (("hotel", "hotels_300m"), ("food", "food_300m")):
        coords = places.loc[places["kind"].eq(kind), ["E", "N"]].to_numpy(float)
        out[col] = (cKDTree(coords).query_ball_point(xy, NEAR_M, return_length=True) if len(coords)
                    else np.zeros(len(xy), int))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ public transport quality classes
def read_oev_classes(folder: Path = OEV_DIR):
    """Polygons of the quality classes (shapely geometries) and their score (A = 4 … D = 1)."""
    import pyogrio

    zips = sorted(folder.glob("*.gpkg.zip"))
    if not zips:
        raise SystemExit(f"missing {folder}/*.gpkg.zip; run scripts/download_ev_data.py --only extra")
    with zipfile.ZipFile(zips[-1]) as z:
        gpkg = next(n for n in z.namelist() if n.endswith(".gpkg"))
    src = f"/vsizip/{zips[-1]}/{gpkg}"
    layer = next(name for name, _ in pyogrio.list_layers(src) if "gueteklassen" in name.lower())
    g = pyogrio.read_dataframe(src, layer=layer, columns=["KLASSE"])
    return g.geometry.values, g["KLASSE"].astype(str).str.strip().str.upper().map(OEV_CLASSES).fillna(0).to_numpy()


def oev_class(E: np.ndarray, N: np.ndarray, polygons, scores: np.ndarray) -> np.ndarray:
    """Best quality class whose polygon contains the point (0 outside every class)."""
    import shapely

    pts = shapely.points(np.asarray(E, float), np.asarray(N, float))
    idx_pt, idx_poly = shapely.STRtree(polygons).query(pts, predicate="intersects")
    best = np.zeros(len(pts))
    np.maximum.at(best, idx_pt, scores[idx_poly])
    return best


# ------------------------------------------------------------------ features of the training points
def point_features(points: pd.DataFrame) -> pd.DataFrame:
    """The extra features for the points (evse_id, E, N); cached in data/features_extra/."""
    if POINT_FEATURES.exists():
        cached = pd.read_parquet(POINT_FEATURES)
        if set(EXTRA) <= set(cached) and cached[["evse_id", "E", "N"]].equals(
                points[["evse_id", "E", "N"]].reset_index(drop=True)):
            return cached
    if HECTARES.exists():
        hectares = pd.read_parquet(HECTARES)
    else:
        if not STATENT_ZIP.exists():
            raise SystemExit(f"missing {STATENT_ZIP}; run scripts/download_ev_data.py --only extra")
        hectares = read_statent()
        HECTARES.parent.mkdir(parents=True, exist_ok=True)
        hectares.to_parquet(HECTARES, index=False)
    if HOSPITALITY_CSV.exists():
        places = pd.read_csv(HOSPITALITY_CSV)
    else:
        if not PBF.exists():
            raise SystemExit(f"missing {PBF}; run scripts/extract_osm.py (downloads the Geofabrik file)")
        print("filtering hotels and food places from the OSM file (a few minutes)...")
        places = extract_hospitality()
    E, N = points["E"].to_numpy(float), points["N"].to_numpy(float)
    polygons, scores = read_oev_classes()
    out = pd.concat([points[["evse_id", "E", "N"]].reset_index(drop=True), statent_features(E, N, hectares),
                     osm_features(E, N, places)], axis=1)
    out["oev_class"] = oev_class(E, N, polygons, scores)
    out.to_parquet(POINT_FEATURES, index=False)
    return out


# ------------------------------------------------------------------ paired comparison
def _subsets(oof: pd.DataFrame, models: list[str]) -> dict[str, pd.DataFrame]:
    site = mv.per_site(oof, models)
    dc = ["DC", "HPC"]
    return {"all": oof, "AC": oof[oof["ladeart"].eq("AC")], "DC+HPC": oof[oof["ladeart"].isin(dc)],
            "per site": site, "per site AC": site[site["ladeart"].eq("AC")],
            "per site DC+HPC": site[site["ladeart"].isin(dc)]}


def paired_gain(oof: pd.DataFrame, pairs: list[tuple[str, str]], min_n: int = 30) -> pd.DataFrame:
    """Spearman of model minus base per fold (same test rows), per subset: mean, spread, folds where better."""
    models = sorted({m for pair in pairs for m in pair})
    rows = []
    for sub, part in _subsets(oof, models).items():
        for model, base in pairs:
            diffs = [mv.metrics(f["y"], f[model])["spearman"] - mv.metrics(f["y"], f[base])["spearman"]
                     for _, f in part.groupby("fold") if len(f) >= min_n]
            if diffs:
                d = np.asarray(diffs)
                rows.append({"scheme": oof["scheme"].iat[0], "subset": sub, "model": model, "base": base,
                             "folds": len(d), "gain": d.mean(), "gain_sd": d.std(ddof=1) if len(d) > 1 else np.nan,
                             "folds_better": int((d > 0).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    p = mvar.read_points()   # with the road and jobs columns of site_features.py
    extra = point_features(p).set_index(p.index)
    p = p.join(extra[[c for c in EXTRA if c not in p]])
    print(f"training points {len(p):,}\n" + p[EXTRA].describe().round(1).to_string())
    print("\nSpearman with the target:\n" + p[EXTRA].corrwith(p[mv.TARGET], method="spearman").round(3).to_string())

    metrics, gains = [], []
    for scheme in ("site", "block_10km"):
        oof = mvar.cross_validate(p, scheme, VARIANTS)
        metrics.append(mv.summarise(oof, list(VARIANTS)))
        gains.append(paired_gain(oof, PAIRS))
    met, gain = pd.concat(metrics, ignore_index=True), pd.concat(gains, ignore_index=True)
    OUT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    met.to_csv(OUT_METRICS, index=False)
    gain.to_csv(OUT_GAIN, index=False)

    show = met[met["subset"].isin(["all", "AC", "DC+HPC", "per site"])]
    print("\nspearman (mean over the folds)")
    print(show.pivot_table(index=["scheme", "subset"], columns="model", values="spearman")[list(VARIANTS)]
          .round(3).to_string())
    print("\npaired gain in Spearman (mean over the folds ± spread, folds better of 5)")
    gain["text"] = (gain["gain"].map("{:+.3f}".format) + " ± " + gain["gain_sd"].map("{:.3f}".format)
                    + " (" + gain["folds_better"].astype(str) + ")")
    gain["pair"] = gain["model"] + " vs " + gain["base"]
    print(gain.pivot_table(index=["scheme", "subset"], columns="pair", values="text", aggfunc="first")
          .reindex(columns=[f"{m} vs {b}" for m, b in PAIRS]).to_string())
    print(f"\nruntime {time.time() - t0:.0f} s | {OUT_METRICS.relative_to(ROOT.parent)}, "
          f"{OUT_GAIN.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()
