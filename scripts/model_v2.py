#!/usr/bin/env python3
"""
Swiss occupancy model, version 2 (variant B): the backbone. Baselines and gradient boosting are compared
in a spatial cross-validation on the 12-month occupancy of today's charging points.
Input: the training table of scripts/build_points.py (columns: docs/points_schema.md), whose location
features come from scripts/site_features.py, the same function as for the candidates table
(docs/candidates_schema.md). Method and results: docs/model_v2.md.

Reads   data/points/points.parquet            rows with use_for_training (target occupied_share_12m)
        data/bfe_history/point_month.parquet  optional: check over time (occupancy one year earlier)
Writes  data/model/v2_cv_metrics.csv          one row per CV scheme, model and subset
        data/model/v2_oof.parquet             out-of-fold predictions per point, scheme and model
        data/model/v2_importance.csv          permutation importance of the app model (site folds), one column per
                                              group of GROUPS

Models  mean, mean_by_type        training mean (overall / per charger type AC, DC, HPC)
        d_ev_per_cp               comparison value D: ev_bev / (cp_other_3x3 + 1), linear on log1p
        neighbour_rule            mean 12-month occupancy of measured stations of the same type within 1 km,
                                  else of the 5 nearest (distance-weighted), else mean by type
        gbm_env                   gradient boosting on surroundings and own attributes
        gbm_nb                    gradient boosting on neighbour occupancy and own attributes
        gbm_all                   both
        gbm_env_hours, _site, _hs gbm_env weighted by known hours, per site, or both (WEIGHTS); the app used
                                  gbm_env_w_hs up to B-v2.2
        gbm_app_w_hs              the model of the app since B-v2.3 (predict_v2.py): surroundings, roads and jobs
                                  (APP_FEATURES), one model for AC and one for DC + HPC (GROUPS), weighted with WEIGHTING
Two CV schemes answer the two questions of the app (5 folds each, metrics averaged over the folds):
  site       a new charging point where measured stations are nearby: folds by site
  block_10km a new region: folds by 10 km block (kanton: the same by canton)
Site = site_id of points.parquet (site_features.site_ids: charging points chained within 50 m plus all points
of the same station). In the SFOE data a "station" is often one column of a larger site: 8'296 pairs of
training points of different stations stand at the same spot (same operator, occupancy Spearman 0.76), so
site_features never counts the own SITE as a neighbour, and a site counts once. The neighbour columns stored
in points.parquet use all measured points: right for the final fit, not for the folds. Every fold recomputes
them with site_features.neighbour_features(): for training points from the training folds only, for test
points from all points (site) or from the training folds only (block_10km, kanton), so a test region never
sees its own occupancy.

Weights (sample_weights): hours_known_12m (a 12-month value from more measured hours is less noisy and less
seasonal) and 1 / training points of the site (a hub with 75 points would otherwise count 75 times; the app
asks about a new site). Normalised to mean 1 in every training set. The metrics are unweighted per point, as
before, plus the same metrics per site (mean of the points of a site, subset "per site").

Run:    python3 scripts/model_v2.py
Needs pandas, numpy, pyarrow, scipy, scikit-learn.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from site_features import JOB_COLUMNS, NEIGHBOUR_COLUMNS, ROAD_COLUMNS, neighbour_features  # noqa: E402

ROOT = (_HERE.parent if _HERE.name == "scripts" else _HERE) / "data"
POINTS = ROOT / "points" / "points.parquet"
POINT_MONTH = ROOT / "bfe_history" / "point_month.parquet"
OUT = ROOT / "model"

TARGET = "occupied_share_12m"
SEED = 42
SCHEMES = {"site": ("site_id", "all"), "block_10km": ("fold_block_10km", "train"),
           "kanton": ("fold_kanton", "train")}
N_SPLITS = 5
PREVIOUS_MONTHS = ("2024-11", "2025-07")  # one year earlier (the archive has no Aug – mid Oct 2025)
TYPES = ["AC", "DC", "HPC"]
WEIGHTS = {"hours": ("hours",), "site": ("site",), "hs": ("hours", "site")}
WEIGHTING = "hs"  # weighting of the model in the app (predict_v2.py), chosen in the cross-validation

ENV = ["pop", "ev_bev", "ev_phev", "share_no_home_charging", "car_km_weekday", "max_dwv_pw",
       "parking_public", "parking_customers", "parking_public_capacity", "parking_customers_capacity",
       "supermarkets", "fuel_stations",
       # around the point (site_features.py): residents and BEV within 1 km, OpenStreetMap within 300 m
       "pop_1km", "ev_bev_1km", "ev_no_home_1km", "ev_no_home_per_cp_1km",
       "poi_parking_public_300m", "poi_parking_customers_300m", "poi_supermarkets_300m", "poi_fuel_stations_300m",
       # competition without the own station (build_points.competition)
       "cp_other_500m", "cp_other_1000m", "cp_dc_other_500m", "cp_dc_other_1000m", "cp_other_cell",
       "cp_dc_other_cell", "cp_other_3x3", "cp_dc_other_3x3", "dist_nearest_other_dc_km", "ev_per_cp_3x3"]
SITE = ["ladeart", "max_power_kw", "station_points", "station_dc_points", "open_24h", "accessibility"]
# at the exact location (site_features.py, since B-v2.3): distance to the motorway and to the next ramp, highest
# traffic within 300 m; employees within 300 m and 1 km, retail employees within 1 km
ROAD = list(ROAD_COLUMNS)
JOBS = list(JOB_COLUMNS)
# the model of the app since B-v2.3 (predict_v2.py): chosen in the cross-validation of scripts/model_variants.py
# and scripts/extra_features.py (docs/model_v2.md); one model per group of charger types
APP_FEATURES = ENV + ROAD + JOBS + SITE
GROUPS = {"AC": ("AC",), "DC+HPC": ("DC", "HPC")}
NB = list(NEIGHBOUR_COLUMNS)  # nb_occ_1km_same, nb_n_1km_same, nb_occ_1km_all, nb_occ_knn_same, nb_dist_knn_km,
                              # nb_charges_1km_same
CATEGORIES = {"ladeart": TYPES, "accessibility": ["Free publicly accessible", "Paying publicly accessible",
                                                   "Restricted access"]}


# ------------------------------------------------------------------ features
def typed(df: pd.DataFrame) -> pd.DataFrame:
    """Features with fixed categories (same codes in every fold and in the candidates) and open_24h as 0/1."""
    df = df.copy()
    for col, cats in CATEGORIES.items():
        df[col] = pd.Categorical(df[col], categories=cats)
    df["open_24h"] = df["open_24h"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}).astype(float)
    return df


def prepare(points: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Training rows (use_for_training and target known) with typed features, and the reference table for the
    neighbour features: all rows of points.parquet (neighbour_features applies the use_* filters itself).
    """
    if "site_id" not in points:
        raise SystemExit("points.parquet has no site_id; rebuild it with scripts/build_points.py")
    ref = points
    p = typed(ref[ref["use_for_training"] & ref[TARGET].notna()])
    return p, ref


def with_neighbours(rows: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """
    rows with the neighbour columns recomputed against `reference` (site_features.neighbour_features: the
    own site is never a neighbour, a site counts once). Rows without a site_id (a new point of the candidates
    table) leave nothing out.
    """
    own = rows["site_id"] if "site_id" in rows else pd.Series(None, index=rows.index, dtype=object)
    sites = rows[["E", "N"]].assign(ladeart=rows["ladeart"].astype(str), site_id=own)
    return rows.drop(columns=NB, errors="ignore").join(neighbour_features(sites, reference))


def fold_frames(p: pd.DataFrame, ref: pd.DataFrame, tr: np.ndarray, te: np.ndarray, scheme: str
                ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training and test rows of one fold with neighbour features as described in the module docstring."""
    group_col, nb_from = SCHEMES[scheme]
    train, test = p.iloc[tr], p.iloc[te]
    ref_train = ref[~ref[group_col].isin(set(test[group_col]))]
    return (with_neighbours(train, ref_train),
            with_neighbours(test, ref if nb_from == "all" else ref_train))


# ------------------------------------------------------------------ weights
def sample_weights(train: pd.DataFrame, weighting: str | None = WEIGHTING) -> np.ndarray | None:
    """
    Training weights, mean 1: known hours of the 12 months (`hours`) and/or 1 / number of training points of
    the same site (`site`), as listed in WEIGHTS. None for no weighting.
    """
    if not weighting:
        return None
    parts = WEIGHTS[weighting]
    w = np.ones(len(train))
    if "hours" in parts:
        w *= train["hours_known_12m"].fillna(0).clip(lower=0).to_numpy(float)
    if "site" in parts:
        w /= train.groupby("site_id")["site_id"].transform("size").to_numpy(float)
    if not np.isfinite(w).all() or w.sum() <= 0:
        raise ValueError("sample weights must be finite and not all zero")
    return w * len(w) / w.sum()


# ------------------------------------------------------------------ models
def _gbm() -> HistGradientBoostingRegressor:
    # Poisson loss suits the skewed, non-negative occupancy (slightly better Spearman than squared error)
    return HistGradientBoostingRegressor(loss="poisson", max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
                                         l2_regularization=1.0, categorical_features="from_dtype",
                                         early_stopping=False, random_state=SEED)


def neighbour_rule(test: pd.DataFrame, train: pd.DataFrame) -> np.ndarray:
    by_type = train.groupby("ladeart", observed=True)[TARGET].mean()
    fallback = test["ladeart"].map(by_type).astype(float).fillna(train[TARGET].mean())
    return test["nb_occ_1km_same"].fillna(test["nb_occ_knn_same"]).fillna(fallback).to_numpy()


def d_ev_per_cp(test: pd.DataFrame, train: pd.DataFrame) -> np.ndarray:
    x_tr, x_te = np.log1p(train["ev_per_cp_3x3"].fillna(0)), np.log1p(test["ev_per_cp_3x3"].fillna(0))
    slope, intercept = np.polyfit(x_tr, train[TARGET], 1)
    return (intercept + slope * x_te).clip(0, 1).to_numpy()


def fit_predict(name: str, train: pd.DataFrame, test: pd.DataFrame):
    """Prediction for `test` and the fitted estimator (None for rules)."""
    if name == "mean":
        return np.full(len(test), train[TARGET].mean()), None
    if name == "mean_by_type":
        by_type = train.groupby("ladeart", observed=True)[TARGET].mean()
        return test["ladeart"].map(by_type).astype(float).fillna(train[TARGET].mean()).to_numpy(), None
    if name == "d_ev_per_cp":
        return d_ev_per_cp(test, train), None
    if name == "neighbour_rule":
        return neighbour_rule(test, train), None
    base, _, weighting = name.partition("_w_") if "_w_" in name else (name, "", None)
    if base == "gbm_app":
        fitted: dict = {}
        return fit_predict_groups(train, test, APP_FEATURES, weighting, fitted=fitted), fitted
    cols = {"gbm_env": ENV + SITE, "gbm_nb": NB + SITE, "gbm_all": ENV + SITE + NB}[base]
    model = _gbm().fit(train[cols], train[TARGET], sample_weight=sample_weights(train, weighting))
    return model.predict(test[cols]).clip(0, 1), model


def fit_predict_groups(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], weighting: str | None,
                       groups: dict[str, tuple[str, ...]] = GROUPS, fitted: dict | None = None) -> np.ndarray:
    """
    One model per group of charger types (ladeart), each trained only on its group with its own weights.
    If `fitted` is a dict, the fitted model of every group is stored in it under the group's name.
    """
    out = np.full(len(test), np.nan)
    for group, kinds in groups.items():
        tr = train[train["ladeart"].astype(str).isin(kinds)]
        te = test["ladeart"].astype(str).isin(kinds).to_numpy()
        if te.any() and len(tr):
            model = _gbm().fit(tr[cols], tr[TARGET], sample_weight=sample_weights(tr, weighting))
            out[te] = model.predict(test.loc[te, cols]).clip(0, 1)
            if fitted is not None:
                fitted[group] = model
    return out


APP_MODEL = f"gbm_app_w_{WEIGHTING}"
MODELS = ["mean", "mean_by_type", "d_ev_per_cp", "neighbour_rule", "gbm_env", "gbm_nb", "gbm_all",
          "gbm_env_w_hours", "gbm_env_w_site", "gbm_env_w_hs", APP_MODEL]


# ------------------------------------------------------------------ evaluation
def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    """Spearman, MAE, R² and lift (mean target of the 10 % highest predictions / overall mean)."""
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    top = pred >= np.quantile(pred, 0.9) if len(np.unique(pred)) > 1 else np.zeros(len(y), bool)
    ss = ((y - y.mean()) ** 2).sum()
    return {"n": len(y),
            "spearman": spearmanr(y, pred).statistic if len(np.unique(pred)) > 1 else np.nan,
            "mae": np.abs(y - pred).mean(),
            "r2": 1 - ((y - pred) ** 2).sum() / ss if ss > 0 else np.nan,
            "lift_top10": y[top].mean() / y.mean() if top.any() else np.nan}


def cross_validate(p: pd.DataFrame, ref: pd.DataFrame, scheme: str, models=MODELS, importance: bool = False,
                   log=print):
    """
    Out-of-fold predictions of all models for one scheme of SCHEMES and, with `importance`, the permutation
    importance of the app model (drop in R² on the test rows of each group, mean over the folds; one column per
    group of GROUPS).
    """
    group_col, _ = SCHEMES[scheme]
    oof = pd.DataFrame({"evse_id": p["evse_id"], "site_id": p["site_id"], "y": p[TARGET],
                        "hours_known_12m": p["hours_known_12m"], "ladeart": p["ladeart"].astype(str),
                        "scheme": scheme, "fold": -1}, index=p.index)
    imp = []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=N_SPLITS).split(p, groups=p[group_col])):
        train, test = fold_frames(p, ref, tr, te, scheme)
        oof.loc[test.index, "fold"] = k
        oof.loc[test.index, "nb_n_1km_same"] = test["nb_n_1km_same"]
        oof.loc[test.index, "nb_dist_knn_km"] = test["nb_dist_knn_km"]
        for name in models:
            pred, est = fit_predict(name, train, test)
            oof.loc[test.index, name] = pred
            if importance and name == APP_MODEL:
                for group, model in est.items():
                    rows = test["ladeart"].astype(str).isin(GROUPS[group])
                    r = permutation_importance(model, test.loc[rows, APP_FEATURES], test.loc[rows, TARGET],
                                               n_repeats=3, random_state=SEED, scoring="r2", n_jobs=1)
                    imp.append(pd.Series(r.importances_mean, index=APP_FEATURES, name=group))
        log(f"  {scheme} fold {k + 1}/{N_SPLITS}: train {len(train):,}, test {len(test):,}")
    if not imp:
        return oof, None
    by_group = pd.concat(imp, axis=1).T.groupby(level=0).mean().T   # features × groups, mean over the folds
    by_group.index.name = "feature"
    return oof, by_group[[g for g in GROUPS if g in by_group]].sort_values(list(GROUPS)[-1], ascending=False)


def per_site(oof: pd.DataFrame, models=MODELS) -> pd.DataFrame:
    """One row per site and fold: occupancy of the site (known hours as weights) and mean prediction."""
    cols = [m for m in models if m in oof]
    w = oof["hours_known_12m"].fillna(0).clip(lower=1)
    x = oof.assign(_w=w, _wy=oof["y"] * w)
    g = x.groupby(["fold", "site_id"])
    out = g[cols].mean().join(g[["_w", "_wy"]].sum()).join(g["ladeart"].first())
    out["y"] = out["_wy"] / out["_w"]
    return out.drop(columns=["_w", "_wy"]).reset_index()


def summarise(oof: pd.DataFrame, models=MODELS, min_n: int = 30) -> pd.DataFrame:
    """
    Metrics per fold, averaged over the folds (a pooled Spearman would mix the fold means), per subset; the
    subset "per site" compares sites instead of points (per_site).
    """
    models = [m for m in models if m in oof]
    by_site = {"per site": per_site(oof, models)} if {"site_id", "hours_known_12m"} <= set(oof) else {}
    subsets = {"all": pd.Series(True, index=oof.index), "AC": oof["ladeart"].eq("AC"),
               "DC+HPC": oof["ladeart"].isin(["DC", "HPC"]),
               "no neighbour within 1 km": oof["nb_n_1km_same"].eq(0),
               "nearest stations > 3 km": oof["nb_dist_knn_km"].gt(3)}
    parts = {sub: oof[mask] for sub, mask in subsets.items()} | by_site
    rows = []
    for sub, part in parts.items():
        if len(part) < min_n:
            continue
        for name in models:
            per_fold = [metrics(f["y"], f[name]) for _, f in part.groupby("fold") if len(f) >= min_n]
            if not per_fold:
                continue
            m = pd.DataFrame(per_fold).mean()
            rows.append({"scheme": oof["scheme"].iat[0], "subset": sub, "model": name, "n": len(part),
                         "folds": len(per_fold), **m.drop("n").to_dict(),
                         "spearman_sd": pd.DataFrame(per_fold)["spearman"].std()})
    return pd.DataFrame(rows)


def previous_year(point_month: pd.DataFrame, months=PREVIOUS_MONTHS, min_months: int = 6) -> pd.Series:
    """Occupancy of the same EvseIDs one year earlier (for points whose ID stayed the same)."""
    pm = point_month[(point_month["month"] >= months[0]) & (point_month["month"] <= months[1])]
    g = pm.groupby("evse_id")
    s = g[["hours_occupied", "hours_known"]].sum()
    occ = (s["hours_occupied"] / s["hours_known"]).where(g["occupied_share"].count() >= min_months)
    return occ.dropna().rename("occ_previous_year")


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-importance", action="store_true", help="skip the permutation importance")
    args = ap.parse_args()
    t0 = time.time()
    if not POINTS.exists():
        raise SystemExit(f"missing {POINTS}; run scripts/build_points.py first")
    p, ref = prepare(pd.read_parquet(POINTS))
    print(f"training points {len(p):,} ({p['ladeart'].value_counts().to_dict()}), "
          f"{p['fold_block_10km'].nunique()} blocks, {p['fold_kanton'].nunique()} cantons")

    all_oof, all_metrics, importance = [], [], None
    for scheme in SCHEMES:
        oof, imp = cross_validate(p, ref, scheme, importance=(scheme == "site" and not args.no_importance))
        all_oof.append(oof)
        all_metrics.append(summarise(oof))
        importance = imp if imp is not None else importance
    oof, met = pd.concat(all_oof), pd.concat(all_metrics, ignore_index=True)

    OUT.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(OUT / "v2_oof.parquet", index=False)
    met.to_csv(OUT / "v2_cv_metrics.csv", index=False)
    if importance is not None:
        importance.to_csv(OUT / "v2_importance.csv")

    # ---- report
    print("\n" + "=" * 72 + "\nRESULTS (out of fold)\n" + "=" * 72)
    for (scheme, sub), part in met.groupby(["scheme", "subset"], sort=False):
        print(f"\n{scheme} | {sub} (n = {part['n'].iat[0]:,})")
        print(part.set_index("model")[["spearman", "spearman_sd", "mae", "r2", "lift_top10"]].round(3).to_string())
    if importance is not None:
        for group in importance:
            print(f"\npermutation importance {APP_MODEL}, {group} (drop in R², site folds), top 15:")
            print(importance[group].sort_values(ascending=False).head(15).round(4).to_string())
    try:
        prev = previous_year(pd.read_parquet(POINT_MONTH, columns=["month", "evse_id", "hours_occupied",
                                                                     "hours_known", "occupied_share"]))
    except (OSError, ValueError) as e:  # missing or unreadable archive: skip the check over time
        print(f"\ncheck over time skipped: {POINT_MONTH} not readable ({str(e)[:60]})")
        prev = None
    if prev is not None:
        o = oof[oof["scheme"].eq("site")].set_index("evse_id").join(prev, how="inner")
        print(f"\none year earlier ({PREVIOUS_MONTHS[0]} – {PREVIOUS_MONTHS[1]}, same EvseID, {len(o):,} points): "
              f"Spearman with the measured 12 months {spearmanr(o['y'], o['occ_previous_year']).statistic:.3f}")
        for name in ("neighbour_rule", "gbm_env", f"gbm_env_w_{WEIGHTING}", "gbm_all", APP_MODEL):
            print(f"  {name:15s} prediction vs one year earlier: "
                  f"Spearman {spearmanr(o[name], o['occ_previous_year']).statistic:.3f}")
    print(f"\nruntime {time.time() - t0:.0f} s | data/model/v2_cv_metrics.csv, v2_oof.parquet, v2_importance.csv")


if __name__ == "__main__":
    main()
