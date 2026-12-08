#!/usr/bin/env python3
"""
Predictions for the app (data contract in docs/architecture.md): the expected 12-month occupancy of
a NEW charging point in every 1 km cell for each charger type, with an 80 % band. The new point is described
by the candidates table of scripts/build_candidates.py (same columns and functions as the training table);
features and models as in scripts/model_v2.py; method and results: docs/model_v2.md.

Reads   data/points/points.parquet            measured charging points (scripts/build_points.py)
        data/candidates/candidates.parquet    one new point per cell and charger type (scripts/build_candidates.py)
Writes  data/model/predictions.parquet        cell_id, charger, pred_occupancy, pred_low, pred_high, model_version,
                                              plus n_sites_1km, nb_dist_knn_km and model_used
        data/model/v2_band_check.csv          coverage of the band in the cross-validation by site
        data/model/v2_band_offsets.csv        widening of the band per charger type (conformal)
        data/model/v2_band_oof.parquet        out-of-fold prediction and measured occupancy per training point
                                              (folds by site): the errors behind the break-even chance of the app
        data/model/live_model.joblib, .json   the fitted models (three per group), band offsets and assumptions of
                                              a new point, for the live prediction of the app (scripts/live_model.py)

Assumptions for the new point (site, station size, opening hours): docs/candidates_schema.md. The neighbour
columns of both tables are recomputed by site (model_v2.with_neighbours): a training point never sees its own
site, and a site counts once, for the training points as for the new points.
Model (B-v2.3, model_v2 "gbm_app"): surroundings, roads, jobs and own attributes (FEATURES = model_v2.APP_FEATURES)
in every cell, one model for AC and one for DC + HPC (model_v2.GROUPS); with the own site left out the neighbour
occupancy adds nothing in the cross-validation (docs/model_v2.md). The neighbour columns are still computed for
n_sites_1km and nb_dist_knn_km. Band: quantile gradient boosting at 10 % and 90 % on the same features and groups,
widened per charger type so that 80 % of the measured points lie inside out of fold (conformalized quantile
regression, folds by site). All models are trained with the weights of model_v2.WEIGHTING (known hours and
1 / points of the site, model_v2.sample_weights), normalised within the group.
Up to B-v2.2: one model for all charger types on surroundings and own attributes (model_v2 "gbm_env_w_hs").

Run:   python3 -I scripts/predict_v2.py                # about 2 min
       python3 -I scripts/predict_v2.py --no-band-check
Needs pandas, numpy, pyarrow, scipy, scikit-learn.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from build_candidates import ACCESSIBILITY, OPEN_24H, station_sizes  # noqa: E402
from model_v2 import (APP_FEATURES, CATEGORIES, GROUPS, N_SPLITS, NB, POINTS, ROOT, SEED, TARGET,  # noqa: E402
                      WEIGHTING, _gbm, fold_frames, prepare, sample_weights, typed, with_neighbours)

CANDIDATES = ROOT / "candidates" / "candidates.parquet"
OUT = ROOT / "model"
LIVE_MODEL = OUT / "live_model.joblib"   # + live_model.json (metadata, readable without unpickling)
MODEL_VERSION = "B-v2.3"
CHARGERS = ["ac_22", "dc_50", "dc_150", "dc_350"]
QUANTILES = (0.1, 0.9)
COVERAGE = 0.8
# Features of the prediction and the band, chosen in the cross-validation: with the own site left out, neighbour
# occupancy adds nothing (docs/model_v2.md, 29.11.2026); separate models for AC and DC + HPC with road and jobs
# features rank better in every fold by site (docs/model_v2.md, 7.12.2026).
MODEL = "gbm_app"
FEATURES = APP_FEATURES
ALL = FEATURES + NB


# ------------------------------------------------------------------ models
def _quantile(q: float) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=400, learning_rate=0.05,
                                         max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
                                         categorical_features="from_dtype", early_stopping=False, random_state=SEED)


def fit_models(train: pd.DataFrame, features: list[str] | None = None, weighting: str | None = WEIGHTING,
               groups: dict[str, tuple[str, ...]] = GROUPS) -> dict:
    """
    Point model and the two quantile models of the band per group of charger types (groups: name -> ladeart
    values), each trained only on its group, on `features` (default FEATURES), weighted within the group.
    """
    cols = features or FEATURES
    fitted = {}
    for name, kinds in groups.items():
        tr = train[train["ladeart"].astype(str).isin(kinds)]
        if tr.empty:
            raise ValueError(f"no training points for the group {name} ({', '.join(kinds)})")
        w = sample_weights(tr, weighting)
        fitted[name] = {"kinds": list(kinds), "main": _gbm().fit(tr[cols], tr[TARGET], sample_weight=w),
                        "low": _quantile(QUANTILES[0]).fit(tr[cols], tr[TARGET], sample_weight=w),
                        "high": _quantile(QUANTILES[1]).fit(tr[cols], tr[TARGET], sample_weight=w)}
    return {"cols": cols, "groups": fitted}


def predict(models: dict, X: pd.DataFrame, offsets: dict[str, float] | None = None) -> pd.DataFrame:
    """
    Point prediction and band from the models of the row's group (by ladeart), the band widened by the conformal
    offset of the charger type if given. A row whose ladeart is in no group gets no prediction (NaN).
    """
    cols = models["cols"]
    kind = X["ladeart"].astype(str).to_numpy()
    raw = {part: np.full(len(X), np.nan) for part in ("main", "low", "high")}
    for group in models["groups"].values():
        rows = np.isin(kind, group["kinds"])
        if rows.any():
            x = X.loc[rows, cols]
            for part, values in raw.items():
                values[rows] = group[part].predict(x)
    pred = raw["main"].clip(0, 1)
    widen = X["ladeart"].astype(str).map(offsets or {}).fillna(0).to_numpy()
    low = np.minimum((raw["low"] - widen).clip(0, 1), pred)
    high = np.maximum((raw["high"] + widen).clip(0, 1), pred)
    return pd.DataFrame({"pred_occupancy": pred, "pred_low": low, "pred_high": high, "model_used": MODEL},
                        index=X.index)


def conformal_offsets(oof: pd.DataFrame, coverage: float = COVERAGE) -> dict[str, float]:
    """Per charger type: widening of [low, high] so that `coverage` of the out-of-fold points lie inside
    (conformalized quantile regression: quantile of max(low - y, y - high))."""
    score = np.maximum(oof["pred_low"] - oof["y"], oof["y"] - oof["pred_high"])
    return {t: float(np.quantile(score[oof["ladeart"].eq(t)], coverage)) for t in oof["ladeart"].unique()}


def coverage_table(o: pd.DataFrame) -> pd.DataFrame:
    o = o.assign(inside=(o["y"] >= o["pred_low"]) & (o["y"] <= o["pred_high"]), width=o["pred_high"] - o["pred_low"])
    rows = [("all", o)] + [(t, o[o["ladeart"].eq(t)]) for t in CATEGORIES["ladeart"]] + \
           [(f"model {m}", o[o["model_used"].eq(m)]) for m in o["model_used"].unique()]
    return pd.DataFrame([{"subset": name, "n": len(x), "inside_band": x["inside"].mean(),
                          "below": (x["y"] < x["pred_low"]).mean(), "above": (x["y"] > x["pred_high"]).mean(),
                          "mean_width": x["width"].mean()} for name, x in rows if len(x)])


def band_check(p: pd.DataFrame, ref: pd.DataFrame, log=print
               ) -> tuple[pd.DataFrame, dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Out of fold (folds by site, neighbour features per fold as in model_v2.py): coverage of the raw band,
    the conformal offsets per charger type, the coverage after widening, and the out-of-fold predictions."""
    parts = []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=N_SPLITS).split(p, groups=p["site_id"])):
        train, test = fold_frames(p, ref, tr, te, "site")
        out = predict(fit_models(train), test)
        parts.append(out.assign(y=test[TARGET].to_numpy(), ladeart=test["ladeart"].astype(str).to_numpy()))
        log(f"  band check fold {k + 1}/{N_SPLITS}")
    o = pd.concat(parts)
    offsets = conformal_offsets(o)
    w = o["ladeart"].map(offsets).fillna(0)
    widened = o.assign(pred_low=np.minimum((o["pred_low"] - w).clip(0, 1), o["pred_occupancy"]),
                       pred_high=np.maximum((o["pred_high"] + w).clip(0, 1), o["pred_occupancy"]))
    return coverage_table(o), offsets, coverage_table(widened), o[["ladeart", "pred_occupancy", "y"]]


def save_live_model(models: dict, offsets: dict[str, float], sizes: dict[str, float], n_train: int,
                    path: Path = LIVE_MODEL) -> dict:
    """
    The fitted models for the live prediction of the app (scripts/live_model.py): joblib file with the
    models and band offsets, and a JSON file beside it with the version, features, library versions and the
    assumptions of a new point. A joblib file only loads reliably with the scikit-learn version that wrote it;
    the app pins that version (app/backend/requirements.txt, checked in app/backend/tests/test_live.py).
    """
    import joblib
    import sklearn

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": models, "offsets": offsets}, path, compress=3)
    meta = {"model_version": MODEL_VERSION, "model": MODEL, "features": list(models["cols"]),
            "groups": {name: g["kinds"] for name, g in models["groups"].items()},
            "weighting": WEIGHTING, "quantiles": list(QUANTILES), "coverage": COVERAGE,
            "offsets": {k: float(v) for k, v in offsets.items()},
            "station_sizes": {k: float(v) for k, v in sizes.items()},
            "accessibility": ACCESSIBILITY, "open_24h": OPEN_24H, "training_points": int(n_train),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sklearn": sklearn.__version__, "numpy": np.__version__, "python": platform.python_version()}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return meta


# ------------------------------------------------------------------ main
def read_candidates(path: Path = CANDIDATES) -> pd.DataFrame:
    """Candidates table with typed features; stops if a model feature is missing."""
    c = pd.read_parquet(path)
    missing = [col for col in ALL if col not in c.columns]
    if missing:
        raise SystemExit(f"{path} lacks model features {missing}; rebuild it with scripts/build_candidates.py")
    return typed(c)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-band-check", action="store_true", help="skip the cross-validated check of the band")
    args = ap.parse_args()
    t0 = time.time()
    for f, script in ((POINTS, "build_points.py"), (CANDIDATES, "build_candidates.py")):
        if not f.exists():
            raise SystemExit(f"missing {f}; run scripts/{script} first")
    p, ref = prepare(pd.read_parquet(POINTS))
    c = read_candidates()
    print(f"training points {len(p):,} | candidates {len(c):,} rows "
          f"({c['cell_id'].nunique():,} cells × {c['charger'].nunique()} charger types)")

    offsets_file = OUT / "v2_band_offsets.csv"
    if args.no_band_check:
        offsets = (pd.read_csv(offsets_file).set_index("ladeart")["offset"].to_dict() if offsets_file.exists() else {})
        print(f"band offsets {'from ' + offsets_file.name if offsets else 'missing: band NOT calibrated'}")
    else:
        raw, offsets, calibrated, oof = band_check(p, ref, log=lambda *a: None)
        OUT.mkdir(parents=True, exist_ok=True)
        oof.reset_index(drop=True).to_parquet(OUT / "v2_band_oof.parquet", index=False)
        pd.concat([raw.assign(band="raw"), calibrated.assign(band="calibrated")]).to_csv(OUT / "v2_band_check.csv",
                                                                                         index=False)
        pd.Series(offsets, name="offset").rename_axis("ladeart").to_csv(offsets_file)
    # final fit and new points: neighbours by site from all measured points
    models = fit_models(with_neighbours(p, ref))
    save_live_model(models, offsets, station_sizes(ref), len(p))
    c = with_neighbours(c, ref)
    c = c.join(predict(models, c, offsets))
    pred = c[["cell_id", "charger", "pred_occupancy", "pred_low", "pred_high"]].assign(
        model_version=MODEL_VERSION, n_sites_1km=c["nb_n_1km_same"].astype(int),
        nb_dist_knn_km=c["nb_dist_knn_km"], model_used=c["model_used"])
    OUT.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(OUT / "predictions.parquet", index=False)

    # ---- checks
    print("\n" + "=" * 72 + "\nCHECKS\n" + "=" * 72)
    summary = pred.groupby("charger").agg(
        cells=("cell_id", "size"), mean=("pred_occupancy", "mean"), p10=("pred_occupancy", lambda x: x.quantile(.1)),
        median=("pred_occupancy", "median"), p90=("pred_occupancy", lambda x: x.quantile(.9)),
        band_width=("pred_high", "mean"), with_site_1km=("n_sites_1km", lambda x: (x > 0).mean()))
    summary["band_width"] -= pred.groupby("charger")["pred_low"].mean()
    print(summary.reindex(CHARGERS).round(3).to_string())
    m = p.groupby(["cell_id", "ladeart"], observed=True)[TARGET].mean().rename("measured").reset_index()
    for charger in CHARGERS:
        x = c[c["charger"].eq(charger)].merge(m, on=["cell_id", "ladeart"])
        print(f"{charger}: cells with measured {x['ladeart'].iat[0] if len(x) else '-'} points {len(x):,}, Spearman "
              f"prediction vs measured mean {x['pred_occupancy'].corr(x['measured'], method='spearman'):.3f} (in sample)")
    top = c[c["charger"].eq("dc_150")].nlargest(10, "pred_occupancy")
    print("\ntop 10 cells for dc_150:\n" + top[["cell_id", "gemeinde", "kanton", "pred_occupancy", "pred_low",
                                               "pred_high", "cp_other_3x3", "nb_n_1km_same", "nb_dist_knn_km"]
                                              ].round(3).to_string(index=False))
    if not args.no_band_check:
        print(f"\nband {QUANTILES[0]:.0%}–{QUANTILES[1]:.0%} out of fold (folds by site), target {COVERAGE:.0%} inside")
        print("raw quantile models:\n" + raw.round(3).to_string(index=False))
        print(f"offsets per charger type: { {k: round(v, 3) for k, v in offsets.items()} }")
        print("after widening:\n" + calibrated.round(3).to_string(index=False))
        print("measured >= prediction out of fold: "
              + ", ".join(f"{t} {np.mean(g['y'] >= g['pred_occupancy']):.2f}" for t, g in oof.groupby("ladeart")))
    print(f"\nruntime {time.time() - t0:.0f} s | data/model/predictions.parquet ({len(pred):,} rows), "
          f"{LIVE_MODEL.relative_to(ROOT.parent)} ({LIVE_MODEL.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
