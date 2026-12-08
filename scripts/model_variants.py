#!/usr/bin/env python3
"""
Variants of the app's model in the cross-validation of scripts/model_v2.py (same folds, weights and metrics):

  one         the model of the app up to B-v2.2 (model_v2 ENV + SITE, weights hours × site): one model for all kinds
  split       the same features, but one model for AC and one for DC + HPC
  one+road    one model with three road features at the exact location (below)
  split+road  both

Road features (site_features.road_features, from the national passenger transport model NPVM 2017+; stored in
points.parquet since B-v2.3):
  dist_motorway_km   distance to the nearest motorway carriageway (link types below 20 with capacity ≥ 3500)
  dist_ramp_km       distance to the nearest motorway link of lower capacity (ramps and junctions; a proxy for
                     the distance to the next exit)
  dwv_max_300m       highest daily traffic of cars (DWV_PW) on a link within 300 m (the cell feature
                     max_dwv_pw covers the whole 1 km cell)

Result (6.12.2026, docs/model_v2.md): split + road improves fast chargers a little (Spearman DC + HPC
by site 0.41 → 0.44, new region 0.40 → 0.44), AC and all points barely. Together with the jobs features of
scripts/extra_features.py it became the app's model B-v2.3 (7.12.2026, model_v2 "gbm_app").

Reads   data/points/points.parquet (with the road columns of scripts/build_points.py)
Writes  data/model/variants_cv_metrics.csv

Run:   python3 -I scripts/model_variants.py
Needs pandas, numpy, scikit-learn, pyarrow.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

_HERE = Path(__file__).resolve().parent
ROOT = (_HERE.parent if _HERE.name == "scripts" else _HERE) / "data"
sys.path.insert(0, str(_HERE))

import model_v2 as mv  # noqa: E402

OUT = ROOT / "model" / "variants_cv_metrics.csv"
BASE = mv.ENV + mv.SITE        # the app's features up to B-v2.2
ROAD = list(mv.ROAD)
VARIANTS = {"one": (BASE, False), "split": (BASE, True), "one+road": (BASE + ROAD, False),
            "split+road": (BASE + ROAD, True)}
GROUPS = tuple(list(kinds) for kinds in mv.GROUPS.values())


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], split: bool) -> np.ndarray:
    """Prediction of the app's model (Poisson boosting, weights hours × site), as one model or per group."""
    groups = GROUPS if split else (GROUPS[0] + GROUPS[1],)
    out = np.full(len(test), np.nan)
    for kinds in groups:
        tr = train[train["ladeart"].astype(str).isin(kinds)]
        te = test["ladeart"].astype(str).isin(kinds).to_numpy()
        if te.any() and len(tr):
            model = mv._gbm().fit(tr[cols], tr[mv.TARGET], sample_weight=mv.sample_weights(tr, "hs"))
            out[te] = model.predict(test.loc[te, cols]).clip(0, 1)
    return out


def cross_validate(p: pd.DataFrame, scheme: str, variants: dict = VARIANTS, log=print) -> pd.DataFrame:
    """Out-of-fold predictions of the variants (folds of model_v2; the variants use no neighbour features)."""
    group_col, _ = mv.SCHEMES[scheme]
    oof = pd.DataFrame({"evse_id": p["evse_id"], "site_id": p["site_id"], "y": p[mv.TARGET],
                        "hours_known_12m": p["hours_known_12m"], "ladeart": p["ladeart"].astype(str),
                        "scheme": scheme, "fold": -1, "nb_n_1km_same": p["nb_n_1km_same"],
                        "nb_dist_knn_km": p["nb_dist_knn_km"]}, index=p.index)
    for k, (tr, te) in enumerate(GroupKFold(n_splits=mv.N_SPLITS).split(p, groups=p[group_col])):
        train, test = p.iloc[tr], p.iloc[te]
        oof.loc[test.index, "fold"] = k
        for name, (cols, split) in variants.items():
            oof.loc[test.index, name] = fit_predict(train, test, cols, split)
        log(f"  {scheme} fold {k + 1}/{mv.N_SPLITS}")
    return oof


def read_points() -> pd.DataFrame:
    """Training rows of points.parquet; stops if the road and jobs columns (B-v2.3) are missing."""
    if not mv.POINTS.exists():
        sys.exit(f"missing {mv.POINTS}; run scripts/build_points.py first")
    p, _ = mv.prepare(pd.read_parquet(mv.POINTS))
    missing = [c for c in ROAD + mv.JOBS if c not in p]
    if missing:
        sys.exit(f"points.parquet lacks {missing}; rebuild it with scripts/build_points.py")
    return p


def main() -> None:
    t0 = time.time()
    p = read_points()
    print(f"training points {len(p):,}\n" + p[ROAD].describe().round(2).to_string())
    out = pd.concat([mv.summarise(cross_validate(p, scheme), list(VARIANTS)) for scheme in ("site", "block_10km")])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    show = out[out["subset"].isin(["all", "AC", "DC+HPC", "per site"])]
    for col in ("spearman", "spearman_sd", "lift_top10"):
        print(f"\n{col} (mean over the folds)")
        print(show.pivot_table(index=["scheme", "subset"], columns="model", values=col)[list(VARIANTS)]
              .round(3).to_string())
    print(f"\nruntime {time.time() - t0:.0f} s | {OUT.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    main()
