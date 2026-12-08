#!/usr/bin/env python3
"""
Model choice: is gradient boosting the right model for the app, and do its settings matter?

The model of the app (B-v2.3: model_v2.APP_FEATURES, one model for AC and one for DC + HPC, weights
model_v2.WEIGHTING) against other models on the same features, in the same folds of scripts/model_v2.py, with the
same weights and metrics:
  gbm             the model of the app (gradient boosting, Poisson loss)
  gbm_squared     the same with squared error instead of Poisson loss
  linear          linear regression (ridge, penalty chosen by leave-one-out inside the training fold)
  poisson_glm     Poisson regression (log link, small ridge penalty): the linear counterpart of the app model
  random_forest   random forest, 300 trees, at least 20 points per leaf
For the two linear models, missing values get the training median plus a missing flag, counts and distances
enter as log(1 + x), all columns are standardised and the categories one-hot coded. The trees use the raw values.

Second, the hyperparameters of the app model: they were set once and not tuned (docs/model_v2.md). Each is made
smaller and larger, one at a time, the others as in the app. Choosing the best setting from these folds would
flatter it, because the test folds would choose; the table shows how much the result depends on the settings.

Gains are paired, as in scripts/extra_features.py: Spearman of a model minus that of the app model on the same
test rows of each fold, with the number of folds where it is better.

Reads   data/points/points.parquet (with the road and jobs columns of B-v2.3)
Writes  data/model/model_choice_cv_metrics.csv   one row per scheme, subset and model (model_v2.summarise)
        data/model/model_choice_gain.csv         paired gain against the app model, per scheme, subset and model
        data/model/model_choice_tuning.csv       one row per scheme, subset and setting of the app model
Run:    python3 -I scripts/model_choice.py   (about 10 minutes)
Needs pandas, numpy, scipy, scikit-learn, pyarrow.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor, RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

_HERE = Path(__file__).resolve().parent
ROOT = (_HERE.parent if _HERE.name == "scripts" else _HERE) / "data"
sys.path.insert(0, str(_HERE))

import model_v2 as mv  # noqa: E402
import model_variants as mvar  # noqa: E402

OUT = ROOT / "model"
OUT_METRICS = OUT / "model_choice_cv_metrics.csv"
OUT_GAIN = OUT / "model_choice_gain.csv"
OUT_TUNING = OUT / "model_choice_tuning.csv"

FEATURES = mv.APP_FEATURES
CATEGORICAL = list(mv.CATEGORIES)                       # ladeart, accessibility
NO_LOG = {"share_no_home_charging", "open_24h"}         # a share and a 0/1 flag; all other numbers are counts,
                                                        # distances, power or sizes (never negative)
MODELS = ["gbm", "gbm_squared", "linear", "poisson_glm", "random_forest"]
COMPARE_SCHEMES = ("site", "block_10km", "kanton")
TUNING_SCHEMES = ("site", "block_10km")
# the settings of the app (model_v2._gbm), each made smaller and larger
TUNING = {"learning_rate": (0.025, 0.1), "max_iter": (200, 800), "max_leaf_nodes": (15, 63),
          "min_samples_leaf": (20, 80), "l2_regularization": (0.0, 5.0)}


# ------------------------------------------------------------------ design matrices
def linear_design(train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Design for the linear models, fitted on `train` only: log(1 + x) for counts and distances, training median
    plus a missing flag for gaps, one-hot categories (fixed categories, so train and test get the same
    columns), standardised.
    """
    numeric = [c for c in FEATURES if c not in CATEGORICAL]
    logged = [c for c in numeric if c not in NO_LOG]

    def raw(df: pd.DataFrame) -> pd.DataFrame:
        x = df[numeric].astype(float)
        x[logged] = np.log1p(x[logged].clip(lower=0))
        return pd.concat([x, pd.get_dummies(df[CATEGORICAL], dtype=float)], axis=1)

    a, b = raw(train), raw(test)
    imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True).fit(a)
    scaler = StandardScaler().fit(imputer.transform(a))
    return scaler.transform(imputer.transform(a)), scaler.transform(imputer.transform(b))


def tree_design(df: pd.DataFrame) -> pd.DataFrame:
    """Features for the random forest: categories as their codes, gaps left as NaN (handled by the trees)."""
    x = df[FEATURES].copy()
    for col in CATEGORICAL:
        x[col] = x[col].cat.codes.replace(-1, np.nan).astype(float)
    return x.astype(float)


def make(name: str, params: dict | None = None):
    """A fresh estimator: the app model with optional other settings, or one of the comparison models."""
    if name == "gbm":
        return mv._gbm().set_params(**(params or {}))
    if name == "gbm_squared":
        return mv._gbm().set_params(loss="squared_error")
    if name == "linear":
        return RidgeCV(alphas=np.logspace(-3, 3, 13))
    if name == "poisson_glm":
        return PoissonRegressor(alpha=1e-3, max_iter=3000)
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=20, max_features=0.33, n_jobs=-1,
                                     random_state=mv.SEED)
    raise ValueError(f"unknown model {name}")


def fit_predict(name: str, train: pd.DataFrame, test: pd.DataFrame, params: dict | None = None) -> np.ndarray:
    """One model per group of model_v2.GROUPS, trained with the weights of the app, predictions clipped to 0–1."""
    out = np.full(len(test), np.nan)
    for kinds in mv.GROUPS.values():
        tr = train[train["ladeart"].astype(str).isin(kinds)]
        te = test["ladeart"].astype(str).isin(kinds).to_numpy()
        if not (te.any() and len(tr)):
            continue
        if name in ("linear", "poisson_glm"):
            x_tr, x_te = linear_design(tr, test.loc[te])
        elif name == "random_forest":
            x_tr, x_te = tree_design(tr), tree_design(test.loc[te])
        else:
            x_tr, x_te = tr[FEATURES], test.loc[te, FEATURES]
        model = make(name, params).fit(x_tr, tr[mv.TARGET], sample_weight=mv.sample_weights(tr, mv.WEIGHTING))
        out[te] = np.asarray(model.predict(x_te), float).clip(0, 1)
    return out


# ------------------------------------------------------------------ cross-validation
def settings() -> dict[str, dict]:
    """The app's settings ("default") and each setting of TUNING made smaller and larger."""
    out = {"default": {}}
    for param, values in TUNING.items():
        for v in values:
            out[f"{param}={v:g}"] = {param: v}
    return out


def cross_validate(p: pd.DataFrame, scheme: str, models: dict[str, tuple[str, dict | None]], log=print
                   ) -> pd.DataFrame:
    """Out-of-fold predictions (folds of model_v2, which these models need no neighbour features for)."""
    group_col, _ = mv.SCHEMES[scheme]
    oof = pd.DataFrame({"evse_id": p["evse_id"], "site_id": p["site_id"], "y": p[mv.TARGET],
                        "hours_known_12m": p["hours_known_12m"], "ladeart": p["ladeart"].astype(str),
                        "scheme": scheme, "fold": -1, "nb_n_1km_same": p["nb_n_1km_same"],
                        "nb_dist_knn_km": p["nb_dist_knn_km"]}, index=p.index)
    for k, (tr, te) in enumerate(GroupKFold(n_splits=mv.N_SPLITS).split(p, groups=p[group_col])):
        train, test = p.iloc[tr], p.iloc[te]
        oof.loc[test.index, "fold"] = k
        for label, (name, params) in models.items():
            oof.loc[test.index, label] = fit_predict(name, train, test, params)
        log(f"  {scheme} fold {k + 1}/{mv.N_SPLITS}")
    return oof


def paired_gain(oof: pd.DataFrame, models: list[str], base: str, min_n: int = 30) -> pd.DataFrame:
    """Spearman of each model minus that of `base` per fold (same test rows): mean, spread, folds better."""
    site = mv.per_site(oof, models + [base])
    parts = {"all": oof, "AC": oof[oof["ladeart"].eq("AC")], "DC+HPC": oof[oof["ladeart"].isin(["DC", "HPC"])],
             "per site": site}
    rows = []
    for sub, part in parts.items():
        for model in models:
            d = np.array([mv.metrics(f["y"], f[model])["spearman"] - mv.metrics(f["y"], f[base])["spearman"]
                          for _, f in part.groupby("fold") if len(f) >= min_n])
            if len(d):
                rows.append({"scheme": oof["scheme"].iat[0], "subset": sub, "model": model, "base": base,
                             "folds": len(d), "gain": d.mean(), "gain_sd": d.std(ddof=1) if len(d) > 1 else np.nan,
                             "folds_better": int((d > 0).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    p = mvar.read_points()
    print(f"training points {len(p):,}, features {len(FEATURES)}, groups {list(mv.GROUPS)}")

    compare = {name: (name, None) for name in MODELS}
    metrics, gains = [], []
    for scheme in COMPARE_SCHEMES:
        print(f"\nmodels, {scheme}")
        oof = cross_validate(p, scheme, compare)
        metrics.append(mv.summarise(oof, MODELS))
        gains.append(paired_gain(oof, [m for m in MODELS if m != "gbm"], "gbm"))
    met, gain = pd.concat(metrics, ignore_index=True), pd.concat(gains, ignore_index=True)

    tune = {label: ("gbm", params) for label, params in settings().items()}
    tuning = []
    for scheme in TUNING_SCHEMES:
        print(f"\nsettings of the app model, {scheme}")
        oof = cross_validate(p, scheme, tune)
        s = mv.summarise(oof, list(tune)).rename(columns={"model": "setting"})
        g = paired_gain(oof, [t for t in tune if t != "default"], "default")
        tuning.append(s.merge(g.rename(columns={"model": "setting"}).drop(columns=["base", "folds"]),
                              on=["scheme", "subset", "setting"], how="left"))
    tun = pd.concat(tuning, ignore_index=True)
    tun.insert(3, "parameter", tun["setting"].str.split("=").str[0])

    OUT.mkdir(parents=True, exist_ok=True)
    met.to_csv(OUT_METRICS, index=False)
    gain.to_csv(OUT_GAIN, index=False)
    tun.to_csv(OUT_TUNING, index=False)

    print("\n" + "=" * 72 + "\nRESULTS (Spearman, mean over the folds)\n" + "=" * 72)
    show = met[met["subset"].isin(["all", "per site", "AC", "DC+HPC"])]
    print(show.pivot_table(index="model", columns=["scheme", "subset"], values="spearman").loc[MODELS].round(3)
          .to_string())
    print("\npaired gain against the app model (subset all):")
    print(gain[gain["subset"].eq("all")].round(3).to_string(index=False))
    print("\nsettings of the app model (subset all):")
    print(tun[tun["subset"].eq("all")][["scheme", "setting", "spearman", "gain", "folds_better", "r2"]]
          .round(3).to_string(index=False))
    print(f"\nruntime {time.time() - t0:.0f} s | {OUT_METRICS.name}, {OUT_GAIN.name}, {OUT_TUNING.name} in data/model/")


if __name__ == "__main__":
    main()
