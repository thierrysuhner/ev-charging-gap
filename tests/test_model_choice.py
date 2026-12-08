import numpy as np
import pandas as pd
import pytest

from scripts import model_v2 as mv
from scripts.model_choice import FEATURES, MODELS, TUNING, fit_predict, linear_design, paired_gain, settings


def _points(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """Synthetic training rows with every feature of the app model: occupancy rises with jobs for AC and falls
    with the distance to the motorway for fast chargers; some parking capacities are missing."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.uniform(0, 100, n) for c in FEATURES if c not in mv.CATEGORIES})
    df["share_no_home_charging"] = rng.uniform(0, 1, n)
    df["open_24h"] = rng.integers(0, 2, n).astype(float)
    df.loc[rng.uniform(size=n) < 0.4, "parking_public_capacity"] = np.nan
    kind = rng.choice(["AC", "DC", "HPC"], n)
    df["ladeart"] = pd.Categorical(kind, categories=mv.CATEGORIES["ladeart"])
    df["accessibility"] = pd.Categorical(["Free publicly accessible"] * n, categories=mv.CATEGORIES["accessibility"])
    signal = np.where(kind == "AC", df["jobs_1km"] / 100, 1 - df["dist_motorway_km"] / 100)
    df[mv.TARGET] = (0.02 + 0.2 * signal + rng.normal(0, 0.01, n)).clip(0, 1)
    df["hours_known_12m"] = 8760.0
    df["site_id"] = [f"s{i}" for i in range(n)]
    return df


def test_linear_design_is_fitted_on_training_rows_and_fills_gaps():
    df = _points()
    a, b = linear_design(df.iloc[:400], df.iloc[400:])
    assert a.shape[1] == b.shape[1] and np.isfinite(a).all() and np.isfinite(b).all()
    assert np.allclose(a.mean(axis=0), 0, atol=1e-9)              # standardised on the training rows
    # numbers + one-hot categories (3 kinds + 3 access types) + one missing flag (parking capacity)
    assert a.shape[1] == len(FEATURES) - 2 + 3 + 3 + 1


@pytest.mark.parametrize("name", MODELS)
def test_every_model_learns_each_group(name):
    df = _points()
    pred = fit_predict(name, df.iloc[:450], df.iloc[450:])
    y = df[mv.TARGET].to_numpy()[450:]
    assert np.isfinite(pred).all() and (pred >= 0).all() and (pred <= 1).all()
    assert np.corrcoef(pred, y)[0, 1] > 0.8


def test_settings_vary_one_app_setting_at_a_time():
    s = settings()
    app = mv._gbm().get_params()
    assert s["default"] == {} and len(s) == 1 + 2 * len(TUNING)
    for label, params in s.items():
        if label != "default":
            (param, value), = params.items()
            assert value != app[param]


def test_paired_gain_compares_the_same_test_rows_per_fold():
    rng = np.random.default_rng(1)
    n = 400
    y = rng.uniform(0, 1, n)
    oof = pd.DataFrame({"y": y, "same": y, "noisy": y + rng.normal(0, 0.5, n), "fold": np.arange(n) % 4,
                        "ladeart": "AC", "site_id": [f"s{i}" for i in range(n)], "hours_known_12m": 8760.0,
                        "scheme": "site"})
    g = paired_gain(oof, ["noisy"], "same").set_index("subset")
    assert g.loc["all", "folds"] == 4 and g.loc["all", "gain"] < 0 and g.loc["all", "folds_better"] == 0
