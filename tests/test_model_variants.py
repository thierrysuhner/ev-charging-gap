"""Model variants (scripts/model_variants.py): separate models per kind."""
import numpy as np
import pandas as pd

from scripts import model_variants as mvar


def test_split_fits_one_model_per_kind():
    rng = np.random.default_rng(0)
    n = 400
    x = rng.uniform(0, 1, n)
    kind = np.where(np.arange(n) % 2 == 0, "AC", "DC")
    # opposite relation in the two kinds: one model averages it away, two models find it
    y = np.where(kind == "AC", 0.05 + 0.2 * x, 0.25 - 0.2 * x)
    df = pd.DataFrame({"x": x, "ladeart": pd.Categorical(kind, categories=["AC", "DC", "HPC"]),
                       "occupied_share_12m": y, "hours_known_12m": 8760.0, "site_id": [f"s{i}" for i in range(n)]})
    train, test = df.iloc[:300], df.iloc[300:]
    one = mvar.fit_predict(train, test, ["x"], split=False)
    two = mvar.fit_predict(train, test, ["x"], split=True)
    err = lambda p: np.abs(p - test["occupied_share_12m"].to_numpy()).mean()  # noqa: E731
    assert np.isfinite(two).all() and err(two) < err(one) / 3
