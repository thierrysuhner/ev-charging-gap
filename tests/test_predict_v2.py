import numpy as np
import pandas as pd
import pytest

import scripts.predict_v2 as pv
from scripts.predict_v2 import conformal_offsets, predict, read_candidates


class _Const:
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.full(len(X), self.value)


def _one_group(main, low, high, kinds=("AC", "DC", "HPC")):
    return {"cols": ["x"], "groups": {"all": {"kinds": list(kinds), "main": _Const(main), "low": _Const(low),
                                              "high": _Const(high)}}}


def test_predict_widens_the_band_per_charger_type_and_keeps_the_point_inside():
    X = pd.DataFrame({"x": [1.0, 2.0], "ladeart": ["AC", "DC"]})
    models = _one_group(0.20, 0.08, 0.15)
    out = predict(models, X, offsets={"AC": 0.05, "DC": 0.0})
    assert out["pred_occupancy"].tolist() == pytest.approx([0.20, 0.20])
    assert out["pred_low"].tolist() == pytest.approx([0.03, 0.08])
    assert out["pred_high"].tolist() == pytest.approx([0.20, 0.20])   # never below the point prediction
    assert (out["model_used"] == pv.MODEL).all()


def test_conformal_offsets_reach_the_target_coverage():
    rng = np.random.default_rng(1)
    y = rng.random(1000)
    oof = pd.DataFrame({"y": y, "pred_low": y - 0.1 + rng.normal(0, 0.1, 1000),
                        "pred_high": y + 0.1 + rng.normal(0, 0.1, 1000), "ladeart": "AC"})
    w = conformal_offsets(oof, coverage=0.8)["AC"]
    inside = ((oof["y"] >= oof["pred_low"] - w) & (oof["y"] <= oof["pred_high"] + w)).mean()
    assert inside == pytest.approx(0.8, abs=0.01)


def test_read_candidates_stops_if_a_model_feature_is_missing(tmp_path):
    cols = {c: [0.0] for c in pv.ALL if c not in ("ladeart", "accessibility", "open_24h", "nb_dist_knn_km")}
    cols.update(ladeart=["AC"], accessibility=["Free publicly accessible"], open_24h=[True])
    pd.DataFrame(cols).to_parquet(tmp_path / "c.parquet")
    with pytest.raises(SystemExit, match="nb_dist_knn_km"):
        read_candidates(tmp_path / "c.parquet")


def test_predict_uses_the_models_of_the_rows_group():
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0], "ladeart": ["HPC", "AC", "DC"]}, index=[10, 11, 12])
    models = {"cols": ["x"], "groups": {
        "AC": {"kinds": ["AC"], "main": _Const(0.10), "low": _Const(0.05), "high": _Const(0.20)},
        "DC+HPC": {"kinds": ["DC", "HPC"], "main": _Const(0.07), "low": _Const(0.02), "high": _Const(0.09)}}}
    out = predict(models, X)
    assert out.index.tolist() == [10, 11, 12]
    assert out["pred_occupancy"].tolist() == pytest.approx([0.07, 0.10, 0.07])
    assert out["pred_high"].tolist() == pytest.approx([0.09, 0.20, 0.09])
    only_ac = {"cols": ["x"], "groups": {"AC": models["groups"]["AC"]}}
    assert np.isnan(predict(only_ac, X)["pred_occupancy"].iloc[0])   # no model for HPC: no prediction


def test_fit_models_trains_each_group_on_its_own_kinds():
    rng = np.random.default_rng(0)
    n = 600
    x = rng.uniform(0, 1, n)
    kind = np.array(["AC", "DC", "HPC"])[np.arange(n) % 3]
    # opposite relation in AC and in DC + HPC: one model would average it away
    y = np.where(kind == "AC", 0.05 + 0.2 * x, 0.25 - 0.2 * x)
    df = pd.DataFrame({"x": x, "ladeart": pd.Categorical(kind, categories=["AC", "DC", "HPC"]),
                       "occupied_share_12m": y, "hours_known_12m": 8760.0, "site_id": [f"s{i}" for i in range(n)]})
    models = pv.fit_models(df.iloc[:450], features=["x"])
    assert {name: g["kinds"] for name, g in models["groups"].items()} == {"AC": ["AC"], "DC+HPC": ["DC", "HPC"]}
    test = df.iloc[450:]
    out = predict(models, test)
    assert np.abs(out["pred_occupancy"] - test["occupied_share_12m"]).mean() < 0.02
    with pytest.raises(ValueError, match="DC\\+HPC"):
        pv.fit_models(df[df["ladeart"].eq("AC")], features=["x"])
