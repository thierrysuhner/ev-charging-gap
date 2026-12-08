import numpy as np
import pandas as pd
import pytest

from scripts.model_v2 import (APP_FEATURES, GROUPS, MODELS, TARGET, WEIGHTING, fit_predict_groups, fold_frames,
                              metrics, neighbour_rule, per_site, prepare, sample_weights, summarise)
from scripts.site_features import site_ids

E0, N0 = 2_600_000.0, 1_200_000.0


def _with_sites(df: pd.DataFrame) -> pd.DataFrame:
    """site_id as build_points.py writes it (site_features.site_ids)."""
    return df.assign(site_id=site_ids(df))


def _points() -> pd.DataFrame:
    """Five AC points: a and b 300 m apart in block X, c next to them but in block Y (other side of a block
    border), d far away in block Y, e in block X but not usable for training (too few months)."""
    return pd.DataFrame({
        "evse_id": list("abcde"), "station_id": ["Sa", "Sb", "Sc", "Sd", "Se"], "ladeart": ["AC"] * 5,
        "E": [E0, E0 + 300, E0 + 600, E0 + 50_000, E0 + 100], "N": [N0] * 5,
        TARGET: [0.10, 0.30, 0.50, 0.05, 0.90], "use_for_training": [True, True, True, True, False],
        "charges_per_day": [1.0, 2.0, 3.0, 0.5, 9.0], "use_for_charges": [True] * 5,
        "fold_block_10km": ["X", "X", "Y", "Y", "X"], "fold_kanton": ["BE"] * 5,
        "open_24h": [True] * 5, "accessibility": ["Free publicly accessible"] * 5,
    }).pipe(_with_sites)


def test_prepare_trains_on_usable_points_but_keeps_all_as_reference():
    p, ref = prepare(_points())
    assert p["evse_id"].tolist() == ["a", "b", "c", "d"] and len(ref) == 5
    assert p["open_24h"].tolist() == [1.0] * 4 and str(p["ladeart"].dtype) == "category"


def test_block_folds_never_see_the_test_region():
    p, ref = prepare(_points())
    tr, te = np.array([2, 3]), np.array([0, 1])            # test block X (a, b), train block Y (c, d)
    train, test = fold_frames(p, ref, tr, te, "block_10km")
    t = test.set_index("evse_id")
    # a only sees c (block Y, 600 m); b, its neighbour in the test block, is hidden
    assert t.loc["a", "nb_n_1km_same"] == 1 and t.loc["a", "nb_occ_1km_same"] == pytest.approx(0.50)
    # training points only see training points: c has no neighbour left within 1 km (a, b are test)
    assert train.set_index("evse_id").loc["c", "nb_n_1km_same"] == 0


def test_site_folds_use_all_points_for_test_rows_only():
    p, ref = prepare(_points())
    sites = dict(zip(ref["evse_id"], ref["site_id"]))
    assert len(set(sites.values())) == 5                    # all at least 100 m apart: five sites
    tr, te = np.array([1, 2, 3]), np.array([0])             # test: a
    train, test = fold_frames(p, ref, tr, te, "site")
    assert test["nb_n_1km_same"].iat[0] == 2               # b and c; e is not usable for the target
    assert test["nb_occ_1km_same"].iat[0] == pytest.approx((0.30 + 0.50) / 2)
    assert train.set_index("evse_id").loc["b", "nb_n_1km_same"] == 1   # c only: a is in the test fold


def test_prepare_needs_the_site_id_of_build_points():
    with pytest.raises(SystemExit, match="site_id"):
        prepare(_points().drop(columns=["site_id"]))


def test_own_site_is_not_a_neighbour():
    pts = _points()
    pts.loc[1, ["E", "N"]] = [E0 + 10, N0]                  # b stands next to a (other station, same site)
    p, ref = prepare(_with_sites(pts))
    _, test = fold_frames(p, ref, np.array([1, 2, 3]), np.array([0]), "site")
    assert test["nb_n_1km_same"].iat[0] == 1               # only c: b belongs to a's site
    assert test["nb_occ_1km_same"].iat[0] == pytest.approx(0.50)


def test_neighbour_rule_falls_back_to_k_nearest_then_type_mean():
    train = pd.DataFrame({"ladeart": ["AC", "AC", "DC"], TARGET: [0.1, 0.3, 0.05]})
    test = pd.DataFrame({"ladeart": ["AC", "AC", "DC"], "nb_occ_1km_same": [0.5, np.nan, np.nan],
                         "nb_occ_knn_same": [0.9, 0.4, np.nan]})
    assert neighbour_rule(test, train).tolist() == pytest.approx([0.5, 0.4, 0.05])


def test_metrics_lift_and_perfect_ranking():
    y = np.arange(1, 101, dtype=float)
    m = metrics(y, y)
    assert m["spearman"] == pytest.approx(1.0) and m["mae"] == 0 and m["r2"] == pytest.approx(1.0)
    assert m["lift_top10"] == pytest.approx(y[90:].mean() / y.mean())
    assert np.isnan(metrics(y, np.full(100, 5.0))["spearman"])           # constant prediction ranks nothing


def test_summarise_averages_over_folds():
    rng = np.random.default_rng(0)
    oof = pd.DataFrame({"y": rng.random(200), "ladeart": ["AC"] * 200, "nb_n_1km_same": [1] * 200,
                        "nb_dist_knn_km": [0.5] * 200, "fold": [0] * 100 + [1] * 100, "scheme": "site"})
    oof["good"] = oof["y"]
    oof["bad"] = -oof["y"]
    s = summarise(oof, models=["good", "bad"]).set_index(["subset", "model"])
    assert s.loc[("all", "good"), "spearman"] == pytest.approx(1.0)
    assert s.loc[("all", "bad"), "spearman"] == pytest.approx(-1.0) and s.loc[("all", "good"), "folds"] == 2


def test_sample_weights_by_known_hours_and_site():
    train = pd.DataFrame({"site_id": ["A", "A", "A", "B"], "hours_known_12m": [8000.0, 8000.0, 4000.0, 4000.0]})
    assert sample_weights(train, None) is None
    hours = sample_weights(train, "hours")
    assert hours.mean() == pytest.approx(1.0) and hours[0] / hours[2] == pytest.approx(2.0)
    site = sample_weights(train, "site")
    # each site weighs the same in total: the three points of A share what the single point of B gets
    assert site[:3].sum() == pytest.approx(site[3]) and site.mean() == pytest.approx(1.0)
    hs = sample_weights(train, "hs")
    assert hs[0] / hs[2] == pytest.approx(2.0) and hs[2] / hs[3] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        sample_weights(train.assign(hours_known_12m=0.0), "hours")


def test_per_site_weights_the_target_by_known_hours():
    oof = pd.DataFrame({"fold": [0, 0, 0], "site_id": ["A", "A", "B"], "ladeart": ["AC"] * 3,
                        "y": [0.1, 0.4, 0.2], "hours_known_12m": [3000.0, 1000.0, 5000.0], "m": [0.2, 0.4, 0.1]})
    s = per_site(oof, ["m"]).set_index("site_id")
    assert s.loc["A", "y"] == pytest.approx((0.1 * 3000 + 0.4 * 1000) / 4000)
    assert s.loc["A", "m"] == pytest.approx(0.3) and s.loc["B", "y"] == pytest.approx(0.2)


def test_app_model_is_cross_validated_with_roads_jobs_and_groups():
    assert f"gbm_app_w_{WEIGHTING}" in MODELS
    assert {"dist_motorway_km", "dwv_max_300m", "jobs_1km", "ladeart"} <= set(APP_FEATURES)
    assert sorted(k for kinds in GROUPS.values() for k in kinds) == ["AC", "DC", "HPC"]   # every kind once


def test_fit_predict_groups_learns_each_group_apart():
    rng = np.random.default_rng(2)
    n = 400
    x = rng.uniform(0, 1, n)
    kind = np.where(np.arange(n) % 2 == 0, "AC", "HPC")
    y = np.where(kind == "AC", 0.05 + 0.2 * x, 0.25 - 0.2 * x)
    df = pd.DataFrame({"x": x, "ladeart": pd.Categorical(kind, categories=["AC", "DC", "HPC"]), TARGET: y,
                       "hours_known_12m": 8760.0, "site_id": [f"s{i}" for i in range(n)]})
    fitted = {}
    pred = fit_predict_groups(df.iloc[:300], df.iloc[300:], ["x"], WEIGHTING, fitted=fitted)
    assert np.isfinite(pred).all() and np.abs(pred - y[300:]).mean() < 0.02
    assert sorted(fitted) == ["AC", "DC+HPC"]          # one fitted model per group, for the importance
