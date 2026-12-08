"""Further location features (scripts/extra_features.py): STATENT, OSM hotels and food, public transport class."""
import zipfile

import numpy as np
import pandas as pd
import shapely

from scripts import extra_features as xf


def test_statent_uses_the_hectare_centre(tmp_path):
    csv = ("E_KOORD;N_KOORD;B08EMPT;B0847EMP;B0855AS;B0856AS;B08VZAT\n"
           "2600000;1200000;10;4;4;;8\n"      # centre 2600050/1200050
           "2600900;1200000;100;20;0;4;90\n")  # centre 2600950/1200050
    path = tmp_path / "statent.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("STATENT_2023.csv", csv)
        z.writestr("STATENT_GMDE_2023.csv", "ignored")
    h = xf.read_statent(path)
    assert h[["E", "N"]].values.tolist() == [[2600050.0, 1200050.0], [2600950.0, 1200050.0]]
    assert h["food_service"].tolist() == [0.0, 4.0]   # empty means none

    # 250 m east of the first centre: first hectare within 300 m, both within 1 km
    f = xf.statent_features(np.array([2600300.0]), np.array([1200050.0]), h)
    assert f.loc[0, "jobs_300m"] == 10 and f.loc[0, "jobs_1km"] == 110
    assert f.loc[0, "retail_jobs_1km"] == 24 and f.loc[0, "hospitality_300m"] == 4


def test_hospitality_kind():
    assert xf.hospitality_kind({"tourism": "hotel"}) == "hotel"
    assert xf.hospitality_kind({"tourism": "guest_house", "amenity": "restaurant"}) == "hotel"
    assert xf.hospitality_kind({"amenity": "restaurant"}) == "food"
    assert xf.hospitality_kind({"shop": "bakery"}) == "food"
    assert xf.hospitality_kind({"tourism": "museum"}) is None
    assert xf.hospitality_kind({"amenity": "parking"}) is None


def test_osm_features_count_within_300_m():
    places = pd.DataFrame({"kind": ["hotel", "food", "food", "food"],
                           "E": [100.0, 0.0, 299.0, 301.0], "N": [0.0, 0.0, 0.0, 0.0]})
    f = xf.osm_features(np.array([0.0, 5000.0]), np.array([0.0, 0.0]), places)
    assert f["hotels_300m"].tolist() == [1, 0]
    assert f["food_300m"].tolist() == [2, 0]


def test_oev_class_takes_the_best_class_at_the_point():
    polygons = np.array([shapely.box(0, 0, 100, 100), shapely.box(50, 0, 300, 100)])  # A, C overlapping
    scores = np.array([4.0, 2.0])
    got = xf.oev_class(np.array([10.0, 75.0, 200.0, 500.0]), np.array([50.0, 50.0, 50.0, 50.0]), polygons, scores)
    assert got.tolist() == [4.0, 4.0, 2.0, 0.0]


def test_paired_gain_compares_the_same_folds():
    rng = np.random.default_rng(1)
    n = 600
    y = rng.uniform(0, 0.3, n)
    oof = pd.DataFrame({"y": y, "fold": np.arange(n) % 3, "scheme": "site", "site_id": [f"s{i}" for i in range(n)],
                        "hours_known_12m": 8760.0, "ladeart": np.where(np.arange(n) % 2 == 0, "AC", "DC"),
                        "base": y + rng.normal(0, 0.2, n), "better": y + rng.normal(0, 0.02, n)})
    g = xf.paired_gain(oof, [("better", "base")])
    row = g[g["subset"].eq("all")].iloc[0]
    assert row["folds"] == 3 and row["folds_better"] == 3 and row["gain"] > 0.3
    assert {"AC", "DC+HPC", "per site", "per site AC", "per site DC+HPC"} <= set(g["subset"])
