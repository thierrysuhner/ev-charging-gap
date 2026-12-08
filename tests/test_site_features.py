import numpy as np
import pandas as pd
import pytest

import zipfile

from scripts import site_features as sf
from scripts.site_features import (demand_features, fold_neighbour_features, job_features, neighbour_features,
                                   poi_features, road_features, site_features, site_ids)

E0, N0 = 2600000.0, 1200000.0


def _reference() -> pd.DataFrame:
    """Measured points (site_id as from site_ids): site s1 (own, 2 AC points), hub s2 (3 AC points) 500 m east,
    s3 (1 AC point) 800 m north, s4 (DC) 300 m west, s5 (AC) 3 km away, s6 (AC, filtered out) 200 m."""
    return pd.DataFrame({
        "site_id": ["s1", "s1", "s2", "s2", "s2", "s3", "s4", "s5", "s6"],
        "ladeart": ["AC"] * 6 + ["DC", "AC", "AC"],
        "E": [E0, E0, E0 + 500, E0 + 500, E0 + 500, E0, E0 - 300, E0 + 3000, E0 + 200],
        "N": [N0, N0, N0, N0, N0, N0 + 800, N0, N0, N0],
        "occupied_share_12m": [0.9, 0.9, 0.1, 0.2, 0.3, 0.6, 0.5, 0.05, 0.99],
        "use_for_training": [True] * 8 + [False],
        "charges_per_day": [5.0, 5.0, 1.0, 1.0, 1.0, 3.0, 2.0, 0.5, 9.0],
        "use_for_charges": [True] * 8 + [False],
    })


def test_neighbours_leave_out_own_site_and_count_sites_not_points():
    sites = pd.DataFrame({"E": [E0], "N": [N0], "ladeart": ["AC"], "site_id": ["s1"]})
    f = neighbour_features(sites, _reference()).iloc[0]
    assert f["nb_n_1km_same"] == 2                         # s2 and s3; not s1 (own), s5 (3 km), s6 (filtered)
    assert f["nb_occ_1km_same"] == pytest.approx((0.2 + 0.6) / 2)   # hub s2 counts once with its mean
    assert f["nb_occ_1km_all"] == pytest.approx((0.2 + 0.6 + 0.5) / 3)
    assert f["nb_charges_1km_same"] == pytest.approx((1.0 + 3.0) / 2)


def test_new_site_counts_every_station():
    sites = pd.DataFrame({"E": [E0], "N": [N0], "ladeart": ["AC"], "site_id": [None]})
    f = neighbour_features(sites, _reference()).iloc[0]
    assert f["nb_n_1km_same"] == 3                         # s1 now counts as well


def test_knn_is_distance_weighted_and_always_present():
    far = pd.DataFrame({"E": [E0 + 50000], "N": [N0], "ladeart": ["DC"], "site_id": [None]})
    f = neighbour_features(far, _reference()).iloc[0]
    assert np.isnan(f["nb_occ_1km_same"]) and f["nb_n_1km_same"] == 0
    assert f["nb_occ_knn_same"] == pytest.approx(0.5)      # only one DC station exists
    assert f["nb_dist_knn_km"] == pytest.approx(50.3)

    sites = pd.DataFrame({"E": [E0], "N": [N0], "ladeart": ["AC"], "site_id": ["s1"]})
    f = neighbour_features(sites, _reference()).iloc[0]
    w = np.array([1 / 500, 1 / 800, 1 / 3000])             # s2, s3, s5 (k=5 but only 3 others)
    assert f["nb_occ_knn_same"] == pytest.approx((w * [0.2, 0.6, 0.05]).sum() / w.sum())
    assert f["nb_dist_knn_km"] == pytest.approx((0.5 + 0.8 + 3.0) / 3)


def test_demand_sums_hectares_within_radius():
    hect = pd.DataFrame({"E": [E0, E0 + 900, E0 + 1500], "N": [N0] * 3,
                         "pop": [100.0, 50.0, 1000.0], "ev_bev": [10.0, 5.0, 100.0],
                         "ev_no_home": [4.0, 1.0, 50.0]})
    sites = pd.DataFrame({"E": [E0, E0 + 5000], "N": [N0, N0]})
    d = demand_features(sites, hect)
    assert d["pop_1km"].tolist() == [150.0, 0.0]
    assert d["ev_no_home_1km"].tolist() == [5.0, 0.0]


def test_pois_and_full_entry_point():
    pois = {"supermarkets": np.array([[E0 + 100, N0], [E0 + 400, N0]]), "fuel_stations": np.empty((0, 2))}
    hect = pd.DataFrame({"E": [E0], "N": [N0], "pop": [10.0], "ev_bev": [2.0], "ev_no_home": [1.0]})
    sites = pd.DataFrame({"E": [E0], "N": [N0], "ladeart": ["AC"], "site_id": ["s1"], "cp_other_1000m": [3]})
    assert poi_features(sites, pois).iloc[0].tolist() == [1, 0]
    roads = pd.DataFrame({"kind": ["motorway", "ramp", "traffic"], "E": [E0, E0, E0], "N": [N0 + 2000, N0 + 500, N0],
                          "dwv": [0, 0, 900]})
    jobs = pd.DataFrame({"E": [E0], "N": [N0 + 200], "jobs": [7], "retail_jobs": [1]})
    f = site_features(sites, _reference(), hect, pois, roads, jobs).iloc[0]
    assert f["ev_no_home_per_cp_1km"] == pytest.approx(1.0 / 4)
    assert f["poi_supermarkets_300m"] == 1
    assert f["dist_motorway_km"] == 2.0 and f["dist_ramp_km"] == 0.5 and f["dwv_max_300m"] == 900
    assert f["jobs_300m"] == 7 and f["retail_jobs_1km"] == 1
    assert set(sf.ROAD_COLUMNS + sf.JOB_COLUMNS) <= set(f.index)


def test_fold_neighbours_use_only_the_training_fold():
    ref = _reference()
    train = ref["site_id"] != "s2"               # s2 is in the test fold
    f = fold_neighbour_features(ref, train)
    s1 = f.iloc[0]
    assert s1["nb_n_1km_same"] == 1                 # only s3; s2 (test fold) is not visible
    assert s1["nb_occ_1km_same"] == pytest.approx(0.6)
    # with all points as reference s2 is visible again (stored columns)
    assert neighbour_features(ref[["E", "N", "ladeart", "site_id"]], ref).iloc[0]["nb_n_1km_same"] == 2


def test_site_ids_chain_close_points_and_keep_stations_together():
    cp = pd.DataFrame({
        "evse_id": ["a1", "b1", "c1", "d1", "d2", "e1"],
        "station_id": ["A", "B", "C", "D", "D", "E"],
        # A–B 40 m, B–C 40 m (chain: A, B, C one site, A–C 80 m); D spans 120 m; E 500 m away
        "E": [E0, E0 + 40, E0 + 80, E0 + 1000, E0 + 1120, E0 + 1600],
        "N": [N0] * 6,
    })
    s = site_ids(cp).tolist()
    assert s == ["a1", "a1", "a1", "d1", "d1", "e1"]   # label = smallest evse_id of the site


def test_other_pillar_at_the_same_place_is_not_a_neighbour():
    # two stations 5 m apart (one installation): with station ids they would see each other
    ref = pd.DataFrame({"site_id": ["x", "x", "y"], "ladeart": ["AC"] * 3,
                        "E": [E0, E0 + 5, E0 + 600], "N": [N0] * 3,
                        "occupied_share_12m": [0.4, 0.5, 0.1], "use_for_training": [True] * 3,
                        "charges_per_day": [1.0] * 3, "use_for_charges": [True] * 3})
    f = neighbour_features(ref[["E", "N", "ladeart", "site_id"]].iloc[[0]], ref).iloc[0]
    assert f["nb_n_1km_same"] == 1 and f["nb_occ_1km_same"] == pytest.approx(0.1)


def test_road_features_at_the_exact_location():
    roads = pd.DataFrame({"kind": pd.Categorical(["motorway", "motorway", "ramp", "traffic", "traffic"],
                                                 categories=sf.ROAD_KINDS),
                          "E": [0, 0, 3000, 100, 2000], "N": [0, 1000, 0, 0, 0], "dwv": [0, 0, 0, 12000, 40000]})
    sites = pd.DataFrame({"E": [0.0, 2000.0, 9000.0], "N": [0.0, 0.0, 0.0]}, index=[5, 6, 7])
    f = road_features(sites, roads)
    assert f.index.tolist() == [5, 6, 7]
    assert np.allclose(f["dist_motorway_km"], [0.0, 2.0, 9.0])
    assert np.allclose(f["dist_ramp_km"], [3.0, 1.0, 6.0])
    assert f["dwv_max_300m"].tolist() == [12000.0, 40000.0, 0.0]   # only links within 300 m


def test_jobs_within_300_m_and_1_km():
    jobs = pd.DataFrame({"E": [E0 + 250, E0 + 900, E0 + 1100], "N": [N0] * 3, "jobs": [10, 100, 1000],
                         "retail_jobs": [1, 20, 300]})
    f = job_features(pd.DataFrame({"E": [E0], "N": [N0]}), jobs).iloc[0]
    assert f["jobs_300m"] == 10 and f["jobs_1km"] == 110 and f["retail_jobs_1km"] == 21


def test_read_jobs_uses_the_hectare_centre(tmp_path):
    csv = ("E_KOORD;N_KOORD;B08EMPT;B0847EMP;B0855AS\n"
           "2600000;1200000;10;4;4\n"
           "2600900;1200000;100;;0\n")
    path = tmp_path / "statent.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("STATENT_2023.csv", csv)
        z.writestr("STATENT_GMDE_2023.csv", "ignored")
    j = sf.read_jobs(path)
    assert j[["E", "N"]].values.tolist() == [[2600050, 1200050], [2600950, 1200050]]
    assert j["retail_jobs"].tolist() == [4, 0]          # empty means none
    assert str(j["jobs"].dtype) == "int32"


def test_read_roads_splits_motorway_ramps_and_traffic(tmp_path):
    gpd = pytest.importorskip("geopandas")
    shapely = pytest.importorskip("shapely")
    pytest.importorskip("pyogrio")
    lines = [shapely.LineString([(0, 0), (120, 0)]),        # motorway carriageway
             shapely.LineString([(0, 0), (120, 0)]),        # other direction: same points
             shapely.LineString([(0, 500), (0, 560)]),      # ramp (low capacity)
             shapely.LineString([(1000, 0), (1000, 101)]),  # ordinary road, midpoint 50.5 -> 50 or 51 m
             shapely.LineString([(2000, 0), (2000, 10)])]   # no traffic: left out
    g = gpd.GeoDataFrame({"TYPENO": [1, 1, 2, 40, 40], "CAPPRT": [4000, 4000, 1500, 800, 800],
                          "DWV_PW": [50000.4, 48000, 9000, 3000.6, 0]}, geometry=lines, crs=2056)
    path = tmp_path / "npvm.gpkg"
    g.to_file(path, driver="GPKG")
    r = sf.read_roads(path)
    by_kind = {k: x for k, x in r.groupby(r["kind"].astype(str))}
    assert sorted(by_kind["motorway"]["E"].tolist()) == [0, 40, 80, 120]   # every 50 m or less, no duplicates
    assert by_kind["ramp"][["E", "N"]].values.tolist() == [[0, 500], [0, 530], [0, 560]]
    traffic = by_kind["traffic"].sort_values("E")
    assert traffic["E"].tolist() == [0, 60, 1000] and traffic["dwv"].tolist() == [9000, 50000, 3001]
    assert all(str(r[c].dtype) == "int32" for c in ("E", "N", "dwv"))
