import numpy as np
import pandas as pd
import pytest

from scripts.build_candidates import CHARGERS, build, check, site_locations, station_sizes
from scripts.build_points import CELL_FEATURES


def test_site_is_residents_weighted_centre_else_cell_centre():
    cells = pd.DataFrame({"cell_id": ["2600_1200", "2601_1200"],
                          "x_center": [2600500.0, 2601500.0], "y_center": [1200500.0, 1200500.0]})
    hect = pd.DataFrame({"cell_id": ["2600_1200", "2600_1200"], "E": [2600050.0, 2600950.0],
                         "N": [1200050.0, 1200050.0], "pop": [300.0, 100.0]})
    s = site_locations(cells, hect).set_index("cell_id")
    assert s.loc["2600_1200", "E"] == pytest.approx((2600050 * 300 + 2600950 * 100) / 400)
    assert s.loc["2600_1200", "site_method"] == "pop_centroid"
    assert s.loc["2601_1200", ["E", "N"]].tolist() == [2601500.0, 1200500.0]
    assert s.loc["2601_1200", "site_method"] == "cell_centre"


def test_site_does_not_overflow_with_int32_hectares():
    # the app's bundle stores hectares as int32: 2'683'450 × 1'604 overflows int32
    cells = pd.DataFrame({"cell_id": ["2683_1247"], "x_center": [2683500.0], "y_center": [1247500.0]})
    hect = pd.DataFrame({"cell_id": ["2683_1247"] * 2, "E": [2683450, 2683950], "N": [1247450, 1247050],
                         "pop": [1604, 400]}).astype({"E": "int32", "N": "int32", "pop": "int32"})
    s = site_locations(cells, hect).iloc[0]
    assert s["E"] == pytest.approx((2683450 * 1604 + 2683950 * 400) / 2004)
    assert s["N"] == pytest.approx((1247450 * 1604 + 1247050 * 400) / 2004)


def test_station_size_is_median_over_stations_not_points():
    # one hub with 6 HPC points and two stations with 2: per point the median would be 6
    p = pd.DataFrame({"station_id": ["hub"] * 6 + ["s1", "s1", "s2", "s2", "x"],
                      "ladeart": ["HPC"] * 10 + ["AC"],
                      "station_points": [6] * 6 + [2, 2, 2, 2, 1],
                      "use_for_training": [True] * 10 + [False]})
    assert station_sizes(p) == {"HPC": 2.0}


E0, N0 = 2600000.0, 1200000.0


def _inputs():
    cells = pd.DataFrame({"cell_id": ["2600_1200", "2601_1200"],
                          "x_center": [E0 + 500, E0 + 1500], "y_center": [N0 + 500] * 2,
                          "gemeinde": ["Bern"] * 2, "kanton": ["BE"] * 2})
    for col in CELL_FEATURES:
        cells[col] = 1.0
    cells["bfs_nummer"] = 351
    points = pd.DataFrame({"station_id": ["s1", "s2", "s3"], "site_id": ["s1", "s2", "s3"],
                           "ladeart": ["AC", "HPC", "DC"],
                           "E": [E0 + 400, E0 + 1600, E0 + 5000], "N": [N0 + 500] * 3,
                           "occupied_share_12m": [0.1, 0.2, 0.3], "use_for_training": [True] * 3,
                           "charges_per_day": [1.0, 2.0, 3.0], "use_for_charges": [True] * 3,
                           "station_points": [2, 4, 2]})
    cp = pd.DataFrame({"evse_id": ["a", "b", "c"], "station_id": ["s1", "s2", "s3"], "E": points["E"],
                       "N": points["N"], "dc": [False, True, True]})
    hect = pd.DataFrame({"E": [E0 + 450], "N": [N0 + 450], "cell_id": ["2600_1200"],
                         "pop": [100.0], "ev_bev": [10.0], "ev_no_home": [3.0]})
    pois = {"supermarkets": np.array([[E0 + 450, N0 + 500]])}
    roads = pd.DataFrame({"kind": ["motorway", "ramp", "traffic"], "E": [E0 + 450, E0 + 3000, E0 + 600],
                          "N": [N0 + 1450, N0 + 450, N0 + 500], "dwv": [0, 0, 25000]})
    jobs = pd.DataFrame({"E": [E0 + 450, E0 + 950], "N": [N0 + 450] * 2, "jobs": [50, 30], "retail_jobs": [5, 0]})
    return cells, points, cp, hect, pois, roads, jobs


def test_build_gives_one_row_per_cell_and_charger_and_check_accepts_matching_points():
    cells, points, cp, hect, pois, roads, jobs = _inputs()
    c = build(cells, points, cp, hect, pois, roads, jobs)
    assert len(c) == len(cells) * len(CHARGERS)
    assert not c.duplicated(["cell_id", "charger"]).any()
    row = c[(c["cell_id"] == "2600_1200") & (c["charger"] == "ac_22")].iloc[0]
    assert row["site_method"] == "pop_centroid" and row["E"] == E0 + 450
    assert row["cp_other_500m"] == 1                       # a new point has no own station
    assert row["nb_occ_1km_same"] == pytest.approx(0.1)    # s1 counts as a neighbour
    assert row["poi_supermarkets_300m"] == 1
    assert row["dist_motorway_km"] == pytest.approx(1.0) and row["dwv_max_300m"] == 25000   # at E0 + 450, N0 + 450
    assert row["jobs_300m"] == 50 and row["jobs_1km"] == 80 and row["retail_jobs_1km"] == 5
    assert c.loc[c["charger"] == "dc_150", "station_points"].unique().tolist() == [4.0]
    # a training table with the same feature columns passes the check
    like = c.drop(columns=["charger", "site_method"]).assign(use_for_training=True)
    check(c, cells, like)


def test_check_stops_on_missing_columns_in_either_direction():
    cells, points, cp, hect, pois, roads, jobs = _inputs()
    c = build(cells, points, cp, hect, pois, roads, jobs)
    like = c.drop(columns=["charger", "site_method"]).assign(use_for_training=True)
    with pytest.raises(ValueError, match="missing here"):
        check(c, cells, like.assign(poi_food_300m=0))      # feature only in the training table
    with pytest.raises(ValueError, match="not in points.parquet"):
        check(c.assign(extra=1.0), cells, like)            # column only in the candidates table
    with pytest.raises(ValueError, match="one row per cell"):
        check(c.iloc[1:], cells, like)


def test_build_stops_without_training_points_of_a_ladeart():
    cells, points, cp, hect, pois, roads, jobs = _inputs()
    with pytest.raises(ValueError, match="DC"):
        build(cells, points[points["ladeart"] != "DC"], cp, hect, pois, roads, jobs)
