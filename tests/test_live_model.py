"""Live prediction for any location (scripts/live_model.py): same features as the candidates table, bundle round trip."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn

from scripts.build_candidates import build, station_sizes
from scripts.build_points import CELL_FEATURES
from scripts.live_model import LiveModel, VersionMismatch, cell_ids, check_against_snapshot, export_bundle
from scripts.model_v2 import typed
from scripts.predict_v2 import FEATURES, predict
from scripts.site_features import ROAD_KINDS

E0, N0 = 2600000.0, 1200000.0
LAYERS = ("parking_public", "parking_customers", "supermarkets", "fuel_stations")


class LinearModel:
    """Stands in for a fitted regressor: a fixed linear function of a few features (picklable)."""

    def __init__(self, shift: float):
        self.shift = shift

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.shift + 1e-4 * X["pop_1km"].to_numpy(float) + 0.01 * X["cp_other_1000m"].to_numpy(float)
                + 0.02 * X["station_points"].to_numpy(float) + 0.001 * X["max_power_kw"].to_numpy(float)
                + 1e-5 * X["jobs_1km"].to_numpy(float) - 0.002 * X["dist_motorway_km"].to_numpy(float))


def _inputs():
    cells = pd.DataFrame({"cell_id": ["2600_1200", "2601_1200", "2600_1201"],
                          "x_center": [E0 + 500, E0 + 1500, E0 + 500], "y_center": [N0 + 500, N0 + 500, N0 + 1500],
                          "gemeinde": ["Bern"] * 3, "kanton": ["BE"] * 3})
    for i, col in enumerate(CELL_FEATURES):
        cells[col] = [1.0 + i, 2.0 + i, 3.0 + i]
    cells["bfs_nummer"] = 351
    points = pd.DataFrame({"station_id": ["s1", "s2", "s3"], "site_id": ["s1", "s2", "s3"],
                           "ladeart": ["AC", "HPC", "DC"],
                           "E": [E0 + 400, E0 + 1600, E0 + 5000], "N": [N0 + 500] * 3,
                           "occupied_share_12m": [0.1, 0.2, 0.3], "use_for_training": [True] * 3,
                           "charges_per_day": [1.0, 2.0, 3.0], "use_for_charges": [True] * 3,
                           "station_points": [2, 4, 2]})
    cp = pd.DataFrame({"evse_id": ["a", "b", "c"], "station_id": ["s1", "s2", "s3"], "E": points["E"],
                       "N": points["N"], "dc": [False, True, True]})
    hect = pd.DataFrame({"E": [E0 + 450, E0 + 550, E0 + 1450], "N": [N0 + 450, N0 + 1650, N0 + 550],
                         "cell_id": ["2600_1200", "2600_1201", "2601_1200"],
                         "pop": [100, 40, 7], "ev_bev": [10.5, 4.25, 0.7], "ev_no_home": [3.0, 1.5, 0.2]})
    pois = {name: np.empty((0, 2)) for name in LAYERS}
    pois["supermarkets"] = np.array([[E0 + 450, N0 + 500]])
    pois["parking_public"] = np.array([[E0 + 1400, N0 + 600], [E0 + 300, N0 + 200]])
    roads, jobs = _roads_jobs()
    return cells, points, cp, hect, pois, roads, jobs


def _roads_jobs():
    """Road and jobs inputs as site_features.read_roads / read_jobs return them (whole numbers)."""
    roads = pd.DataFrame({"kind": pd.Categorical(["motorway", "motorway", "ramp", "traffic", "traffic"],
                                                 categories=ROAD_KINDS),
                          "E": np.array([E0 - 2000, E0 - 2000, E0 + 3000, E0 + 500, E0 + 1500], dtype="int32"),
                          "N": np.array([N0, N0 + 1000, N0 + 500, N0 + 500, N0 + 600], dtype="int32"),
                          "dwv": np.array([0, 0, 0, 12000, 30000], dtype="int32")})
    jobs = pd.DataFrame({"E": np.array([E0 + 450, E0 + 1350], dtype="int32"),
                         "N": np.array([N0 + 450, N0 + 550], dtype="int32"),
                         "jobs": np.array([200, 40], dtype="int32"), "retail_jobs": np.array([20, 0], dtype="int32")})
    return roads, jobs


def _bundle(tmp_path, sklearn_version=None):
    cells, points, cp, hect, pois, roads, jobs = _inputs()
    models = {"cols": FEATURES, "groups": {
        "AC": {"kinds": ["AC"], "main": LinearModel(0.05), "low": LinearModel(0.0), "high": LinearModel(0.1)},
        "DC+HPC": {"kinds": ["DC", "HPC"], "main": LinearModel(0.06), "low": LinearModel(0.01),
                   "high": LinearModel(0.12)}}}
    offsets = {"AC": 0.01, "DC": 0.02, "HPC": 0.03}
    joblib.dump({"models": models, "offsets": offsets}, tmp_path / "live_model.joblib")
    meta = {"model_version": "test", "features": FEATURES, "station_sizes": station_sizes(points),
            "sklearn": sklearn_version or sklearn.__version__}
    (tmp_path / "live_model.json").write_text(json.dumps(meta))
    export_bundle(tmp_path / "live", tmp_path / "live_model.joblib", cells, cp, hect, pois, roads, jobs)
    return models, offsets


def test_cell_ids_floor_the_coordinates():
    assert cell_ids([2600999.9, 2601000.0], [1200000.0, 1199999.9]).tolist() == ["2600_1200", "2601_1199"]


def test_live_features_equal_the_candidates_table():
    cells, points, cp, hect, pois, roads, jobs = _inputs()
    cand = typed(build(cells, points, cp, hect, pois, roads, jobs))
    live = LiveModel(None, {}, {"station_sizes": station_sizes(points), "features": FEATURES}, cells,
                     cp[["E", "N", "dc"]], hect, pois, roads, jobs)
    X = live.features(cand[["E", "N", "charger"]])
    for col in FEATURES:
        pd.testing.assert_series_equal(X[col], cand[col], check_names=False, obj=col)


def test_own_station_size_and_opening_hours_are_used(tmp_path):
    _bundle(tmp_path)
    live = LiveModel.load(tmp_path / "live")
    sites = pd.DataFrame({"E": [E0 + 450] * 3, "N": [N0 + 450] * 3, "charger": ["dc_150"] * 3,
                          "station_points": [np.nan, 6.0, 1.0], "open_24h": [None, False, True]})
    X = live.features(sites)
    hpc = station_sizes(_inputs()[1])["HPC"]
    assert X["station_points"].tolist() == [hpc, 6.0, 1.0]          # default: assumed size of HPC
    assert X["station_dc_points"].tolist() == [hpc, 6.0, 1.0]
    assert X["open_24h"].tolist() == [1.0, 0.0, 1.0]
    p = live.predict(sites)
    assert p["pred_occupancy"].iloc[1] > p["pred_occupancy"].iloc[0]   # the linear stand-in rises with size


def test_bundle_round_trip_reproduces_the_snapshot(tmp_path):
    models, offsets = _bundle(tmp_path)
    cells, points, cp, hect, pois, roads, jobs = _inputs()
    cand = build(cells, points, cp, hect, pois, roads, jobs)
    snapshot = cand[["cell_id", "charger"]].join(predict(models, typed(cand), offsets))
    live = LiveModel.load(tmp_path / "live")
    assert live.model_version == "test"
    check = check_against_snapshot(live, cand, snapshot)
    assert check["ok"] and check["rows"] == len(cand) and check["max_abs_diff"] == 0


def test_snapshot_check_fails_without_matching_rows(tmp_path):
    """Predictions of another cell table (no common rows), missing rows or other values must not pass."""
    models, offsets = _bundle(tmp_path)
    cells, points, cp, hect, pois, roads, jobs = _inputs()
    cand = build(cells, points, cp, hect, pois, roads, jobs)
    snapshot = cand[["cell_id", "charger"]].join(predict(models, typed(cand), offsets))
    live = LiveModel.load(tmp_path / "live")
    none = check_against_snapshot(live, cand, snapshot.assign(cell_id="9999_9999"))
    assert none["rows"] == 0 and not none["ok"]
    assert not check_against_snapshot(live, cand, snapshot.iloc[1:])["ok"]
    shifted = snapshot.assign(pred_high=snapshot["pred_high"] + 0.01)
    assert not check_against_snapshot(live, cand, shifted)["ok"]
    gone = snapshot.assign(pred_low=np.nan)
    assert not check_against_snapshot(live, cand, gone)["ok"]


def test_sites_outside_the_cells_get_no_prediction(tmp_path):
    _bundle(tmp_path)
    live = LiveModel.load(tmp_path / "live")
    p = live.predict(pd.DataFrame({"E": [E0 + 450, E0 + 9500], "N": [N0 + 450, N0 + 9500],
                                   "charger": ["ac_22", "ac_22"]}))
    assert p["in_cells"].tolist() == [True, False]
    assert np.isfinite(p["pred_occupancy"].iloc[0]) and np.isnan(p["pred_occupancy"].iloc[1])
    assert p["pred_low"].iloc[0] <= p["pred_occupancy"].iloc[0] <= p["pred_high"].iloc[0]


def test_unknown_charger_is_rejected(tmp_path):
    _bundle(tmp_path)
    live = LiveModel.load(tmp_path / "live")
    with pytest.raises(ValueError, match="unknown charger"):
        live.predict(pd.DataFrame({"E": [E0 + 450], "N": [N0 + 450], "charger": ["dc_999"]}))


def test_other_scikit_learn_version_is_refused(tmp_path):
    _bundle(tmp_path, sklearn_version="0.0.1")
    with pytest.raises(VersionMismatch):
        LiveModel.load(tmp_path / "live")


def test_cell_sites(tmp_path):
    _bundle(tmp_path)
    live = LiveModel.load(tmp_path / "live")
    cells = _inputs()[0]
    s = live.cell_sites(cells[["cell_id", "x_center", "y_center"]])
    assert s["cell_id"].tolist() == cells["cell_id"].tolist()
    assert np.isclose(s.loc[0, "E"], E0 + 450) and np.isclose(s.loc[0, "N"], N0 + 450)   # only one inhabited hectare


def test_roads_and_jobs_survive_the_bundle(tmp_path):
    _bundle(tmp_path)
    live = LiveModel.load(tmp_path / "live")
    roads, jobs = _roads_jobs()
    got = live.roads.sort_values(["kind", "E", "N"]).reset_index(drop=True)
    want = roads.assign(kind=roads["kind"].astype(str)).sort_values(["kind", "E", "N"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(got.assign(kind=got["kind"].astype(str)), want)
    pd.testing.assert_frame_equal(live.jobs, jobs)
    X = live.features(pd.DataFrame({"E": [E0 + 450], "N": [N0 + 450], "charger": ["dc_150"]}))
    assert X["jobs_300m"].iat[0] == 200 and X["jobs_1km"].iat[0] == 240 and X["retail_jobs_1km"].iat[0] == 20
    assert X["dwv_max_300m"].iat[0] == 12000                     # the busier link is 1 km away
    assert X["dist_motorway_km"].iat[0] == pytest.approx(np.hypot(2450, 450) / 1000)
