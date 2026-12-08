"""Gap rule (gaps.py): break-even chance from out-of-fold errors and distance to the nearest charger."""
import numpy as np
import pandas as pd
import pytest

import gaps


def _errors(n: int = 1000) -> pd.DataFrame:
    """AC points predicted at 0.1: measured 0.05, 0.10, 0.15, 0.20 in equal shares (ratios 0.5, 1, 1.5, 2)."""
    y = np.tile([0.05, 0.10, 0.15, 0.20], n // 4)
    return pd.DataFrame({"ladeart": "AC", "pred_occupancy": 0.1, "y": y})


def test_chance_is_the_share_of_ratios_that_reach_break_even():
    m = gaps.chance_model(_errors())
    assert m.available
    occ = np.array([0.1, 0.1, 0.1, 0.2, np.nan])
    be = np.array([0.05, 0.12, 0.25, 0.25, 0.1])
    c = m.chance("ac_22", occ, be)
    # needs ratios >= 0.5, 1.2, 2.5 and (at 0.2) 1.25
    assert c[:4] == pytest.approx([1.0, 0.5, 0.0, 0.5])
    assert np.isnan(c[4])
    assert m.chance("ac_22", np.array([0.1]), np.array([np.inf]))[0] == 0.0   # never breaks even


def test_bins_by_prediction_level():
    low = pd.DataFrame({"ladeart": "DC", "pred_occupancy": np.linspace(0.01, 0.05, 600), "y": 0.0})
    high = pd.DataFrame({"ladeart": "DC", "pred_occupancy": np.linspace(0.2, 0.3, 600), "y": 0.5})
    m = gaps.chance_model(pd.concat([low, high]))
    assert len(m.ratios["DC"]) == 4                          # 1'200 points, 300 per bin
    # a high prediction is judged by the high bin (all reached 0.5 / pred >= 1.6), a low one by the low bin
    c = m.chance("dc_50", np.array([0.25, 0.02]), np.array([0.1, 0.01]))
    assert c == pytest.approx([1.0, 0.0])


def test_ratios_for_the_crash_test_come_from_the_bin_of_the_prediction():
    low = pd.DataFrame({"ladeart": "DC", "pred_occupancy": np.linspace(0.01, 0.05, 600), "y": 0.0})
    high = pd.DataFrame({"ladeart": "DC", "pred_occupancy": np.linspace(0.2, 0.3, 600), "y": 0.5})
    m = gaps.chance_model(pd.concat([low, high]))
    assert (m.ratios_for("dc_50", 0.02) == 0).all()
    assert (m.ratios_for("dc_50", 0.25) > 1.6).all() and len(m.ratios_for("dc_50", 0.25)) == 300
    assert m.ratios_for("ac_22", 0.1) is None                   # no AC errors
    assert gaps.ChanceModel().ratios_for("dc_50", 0.1) is None
    assert m.ratios_for("dc_50", float("nan")) is None


def test_without_errors_the_chance_is_the_npv_rule():
    m = gaps.ChanceModel()
    assert not m.available
    c = m.chance("dc_150", np.array([0.1, 0.05, np.nan]), np.array([0.08, 0.08, 0.08]))
    assert c[:2].tolist() == [1.0, 0.0] and np.isnan(c[2])


def test_read_errors_prefers_the_model_folder(tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "app").mkdir()
    _errors(8).to_parquet(tmp_path / "app" / "prediction_errors.parquet")
    assert gaps.read_errors(tmp_path)[1].endswith("prediction_errors.parquet")
    _errors(8).to_parquet(tmp_path / "model" / "v2_band_oof.parquet")
    assert gaps.read_errors(tmp_path)[1].endswith("v2_band_oof.parquet")
    assert not gaps.load_chance(tmp_path, mock=True).available
    assert gaps.read_errors(tmp_path / "nothing") == (None, None)


def test_nearest_charger_of_the_same_kind():
    cells = pd.DataFrame({"lat": [46.8, 46.8], "lon": [8.0, 8.5]})
    points = pd.DataFrame({"lat": [46.8, 46.8, 46.8], "lon": [8.01, 8.5, 8.0],
                           "dc": [False, True, True], "max_power_kw": [22, 50, 150]})
    d = gaps.nearest_km(cells, points)
    km_per_deg_lon = gaps.KM_PER_DEG_LAT * np.cos(np.deg2rad(46.8))
    assert d["ac_22"] == pytest.approx([0.01 * km_per_deg_lon, 0.49 * km_per_deg_lon], rel=1e-4)
    assert d["dc_50"] == pytest.approx([0.0, 0.0], abs=1e-6)            # any DC point
    assert d["dc_150"][1] == pytest.approx(0.5 * km_per_deg_lon, rel=1e-4)  # only the 150 kW point counts
    assert np.isnan(gaps.nearest_km(cells, None)["ac_22"]).all()
