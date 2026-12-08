"""Backtest of new sites (scripts/backtest_new_sites.py): charger type and competition as of the opening."""
import numpy as np
import pandas as pd
import pytest
from test_live_model import E0, N0, _inputs

from scripts import backtest_new_sites as bt
from scripts.build_candidates import station_sizes
from scripts.live_model import LiveModel
from scripts.predict_v2 import FEATURES


@pytest.mark.parametrize("kw, charger", [(np.nan, "dc_50"), (50, "dc_50"), (150, "dc_150"), (299, "dc_150"),
                                         (300, "dc_350")])
def test_dc_charger_by_power(kw, charger):
    assert bt.dc_charger(kw) == charger


def test_opening_month_of_todays_points():
    cp = pd.DataFrame({"evse_id": ["a", "b", "x"]})
    evse = pd.DataFrame({"evse_id": ["a", "b"], "site_id": ["S1", "S2"]})
    sites = pd.DataFrame({"site_id": ["S1", "S2"], "first_seen": pd.to_datetime(["2022-06-15", "2024-05-02"])})
    m = bt.opening_month(cp, evse, sites)
    assert m[0] == pd.Period("2022-06", freq="M").ordinal and m[1] == pd.Period("2024-05", freq="M").ordinal
    assert m[2] < m[0]                                  # unknown: counts as old


def test_points_opened_later_are_not_competition_yet():
    cells, points, cp, hect, pois, roads, jobs = _inputs()
    live = LiveModel(None, {}, {"station_sizes": station_sizes(points), "features": FEATURES}, cells,
                     cp[["E", "N", "dc"]], hect, pois, roads, jobs)
    may_2024 = pd.Period("2024-05", freq="M").ordinal
    opened = np.array([0, may_2024, 0])                 # point b (DC, cell 2601_1200) opened in May 2024
    site = pd.DataFrame({"E": [E0 + 1500], "N": [N0 + 450], "charger": ["dc_150"]})

    before = bt.as_of(live, None, cp, opened, "2024-03")
    after = bt.as_of(live, None, cp, opened, "2024-06")
    assert len(before.cp) == 2 and len(after.cp) == 3
    c0, c1 = live.cells.set_index("cell_id"), before.cells.set_index("cell_id")
    assert c1.at["2601_1200", "cp_total"] == c0.at["2601_1200", "cp_total"] - 1
    assert c1.at["2601_1200", "cp_dc"] == c0.at["2601_1200", "cp_dc"] - 1
    assert c1.at["2600_1200", "cp_total"] == c0.at["2600_1200", "cp_total"]          # other cell
    assert (c1["cp_total_3x3"] == c0["cp_total_3x3"] - 1).all()                       # all three are neighbours
    assert after.cells.equals(live.cells)
    f_before, f_after = before.features(site), after.features(site)
    assert f_before["cp_other_500m"].iat[0] == f_after["cp_other_500m"].iat[0] - 1
    assert f_before["dist_nearest_other_dc_km"].iat[0] > f_after["dist_nearest_other_dc_km"].iat[0]
