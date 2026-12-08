"""Coverage for municipalities (coverage.py): unserved EVs, EVs a new point serves, funding stages and the plan."""
import numpy as np
import pandas as pd
import pytest

import coverage
import gaps

# four cells in a row; the new point of each cell stands at its centre
CELLS = {"2600_1200": 0, "2601_1200": 1, "2610_1200": 2, "2605_1200": 3}
SITE_E = np.array([2600500.0, 2601500.0, 2610500.0, 2605500.0])
SITE_N = np.full(4, 1200500.0)
# one hectare per cell (centres); the one in cell 3 lies 71 m from the only public AC point, a fifth outside the cells
HECT = pd.DataFrame({
    "E": [2600450, 2601550, 2610550, 2605050, 2700050],
    "N": [1200450, 1200550, 1200550, 1200550, 1200050],
    "ev_no_home": [30.0, 20.0, 50.0, 40.0, 99.0],
    "ev_no_home_work": [15.0, 12.0, 25.0, 20.0, 99.0],
})
AC_E, AC_N = np.array([2605000.0]), np.array([1200500.0])


def cov() -> coverage.Coverage:
    return coverage.build(HECT, CELLS, AC_E, AC_N, SITE_E, SITE_N)


def test_build_maps_hectares_to_cells_and_measures_the_walk_to_ac():
    c = cov()
    assert c.available and c.n_cells == 4
    assert c.cell.tolist() == [0, 1, 2, 3, -1]
    assert c.dist_ac_m[3] == pytest.approx(np.hypot(50, 50))
    assert c.dist_ac_m[0] > 4000


def test_unserved_per_cell_leaves_out_hectares_near_an_ac_point():
    c = cov()
    w = c.weights("no_home_work", 500)
    assert w.tolist() == [15.0, 12.0, 25.0, 0.0, 0.0]                 # the hectare outside the cells does not count
    assert c.per_cell(w).tolist() == [15.0, 12.0, 25.0, 0.0]
    assert c.per_cell(c.weights("no_home", 500)).tolist() == [30.0, 20.0, 50.0, 0.0]
    # within 50 m nobody is served
    assert c.per_cell(c.weights("no_home_work", 50)).tolist() == [15.0, 12.0, 25.0, 20.0]


def test_gains_count_unserved_evs_within_the_reach_of_the_new_point():
    c = cov()
    assert c.gains("no_home_work", 500, 500).tolist() == [15.0, 12.0, 25.0, 0.0]
    # a hub reaches 2 km: the two neighbouring cells serve each other's hectares
    assert c.gains("no_home_work", 500, coverage.HUB_RADIUS_M).tolist() == [27.0, 27.0, 25.0, 0.0]
    # in a canton only its own cells' EVs count
    mask = np.array([True, False, False, False])
    assert c.gains("no_home_work", 500, coverage.HUB_RADIUS_M, cell_mask=mask).tolist() == [15.0, 0.0, 0.0, 0.0]


def test_ball_sums_in_chunks_equal_one_query(monkeypatch):
    c = cov()
    whole = c.ball_sums(np.arange(4), 2000, [c.weights("no_home", 500)])[0]
    monkeypatch.setattr(coverage, "CHUNK", 1)
    assert c.ball_sums(np.arange(4), 2000, [c.weights("no_home", 500)])[0].tolist() == whole.tolist()


def test_stages_by_funding_gap():
    s = coverage.stages(np.array([0.0, 0.4, 2000.0, 3000.0, 3001.0, np.nan]), allowed=3000.0)
    assert s.tolist() == [0, 0, 1, 1, 2, -1]
    assert coverage.stages(np.array([10.0]), allowed=0.0).tolist() == [2]   # without contribution nothing is closed


def test_reach_of_the_solutions():
    assert coverage.reach_m("ac_22", 300) == 300
    assert coverage.reach_m("dc_50", 300) == coverage.reach_m("dc_150", 1000) == coverage.HUB_RADIUS_M


ALLOWED = 3000.0


def score(occ, idx):
    """Funding gap 0 from an occupancy of 0.15, CHF 100'000 per point of occupancy below it."""
    occ = np.asarray(occ, float)
    gap = np.maximum(0.0, (0.15 - occ) * 1e5)
    return coverage.stages(gap, ALLOWED), gap, (occ - 0.15) * 1e5, np.clip(occ * 4, 0, 1)


OCC0 = np.array([0.20, 0.13, 0.05, 0.30])          # self, contribution (gap 2'000), support (10'000), self
ALL = np.ones(4, bool)


def test_plan_takes_self_first_then_contribution_then_support():
    out = coverage.plan(cov(), 4, "no_home_work", 500, 500, ALL, OCC0, score, loss=0.0)
    # cell 2 serves the most EVs but needs support; cell 3 pays off but serves nobody (below MIN_GAIN)
    assert [p["index"] for p in out["picks"]] == [0, 1, 2]
    assert [p["stage"] for p in out["picks"]] == [0, 1, 2]
    assert out["picks"][1]["gap"] == pytest.approx(2000)
    assert out["unserved_before"] == 52 and out["unserved_after"] == 0
    assert out["ev_total"] == 72                      # EVs in the cells, also those already served


def test_served_evs_count_once():
    out = coverage.plan(cov(), 4, "no_home_work", 500, coverage.HUB_RADIUS_M, ALL, OCC0, score, loss=0.0)
    # the hub in cell 0 serves cell 1's hectare too, so cell 1 has nothing left to serve
    assert [p["index"] for p in out["picks"]] == [0, 2]
    assert out["picks"][0]["newly_served"] == 27
    assert out["unserved_after"] == 0


def test_support_sites_by_evs_per_franc():
    occ = np.array([0.10, 0.12, 0.05, 0.30])          # gaps 5'000 (support), 3'000 (contribution), 10'000 (support)
    out = coverage.plan(cov(), 3, "no_home_work", 500, 500, ALL, occ, score, loss=0.0)
    assert out["picks"][0]["index"] == 1             # gap 3'000 is closed by the contribution
    # then 15 EVs for 5'000 (0.0030 per franc) before 25 EVs for 10'000 (0.0025)
    assert [p["index"] for p in out["picks"][1:]] == [0, 2]


def test_neighbours_in_the_plan_lose_occupancy():
    out = coverage.plan(cov(), 3, "no_home_work", 500, 500, ALL, OCC0, score, loss=0.5)
    # cells 0 and 1 are 1 km apart: after cell 0, cell 1 falls to 0.065 (gap 8'500, support) and comes after cell 2
    assert [p["index"] for p in out["picks"]] == [0, 2, 1]
    first, last = out["picks"][0], out["picks"][2]
    assert last["occupancy"] == pytest.approx(0.065) and last["stage"] == 2
    # with the whole plan the first site loses to the last one too
    assert first["stage_at_pick"] == 0 and first["occupancy_at_pick"] == pytest.approx(0.20)
    assert first["occupancy"] == pytest.approx(0.10) and first["stage"] == 2 and first["competes_with"] == 1
    assert out["picks"][1]["competes_with"] == 0


def test_plan_respects_eligible_cells_and_the_canton():
    elig = np.array([False, True, True, True])
    assert [p["index"] for p in coverage.plan(cov(), 4, "no_home_work", 500, 500, elig, OCC0, score, 0.0)["picks"]] \
        == [1, 2]
    mask = np.array([True, True, False, False])
    out = coverage.plan(cov(), 4, "no_home_work", 500, 500, ALL, OCC0, score, 0.0, cell_mask=mask)
    assert [p["index"] for p in out["picks"]] == [0, 1]
    assert out["unserved_before"] == 27 and out["ev_total"] == 27


def test_plan_without_prediction_or_evs_is_empty():
    out = coverage.plan(cov(), 3, "no_home_work", 500, 500, ALL, np.full(4, np.nan), score, 0.0)
    assert out["picks"] == []


def test_load_without_file_or_with_test_data(tmp_path):
    cells = pd.DataFrame({"cell_id": list(CELLS)})
    assert not coverage.load(tmp_path, cells, None, SITE_E, SITE_N).available
    assert coverage.load(tmp_path, cells, None, SITE_E, SITE_N, mock=True).reason == "test data"
    (tmp_path / "app").mkdir()
    HECT.to_parquet(tmp_path / "app" / coverage.FILE)
    pts = pd.DataFrame({"lat": [46.95], "lon": [7.45], "dc": [False]})
    c = coverage.load(tmp_path, cells, pts, SITE_E, SITE_N)
    assert c.available and c.summary()["ev_total"]["no_home_work"] == 171


def test_reachable_is_the_inverse_of_the_chance():
    y = np.tile([0.05, 0.10, 0.15, 0.20], 250)
    m = gaps.chance_model(pd.DataFrame({"ladeart": "AC", "pred_occupancy": 0.1, "y": y}))
    occ = np.array([0.1, 0.2, np.nan])
    for q in (0.5, 0.6, 0.75):
        be = m.reachable("ac_22", occ, q)
        assert np.isnan(be[2])
        assert (m.chance("ac_22", occ[:2], be[:2]) >= q - 1e-9).all()             # reached with the chance
        assert (m.chance("ac_22", occ[:2], be[:2] * 1.01) < q).all()              # a higher break-even is not
    assert gaps.ChanceModel().reachable("ac_22", np.array([0.12]), 0.6).tolist() == [0.12]   # fallback NPV > 0
