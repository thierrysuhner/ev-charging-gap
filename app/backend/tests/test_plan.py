"""Joint plan of several sites (plan.py): a planned site lowers its neighbours within 1 km, spacing, minimum chance."""
import numpy as np
import pytest

import plan

# five cells in a row (E): 0, 1, 2 km apart from each other, then 10 and 20 km away
E = np.array([2600500.0, 2601500.0, 2602500.0, 2610500.0, 2620500.0])
N = np.full(5, 1200500.0)
OCC0 = np.array([0.20, 0.19, 0.10, 0.18, 0.05])
ALL = np.ones(5, bool)


def score(occ, idx):
    """NPV rises with occupancy, chance too (break-even 0.10)."""
    return (occ - 0.10) * 1e6, np.clip(0.5 + 2 * (occ - 0.10), 0, 1)


def cells():
    return plan.Cells.from_sites(E, N)


def test_a_planned_neighbour_lowers_the_next_pick():
    out = plan.plan(3, ALL, OCC0, cells(), score, loss=0.2, min_chance=0.5)
    assert [p["index"] for p in out["picks"]] == [0, 3, 1]   # cell 1 drops to 0.152 next to cell 0, cell 3 first
    first, third = out["picks"][0], out["picks"][2]
    assert np.isclose(third["occupancy_at_pick"], 0.19 * 0.8)
    # with the whole plan both neighbours lose 20 %, the far site nothing
    assert np.isclose(first["occupancy"], 0.16) and np.isclose(third["occupancy"], 0.152)
    assert np.isclose(out["picks"][1]["occupancy"], 0.18)
    assert first["competes_with"] == [2] and out["picks"][1]["competes_with"] == []
    assert first["occupancy_alone"] == 0.20 and first["npv"] < first["npv_alone"]
    # the ranking alone puts the two neighbours first and second; built together both lose
    assert [r["index"] for r in out["ranking_top"]] == [0, 1, 3]
    assert np.isclose(out["ranking_top"][1]["occupancy"], 0.152)


def test_a_strong_loss_keeps_the_neighbour_out_of_the_plan():
    out = plan.plan(3, ALL, OCC0, cells(), score, loss=0.6, min_chance=0.5)
    # cell 1 next to cell 0 falls to 0.076, below the minimum chance; cell 2 (2 km from cell 0) stays at 0.10
    assert [p["index"] for p in out["picks"]] == [0, 3, 2]


def test_several_neighbours_compound():
    out = plan.plan(5, ALL, OCC0, cells(), score, loss=0.1, min_chance=0.0)
    by = {p["index"]: p for p in out["picks"]}
    assert set(by) == {0, 1, 2, 3, 4}
    assert np.isclose(by[1]["occupancy"], 0.19 * 0.9 ** 2)    # cells 0 and 2 within 1 km
    assert np.isclose(by[2]["occupancy"], 0.10 * 0.9)
    assert np.isclose(by[4]["occupancy"], 0.05)


def test_spacing_keeps_planned_sites_apart():
    out = plan.plan(3, ALL, OCC0, cells(), score, loss=0.0, min_chance=0.5, min_spacing_km=5)
    assert [p["index"] for p in out["picks"]] == [0, 3]       # cells 1 and 2 are too close, cell 4 below the chance


def test_only_eligible_cells_above_the_minimum_chance_are_planned():
    out = plan.plan(5, ALL, OCC0, cells(), score, loss=0.0, min_chance=0.6)
    # chance = 0.5 + 2 (occ - 0.1) >= 0.6  <=>  occ >= 0.15: cells 0, 1, 3
    assert sorted(p["index"] for p in out["picks"]) == [0, 1, 3]
    none = plan.plan(3, np.zeros(5, bool), OCC0, cells(), score, loss=0.2, min_chance=0.5)
    assert none["picks"] == [] and none["ranking_top"] == []


@pytest.mark.parametrize("charger, kind", [("ac_22", "AC"), ("dc_50", "DC"), ("dc_150", "DC"), ("dc_350", "DC")])
def test_kind_of_each_charger_has_a_measured_loss(charger, kind):
    assert plan.kind(charger) == kind
    assert 0 < plan.LOSS[kind] < 0.5
