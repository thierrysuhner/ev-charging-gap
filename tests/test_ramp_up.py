"""Ramp-up of new sites (scripts/ramp_up.py) on small synthetic data."""
import numpy as np
import pandas as pd

from scripts.ramp_up import bulk_joins, new_sites, per_unit, summarise, unit_months, within_unit


def _sites(rows):
    df = pd.DataFrame(rows, columns=["site_id", "operators", "first_seen", "first_seen_source", "first_seen_censored"])
    df["first_seen"] = pd.to_datetime(df["first_seen"], utc=True)
    return df


def test_bulk_joins_and_credible_openings():
    rows = [(i, "CH*BIG", "2024-08-05", "archive", False) for i in range(30)]          # operator joins the feed
    rows += [(100 + i, "CH*BIG", f"2024-0{1 + i % 6}-10", "archive", False) for i in range(6)]
    rows += [(200, "CH*A", "2023-03-01", "archive", False),
             (201, "CH*A", "2022-06-10", "archive", False),     # archive start
             (202, "CH*A", "2025-10-20", "archive", False),     # after the archive gap
             (203, "CH*A", "2021-01-01", "snapshot", True)]     # censored
    s = _sites(rows)
    s["open"] = s["first_seen"].dt.strftime("%Y-%m")
    assert bulk_joins(s).sum() == 30
    kept = new_sites(s)
    assert set(kept["site_id"]) == {*(100 + i for i in range(6)), 200}


def _archive():
    """Two new AC sites opened 2023-01 with occupancy 5 % in year 1 and 10 % in year 2; the network stays at 10 %."""
    months = pd.period_range("2023-01", "2024-12", freq="M").strftime("%Y-%m")
    rows = []
    for m in months:
        year2 = m >= "2024-01"
        for evse, site in (("new1", 1), ("new2", 2)):
            rows.append((m, evse, (0.10 if year2 else 0.05) * 700, 700.0))
        rows.append((m, "old", 0.10 * 7000 + 0.05 * 1400 * (not year2), 7000.0 + 1400 * (not year2)))
    pm = pd.DataFrame(rows, columns=["month", "evse_id", "hours_occupied", "hours_known"])
    evse = pd.DataFrame({"evse_id": ["new1", "new2", "old"], "site_id": [1, 2, 9], "dc": [False, False, False]})
    sites = _sites([(1, "CH*A", "2023-01-03", "archive", False), (2, "CH*B", "2023-01-20", "archive", False),
                    (9, "CH*C", "2020-01-01", "snapshot", True)])
    return pm, evse, sites, set(months)


def test_relative_level_by_age_and_within_unit_ratio():
    pm, evse, sites, good = _archive()
    u = unit_months(pm, evse, sites, good)
    assert set(u["site_id"]) == {1, 2} and u["age"].between(0, 23).all()
    out = summarise(u).set_index(["measure", "kind", "age_from"])
    # network (all points, the new ones included): year 1 (2 * 35 + 70 + 700) / 9800, year 2 = 0.10
    year1 = out.loc[("cross_section", "AC", 0), "value"]
    assert np.isclose(year1, 0.05 / (840 / 9800))
    assert np.isclose(out.loc[("cross_section", "AC", 12), "value"], 1.0)
    rng = np.random.default_rng(0)
    r = within_unit(per_unit(u), "AC", 1, rng)
    assert r == {}  # fewer than 20 units: no ratio


def test_kind_added_later_is_not_a_new_unit():
    pm, evse, sites, good = _archive()
    late = pd.DataFrame({"month": ["2023-06"], "evse_id": ["dc1"], "hours_occupied": [50.0], "hours_known": [700.0]})
    evse = pd.concat([evse, pd.DataFrame({"evse_id": ["dc1"], "site_id": [1], "dc": [True]})])
    u = unit_months(pd.concat([pm, late]), evse, sites, good)
    assert "DC" not in set(u["kind"])
