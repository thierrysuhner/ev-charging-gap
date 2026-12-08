"""Difference in differences of scripts/competition_effect.py on a small made-up network."""
import numpy as np
import pandas as pd
import pytest

from scripts import competition_effect as ce

MONTHS = [str(p) for p in pd.period_range("2022-01", "2025-12", freq="M")]
OPEN = "2024-06"


def _network(drop: float, km: float = 0.5):
    """Site T (DC) and 25 far-away DC controls since 2022; a new DC site X opens in OPEN `km` from T.
    T's occupancy falls by `drop` after the opening, the controls stay flat."""
    sites = pd.DataFrame({
        "site_id": ["T", "X"] + [f"C{k}" for k in range(25)],
        "E": [2600000.0, 2600000.0 + km * 1000] + [2600000.0 + 10000.0 * (k + 1) for k in range(25)],
        "N": 1200000.0,
        "first_seen": pd.to_datetime(["2022-06-01", f"{OPEN}-01"] + ["2022-06-01"] * 25),
        "first_seen_source": "archive",
        "first_seen_censored": [True, False] + [True] * 25,
        "operators": "op",
    })
    evse = pd.DataFrame({"evse_id": sites["site_id"] + "-1", "site_id": sites["site_id"], "dc": True})
    rows = []
    for m in MONTHS:
        for s in sites["site_id"]:
            if s == "X" and m < OPEN:
                continue
            occ = 100.0 * (1 - drop) if (s == "T" and m > OPEN) else 100.0
            rows.append({"month": m, "evse_id": f"{s}-1", "hours_occupied": occ, "hours_known": 700.0})
    return sites, evse, pd.DataFrame(rows)


@pytest.mark.parametrize("drop", [0.0, 0.2])
def test_a_drop_after_the_opening_is_measured_against_the_controls(drop):
    sites, evse, pm = _network(drop)
    um = ce.unit_month(pm, evse, set(MONTHS))
    ev = ce.events(sites, evse, pm)
    assert ev["site_id"].tolist() == ["X"] and ev["kind"].tolist() == ["DC"]
    res = ce.study(um, ev, sites, "DC")
    assert res["site_id"].tolist() == ["T"] and res["open"].tolist() == [OPEN]
    assert np.isclose(res["km"].iloc[0], 0.5) and res["n_control"].iloc[0] == 25
    assert np.isclose(np.expm1(res["log_ratio"].iloc[0] - res["control"].iloc[0]), -drop)
    # placebo: 13 months earlier nothing has happened yet
    placebo = ce.study(um, ev, sites, "DC", shift=13)
    assert np.isclose(placebo["log_ratio"].iloc[0] - placebo["control"].iloc[0], 0.0)


def test_a_kind_added_years_after_the_opening_is_no_opening():
    sites, evse, pm = _network(0.2)
    pm.loc[pm["evse_id"] == "X-1", "month"] = pm.loc[pm["evse_id"] == "X-1", "month"].where(
        pm.loc[pm["evse_id"] == "X-1", "month"] > "2024-09")
    pm = pm.dropna(subset=["month"])
    assert ce.events(sites, evse, pm).empty


def test_effect_per_distance_band():
    r = pd.DataFrame({"km": np.r_[np.full(12, 0.4), np.full(12, 2.0)], "new_site": [f"X{k}" for k in range(24)],
                      "log_ratio": np.r_[np.full(12, np.log(0.8)), np.zeros(12)], "control": 0.0, "n_control": 30})
    out = ce.summarise({"DC": r}).set_index(["km_from", "km_to"])
    assert np.isclose(out.loc[(0.0, 1.0), "effect"], -0.2) and np.isclose(out.loc[(1.0, 3.0), "effect"], 0.0)
    assert np.isclose(out.loc[(0.0, 1.0), "low"], -0.2) and np.isclose(out.loc[(0.0, 1.0), "high"], -0.2)
    assert out.loc[(0.0, 1.0), "n_units"] == 12
