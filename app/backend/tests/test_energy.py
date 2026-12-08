"""Municipal electricity prices (energy.py): lookup, fallbacks and the API switch."""
import numpy as np
import pandas as pd
import pytest

import energy

CATEGORIES = {"ac_22": "C2", "dc_150": "C4"}


def _tariffs() -> pd.DataFrame:
    return pd.DataFrame({
        "bfs_nummer": [1, 1, 2, 2, 3, 1],
        "jahr": [2026, 2026, 2026, 2026, 2026, 2026],
        "kategorie": ["C2", "C4", "C2", "C4", "C2", "C2"],
        # municipality 1 has two grid operators for C2: median 0.25
        "chf_per_kwh_excl_vat": [0.20, 0.18, 0.30, 0.26, 0.40, 0.30],
    })


def _cells() -> pd.DataFrame:
    return pd.DataFrame({
        "bfs_nummer": pd.array([1, 2, 3, 4, None], dtype="Int32"),
        "kanton": ["ZH", "ZH", "BE", "ZH", "GR"],
    })


def test_municipality_price_and_fallbacks():
    p = energy.cell_prices(_cells(), _tariffs(), CATEGORIES)
    ac, dc = p.price["ac_22"], p.price["dc_150"]
    assert ac[:3] == pytest.approx([0.25, 0.30, 0.40])
    # municipality 4 has no tariff: median of the ZH municipalities 1 and 2
    assert ac[3] == pytest.approx(0.275)
    # no municipality and a canton without tariffs: Swiss median of the municipalities 1, 2, 3
    assert ac[4] == pytest.approx(0.30)
    assert list(p.source["ac_22"]) == [0, 0, 0, 1, 2]
    # municipality 3 has no C4 tariff: BE has no other municipality, so the Swiss median
    assert dc[2] == pytest.approx(np.median([0.18, 0.26]))
    assert p.source["dc_150"][2] == 2
    s = p.summary()
    assert s["available"] and s["year"] == 2026 and s["categories"] == CATEGORIES
    assert s["fallback_cells"]["ac_22"] == {"canton": 1, "switzerland": 1}


def test_read_tariffs_uses_latest_year_and_drops_zero_prices(tmp_path):
    t = _tariffs()
    old = t.assign(jahr=2025, chf_per_kwh_excl_vat=0.99)
    zero = pd.DataFrame({"bfs_nummer": [9], "jahr": [2026], "kategorie": ["C2"], "chf_per_kwh_excl_vat": [0.0]})
    (tmp_path / "business").mkdir()
    pd.concat([old, t, zero]).to_csv(tmp_path / "business" / "energy_price_municipality.csv", index=False)
    df, path = energy.read_tariffs(tmp_path)
    assert path.endswith("energy_price_municipality.csv")
    assert set(df["jahr"]) == {2026}
    assert 9 not in set(df["bfs_nummer"])
    assert energy.read_tariffs(tmp_path / "nothing") == (None, None)


def test_load_without_categories_or_file(tmp_path):
    assert energy.load(tmp_path, _cells(), CATEGORIES) is None
    assert energy.load(tmp_path, _cells(), None) is None


def test_api_switches_between_municipal_and_uniform_prices(client):
    meta = client.get("/api/meta").json()["energy_prices"]
    if not meta["available"]:
        pytest.skip("no ElCom tariff file in this data folder")
    assert set(meta["categories"]) == {"ac_22", "dc_50", "dc_150", "dc_350"}
    municipal = client.post("/api/cells/evaluate", json={"charger": "dc_150"}).json()
    assert municipal["energy_prices"] == "municipal"
    # the uniform price slider has no effect on municipal prices ...
    ignored = client.post("/api/cells/evaluate",
                          json={"charger": "dc_150", "params": {"energy_price_chf_kwh": 0.5}}).json()
    assert ignored["npv_chf"] == municipal["npv_chf"]
    # ... but sets every cell in uniform mode
    dear = client.post("/api/cells/evaluate", json={"charger": "dc_150", "energy_prices": "uniform",
                                                    "params": {"energy_price_chf_kwh": 0.5}}).json()
    assert dear["energy_prices"] == "uniform"
    assert dear["kpis"]["gap_cells"] < municipal["kpis"]["gap_cells"]

    cid = client.get("/api/ranking?charger=dc_150&limit=1").json()["rows"][0]["cell_id"]
    b = client.post(f"/api/cells/{cid}/business", json={}).json()
    row = next(c for c in b["chargers"] if c["available"])
    assert row["energy_price_source"] in energy.SOURCES
    assert row["energy_price_category"] == meta["categories"][row["charger"]]
    assert 0.03 < row["energy_price_chf_kwh"] < 0.6
    u = client.post(f"/api/cells/{cid}/business",
                    json={"energy_prices": "uniform", "params": {"energy_price_chf_kwh": 0.3}}).json()
    assert all(c["energy_price_chf_kwh"] == 0.3 for c in u["chargers"] if c["available"])
    assert client.get("/api/ranking?energy_prices=cheap").status_code == 422

