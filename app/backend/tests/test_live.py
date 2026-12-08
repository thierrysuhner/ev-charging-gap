"""Own sites: reading the list (live.py) and the live prediction endpoint (bundle data/app/live/ if present)."""
import json
import re

import numpy as np
import pandas as pd
import pytest

import live
from config import BACKEND_DIR, CHARGER_TYPES, data_dir

BUNDLE = data_dir() / "app" / "live"


# ------------------------------------------------------------------ reading the sites (no data needed)
def test_semicolons_decimal_commas_and_german_headers():
    csv = ("Standort;Breite;Länge;Leistung kW;Ladepunkte;Investition CHF\n"
           "Bern;46,9490;7,4395;150;4;80'000\n"
           "Chur;46.8590;9.5110;AC 22;;\n")
    s, errors, info = live.read_sites(csv)
    assert errors == []
    assert info["columns"]["capex_chf"] == "Investition CHF"
    assert s["name"].tolist() == ["Bern", "Chur"]
    assert s["charger"].tolist() == ["dc_150", "ac_22"]
    assert s["station_points"].iloc[0] == 4 and np.isnan(s["station_points"].iloc[1])
    assert s["own_capex_chf"].iloc[0] == 80000 and np.isnan(s["own_capex_chf"].iloc[1])
    assert s["E"].iloc[0] == pytest.approx(2600000, abs=1500) and s["N"].iloc[0] == pytest.approx(1200000, abs=1500)


def test_lv95_lv03_swapped_axes_and_one_coordinates_column():
    s, errors, _ = live.read_sites("E,N\n2600000,1200000\n600000,200000\n1200000,2600000\n")
    assert errors == []
    assert s[["E", "N"]].round().drop_duplicates().values.tolist() == [[2600000, 1200000]]
    assert s["lat"].iloc[0] == pytest.approx(46.951, abs=1e-3)
    s, errors, _ = live.read_sites("lat,lon\n7.4395,46.9490\n")          # lat and lon swapped
    assert errors == [] and s["lat"].iloc[0] == pytest.approx(46.949)
    s, errors, _ = live.read_sites('coordinates\n"46.9490, 7.4395"\n')    # as copied from a web map
    assert errors == [] and s["lon"].iloc[0] == pytest.approx(7.4395)


def test_rows_with_problems_are_reported_and_left_out():
    csv = ("name,lat,lon,charger,points,access\n"
           "ok,46.95,7.44,dc_50,2,paying\n"
           "abroad,45.46,9.19,dc_50,,\n"
           "empty,,,dc_50,,\n"
           "charger,46.95,7.44,xyz,,\n"
           "points,46.95,7.44,dc_50,0,\n"
           "access,46.95,7.44,dc_50,,members\n")
    s, errors, _ = live.read_sites(csv)
    assert s["name"].tolist() == ["ok"]
    assert s["accessibility"].iloc[0] == "Paying publicly accessible"
    assert [(e["row"], e["code"]) for e in errors] == [(2, "outside_switzerland"), (3, "no_coordinates"),
                                                       (4, "bad_charger"), (5, "bad_points"), (6, "bad_access")]
    assert [e["line"] for e in errors] == [3, 4, 5, 6, 7]  # header on line 1


def test_lines_count_blank_lines_as_a_spreadsheet_does():
    csv = "\nname;lat;lon\nok;46.95;7.44\n;;\n\nabroad;45.46;9.19\n"
    s, errors, _ = live.read_sites(csv, records=[{"name": "added", "lat": 45.46, "lon": 9.19}])
    assert s["line"].tolist() == [3]
    assert [(e["row"], e["line"], e["code"]) for e in errors] == [(2, 6, "outside_switzerland"),
                                                                  (3, None, "outside_switzerland")]


def test_default_charger_and_all_types():
    s, _, _ = live.read_sites("lat,lon\n46.95,7.44\n", default_charger="ac_22")
    assert s["charger"].tolist() == ["ac_22"]
    s, _, _ = live.read_sites("lat,lon,charger\n46.95,7.44,\n46.80,7.10,dc_50\n", default_charger="all")
    assert s["charger"].tolist() == list(CHARGER_TYPES) + ["dc_50"]
    assert s["row"].tolist() == [1, 1, 1, 1, 2]


@pytest.mark.parametrize("text, expected", [
    ("dc_150", "dc_150"), ("DC 150 kW", "dc_150"), ("150", "dc_150"), ("HPC", "dc_150"), ("350kW", "dc_350"),
    ("DC", "dc_50"), ("50", "dc_50"), ("AC", "ac_22"), ("11 kW", "ac_22"), ("all", "all"), ("xyz", None), ("", None),
    # decimals as Excel writes them must keep their value
    ("22.0", "ac_22"), ("150.0", "dc_150"), ("11.0 kW", "ac_22"), ("7,4 kW", "ac_22"), ("350,0", "dc_350"),
    (22.0, "ac_22"), (150.0, "dc_150"),
])
def test_parse_charger(text, expected):
    assert live.parse_charger(text) == expected


def test_list_that_cannot_be_used():
    for csv, code in (("a,b\n1,2\n", "no_coordinate_columns"), ("", "no_rows"), ("lat,lon\n", "no_rows"),
                      ("lat,lon\n" + "46.95,7.44\n" * (live.MAX_SITES + 1), "too_many_rows")):
        with pytest.raises(live.SitesError) as e:
            live.read_sites(csv)
        assert e.value.code == code


def test_file_and_single_sites_together():
    s, errors, info = live.read_sites("Breite;Länge;Typ\n46.95;7.44;AC\n",
                                      records=[{"name": "added", "coordinates": "46.80, 7.10", "charger": "dc_50"}])
    assert errors == [] and s["row"].tolist() == [1, 2]
    assert s["charger"].tolist() == ["ac_22", "dc_50"] and s["name"].tolist() == ["Site 1", "added"]
    assert info["columns"] == {"lat": "Breite", "lon": "Länge", "charger": "Typ"}


def test_records_without_optional_keys_are_fine():
    s, errors, _ = live.read_sites(records=[{"name": "a", "e": 2600000, "n": 1200000, "charger": "dc_150"},
                                            {"lat": 46.95, "lon": 7.44, "capex_chf": 50000}])
    assert errors == [] and len(s) == 2
    assert np.isnan(s["own_capex_chf"].iloc[0]) and s["own_capex_chf"].iloc[1] == 50000


# ------------------------------------------------------------------ the bundle and the endpoint
def test_pinned_scikit_learn_matches_the_exported_model():
    """model.joblib only loads with the scikit-learn version that wrote it: the Docker image must install it."""
    if not (BUNDLE / "model.json").exists():
        pytest.skip("no live model bundle")
    wrote = json.loads((BUNDLE / "model.json").read_text())["sklearn"]
    pin = re.search(r"^scikit-learn==(\S+)", (BACKEND_DIR / "requirements.txt").read_text(), re.M)
    assert pin and pin.group(1) == wrote, f"model written with scikit-learn {wrote}; pin it in requirements.txt"


def _available(client) -> bool:
    return client.get("/api/meta").json()["live"]["available"]


def test_meta_says_whether_the_live_model_runs(client):
    m = client.get("/api/meta").json()["live"]
    assert set(m) >= {"available", "reason", "model_version", "max_sites"}
    if BUNDLE.exists() and not client.get("/api/meta").json()["is_mock"]:
        assert m["available"], m["reason"]


def test_endpoint_without_the_model_says_so(client):
    if _available(client):
        pytest.skip("live model available")
    r = client.post("/api/sites/predict", json={"csv": "lat,lon\n46.95,7.44\n"})
    assert r.status_code == 503 and r.json()["detail"]["code"] == "live_unavailable"


def test_predict_sites_and_send_them_again(client):
    if not _available(client):
        pytest.skip("no live model")
    csv = ("name;lat;lon;charger;points;capex_chf\n"
           "Bern;46.9490;7.4395;dc_150;4;\n"
           "Zurich;47.3850;8.5170;all;;80000\n"
           "Milano;45.46;9.19;dc_150;;\n")
    r = client.post("/api/sites/predict", json={"csv": csv})
    assert r.status_code == 200, r.text
    j = r.json()
    assert [(e["row"], e["code"]) for e in j["errors"]] == [(3, "outside_switzerland")]
    assert len(j["rows"]) == 1 + len(CHARGER_TYPES)
    bern = j["rows"][0]
    assert bern["gemeinde"] == "Bern" and bern["station_points"] == 4
    assert 0 <= bern["pred_low"] <= bern["pred_occupancy"] <= bern["pred_high"] <= 1
    assert 0 <= bern["break_even_chance"] <= 1 and bern["npv_chf"] is not None
    zurich = [x for x in j["rows"] if x["row"] == 2]
    assert {x["charger"] for x in zurich} == set(CHARGER_TYPES)
    assert all(x["capex_chf"] == 80000 and x["own"] == ["capex_chf"] for x in zurich)
    # the rows can be sent again (e.g. with other parameters) and give the same answer
    again = client.post("/api/sites/predict", json={"sites": [x["input"] for x in j["rows"]]}).json()
    keys = ("pred_occupancy", "pred_low", "pred_high", "npv_chf", "break_even_chance", "capex_chf")
    assert [{k: x[k] for k in keys} for x in again["rows"]] == [{k: x[k] for k in keys} for x in j["rows"]]
    cheaper = client.post("/api/sites/predict", json={"sites": [bern["input"]], "params": {"grant_chf": 20000}})
    assert cheaper.json()["rows"][0]["npv_chf"] > bern["npv_chf"]


def test_live_prediction_equals_the_map_where_the_map_puts_the_new_point(client):
    """At the residents-weighted centre of a cell (the location of the candidates table), the live model gives
    the cell's value of predictions.parquet: same model, same features, same data."""
    if not _available(client):
        pytest.skip("no live model")
    h = pd.read_parquet(BUNDLE / "hectares.parquet")
    h = h[h["pop"] > 0]
    cell = (h["E"] // 1000).astype(str) + "_" + (h["N"] // 1000).astype(str)
    w = h.assign(cell=cell, pe=h["E"] * h["pop"], pn=h["N"] * h["pop"]).groupby("cell")[["pe", "pn", "pop"]].sum()
    sample = w.sample(40, random_state=1)
    sites = [{"e": r.pe / r.pop, "n": r.pn / r.pop, "charger": ch}
             for r in sample.itertuples() for ch in CHARGER_TYPES]
    rows = client.post("/api/sites/predict", json={"sites": sites}).json()["rows"]
    assert len(rows) == len(sites)
    diff = [abs(x["pred_occupancy"] - x["map_occupancy"]) for x in rows if x["map_occupancy"] is not None]
    assert len(diff) == len(rows) and max(diff) <= 1e-4 + 1e-9
