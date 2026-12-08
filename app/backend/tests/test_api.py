"""All endpoints, run against whatever data is present (test data if no real files)."""
import time

import pytest

from config import CHARGER_TYPES, FEATURES, MODEL_FEATURES


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["cells"] > 1000


def test_meta(client):
    m = client.get("/api/meta").json()
    assert m["data"]["cells"]["kind"] in ("mock", "real")
    assert m["data"]["predictions"]["kind"] in ("mock", "real")
    assert m["business"]["kind"] in ("stub", "real")
    assert [c["key"] for c in m["chargers"]] == list(CHARGER_TYPES)
    assert m["defaults"] and m["params"]
    assert {p["key"] for p in m["params"]} <= set(m["defaults"])
    # fixed assumptions are not offered as sliders, but stay in the defaults
    assert not {p["key"] for p in m["params"]} & {"vat_rate", "eur_chf", "payment_fee_share"}
    assert "ZH" in m["kantone"]
    assert "gap" in m["metrics"]
    assert isinstance(m["schema"], list)
    assert m["model_version"]


def test_geometry_and_cache(client):
    r = client.get("/api/cells/geometry")
    assert r.status_code == 200
    g = r.json()
    assert g["n"] == len(g["cell_id"]) == len(g["polygons"]) == len(g["props"]["pop"])
    lon, lat = g["polygons"][0][0], g["polygons"][0][1]
    assert 5.8 < lon < 10.6 and 45.7 < lat < 47.9  # Switzerland
    assert r.headers["etag"]
    r2 = client.get("/api/cells/geometry", headers={"If-None-Match": r.headers["etag"]})
    assert r2.status_code == 304


def test_evaluate_aligned_and_kpis(client):
    n = client.get("/api/health").json()["cells"]
    for ch in CHARGER_TYPES:
        e = client.post("/api/cells/evaluate", json={"charger": ch}).json()
        for k in ("pred_occupancy", "npv_chf", "break_even_occupancy", "break_even_chance", "nearest_same_kind_km",
                  "gap", "visible"):
            assert len(e[k]) == n, k
        assert {"gap_cells", "top50_npv_chf", "pop_share_gap"} <= set(e["kpis"])
        assert e["kpis"]["gap_cells"] == sum(e["gap"])


def test_evaluate_reacts_to_params_and_filters(client):
    base = client.post("/api/cells/evaluate", json={"charger": "ac_22"}).json()
    cheap = client.post("/api/cells/evaluate",
                        json={"charger": "ac_22", "params": {"sale_price_chf_kwh": 0.9}}).json()
    assert cheap["kpis"]["gap_cells"] >= base["kpis"]["gap_cells"]
    zh = client.post("/api/cells/evaluate", json={"charger": "ac_22", "filters": {"kanton": "ZH"}}).json()
    assert zh["kpis"]["visible_cells"] < base["kpis"]["visible_cells"]
    assert not any(g and not v for g, v in zip(zh["gap"], zh["visible"]))
    strict = client.post("/api/cells/evaluate", json={"charger": "ac_22", "filters": {"min_chance": 0.8}}).json()
    assert strict["kpis"]["gap_cells"] <= base["kpis"]["gap_cells"]


def test_fixed_parameters_sent_back_by_the_frontend_change_nothing(client):
    """The map sends all defaults back, including the fixed eur_chf, vat_rate and payment_fee_share."""
    meta = client.get("/api/meta").json()
    for charger in ("ac_22", "dc_150"):
        plain = client.post("/api/cells/evaluate", json={"charger": charger}).json()
        echoed = client.post("/api/cells/evaluate", json={"charger": charger, "params": meta["defaults"]}).json()
        assert echoed["npv_chf"] == plain["npv_chf"]
        assert echoed["kpis"]["gap_cells"] == plain["kpis"]["gap_cells"]


def test_gap_is_the_break_even_chance(client):
    gap = client.get("/api/meta").json()["gap"]
    assert gap["min_chance_default"] in gap["min_chance_options"]
    for ch in ("ac_22", "dc_150"):
        e = client.post("/api/cells/evaluate", json={"charger": ch}).json()
        chance = [c if c is not None else -1 for c in e["break_even_chance"]]
        assert all(0 <= c <= 1 for c in chance if c >= 0)
        assert e["gap"] == [v and c >= gap["min_chance_default"] for v, c in zip(e["visible"], chance)]
    assert client.post("/api/cells/evaluate", json={"filters": {"min_chance": 1.5}}).status_code == 422


def test_evaluate_rejects_unknown_charger(client):
    assert client.post("/api/cells/evaluate", json={"charger": "dc_999"}).status_code == 422


def test_evaluate_fast(client):
    client.post("/api/cells/evaluate", json={"charger": "dc_150"})  # warm up
    t = time.perf_counter()
    r = client.post("/api/cells/evaluate", json={"charger": "dc_150", "params": {"interest_rate": 0.07}})
    ms = (time.perf_counter() - t) * 1000
    assert r.status_code == 200
    assert ms < 500, f"evaluate over all cells took {ms:.0f} ms"


def _some_cell(client):
    rows = client.get("/api/ranking?limit=1").json()["rows"]
    return rows[0]["cell_id"]


def test_cell_detail(client):
    cid = _some_cell(client)
    d = client.get(f"/api/cells/{cid}").json()
    assert d["cell"]["cell_id"] == cid
    # with the live model: its inputs at the cell's new point; without: the cells table
    live = client.get("/api/meta").json()["live"]["available"]
    assert d["features_source"] == ("model" if live else "cells")
    assert [f["key"] for f in d["features"]] == (MODEL_FEATURES if live else FEATURES)
    assert {"value", "kanton_median", "ch_median"} <= set(d["features"][0])
    assert [p["charger"] for p in d["predictions"]] == list(CHARGER_TYPES)
    assert len(d["neighbours"]) == 9
    assert client.get("/api/cells/0_0").status_code == 404


def test_cell_business(client):
    cid = _some_cell(client)
    b = client.post(f"/api/cells/{cid}/business", json={"params": {"energy_price_chf_kwh": 0.3}}).json()
    assert [c["charger"] for c in b["chargers"]] == list(CHARGER_TYPES)
    first = b["chargers"][0]
    assert {"npv_chf", "profit_chf_y", "capex_chf", "break_even_occupancy"} <= set(first["result"])
    assert "sensitivity" not in first          # the site page shows tipping points and the crash test instead
    assert b["params"]["energy_price_chf_kwh"] == 0.3
    if b["business"] == "real":
        for c in (c for c in b["chargers"] if c["available"]):
            tips = c["tipping_points"]
            assert tips[0]["parameter"] == "occupancy"
            assert tips[0]["tipping_value"] == pytest.approx(c["break_even_occupancy"], abs=1e-4)
            assert {t["status"] for t in tips} <= {"robust", "at_risk", "reachable", "out_of_reach", None}
            assert all(t["low"] <= t["value"] <= t["high"] for t in tips[1:])
            crash = c["crash_test"]
            assert 0 <= crash["chance"] <= 1 and crash["n_draws"] > 0
            assert crash["npv_p10"] <= crash["npv_p50"] <= crash["npv_p90"]


def test_ranking_json_and_csv(client):
    r = client.get("/api/ranking?charger=dc_50&sort=gap&limit=20").json()
    assert r["count"] <= 20 and r["rows"]
    npv = [x["npv_chf"] for x in r["rows"] if x["gap"]]
    assert npv == sorted(npv, reverse=True)
    zh = client.get("/api/ranking?kanton=ZH&limit=50").json()
    assert all(x["kanton"] == "ZH" for x in zh["rows"])
    csv = client.get("/api/ranking?format=csv&limit=5")
    assert csv.headers["content-type"].startswith("text/csv")
    assert "attachment" in csv.headers["content-disposition"]
    assert csv.text.splitlines()[0].startswith("rank,cell_id")
    assert len(csv.text.strip().splitlines()) == 6


def test_sources(client):
    s = client.get("/api/sources").json()
    assert len(s["sources"]) >= 10
    assert any("OpenStreetMap" in a for a in s["attributions"])
    assert any("swisstopo" in a for a in s["attributions"])
    assert s["licence_note"]


def test_plan_of_several_sites(client):
    meta = client.get("/api/meta").json()
    r = client.post("/api/plan", json={"charger": "dc_150", "n": 3, "min_spacing_km": 2})
    assert r.status_code == 200
    body = r.json()
    assert body["competition"]["kind"] == "DC" and 0 < body["competition"]["loss"] < 0.5
    assert 0 < len(body["picks"]) <= 3 and len(body["ranking_top"]) <= 3
    for p in body["picks"]:
        assert p["occupancy"] <= p["occupancy_alone"] + 1e-9
        assert p["chance_alone"] >= meta["gap"]["min_chance_default"] - 1e-9
        assert p["competes_with"] == []               # 2 km apart: no planned site within 1 km
    assert body["summary"]["planned"] == len(body["picks"])
    ac = client.post("/api/plan", json={"charger": "ac_22", "n": 3, "filters": {"min_chance": 0.5}}).json()
    assert ac["competition"]["kind"] == "AC"
    assert client.post("/api/plan", json={"charger": "dc_999"}).status_code == 422
    assert client.post("/api/plan", json={"charger": "dc_150", "n": 99}).status_code == 422


def test_coverage_endpoints(client):
    m = client.get("/api/meta").json()["coverage"]
    body = {"solution": "ac_22", "contribution_share": 0.3}
    if not m["available"]:   # test data: coverage is off and says why
        r = client.post("/api/coverage", json=body)
        assert r.status_code == 503 and r.json()["detail"]["code"] == "coverage_unavailable"
        return
    n = client.get("/api/health").json()["cells"]
    e = client.post("/api/coverage", json=body).json()
    for k in ("unserved", "unserved_upper", "newly_served", "stage", "npv_chf", "funding_gap_chf",
              "break_even_chance", "visible"):
        assert len(e[k]) == n, k
    k = e["kpis"]
    # the main number (neither home nor work) is at most the upper bound (no home charging)
    assert 0 < k["unserved"] <= k["unserved_upper"] and k["unserved"] <= k["ev_total"]
    assert sum(k["stages"].values()) == k["sites_worth"]
    assert e["contribution_max_chf"] == pytest.approx(0.3 * e["capex_chf"], abs=1)
    # a stage is self exactly where there is no funding gap, contribution where the share closes it
    for s, g in zip(e["stage"], e["funding_gap_chf"]):
        if s == 0:
            assert g == 0
        elif s == 1:
            assert 0 < g <= e["contribution_max_chf"] + 1
    wider = client.post("/api/coverage", json={**body, "radius_m": 1000}).json()["kpis"]
    assert wider["unserved"] < k["unserved"]
    hub = client.post("/api/coverage", json={**body, "solution": "dc_150"}).json()
    assert hub["reach_m"] == m["hub_radius_m"]
    assert client.post("/api/coverage", json={**body, "radius_m": 400}).status_code == 422
    assert client.post("/api/coverage", json={**body, "solution": "dc_350"}).status_code == 422

    p = client.post("/api/coverage/plan", json={**body, "n": 5, "filters": {"kanton": "ZH"}}).json()
    s = p["summary"]
    assert 0 < s["planned"] <= 5 and all(x["kanton"] == "ZH" for x in p["picks"])
    assert s["unserved_after"] == pytest.approx(s["unserved_before"] - s["newly_served"], abs=1)
    assert all(x["newly_served"] >= m["min_unserved"] for x in p["picks"])

    cid = p["picks"][0]["cell_id"]
    c = client.post(f"/api/cells/{cid}/coverage", json=body).json()
    assert [x["solution"] for x in c["solutions"]] == m["solutions"]
    assert client.post("/api/cells/nope/coverage", json=body).status_code == 404
