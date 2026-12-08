import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import business_case
from business_case import (
    CHARGERS,
    CRASH_PARAMS,
    DEFAULTS,
    RANGES,
    Range,
    break_even_occupancy,
    crash_test,
    evaluate,
    sensitivity,
    tipping_points,
)


def test_defaults_and_metadata():
    assert CHARGERS == ["ac_22", "dc_50", "dc_150", "dc_350"]
    for charger in CHARGERS:
        assert DEFAULTS[charger]["avg_kw"] > 0
        assert "value" in DEFAULTS[charger]["avg_kw"].metadata()
        assert DEFAULTS[charger]["avg_kw"]["source"]
        assert DEFAULTS[charger]["avg_kw"]["date"]


def test_formula_ac():
    result = evaluate(
        0.5,
        "ac_22",
        0.20,
        avg_kw=22.0,
        charging_share=0.5,
        selling_price_chf_kwh=0.29,
        payment_fee_share=0.0,
        vat_rate=0.0,
        capex_chf=1000.0,
        grant_chf=0.0,
        opex_chf_y=100.0,
        lifetime_years=10.0,
        discount_rate=0.0,
    )
    assert result["kwh_per_day"] == 132.0
    assert result["revenue_chf_y"] == 132.0 * 365.0 * 0.29
    assert result["energy_cost_chf_y"] == 132.0 * 365.0 * 0.20


def test_array_output_and_monotonicity():
    occ = np.array([0.1, 0.3, 0.6])
    result = evaluate(occ, "dc_150", 0.22)
    assert result["kwh_per_day"].shape == (3,)
    assert np.all(np.diff(result["profit_chf_y"]) > 0)


def test_municipality_tariffs_can_be_passed_per_cell():
    result = evaluate(
        np.array([0.2, 0.2]),
        "dc_150",
        energy_price_chf_kwh=np.array([0.18, 0.30]),
    )
    assert result["energy_cost_chf_y"][1] > result["energy_cost_chf_y"][0]
    assert result["profit_chf_y"][1] < result["profit_chf_y"][0]
    assert result["break_even_occupancy"][1] > result["break_even_occupancy"][0]


def test_selling_price_override_scales_revenue():
    result = evaluate(0.2, "dc_150", selling_price_chf_kwh=0.58)
    default = evaluate(0.2, "dc_150")
    # the override replaces the default price: revenue scales with the price ratio, whatever the default is
    ratio = 0.58 / float(DEFAULTS["dc_150"]["selling_price_chf_kwh"])
    assert np.isclose(result["revenue_chf_y"], default["revenue_chf_y"] * ratio)


def test_invalid_occupancy_and_charger():
    try:
        evaluate(-0.1, "ac_22")
        assert False
    except ValueError:
        pass
    try:
        evaluate(1.1, "ac_22")
        assert False
    except ValueError:
        pass
    try:
        evaluate(0.2, "unknown")
        assert False
    except ValueError:
        pass


def test_nidau_case_is_negative():
    result = evaluate(
        108.0 / (24.0 * 0.70 * 75.0),
        "dc_150",
        0.20,
        capex_chf=177766.0,
        grant_chf=0.0,
        selling_price_chf_kwh=0.45,
        avg_kw=75.0,
        charging_share=0.70,
    )
    assert 15000 <= result["revenue_chf_y"] <= 17000
    assert result["profit_chf_y"] < 0


def test_break_even_rises_with_energy_price():
    low = break_even_occupancy("dc_150", 0.15)
    high = break_even_occupancy("dc_150", 0.30)
    assert high > low


def test_sensitivity_dataframe():
    table = sensitivity(0.25, "dc_50", energy_price_chf_kwh=0.22)
    assert isinstance(table, pd.DataFrame)
    assert "parameter" in table.columns
    assert "npv_change_minus20_chf" in table.columns
    assert len(table) == 12 and {"occupancy_growth", "ramp_up_scale"} <= set(table["parameter"])


def test_sensitivity_accepts_single_value_array():
    scalar = sensitivity(0.25, "dc_50")
    one_element = sensitivity(np.array([0.25]), "dc_50")
    pd.testing.assert_frame_equal(one_element, scalar)


def test_without_growth_the_formulas_are_the_constant_cash_flow_ones():
    occ = np.array([0.05, 0.12, 0.3])
    r = evaluate(occ, "dc_150", occupancy_growth=0.0, ramp_up_scale=0.0)
    p = {k: float(v) for k, v in DEFAULTS["dc_150"].items()}
    cash = r["revenue_chf_y"] - r["energy_cost_chf_y"] - r["opex_chf_y"]
    disc = (1 + p["discount_rate"]) ** -np.arange(1, int(p["lifetime_years"]) + 1)
    assert np.allclose(r["npv_chf"], -r["capex_chf"] + cash * disc.sum())
    margin_per_occ = (r["revenue_chf_y"] - r["energy_cost_chf_y"]) / occ
    assert np.allclose(r["break_even_occupancy"], (r["opex_chf_y"] + r["annuity_chf_y"]) / margin_per_occ)
    paying = cash > 0
    assert np.allclose(r["payback_years"][paying], r["capex_chf"][paying] / cash[paying])
    assert np.isclose(break_even_occupancy("dc_150", occupancy_growth=0.0, ramp_up_scale=0.0),
                      r["break_even_occupancy"][0])


def test_growth_raises_npv_lowers_break_even_and_npv_is_zero_there():
    flat = evaluate(0.1, "ac_22", occupancy_growth=0.0)
    grow = evaluate(0.1, "ac_22", occupancy_growth=0.06)
    assert grow["npv_chf"] > flat["npv_chf"] and grow["break_even_occupancy"] < flat["break_even_occupancy"]
    assert grow["kwh_per_day"] == flat["kwh_per_day"]          # first-year values stay the same
    be = break_even_occupancy("ac_22", occupancy_growth=0.06)
    assert abs(evaluate(be, "ac_22", occupancy_growth=0.06)["npv_chf"]) < 1.0


def test_occupancy_never_grows_above_the_ceiling():
    from scripts.business_case import MAX_OCCUPANCY
    capped = evaluate(0.3, "dc_150", occupancy_growth=0.5)
    at_ceiling = evaluate(MAX_OCCUPANCY, "dc_150", occupancy_growth=0.0)
    assert capped["npv_chf"] < at_ceiling["npv_chf"]
    high_start = evaluate(0.8, "dc_150", occupancy_growth=0.0)  # a start value above it is kept
    assert high_start["kwh_per_day"] > at_ceiling["kwh_per_day"]


def test_nidau_energy_and_loss_with_measured_occupancy():
    # Nidau 2 x 150 kW: 4.0 % occupancy per point in 2024 (SFOE archive), 39,551 kWh = 108 kWh/day
    r = evaluate(0.040, "dc_150")
    assert abs(2 * r["kwh_per_day"] - 108.0) / 108.0 < 0.15
    # at its own price (CHF 0.45) and with the grant (CHF 20,000 for 2 points) it does not pay off
    own = evaluate(0.040, "dc_150", selling_price_chf_kwh=0.45, grant_chf=10000.0)
    assert own["npv_chf"] < 0 and own["payback_years"] > 10


def test_capex_is_at_swiss_level_and_dc350_power_is_calibrated():
    assert np.isclose(float(DEFAULTS["dc_150"]["capex_chf"]), 197766 / 1.081 / 2, rtol=0.001)   # Nidau, net
    energy_per_occupied_hour = float(DEFAULTS["dc_350"]["avg_kw"]) * float(DEFAULTS["dc_350"]["charging_share"])
    assert 63.0 <= energy_per_occupied_hour <= 77.0


def test_capex_and_opex_lie_in_the_swiss_ranges():
    # docs/business_case.md: Swiss sources per point (CHF excl. VAT) and the Lanz et al. 2022 rule for opex
    capex = {"ac_22": (7500, 25000), "dc_50": (15000, 55000), "dc_150": (75000, 107000)}
    opex = {"ac_22": (250, 400), "dc_50": (470, 870), "dc_150": (870, 1770), "dc_350": (2170, 3170)}
    for charger, (low, high) in capex.items():
        assert low <= float(DEFAULTS[charger]["capex_chf"]) <= high, charger
    for charger, (low, high) in opex.items():
        assert low <= float(DEFAULTS[charger]["opex_chf_y"]) <= high, charger
    yearly = [float(DEFAULTS[c]["opex_chf_y"]) for c in CHARGERS]
    assert yearly == sorted(yearly)   # more power, more expensive hardware, more maintenance


def test_elcom_category_per_charger():
    import business_case

    categories = business_case.ELCOM_CATEGORY
    assert set(categories) == set(CHARGERS)
    assert set(categories.values()) <= {f"C{n}" for n in range(1, 8)}
    # the download only fetches C2-C5
    assert set(categories.values()) <= {"C2", "C3", "C4", "C5"}


def test_evaluate_with_one_tariff_per_cell():
    occupancy = np.array([0.10, 0.10])
    result = evaluate(occupancy, "dc_150", energy_price_chf_kwh=np.array([0.20, 0.30]))
    assert result["npv_chf"][0] > result["npv_chf"][1]
    assert result["break_even_occupancy"][0] < result["break_even_occupancy"][1]


def test_ramp_up_defaults_follow_the_measurement():
    # scripts/ramp_up.py: year 1 and 2 relative to the network, AC 0.64 / 0.87, DC 0.79 / 0.97
    for charger in CHARGERS:
        y1, y2 = float(DEFAULTS[charger]["ramp_up_year1"]), float(DEFAULTS[charger]["ramp_up_year2"])
        assert 0.5 < y1 < y2 <= 1.0, charger
        assert float(DEFAULTS[charger]["ramp_up_scale"]) == 1.0
        assert "ramp_up.py" in DEFAULTS[charger]["ramp_up_year1"]["source"]
    assert float(DEFAULTS["ac_22"]["ramp_up_year1"]) < float(DEFAULTS["dc_150"]["ramp_up_year1"])


def test_ramp_up_lowers_npv_raises_break_even_and_npv_is_zero_there():
    none = evaluate(0.08, "dc_150", ramp_up_scale=0.0)
    measured = evaluate(0.08, "dc_150")
    slow = evaluate(0.08, "dc_150", ramp_up_scale=2.0)
    assert slow["npv_chf"] < measured["npv_chf"] < none["npv_chf"]
    assert none["break_even_occupancy"] < measured["break_even_occupancy"] < slow["break_even_occupancy"]
    assert none["payback_years"] <= measured["payback_years"]
    # values at the predicted level do not change
    assert measured["kwh_per_day"] == none["kwh_per_day"] and measured["profit_chf_y"] == none["profit_chf_y"]
    be = break_even_occupancy("dc_150")
    assert np.isclose(be, measured["break_even_occupancy"])
    assert abs(evaluate(be, "dc_150")["npv_chf"]) < 1.0


def test_ramp_up_path_without_growth_or_discount():
    # years 1 and 2 at 50 % and 80 % of the level, then 100 %: NPV = margin x (0.5 + 0.8 + 8) x occ - capex - 10 x opex
    kw = dict(occupancy_growth=0.0, discount_rate=0.0, lifetime_years=10.0, ramp_up_year1=0.5, ramp_up_year2=0.8,
              vat_rate=0.0, payment_fee_share=0.0, selling_price_chf_kwh=0.5, avg_kw=10.0, charging_share=1.0,
              capex_chf=10000.0, opex_chf_y=100.0)
    r = evaluate(0.1, "ac_22", 0.2, **kw)
    margin_per_occ = 365 * 24 * 10.0 * (0.5 - 0.2)
    assert np.isclose(r["npv_chf"], margin_per_occ * 0.1 * 9.3 - 10000.0 - 1000.0)
    half = evaluate(0.1, "ac_22", 0.2, **{**kw, "ramp_up_scale": 0.5})   # half the shortfall: 0.75, 0.9
    assert np.isclose(half["npv_chf"], margin_per_occ * 0.1 * 9.65 - 11000.0)
    with pytest.raises(ValueError):
        evaluate(0.1, "ac_22", ramp_up_year1=1.2)
    with pytest.raises(ValueError):
        evaluate(0.1, "ac_22", ramp_up_scale=-0.1)


# ------------------------------------------------------------------ crash test

def test_vectorised_npv_equals_evaluate():
    rng = np.random.default_rng(1)
    for charger in CHARGERS:
        for _ in range(30):
            occ = rng.uniform(0, 0.5)
            over = {"selling_price_chf_kwh": rng.uniform(0.3, 0.9), "capex_chf": rng.uniform(1e3, 3e5),
                    "opex_chf_y": rng.uniform(0, 3000), "charging_share": rng.uniform(0.2, 1),
                    "occupancy_growth": rng.uniform(-0.1, 0.3), "ramp_up_scale": rng.uniform(0, 2),
                    "grant_chf": rng.uniform(0, 5e4), "lifetime_years": float(rng.integers(1, 20)),
                    "discount_rate": rng.uniform(0, 0.1)}
            price = rng.uniform(0.1, 0.4)
            p = business_case._params(charger, price, over)
            got = float(business_case._npv_draws(occ, p, business_case._gross_capex(p, over)))
            assert got == pytest.approx(evaluate(occ, charger, price, **over)["npv_chf"], rel=1e-9, abs=1e-6)


def test_ranges_contain_the_values_in_use():
    for charger in CHARGERS:
        assert list(RANGES[charger]) == CRASH_PARAMS
        for name, r in RANGES[charger].items():
            value = float(DEFAULTS[charger][name])
            low, high = r.around(value)
            assert low <= value <= high and low < high, (charger, name)
            assert r.source
    # documented Swiss ranges (docs/business_case.md)
    assert RANGES["dc_150"]["capex_chf"].around(91_470) == pytest.approx((75_000, 107_000))
    assert RANGES["ac_22"]["selling_price_chf_kwh"].around(0.53) == pytest.approx((0.40, 0.61))
    assert RANGES["dc_50"]["occupancy_growth"].around(0.06) == pytest.approx((0.0, 0.12))


def test_tipping_points_are_where_the_npv_changes_sign():
    for charger, occ in (("ac_22", 0.20), ("dc_150", 0.07), ("dc_350", 0.05)):
        tp = tipping_points(occ, charger, 0.24, occupancy_range=(occ / 2, occ * 1.5)).set_index("parameter")
        assert list(tp.index) == ["occupancy", *CRASH_PARAMS]
        assert tp.loc["occupancy", "tipping_value"] == pytest.approx(break_even_occupancy(charger, 0.24))
        base = evaluate(occ, charger, 0.24)["npv_chf"]
        for name in CRASH_PARAMS:
            t = tp.loc[name, "tipping_value"]
            if np.isnan(t):
                continue
            npv = (evaluate(occ, charger, t)["npv_chf"] if name == "energy_price_chf_kwh"
                   else evaluate(occ, charger, 0.24, **{name: t})["npv_chf"])
            assert abs(npv) < 1.0, (charger, name, npv)
        expected = {"at_risk", "robust"} if base >= 0 else {"reachable", "out_of_reach"}
        assert set(tp["status"]) <= expected


def test_tipping_status_follows_the_range():
    # DC 150 kW at 7 %: NPV about +6,000; a 10 % lower price (0.60) is inside the OCPI range and tips it
    tp = tipping_points(0.07, "dc_150", 0.24).set_index("parameter")
    assert evaluate(0.07, "dc_150", 0.24)["npv_chf"] > 0
    assert 0.60 <= tp.loc["selling_price_chf_kwh", "tipping_value"] <= 0.67
    assert tp.loc["selling_price_chf_kwh", "status"] == "at_risk"
    assert tp.loc["opex_chf_y", "status"] == "robust"          # tips only above 1,770
    assert tp.loc["occupancy", "status"] is None                # no band given
    # a hopeless site: nothing inside the ranges helps
    bad = tipping_points(0.01, "dc_150", 0.24, occupancy_range=(0.005, 0.02)).set_index("parameter")
    assert set(bad["status"]) == {"out_of_reach"}


def test_crash_test_without_spread_is_the_npv_rule(monkeypatch):
    flat = {ch: {name: Range(0.0, 0.0, "shift", "test") for name in CRASH_PARAMS} for ch in CHARGERS}
    monkeypatch.setattr(business_case, "RANGES", flat)
    for occ in (0.03, 0.10):
        npv = evaluate(occ, "dc_150", 0.24)["npv_chf"]
        r = crash_test(occ, "dc_150", 0.24, n_draws=50)
        assert r["chance"] == (1.0 if npv > 0 else 0.0)
        assert r["npv_p10"] == pytest.approx(npv) and r["npv_p90"] == pytest.approx(npv)
        assert r["model_error"] is False
    # model error only: the chance is the share of ratios that reach break-even (as in the app)
    ratios = np.linspace(0.05, 2.5, 200)
    be = break_even_occupancy("dc_150", 0.24)
    r = crash_test(0.07, "dc_150", 0.24, occupancy_ratios=ratios, n_draws=40_000)
    assert r["model_error"] is True
    assert r["chance"] == pytest.approx(np.mean(ratios >= be / 0.07), abs=0.01)


def test_crash_test_is_reproducible_and_uncertainty_lowers_a_marginal_site():
    a = crash_test(0.07, "dc_150", 0.24, seed=3)
    assert a == crash_test(0.07, "dc_150", 0.24, seed=3)
    assert a["n_draws"] == business_case.CRASH_DRAWS
    assert a["npv_p10"] < evaluate(0.07, "dc_150", 0.24)["npv_chf"] < a["npv_p90"]
    assert 0.3 < a["chance"] < 0.9
    ratios = np.random.default_rng(0).lognormal(-0.25, 0.8, 5000)
    b = crash_test(0.07, "dc_150", 0.24, occupancy_ratios=ratios)
    assert b["npv_p90"] - b["npv_p10"] > a["npv_p90"] - a["npv_p10"]
    with pytest.raises(ValueError):
        crash_test([0.1, 0.2], "dc_150")
