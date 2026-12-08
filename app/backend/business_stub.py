"""
Placeholder for scripts/business_case.py (delivered later by the team).

Same interface as the real module, simple formulas:
    CHARGERS, DEFAULTS
    evaluate(occupancy, charger, energy_price_chf_kwh=None, **overrides) -> dict of arrays/floats
    break_even_occupancy(charger, energy_price_chf_kwh=None, **overrides) -> float

All functions are vectorised: `occupancy` may be a float or a numpy array.
Cost figures are rough placeholders (Agora 2021 per point incl. installation, Nidau 2024 as a check)
and must not be quoted as results.
"""
from __future__ import annotations

import numpy as np

IS_STUB = True

# Per charger type: rated power, share of rated power a car actually draws on average,
# investment per point incl. installation and grid connection, operating cost per year,
# price premium on top of the base selling price (fast charging costs more).
CHARGERS: dict[str, dict] = {
    "ac_22": {"label": "AC 22 kW", "power_kw": 22.0, "power_factor": 0.50,
              "capex_chf": 9_000.0, "opex_chf_y": 400.0, "price_premium_chf_kwh": 0.00},
    "dc_50": {"label": "DC 50 kW", "power_kw": 50.0, "power_factor": 0.75,
              "capex_chf": 45_000.0, "opex_chf_y": 1_500.0, "price_premium_chf_kwh": 0.10},
    "dc_150": {"label": "DC 150 kW", "power_kw": 150.0, "power_factor": 0.55,
               "capex_chf": 110_000.0, "opex_chf_y": 3_000.0, "price_premium_chf_kwh": 0.15},
    "dc_350": {"label": "DC 350 kW", "power_kw": 350.0, "power_factor": 0.35,
               "capex_chf": 220_000.0, "opex_chf_y": 5_000.0, "price_premium_chf_kwh": 0.20},
}

DEFAULTS: dict[str, float] = {
    "sale_price_chf_kwh": 0.50,     # base selling price (AC); DC adds the premium above
    "energy_price_chf_kwh": 0.25,   # purchase price of electricity incl. grid fees
    "capex_factor": 1.0,            # multiplies the investment of every charger type
    "charging_share": 0.70,         # share of occupied time a car actually draws power
    "interest_rate": 0.05,          # discount rate for annuity and NPV
    "lifetime_years": 10.0,         # depreciation period
}

HOURS_PER_YEAR = 24 * 365


def _params(charger: str, energy_price_chf_kwh=None, **overrides) -> dict:
    if charger not in CHARGERS:
        raise ValueError(f"unknown charger {charger!r}; expected one of {list(CHARGERS)}")
    unknown = set(overrides) - set(DEFAULTS) - set(CHARGERS[charger])
    if unknown:
        raise ValueError(f"unknown parameter(s): {sorted(unknown)}")
    p = {**DEFAULTS, **CHARGERS[charger]}
    p.update({k: v for k, v in overrides.items() if v is not None})
    if energy_price_chf_kwh is not None:
        p["energy_price_chf_kwh"] = energy_price_chf_kwh
    return p


def _annuity_factor(r, n):
    r = np.asarray(r, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        af = np.where(r > 0, (1 - (1 + r) ** -n) / np.where(r > 0, r, 1), n)
    return af  # present value of 1 CHF per year over n years


def evaluate(occupancy, charger: str, energy_price_chf_kwh=None, **overrides) -> dict:
    p = _params(charger, energy_price_chf_kwh, **overrides)
    occ = np.clip(np.asarray(occupancy, dtype=float), 0.0, 1.0)
    price = p["sale_price_chf_kwh"] + p["price_premium_chf_kwh"]
    kwh_per_day = occ * 24 * p["charging_share"] * p["power_kw"] * p["power_factor"]
    revenue = kwh_per_day * 365 * price
    energy_cost = kwh_per_day * 365 * p["energy_price_chf_kwh"]
    opex = np.full_like(occ, p["opex_chf_y"], dtype=float)
    capex = p["capex_chf"] * p["capex_factor"]
    af = _annuity_factor(p["interest_rate"], p["lifetime_years"])
    annuity = capex / af
    cash = revenue - energy_cost - opex
    profit = cash - annuity
    with np.errstate(divide="ignore", invalid="ignore"):
        payback = np.where(cash > 0, capex / np.where(cash > 0, cash, 1), np.inf)
    npv = cash * af - capex
    be = break_even_occupancy(charger, energy_price_chf_kwh, **overrides)
    return {
        "kwh_per_day": kwh_per_day,
        "revenue_chf_y": revenue,
        "energy_cost_chf_y": energy_cost,
        "opex_chf_y": opex,
        "capex_chf": np.full_like(occ, capex, dtype=float),
        "annuity_chf_y": np.full_like(occ, annuity, dtype=float),
        "profit_chf_y": profit,
        "payback_years": payback,
        "npv_chf": npv,
        "break_even_occupancy": np.full_like(occ, be, dtype=float),
    }


def break_even_occupancy(charger: str, energy_price_chf_kwh=None, **overrides) -> float:
    """Occupancy at which NPV = 0 (inf if the margin per kWh is not positive)."""
    p = _params(charger, energy_price_chf_kwh, **overrides)
    margin = p["sale_price_chf_kwh"] + p["price_premium_chf_kwh"] - p["energy_price_chf_kwh"]
    kwh_at_full = HOURS_PER_YEAR * p["charging_share"] * p["power_kw"] * p["power_factor"]
    af = float(_annuity_factor(p["interest_rate"], p["lifetime_years"]))
    fixed = p["opex_chf_y"] + p["capex_chf"] * p["capex_factor"] / af
    if margin <= 0 or kwh_at_full <= 0:
        return float("inf")
    return float(fixed / (kwh_at_full * margin))
