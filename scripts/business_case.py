"""Business-case calculations for public EV charging points.

This module has no file or network side effects at import time.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any, Mapping

import numpy as np
import pandas as pd


CHARGERS = ["ac_22", "dc_50", "dc_150", "dc_350"]


class SourceValue(float):
    """Numeric default carrying source and date metadata."""

    def __new__(cls, value: float, source: str, since: str) -> "SourceValue":
        obj = super().__new__(cls, value)
        obj.source = source
        obj.date = since
        return obj

    def __getitem__(self, key: str) -> Any:
        return {"value": float(self), "source": self.source, "date": self.date}[key]

    def metadata(self) -> dict[str, str | float]:
        return {"value": float(self), "source": self.source, "date": self.date}


def _v(value: float, source: str, date_str: str = "2026-11-18") -> SourceValue:
    return SourceValue(value, source, date_str)


_AGORA_2021 = "Agora Verkehrswende, Ladeinfrastruktur_Tab-1 (2021), per charging point"
_CHARGING_SHARE = ("Assumption: share of occupied time that is spent charging; range 0.5-0.9, lower for AC "
                   "(Swiss status data do not separate plugged in from charging); docs/business_case.md")
_OCPI_PRICE = ("Median energy price incl. 8.1 % VAT of the public OCPI tariffs of Swiss operators in the SFOE "
               "status archive (github.com/ebp-group/225469-BFE-Ladeinfrastruktur-Data, data/ocpi/tariffs.json, "
               "Nov 2026; 4,211 EVSEs of 8 operators): AC 0.53 (10-90 %: 0.40-0.61), DC <150 kW 0.60 (0.50-0.69), "
               "DC >=150 kW 0.67 (0.60-0.75); time and parking fees not included")
_ELCOM = ("Uniform electricity price excl. VAT, used when no municipal tariff is passed (app option "
          "'Uniform'); the app passes the ElCom tariff of the municipality by default, see ELCOM_CATEGORY")
_SWISS_CAPEX = ("Agora Verkehrswende 2021 (per charging point incl. grid connection) x 0.94 CHF/EUR x 1.216 Swiss "
                "cost level; factor from Nidau 2 x 150 kW: CHF 197,766 incl. VAT = CHF 91,474 net per point vs "
                "CHF 75,200 (Agora); one station, range 1.0-1.5 (docs/business_case.md)")
_AC_CAPEX = ("Swiss public AC points, CHF excl. VAT per point incl. grid connection and civil works: "
             "BFE/EnergieSchweiz LadenPunkt 2024 typical values 7,500-15,000 (2 x 22 kW station 15,000-30,000); "
             "BFE/EnergieSchweiz 2025 example network of 85 AC points 12,600; Basel and St. Gallen pilots on public "
             "ground 15,000-20,000 (INFRAS for Winterthur 2023); Wangen an der Aare 2023 24,800; range 7,500-25,000 "
             "(docs/business_case.md)")
_DC50_CAPEX = (_SWISS_CAPEX + "; Swiss range 15,000-55,000 per point (BFE/EnergieSchweiz 2024: 2 x 50 kW "
               "30,000-60,000 without grid contribution; Wangen an der Aare 2023: 75 kW station 109,805)")
_DC150_CAPEX = (_SWISS_CAPEX + "; confirmed by Basel IWB 150 kW station CHF 107,000 per point (INFRAS for "
                "Winterthur 2023) and BFE/EnergieSchweiz 2024: 40,000-50,000 per point plus grid connection")
_DC350_CAPEX = (_SWISS_CAPEX + "; no Swiss source, least certain capex; Fastned 2025/26 invests about EUR 892,000 "
                "per new site incl. grid and canopy, which suggests a lower value per point")
_OPEX = ("Lanz et al. 2022 (Nature Communications 13:5277): operation and maintenance of public charging 4 % of the "
         "hardware cost per year + EUR 180 (about CHF 170) for billing and backend; hardware per point ")


def _opex_source(hardware: str, result: str, extra: str = "") -> str:
    return f"{_OPEX}{hardware} gives {result}{extra}"
_DC350_KW = ("Calibrated energy per occupied hour: Nidau 2024 (39,551 kWh at 4.0 % occupancy, SFOE archive) gives "
             "56-62 kWh at 150 kW; sessions at >=300 kW last 31 vs 39 min (wattradar KW41-45), so x1.25 = "
             "70-77 kWh, i.e. avg_kw about 100 at charging_share 0.7; range 90-110 (issue #7)")
_GROWTH = ("Yearly occupancy growth of the average Swiss public charging point 2022-2026, seasonally adjusted "
           "(scripts/occupancy_growth.py): +6 % (AC +5 %, DC +11 %); the same points grow +15-25 % but that "
           "includes ramp-up and no new competition; crash-test range 0-12 % (RANGES)")
_RAMP = ("Ramp-up of new sites, occupancy relative to the network in the same month, years 1 and 2 after the "
         "opening (scripts/ramp_up.py, SFOE archive 2022-2026, {n} new sites): {kind} {y1:.2f} (10-90 %: {r1}) "
         "and {y2:.2f} ({r2}); from year 3 on about 1.0. The same units one year later confirm year 1 / year 2")
_RAMP_AC = _RAMP.format(n="2,458", kind="AC", y1=0.64, r1="0.59-0.69", y2=0.87, r2="0.79-0.95")
_RAMP_DC = _RAMP.format(n="599", kind="DC (all DC points)", y1=0.79, r1="0.74-0.84", y2=0.97, r2="0.91-1.03")
_RAMP_SCALE = ("Strength of the ramp-up: 1 = measured (scripts/ramp_up.py), 0 = a new site is as full as an "
               "established one from the start, 2 = twice the measured shortfall")

# Occupancy never grows above this share of the time (queues, idle time); the start value is never cut.
MAX_OCCUPANCY = 0.6
# Years looked at for the payback period (it may exceed the lifetime).
PAYBACK_HORIZON_YEARS = 50

# ElCom tariff category per charger type for municipal electricity prices (total price excl. VAT,
# LINDAS dataset electricityprice, data/business/energy_price_municipality.csv). Chosen by the power of
# the connection: C2 up to 15 kW, C3 up to 50 kW, C4 up to 150 kW at low voltage. DC 350 kW also uses
# C4: the medium-voltage category C5 is published for only 57 % of the municipalities.
ELCOM_CATEGORY = {"ac_22": "C2", "dc_50": "C3", "dc_150": "C4", "dc_350": "C4"}


# All parameter values in DEFAULTS are numeric SourceValue objects and expose
# {"value", "source", "date"} via item access.
DEFAULTS: dict[str, dict[str, SourceValue]] = {
    "ac_22": {
        "avg_kw": _v(7.4, "Average-load assumption from charging curve; project reference"),
        "charging_share": _v(0.50, _CHARGING_SHARE),
        "capex_eur": _v(4500.0, _AGORA_2021, "2021"),
        "eur_chf": _v(0.94, "Working EUR/CHF conversion rate", "2026-11-18"),
        "capex_chf": _v(12000.0, _AC_CAPEX, "2026-12-01"),
        "opex_chf_y": _v(300.0, _opex_source(
            "2,000-3,500 (BFE/EnergieSchweiz 2024)", "250-310",
            "; INFRAS for Winterthur 2023: 400-800 per 2-point station; NPM 2020 (Agora): EUR 250"), "2026-12-01"),
        "selling_price_chf_kwh": _v(0.53, _OCPI_PRICE, "2026-11-25"),
        "payment_fee_share": _v(0.03, "Project working assumption for payment/roaming fees"),
        "vat_rate": _v(0.081, "Swiss VAT rate", "2024-01-01"),
        "energy_price_chf_kwh": _v(0.22, _ELCOM),
        "grant_chf": _v(0.0, "No grant unless supplied"),
        "lifetime_years": _v(10.0, "Project default"),
        "discount_rate": _v(0.06, "Project default"),
        "occupancy_growth": _v(0.06, _GROWTH, "2026-12-01"),
        "ramp_up_year1": _v(0.64, _RAMP_AC, "2026-12-02"),
        "ramp_up_year2": _v(0.87, _RAMP_AC, "2026-12-02"),
        "ramp_up_scale": _v(1.0, _RAMP_SCALE, "2026-12-02"),
    },
    "dc_50": {
        "avg_kw": _v(35.0, "Average-load assumption from charging curve; project reference"),
        "charging_share": _v(0.70, _CHARGING_SHARE),
        "capex_eur": _v(40000.0, _AGORA_2021, "2021"),
        "eur_chf": _v(0.94, "Working EUR/CHF conversion rate", "2026-11-18"),
        "capex_chf": _v(45740.0, _DC50_CAPEX, "2026-12-01"),
        "opex_chf_y": _v(700.0, _opex_source("7,500-17,500 (BFE/EnergieSchweiz 2024)", "470-870"), "2026-12-01"),
        "selling_price_chf_kwh": _v(0.60, _OCPI_PRICE, "2026-11-25"),
        "payment_fee_share": _v(0.03, "Project working assumption for payment/roaming fees"),
        "vat_rate": _v(0.081, "Swiss VAT rate", "2024-01-01"),
        "energy_price_chf_kwh": _v(0.22, _ELCOM),
        "grant_chf": _v(0.0, "No grant unless supplied"),
        "lifetime_years": _v(10.0, "Project default"),
        "discount_rate": _v(0.06, "Project default"),
        "occupancy_growth": _v(0.06, _GROWTH, "2026-12-01"),
        "ramp_up_year1": _v(0.79, _RAMP_DC, "2026-12-02"),
        "ramp_up_year2": _v(0.97, _RAMP_DC, "2026-12-02"),
        "ramp_up_scale": _v(1.0, _RAMP_SCALE, "2026-12-02"),
    },
    "dc_150": {
        "avg_kw": _v(75.0, "Average-load assumption from charging curve; project reference"),
        "charging_share": _v(0.70, _CHARGING_SHARE),
        "capex_eur": _v(80000.0, _AGORA_2021, "2021"),
        "eur_chf": _v(0.94, "Working EUR/CHF conversion rate", "2026-11-18"),
        "capex_chf": _v(91470.0, _DC150_CAPEX, "2026-12-01"),
        "opex_chf_y": _v(1300.0, _opex_source("17,500-40,000 (BFE/EnergieSchweiz 2024)", "870-1,770"), "2026-12-01"),
        "selling_price_chf_kwh": _v(0.67, _OCPI_PRICE, "2026-11-25"),
        "payment_fee_share": _v(0.03, "Project working assumption for payment/roaming fees"),
        "vat_rate": _v(0.081, "Swiss VAT rate", "2024-01-01"),
        "energy_price_chf_kwh": _v(0.22, _ELCOM),
        "grant_chf": _v(0.0, "No grant unless supplied"),
        "lifetime_years": _v(10.0, "Project default"),
        "discount_rate": _v(0.06, "Project default"),
        "occupancy_growth": _v(0.06, _GROWTH, "2026-12-01"),
        "ramp_up_year1": _v(0.79, _RAMP_DC, "2026-12-02"),
        "ramp_up_year2": _v(0.97, _RAMP_DC, "2026-12-02"),
        "ramp_up_scale": _v(1.0, _RAMP_SCALE, "2026-12-02"),
    },
    "dc_350": {
        "avg_kw": _v(100.0, _DC350_KW, "2026-12-01"),
        "charging_share": _v(0.70, _CHARGING_SHARE),
        "capex_eur": _v(190000.0, _AGORA_2021, "2021"),
        "eur_chf": _v(0.94, "Working EUR/CHF conversion rate", "2026-11-18"),
        "capex_chf": _v(217250.0, _DC350_CAPEX, "2026-12-01"),
        "opex_chf_y": _v(2500.0, _opex_source("about 50,000-75,000 (assumption)", "2,170-3,170"), "2026-12-01"),
        "selling_price_chf_kwh": _v(0.67, _OCPI_PRICE, "2026-11-25"),
        "payment_fee_share": _v(0.03, "Project working assumption for payment/roaming fees"),
        "vat_rate": _v(0.081, "Swiss VAT rate", "2024-01-01"),
        "energy_price_chf_kwh": _v(0.22, _ELCOM),
        "grant_chf": _v(0.0, "No grant unless supplied"),
        "lifetime_years": _v(10.0, "Project default"),
        "discount_rate": _v(0.06, "Project default"),
        "occupancy_growth": _v(0.06, _GROWTH, "2026-12-01"),
        "ramp_up_year1": _v(0.79, _RAMP_DC, "2026-12-02"),
        "ramp_up_year2": _v(0.97, _RAMP_DC, "2026-12-02"),
        "ramp_up_scale": _v(1.0, _RAMP_SCALE, "2026-12-02"),
    },
}


def _number(value: Any) -> float:
    return float(value)


def _validate_charger(charger: str) -> None:
    if charger not in CHARGERS:
        raise ValueError(f"charger must be one of {CHARGERS}")


def _params(charger: str, energy_price_chf_kwh: float | None, overrides: Mapping[str, Any]) -> dict[str, float]:
    _validate_charger(charger)
    result = {name: _number(value) for name, value in DEFAULTS[charger].items()}
    for name, value in overrides.items():
        if name not in result:
            raise KeyError(f"Unknown business-case parameter: {name}")
        result[name] = _number(value)
    if energy_price_chf_kwh is not None:
        result["energy_price_chf_kwh"] = _number(energy_price_chf_kwh)

    if not 0.0 <= result["charging_share"] <= 1.0:
        raise ValueError("charging_share must be between 0 and 1")
    if not 0.0 <= result["payment_fee_share"] <= 1.0:
        raise ValueError("payment_fee_share must be between 0 and 1")
    if result["lifetime_years"] <= 0:
        raise ValueError("lifetime_years must be positive")
    if result["discount_rate"] <= -1:
        raise ValueError("discount_rate must be greater than -1")
    if result["energy_price_chf_kwh"] < 0:
        raise ValueError("energy_price_chf_kwh must be non-negative")
    if result["occupancy_growth"] <= -1:
        raise ValueError("occupancy_growth must be greater than -1")
    for name in ("ramp_up_year1", "ramp_up_year2"):
        if not 0.0 <= result[name] <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1")
    if result["ramp_up_scale"] < 0:
        raise ValueError("ramp_up_scale must be non-negative")
    return result


def _gross_capex(p: Mapping[str, float], overrides: Mapping[str, Any]) -> float:
    """Investment per point before the grant: capex_chf, or the Agora reference if only it was overridden."""
    if "capex_chf" not in overrides and ("capex_eur" in overrides or "eur_chf" in overrides):
        return p["capex_eur"] * p["eur_chf"]
    return p["capex_chf"]


def _ramp_factors(p: Mapping[str, float], n_years: int) -> np.ndarray:
    """Occupancy of a new site relative to the predicted level in the years t = 1 .. n_years: the measured
    years 1 and 2 (shortfall times ramp_up_scale, never below 0), then 1."""
    ramp = np.ones(n_years)
    for t, name in enumerate(("ramp_up_year1", "ramp_up_year2")[:n_years]):
        ramp[t] = max(1.0 - p["ramp_up_scale"] * (1.0 - p[name]), 0.0)
    return ramp


def _growth_factors(p: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Occupancy factor ramp(t) * (1 + g)^(t-1) and discount factor (1 + r)^-t for the years t = 1 .. lifetime."""
    years = np.arange(1, int(round(p["lifetime_years"])) + 1, dtype=float)
    occupancy = _ramp_factors(p, len(years)) * (1.0 + p["occupancy_growth"]) ** (years - 1.0)
    return occupancy, (1.0 + p["discount_rate"]) ** -years


def _occupancy_path(occ: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """Occupancy per year (last axis): start value times the growth factor, at most MAX_OCCUPANCY
    (a start value above it is kept)."""
    ceiling = np.maximum(occ, MAX_OCCUPANCY)[..., None]
    return np.minimum(np.multiply.outer(occ, factors), ceiling)


def _occupancy_array(occupancy: Real | np.ndarray | pd.Series | list) -> np.ndarray:
    arr = np.asarray(occupancy, dtype=float)
    if np.any(~np.isfinite(arr)):
        raise ValueError("occupancy must contain only finite values")
    if np.any((arr < 0) | (arr > 1)):
        raise ValueError("occupancy must be between 0 and 1")
    return arr


def evaluate(
    occupancy: Real | np.ndarray | pd.Series | list,
    charger: str,
    energy_price_chf_kwh: float | np.ndarray | pd.Series | list | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """
    Evaluate one charger or arrays of cells, optionally with one tariff per cell. ``occupancy`` is the level
    of an established site, as the model predicts it. A new site starts lower (ramp-up: ramp_up_year1 and
    ramp_up_year2 of that level, scaled by ramp_up_scale), and the level grows by ``occupancy_growth`` per
    year (at most MAX_OCCUPANCY). kwh_per_day, revenue, energy cost and profit are values at ``occupancy``
    (no ramp-up, no growth); npv, payback and break-even use the yearly path with ramp-up and growth.
    """
    occ = _occupancy_array(occupancy)
    p = _params(charger, None, overrides)
    energy_prices = np.asarray(
        p["energy_price_chf_kwh"] if energy_price_chf_kwh is None else energy_price_chf_kwh,
        dtype=float,
    )
    if np.any(~np.isfinite(energy_prices)) or np.any(energy_prices < 0):
        raise ValueError("energy_price_chf_kwh must contain finite, non-negative values")
    try:
        occ, energy_prices = np.broadcast_arrays(occ, energy_prices)
    except ValueError as exc:
        raise ValueError("occupancy and energy_price_chf_kwh must be broadcast-compatible") from exc

    charged_hours = occ * 24.0 * p["charging_share"]
    kwh_per_day = charged_hours * p["avg_kw"]
    kwh_per_year = kwh_per_day * 365.0

    net_selling_price = p["selling_price_chf_kwh"] / (1.0 + p["vat_rate"])
    revenue = kwh_per_year * net_selling_price * (1.0 - p["payment_fee_share"])
    energy_cost = kwh_per_year * energy_prices
    opex = np.full_like(kwh_per_year, p["opex_chf_y"], dtype=float)
    capex = max(_gross_capex(p, overrides) - p["grant_chf"], 0.0)

    r = p["discount_rate"]
    n = p["lifetime_years"]
    annuity = capex * r * (1.0 + r) ** n / ((1.0 + r) ** n - 1.0) if r != 0 else capex / n

    operating_cash_flow = revenue - energy_cost - opex
    profit = operating_cash_flow - annuity

    selling_margin = net_selling_price * (1.0 - p["payment_fee_share"]) - energy_prices
    annual_kwh_per_full_occupancy = 365.0 * 24.0 * p["charging_share"] * p["avg_kw"]
    margin_per_occupancy = annual_kwh_per_full_occupancy * selling_margin   # CHF per year at occupancy 1

    # yearly cash flows with growing occupancy (last axis = year)
    growth, discount = _growth_factors(p)
    yearly_cash = _occupancy_path(occ, growth) * margin_per_occupancy[..., None] - p["opex_chf_y"]
    npv = -capex + np.sum(yearly_cash * discount, axis=-1)

    # payback: first year in which the cumulative (undiscounted) cash flow covers the investment
    long_growth = (_ramp_factors(p, PAYBACK_HORIZON_YEARS)
                   * (1.0 + p["occupancy_growth"]) ** np.arange(PAYBACK_HORIZON_YEARS, dtype=float))
    long_cash = _occupancy_path(occ, long_growth) * margin_per_occupancy[..., None] - p["opex_chf_y"]
    cumulative = np.cumsum(long_cash, axis=-1)
    reached = cumulative >= capex
    first = np.argmax(reached, axis=-1)
    before = np.where(first > 0, np.take_along_axis(cumulative, np.maximum(first - 1, 0)[..., None], -1)[..., 0], 0.0)
    cash_then = np.take_along_axis(long_cash, first[..., None], -1)[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        payback = np.where(reached.any(axis=-1) & (cash_then > 0), first + (capex - before) / cash_then, np.inf)

    # break-even: established level with NPV = 0 (analytic, ignoring the ceiling);
    # without ramp-up and growth this is (opex + annuity) / margin_per_occupancy
    need = capex + p["opex_chf_y"] * discount.sum()
    scale = margin_per_occupancy * float(np.sum(growth * discount))
    break_even = np.divide(need, scale, out=np.full(np.shape(occ), np.inf, dtype=float), where=scale > 0)

    scalar = occ.ndim == 0
    if scalar:
        return {
            "kwh_per_day": float(kwh_per_day),
            "revenue_chf_y": float(revenue),
            "energy_cost_chf_y": float(energy_cost),
            "opex_chf_y": float(opex),
            "capex_chf": float(capex),
            "annuity_chf_y": float(annuity),
            "profit_chf_y": float(profit),
            "payback_years": float(payback),
            "npv_chf": float(npv),
            "break_even_occupancy": float(break_even),
        }

    return {
        "kwh_per_day": kwh_per_day,
        "revenue_chf_y": revenue,
        "energy_cost_chf_y": energy_cost,
        "opex_chf_y": opex,
        "capex_chf": np.full_like(kwh_per_year, capex),
        "annuity_chf_y": np.full_like(kwh_per_year, annuity),
        "profit_chf_y": profit,
        "payback_years": payback,
        "npv_chf": npv,
        "break_even_occupancy": break_even,
    }


def break_even_occupancy(
    charger: str,
    energy_price_chf_kwh: float | None = None,
    **overrides: Any,
) -> float:
    """Analytical established level at which the NPV is zero (with ramp-up and growth, ignoring the ceiling)."""
    p = _params(charger, energy_price_chf_kwh, overrides)
    capex = max(_gross_capex(p, overrides) - p["grant_chf"], 0.0)
    net_selling = p["selling_price_chf_kwh"] / (1.0 + p["vat_rate"])
    margin = net_selling * (1.0 - p["payment_fee_share"]) - p["energy_price_chf_kwh"]
    annual_kwh_per_full_occupancy = 365.0 * 24.0 * p["charging_share"] * p["avg_kw"]
    growth, discount = _growth_factors(p)
    scale = annual_kwh_per_full_occupancy * margin * float(np.sum(growth * discount))
    if scale <= 0:
        return float("inf")
    return float((capex + p["opex_chf_y"] * discount.sum()) / scale)


def sensitivity(
    occupancy: Real | np.ndarray | pd.Series | list,
    charger: str,
    **overrides: Any,
) -> pd.DataFrame:
    """NPV effect of a +/-20% change for each sensitive business-case parameter."""
    occ = _occupancy_array(occupancy)
    if occ.size != 1:
        raise ValueError("sensitivity expects exactly one occupancy value")
    occ = float(occ.reshape(-1)[0])
    base_npv = float(evaluate(occ, charger, **overrides)["npv_chf"])

    # energy_price_chf_kwh is a named argument in evaluate and not also an override.
    energy_price = overrides.pop("energy_price_chf_kwh", None)
    p = _params(charger, energy_price, overrides)
    parameters = [
        "avg_kw", "charging_share", "capex_chf", "opex_chf_y",
        "selling_price_chf_kwh", "payment_fee_share", "energy_price_chf_kwh",
        "grant_chf", "lifetime_years", "discount_rate", "occupancy_growth", "ramp_up_scale",
    ]
    rows: list[dict[str, Any]] = []
    for name in parameters:
        low = p[name] * 0.8
        high = p[name] * 1.2
        if name == "energy_price_chf_kwh":
            low_result = evaluate(occ, charger, low, **overrides)
            high_result = evaluate(occ, charger, high, **overrides)
        else:
            low_result = evaluate(occ, charger, energy_price, **({**overrides, name: low}))
            high_result = evaluate(occ, charger, energy_price, **({**overrides, name: high}))
        low_npv = float(low_result["npv_chf"])
        high_npv = float(high_result["npv_chf"])
        rows.append({
            "parameter": name,
            "minus20_npv_chf": low_npv,
            "plus20_npv_chf": high_npv,
            "npv_change_minus20_chf": low_npv - base_npv,
            "npv_change_plus20_chf": high_npv - base_npv,
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ crash test
# How robust is a site when the assumptions change? Each uncertain assumption has a plausible range from its
# sources (RANGES). tipping_points() finds, one assumption at a time, the value at which the NPV changes sign;
# crash_test() varies all of them at once, together with the model error, and counts the scenarios in which
# the site breaks even (docs/business_case.md, «Crash-Test»).

_R_PRICE = "OCPI tariffs of Swiss operators, 10-90 % (see selling_price_chf_kwh)"
_R_ENERGY = ("ElCom 2026, tariffs of all municipalities in the category, 10-90 % relative to the median "
             "(C2 0.224-0.297, C3 0.214-0.285, C4 0.209-0.277 CHF/kWh), applied to the price of the cell")
_R_CAPEX = "Swiss sources per point (docs/business_case.md, Investition)"
_R_CAPEX_350 = ("No Swiss source: Agora x 0.94 x Swiss factor 1.0-1.5 gives up to 268,000; lower end 150,000 "
                "because Fastned suggests a lower value per point (assumption)")
_R_OPEX = "Lanz et al. 2022 rule (4 % of the hardware + EUR 180) over the BFE hardware range"
_R_OPEX_AC = "Winterthur 2023: 400-800 per station with 2 points; Lanz et al. 2022 rule: 250-310"
_R_SHARE = ("Project range 0.5-0.9 for the charging share (docs/business_case.md); for AC the same relative "
            "range around 0.5 (0.36-0.64)")
_R_GROWTH = "No growth (0 %) to +12 % per year (DC network +11 %), around the +6 % in use"
_R_RAMP = ("10-90 % band of the measured year-1 level (scripts/ramp_up.py): AC 0.59-0.69, DC 0.74-0.84, "
           "i.e. the measured shortfall times {lo:.2f}-{hi:.2f}")


@dataclass(frozen=True)
class Range:
    """Plausible range of an assumption around the value in use: kind "factor" multiplies the value by low
    and high, kind "shift" adds them. Relative, so that the range moves with an override (map controls)."""

    low: float
    high: float
    kind: str
    source: str

    def around(self, value: float) -> tuple[float, float]:
        if self.kind == "shift":
            return value + self.low, value + self.high
        return value * self.low, value * self.high


def _between(charger: str, name: str, low: float, high: float, source: str) -> Range:
    """A documented range in absolute values, kept as factors of the default."""
    default = float(DEFAULTS[charger][name])
    return Range(low / default, high / default, "factor", source)


def _ranges(charger: str) -> dict[str, Range]:
    capex = {"ac_22": (7_500, 25_000, _R_CAPEX), "dc_50": (15_000, 55_000, _R_CAPEX),
             "dc_150": (75_000, 107_000, _R_CAPEX), "dc_350": (150_000, 268_000, _R_CAPEX_350)}[charger]
    opex = {"ac_22": (200, 400, _R_OPEX_AC), "dc_50": (470, 870, _R_OPEX), "dc_150": (870, 1_770, _R_OPEX),
            "dc_350": (2_170, 3_170, _R_OPEX)}[charger]
    price = {"ac_22": (0.40, 0.61), "dc_50": (0.50, 0.69), "dc_150": (0.60, 0.75), "dc_350": (0.60, 0.75)}[charger]
    energy = {"C2": (0.89, 1.18), "C3": (0.89, 1.18), "C4": (0.90, 1.19)}[ELCOM_CATEGORY[charger]]
    ramp = (0.86, 1.14) if charger == "ac_22" else (0.76, 1.24)
    return {
        "selling_price_chf_kwh": _between(charger, "selling_price_chf_kwh", *price, _R_PRICE),
        "energy_price_chf_kwh": Range(*energy, "factor", _R_ENERGY),
        "capex_chf": _between(charger, "capex_chf", *capex),
        "opex_chf_y": _between(charger, "opex_chf_y", *opex),
        "charging_share": Range(0.5 / 0.7, 0.9 / 0.7, "factor", _R_SHARE),
        "occupancy_growth": Range(-0.06, 0.06, "shift", _R_GROWTH),
        "ramp_up_scale": Range(*ramp, "factor", _R_RAMP.format(lo=ramp[0], hi=ramp[1])),
    }


RANGES: dict[str, dict[str, Range]] = {charger: _ranges(charger) for charger in CHARGERS}
CRASH_PARAMS = list(RANGES[CHARGERS[0]])
CRASH_DRAWS = 5000


def _npv_draws(occupancy: np.ndarray, p: Mapping[str, float], gross_capex: float, **draws: Any) -> np.ndarray:
    """
    NPV for many scenarios at once, with the same cash flows as evaluate(). ``occupancy`` and any of
    CRASH_PARAMS in ``draws`` are arrays (broadcast together); the other parameters come from ``p``.
    capex_chf in ``draws`` is the investment before the grant.
    """
    vals = {name: np.asarray(draws.get(name, gross_capex if name == "capex_chf" else p[name]), dtype=float)
            for name in CRASH_PARAMS}
    occ = np.asarray(occupancy, dtype=float)
    shape = np.broadcast_shapes(occ.shape, *(v.shape for v in vals.values()))
    occ = np.broadcast_to(occ, shape)
    v = {name: np.broadcast_to(a, shape) for name, a in vals.items()}

    years = np.arange(1, int(round(p["lifetime_years"])) + 1, dtype=float)
    discount = (1.0 + p["discount_rate"]) ** -years
    ramp = np.ones(shape + (len(years),))
    for t, name in enumerate(("ramp_up_year1", "ramp_up_year2")[:len(years)]):
        ramp[..., t] = np.maximum(1.0 - v["ramp_up_scale"] * (1.0 - p[name]), 0.0)
    factors = ramp * (1.0 + v["occupancy_growth"])[..., None] ** (years - 1.0)
    path = np.minimum(occ[..., None] * factors, np.maximum(occ, MAX_OCCUPANCY)[..., None])

    kwh_full = 365.0 * 24.0 * v["charging_share"] * p["avg_kw"]
    margin = (v["selling_price_chf_kwh"] / (1.0 + p["vat_rate"]) * (1.0 - p["payment_fee_share"])
              - v["energy_price_chf_kwh"])
    capex = np.maximum(v["capex_chf"] - p["grant_chf"], 0.0)
    cash = path * (kwh_full * margin)[..., None] - v["opex_chf_y"][..., None]
    return -capex + np.sum(cash * discount, axis=-1)


def _search_interval(name: str, value: float, p: Mapping[str, float]) -> tuple[float, float]:
    """Where a tipping point is looked for; outside, it would not be a meaningful value."""
    if name in ("selling_price_chf_kwh", "energy_price_chf_kwh"):
        return 0.0, max(5.0, 2.0 * value)
    if name in ("capex_chf", "opex_chf_y"):
        return 0.0, max(100.0 * value, 1e7)
    if name == "charging_share":
        return 0.0, 1.0
    if name == "occupancy_growth":
        return -0.5, 1.0
    # ramp_up_scale: beyond the scale at which years 1 and 2 are empty, nothing changes
    return 0.0, 1.0 / max(1.0 - min(p["ramp_up_year1"], p["ramp_up_year2"]), 1e-6)


def _root(f, lo: float, hi: float, iterations: int = 60) -> float | None:
    """Sign change of a monotone function between lo and hi (bisection); None if it keeps its sign."""
    f_lo, f_hi = f(lo), f(hi)
    if f_lo == 0:
        return lo
    if f_lo * f_hi > 0:
        return None
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        f_mid = f(mid)
        if f_mid == 0:
            return mid
        if (f_mid > 0) == (f_lo > 0):
            lo, f_lo = mid, f_mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _status(base_npv: float, tipping: float | None, low: float, high: float) -> str | None:
    if not (np.isfinite(low) and np.isfinite(high)):
        return None
    inside = tipping is not None and low <= tipping <= high
    if base_npv >= 0:
        return "at_risk" if inside else "robust"
    return "reachable" if inside else "out_of_reach"


def _single(occupancy: Real | np.ndarray | pd.Series | list, what: str) -> float:
    occ = _occupancy_array(occupancy)
    if occ.size != 1:
        raise ValueError(f"{what} expects exactly one occupancy value")
    return float(occ.reshape(-1)[0])


def tipping_points(
    occupancy: Real | np.ndarray | pd.Series | list,
    charger: str,
    energy_price_chf_kwh: float | None = None,
    occupancy_range: tuple[float, float] | None = None,
    **overrides: Any,
) -> pd.DataFrame:
    """
    Tipping point of each uncertain assumption for one site: the value at which the NPV changes sign, all
    other assumptions as in use, next to its plausible range (RANGES; for the occupancy the break-even
    occupancy next to ``occupancy_range``, e.g. the model band). status if the NPV is >= 0 now: "robust"
    (no tipping point inside the range) or "at_risk"; if it is < 0: "reachable" (a value inside the range
    breaks even) or "out_of_reach"; None without a range.
    Columns: parameter, value, low, high, tipping_value (NaN: the NPV never changes sign), status, source.
    """
    occ = _single(occupancy, "tipping_points")
    p = _params(charger, energy_price_chf_kwh, overrides)
    gross = _gross_capex(p, overrides)
    base = float(_npv_draws(occ, p, gross))

    be = break_even_occupancy(charger, energy_price_chf_kwh, **overrides)
    low, high = occupancy_range if occupancy_range is not None else (np.nan, np.nan)
    low, high = float(low), float(high)
    rows = [{"parameter": "occupancy", "value": occ, "low": low, "high": high,
             "tipping_value": be if np.isfinite(be) else np.nan,
             "status": _status(base, be if np.isfinite(be) else None, low, high),
             "source": "Model band (pred_low-pred_high); tipping value = break-even occupancy"}]
    for name, rng in RANGES[charger].items():
        value = gross if name == "capex_chf" else p[name]
        low, high = rng.around(value)

        def npv_at(x: float, name: str = name) -> float:
            return float(_npv_draws(occ, p, gross, **{name: x}))

        tipping = _root(npv_at, *_search_interval(name, value, p))
        rows.append({"parameter": name, "value": value, "low": low, "high": high,
                     "tipping_value": np.nan if tipping is None else tipping,
                     "status": _status(base, tipping, low, high), "source": rng.source})
    return pd.DataFrame(rows)


def crash_test(
    occupancy: Real | np.ndarray | pd.Series | list,
    charger: str,
    energy_price_chf_kwh: float | None = None,
    occupancy_ratios: np.ndarray | list | None = None,
    n_draws: int = CRASH_DRAWS,
    seed: int = 0,
    **overrides: Any,
) -> dict[str, Any]:
    """
    Monte Carlo crash test of one site: n_draws scenarios in which all assumptions in RANGES vary at the
    same time, independently (triangular between low and high, peak at the value in use). With
    ``occupancy_ratios`` (measured / predicted occupancy of comparable points out of fold, as for the
    break-even chance) the occupancy of each scenario is the prediction times a randomly drawn ratio,
    otherwise the prediction. Same seed, same result.
    Returns chance (share of scenarios with NPV > 0), npv_p10, npv_p50, npv_p90, n_draws, model_error.
    """
    occ = _single(occupancy, "crash_test")
    if n_draws < 1:
        raise ValueError("n_draws must be positive")
    p = _params(charger, energy_price_chf_kwh, overrides)
    gross = _gross_capex(p, overrides)
    rng = np.random.default_rng(seed)

    draws: dict[str, np.ndarray] = {}
    for name, r in RANGES[charger].items():
        value = gross if name == "capex_chf" else p[name]
        low, high = r.around(value)
        draws[name] = rng.triangular(low, value, high, n_draws) if high > low else np.full(n_draws, value)
    draws["charging_share"] = np.clip(draws["charging_share"], 0.0, 1.0)
    draws["occupancy_growth"] = np.maximum(draws["occupancy_growth"], -0.99)
    for name in ("energy_price_chf_kwh", "capex_chf", "opex_chf_y", "ramp_up_scale", "selling_price_chf_kwh"):
        draws[name] = np.maximum(draws[name], 0.0)

    ratios = np.asarray([] if occupancy_ratios is None else occupancy_ratios, dtype=float).ravel()
    ratios = ratios[np.isfinite(ratios) & (ratios >= 0)]
    occs = (np.clip(occ * rng.choice(ratios, n_draws), 0.0, 1.0) if ratios.size
            else np.full(n_draws, occ))

    npv = _npv_draws(occs, p, gross, **draws)
    p10, p50, p90 = np.quantile(npv, [0.1, 0.5, 0.9])
    return {"chance": float(np.mean(npv > 0)), "npv_p10": float(p10), "npv_p50": float(p50),
            "npv_p90": float(p90), "n_draws": int(n_draws), "model_error": bool(ratios.size)}
