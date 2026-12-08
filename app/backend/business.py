"""
Pick the business-case module: scripts/business_case.py if it exists, otherwise business_stub.py.
Both must offer CHARGERS, DEFAULTS, evaluate, break_even_occupancy (the site page shows tipping points and the
crash test instead of the ±20 % sensitivity since 7.12., so `sensitivity` is no longer needed).
"""
from __future__ import annotations

import importlib.util
import logging
import os
import sys
from pathlib import Path
from types import ModuleType

import business_stub
from config import HIDDEN_PARAMS, PARAM_SPECS, PROJECT_DIR

log = logging.getLogger("app.business")

REQUIRED = ("CHARGERS", "DEFAULTS", "evaluate", "break_even_occupancy")
RESULT_KEYS = ("kwh_per_day", "revenue_chf_y", "energy_cost_chf_y", "opex_chf_y", "capex_chf", "annuity_chf_y",
               "profit_chf_y", "payback_years", "npv_chf", "break_even_occupancy")


def real_module_path() -> Path:
    return Path(os.environ.get("APP_BUSINESS_MODULE", PROJECT_DIR / "scripts" / "business_case.py"))


def load_real() -> ModuleType | None:
    path = real_module_path()
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location("business_case", path)
    mod = importlib.util.module_from_spec(spec)
    # registered before running it, like a normal import (dataclasses look the module up in sys.modules)
    previous = sys.modules.get(spec.name)

    def unregister() -> None:
        # the app uses the stub instead: leave sys.modules as it was
        if previous is None:
            sys.modules.pop(spec.name, None)
        else:
            sys.modules[spec.name] = previous

    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    except Exception as e:  # noqa: BLE001
        unregister()
        log.error("business: %s fails to import (%s), using the stub", path, e)
        return None
    missing = [n for n in REQUIRED if not hasattr(mod, n)]
    if missing:
        unregister()
        log.error("business: %s lacks %s, using the stub", path, missing)
        return None
    return _app_compatible_module(mod)


def _app_compatible_module(mod: ModuleType) -> ModuleType:
    """Adapt nested per-charger defaults for the app without changing the source module."""
    chargers = mod.CHARGERS
    defaults = mod.DEFAULTS
    if not isinstance(chargers, list) or not all(
        isinstance(defaults.get(charger), dict) for charger in chargers
    ):
        return mod

    per_charger = [defaults[charger] for charger in chargers]
    common_keys = set.intersection(*(set(values) for values in per_charger))
    preferred_order = (
        "energy_price_chf_kwh", "payment_fee_share", "vat_rate", "grant_chf",
        "lifetime_years", "discount_rate", "eur_chf",
    )
    ordered_keys = [key for key in preferred_order if key in common_keys]
    ordered_keys.extend(key for key in per_charger[0] if key in common_keys and key not in ordered_keys)

    shared_defaults = {}
    for key in ordered_keys:
        values = [charger_defaults[key] for charger_defaults in per_charger]
        if all(isinstance(value, (int, float)) and float(value) == float(values[0]) for value in values):
            shared_defaults[key] = values[0]

    app_module = ModuleType(mod.__name__)
    app_module.__dict__.update(mod.__dict__)
    app_module.CHARGER_DEFAULTS = defaults
    app_module.DEFAULTS = shared_defaults
    return app_module


def charger_info(mod: ModuleType, charger: str) -> dict:
    """Return display metadata for either legacy dict or specification list chargers."""
    chargers = mod.CHARGERS
    if isinstance(chargers, dict):
        return chargers.get(charger, {})
    if charger not in chargers:
        return {}
    try:
        power_kw = float(charger.split("_", 1)[1])
    except (IndexError, ValueError):
        return {"label": charger, "power_kw": None}
    kind = charger.split("_", 1)[0].upper()
    return {"label": f"{kind} {power_kw:g} kW", "power_kw": power_kw}


def load() -> tuple[ModuleType, str]:
    mod = load_real()
    if mod is not None:
        log.info("business: using %s", real_module_path())
        return mod, "real"
    log.warning("business: scripts/business_case.py not found, using PLACEHOLDER formulas (business_stub.py)")
    return business_stub, "stub"


def param_specs(mod: ModuleType) -> list[dict]:
    """Slider definitions for every numeric parameter in DEFAULTS, except the fixed ones (HIDDEN_PARAMS)."""
    out = []
    for key, default in mod.DEFAULTS.items():
        if not isinstance(default, (int, float)) or isinstance(default, bool) or key in HIDDEN_PARAMS:
            continue
        spec = PARAM_SPECS.get(key)
        if spec is None:
            hi = abs(default) * 2 or 1.0
            spec = {"min": 0.0, "max": hi, "step": hi / 100, "unit": ""}
        out.append({"key": key, "default": float(default), **spec})
    return out


def clean_overrides(mod: ModuleType, overrides: dict | None) -> dict:
    """
    Keep only known numeric parameters (unknown keys would make evaluate() fail). Fixed assumptions
    (HIDDEN_PARAMS) are dropped as well: the frontend sends every default back, and an explicit eur_chf
    makes business_case.evaluate() rebuild the investment from capex_eur instead of the Swiss capex_chf.
    """
    if not overrides:
        return {}
    return {k: float(v) for k, v in overrides.items()
            if k in mod.DEFAULTS and k not in HIDDEN_PARAMS and v is not None}
