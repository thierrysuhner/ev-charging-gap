"""Schema check and business-module interface."""
import inspect
import sys

import numpy as np
import pandas as pd
import pytest

import business
import business_stub
import data
import mock_data
from config import CELL_COLUMNS, CELL_KEY_COLUMNS, CHARGER_TYPES, PRED_COLUMNS, PRED_KEY_COLUMNS
from schema import check


@pytest.fixture(scope="module")
def mock():
    return mock_data.load_mock()


def test_mock_has_exact_contract_columns(mock):
    cells, pred = mock
    assert list(cells.columns) == list(CELL_COLUMNS)
    assert list(pred.columns) == list(PRED_COLUMNS)
    assert set(pred["charger"]) == set(CHARGER_TYPES)
    assert pred["pred_occupancy"].between(0, 1).all()
    assert (cells["cell_id"] == cells["cell_e"].astype(str) + "_" + cells["cell_n"].astype(str)).all()


def test_mock_is_deterministic():
    a = mock_data.make_cells().head(500)
    b = mock_data.make_cells().head(500)
    pd.testing.assert_frame_equal(a, b)


def test_mock_cities_stand_out(mock):
    cells, _ = mock
    by_town = cells.groupby("gemeinde")["pop"].sum()
    if "Zürich" in by_town:  # municipality names only with swissBOUNDARIES3D
        for town in ("Zürich", "Genève", "Basel", "Bern", "Lausanne", "St. Gallen"):
            assert by_town[town] > 50_000, town
    dense = cells.nlargest(200, "pop")
    assert dense["cp_total"].mean() > cells["cp_total"].mean() * 5


def test_schema_ok(mock):
    cells, _ = mock
    _, rep = check(cells, CELL_COLUMNS, CELL_KEY_COLUMNS, "cells")
    assert rep["ok"] and not rep["missing"]


def test_schema_flags_missing_column(mock):
    cells, _ = mock
    df, rep = check(cells.drop(columns=["cp_total_3x3"]), CELL_COLUMNS, CELL_KEY_COLUMNS, "cells")
    assert not rep["ok"]
    assert rep["missing"] == ["cp_total_3x3"]
    assert not rep["fatal"]
    assert "cp_total_3x3" in df and df["cp_total_3x3"].isna().all()


def test_schema_suggests_renamed_column(mock):
    cells, _ = mock
    _, rep = check(cells.rename(columns={"dist_nearest_dc_km": "dist_nearest_dc"}), CELL_COLUMNS,
                   CELL_KEY_COLUMNS, "cells")
    assert rep["missing"] == ["dist_nearest_dc_km"]
    assert rep["renamed"] == {"dist_nearest_dc_km": "dist_nearest_dc"}


def test_schema_fatal_without_key(mock):
    _, pred = mock
    _, rep = check(pred.drop(columns=["pred_occupancy"]), PRED_COLUMNS, PRED_KEY_COLUMNS, "pred")
    assert rep["fatal"]


def test_loader_reports_broken_real_file(tmp_path, monkeypatch, mock):
    """A real cells file with a missing column is used, and the problem is reported."""
    cells, pred = mock
    (tmp_path / "cells").mkdir()
    (tmp_path / "model").mkdir()
    cells.drop(columns=["supermarkets"]).head(2000).to_parquet(tmp_path / "cells" / "cells.parquet")
    pred[pred["cell_id"].isin(cells["cell_id"].head(2000))].to_parquet(tmp_path / "model" / "predictions.parquet")
    monkeypatch.setenv("APP_DATA_DIR", str(tmp_path))
    st = data.load()
    assert st.sources["cells"]["kind"] == "real" and st.sources["predictions"]["kind"] == "real"
    assert len(st.cells) == 2000
    rep = next(r for r in st.reports if r["file"].endswith("cells.parquet"))
    assert rep["missing"] == ["supermarkets"]


def test_loader_falls_back_to_mock_without_key(tmp_path, monkeypatch, mock):
    cells, _ = mock
    (tmp_path / "cells").mkdir()
    cells.drop(columns=["cell_id"]).head(100).to_parquet(tmp_path / "cells" / "cells.parquet")
    monkeypatch.setenv("APP_DATA_DIR", str(tmp_path))
    st = data.load()
    assert st.sources["cells"]["kind"] == "mock"
    assert any(r.get("fatal") for r in st.reports)


# ------------------------------------------------------------------ business interface
def _modules():
    mods = [("stub", business_stub)]
    real = business.load_real()
    if real is not None:
        mods.append(("real", real))
    return mods


@pytest.mark.parametrize("name,mod", _modules())
def test_business_interface(name, mod):
    for attr in business.REQUIRED:
        assert hasattr(mod, attr), f"{name}: {attr} missing"
    assert set(CHARGER_TYPES) <= set(mod.CHARGERS)
    occ = np.linspace(0.01, 0.6, 50)
    for ch in CHARGER_TYPES:
        res = mod.evaluate(occ, ch)
        assert set(business.RESULT_KEYS) <= set(res), f"{name}: keys {set(business.RESULT_KEYS) - set(res)}"
        npv = np.broadcast_to(np.asarray(res["npv_chf"], dtype=float), occ.shape)
        assert np.all(np.diff(npv) >= -1e-6), f"{name}: NPV must not fall with occupancy"
        be = mod.break_even_occupancy(ch)
        if np.isfinite(be) and 0 < be < 1:
            at_be = np.asarray(mod.evaluate(np.array([be]), ch)["npv_chf"], dtype=float).ravel()[0]
            assert abs(at_be) < 1.0, f"{name}: NPV at break-even should be 0, got {at_be}"
        # explicit energy price and overrides by DEFAULTS keys
        mod.evaluate(occ, ch, energy_price_chf_kwh=0.3)
        key = next(iter(mod.DEFAULTS))
        mod.evaluate(occ, ch, **{key: mod.DEFAULTS[key]})


def test_stub_and_real_have_same_signatures():
    real = business.load_real()
    if real is None:
        pytest.skip("scripts/business_case.py does not exist yet")
    for fn in ("evaluate", "break_even_occupancy"):
        a = list(inspect.signature(getattr(business_stub, fn)).parameters)
        b = list(inspect.signature(getattr(real, fn)).parameters)
        assert a == b, f"{fn}: stub {a} vs real {b}"


def test_real_module_loads_without_a_prior_import(monkeypatch):
    """The app loads scripts/business_case.py by path; it must not need an earlier `import business_case`
    (a failed load would silently switch the app to the stub)."""
    if not business.real_module_path().exists():
        pytest.skip("scripts/business_case.py does not exist")
    monkeypatch.delitem(sys.modules, "business_case", raising=False)
    real = business.load_real()
    assert real is not None
    assert hasattr(real, "tipping_points") and hasattr(real, "crash_test")


@pytest.mark.parametrize("source", ["raise RuntimeError('broken')\n", "CHARGERS = ['ac_22']\n"])
def test_failed_load_leaves_no_module_behind(tmp_path, monkeypatch, source):
    """A module that fails to import or lacks required names makes the app use the stub; it must not stay
    registered as business_case either."""
    path = tmp_path / "business_case.py"
    path.write_text(source)
    monkeypatch.setenv("APP_BUSINESS_MODULE", str(path))
    monkeypatch.delitem(sys.modules, "business_case", raising=False)
    assert business.load_real() is None
    assert "business_case" not in sys.modules
