import numpy as np
import pandas as pd
import pytest

from scripts.occupancy_growth import clean_months, matched_ratios, seasonal_trend, summarise_ratios


def test_clean_months_drop_coarse_snapshots_breaks_and_archive_start():
    months = pd.DataFrame({"month": ["2022-06", "2023-01", "2025-11", "2026-05"],
                           "median_snapshot_gap_min": [15.3, 15.2, 12.7, 40.1],
                           "mean_out_of_service_share": [0.04, 0.06, 0.26, 0.05]})
    assert clean_months(months) == {"2023-01"}


def test_matched_ratio_compares_the_same_point_one_year_later():
    pm = pd.DataFrame({
        "month": ["2023-01", "2024-01", "2023-01", "2024-02", "2023-01"],
        "evse_id": ["a", "a", "b", "b", "c"],
        "kind": ["AC"] * 5,
        "hours_occupied": [10.0, 20.0, 50.0, 90.0, 30.0],
        "hours_known": [100.0, 100.0, 100.0, 100.0, 100.0],
    })
    r = matched_ratios(pm)
    assert len(r) == 1 and r["n"].iat[0] == 1                 # only a: b is a month off, c has no later value
    assert r["ratio"].iat[0] == pytest.approx(2.0)
    s = summarise_ratios(r, "matched").set_index("kind")
    assert s.loc["AC", "growth_per_year"] == pytest.approx(1.0)


def test_seasonal_trend_recovers_growth_despite_seasonality():
    months = pd.period_range("2022-08", "2026-10", freq="M")
    t = (months.asi8 - months[0].ordinal) / 12
    season = 1 + 0.15 * np.cos(2 * np.pi * months.month / 12)
    monthly = pd.DataFrame({"month": months.strftime("%Y-%m"), "occ": 0.09 * 1.06 ** t * season})
    assert seasonal_trend(monthly) == pytest.approx(0.06, abs=1e-6)
