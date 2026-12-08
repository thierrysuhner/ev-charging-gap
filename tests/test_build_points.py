import numpy as np
import pandas as pd
import pytest

from scripts.build_points import (archive_12m, archive_unknown_share, check, competition, point_targets,
                                  training_flags, wattradar_months)


def test_point_targets_pool_weeks_by_measured_days():
    weeks = pd.DataFrame({
        "evse_id": ["A", "A"], "kw": [41, 42], "messtage": [7, 3],
        "belegte_stunden": [24.0, 12.0], "ladungen": [7, 3], "stunden_ausser_betrieb": [0.0, 24.0],
    })
    row = point_targets(weeks).loc["A"]
    assert row["days_measured"] == 10
    assert row["weeks"] == 2
    # occupancy and charges refer to the 216 hours in service, not to all 240 measured hours
    assert row["occupied_share"] == pytest.approx(36 / 216)
    assert row["charges_per_day"] == pytest.approx(10 / 9)
    assert row["out_of_service_share"] == pytest.approx(24 / 240)


def test_point_targets_never_in_service_gives_nan():
    weeks = pd.DataFrame({"evse_id": ["B"], "kw": [41], "messtage": [7], "belegte_stunden": [0.0],
                          "ladungen": [0], "stunden_ausser_betrieb": [168.0]})
    row = point_targets(weeks).loc["B"]
    assert np.isnan(row["occupied_share"]) and np.isnan(row["charges_per_day"])
    assert row["out_of_service_share"] == pytest.approx(1.0)


def test_training_flags_keep_zero_charges_and_name_first_reason():
    # wattradar columns (charges target)
    p = pd.DataFrame({
        "days_measured": [35, 35, 20, 35, 35, 35, 35, np.nan],
        "out_of_service_share": [0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0, np.nan],
        "occupied_share": [0.0, 0.6, 0.0, 0.1, 0.1, 0.0, 0.0, np.nan],
        "charges_per_day": [0.0, 0.1, 0.0, 1.0, 1.0, 0.0, 0.0, np.nan],
        "accessibility": ["Free publicly accessible"] * 4 + ["Test Station"] + ["Free publicly accessible"] * 3,
        # row 5: no status in the archive (false zero); row 6: not in the archive; row 7: archive only
        "archive_unknown_share": [0.1, 0.0, 1.0, np.nan, 0.0, 0.35, np.nan, 0.0],
        # archive columns (main target)
        "occupied_share_12m": [0.05, 0.6, 0.1, 0.1, 0.1, np.nan, np.nan, 0.2],
        "months_12m": [12, 12, 12, 3, 12, np.nan, np.nan, 8],
        "out_of_service_share_12m": [0.0, 0.0, 0.0, 0.0, 0.0, np.nan, np.nan, 0.0],
        "sessions_per_day_12m": [0.5, 0.1, 0.5, 0.5, 0.5, np.nan, np.nan, 1.0],
    })
    f = training_flags(p)
    assert f["exclude_reason"].tolist() == ["", "long_term_parker", "", "too_few_months", "test_station",
                                            "no_archive_data", "no_archive_data", ""]
    assert f["use_for_training"].tolist() == [True, False, True, False, False, False, False, True]
    assert f["exclude_reason_charges"].tolist() == ["", "long_term_parker", "too_few_days", "", "test_station",
                                                    "no_status", "", "not_in_wattradar"]
    assert f["use_for_charges"].tolist() == [True, False, False, True, False, False, True, False]


def test_long_term_parker_uses_archive_sessions_without_wattradar():
    p = pd.DataFrame({
        "days_measured": [np.nan], "out_of_service_share": [np.nan], "occupied_share": [np.nan],
        "charges_per_day": [np.nan], "accessibility": ["Free publicly accessible"],
        "archive_unknown_share": [0.0], "occupied_share_12m": [0.7], "months_12m": [12],
        "out_of_service_share_12m": [0.0], "sessions_per_day_12m": [0.05],
    })
    assert training_flags(p)["exclude_reason"].iloc[0] == "long_term_parker"


def _history() -> pd.DataFrame:
    return pd.DataFrame({
        "month": ["2025-10", "2025-11", "2026-10", "2026-09", "2026-10", "2026-03"],
        "evse_id": ["a", "a", "a", "b", "b", "c"],
        "hours_occupied": [500.0, 100.0, 300.0, 0.0, 0.0, 10.0],
        "hours_known": [700.0, 700.0, 300.0, 0.0, 0.0, 10.0],
        "hours_out_of_service": [0.0, 20.0, 0.0, 0.0, 0.0, 0.0],
        "hours_unknown": [0.0, 0.0, 400.0, 700.0, 100.0, 700.0],
        "hours_observed": [700.0, 720.0, 700.0, 700.0, 100.0, 710.0],
        "sessions": [10, 30, 6, 0, 0, 1],
        "occupied_share": [500 / 700, 100 / 700, 1.0, np.nan, np.nan, np.nan],
    })


def test_archive_12m_pools_hours_in_window_only():
    a = archive_12m(_history(), window=("2025-11", "2026-10"))
    assert a.loc["a", "occupied_share_12m"] == pytest.approx(400 / 1000)  # Oct 2025 is outside
    assert a.loc["a", "months_12m"] == 2
    assert a.loc["a", "hours_known_12m"] == 1000
    assert a.loc["a", "out_of_service_share_12m"] == pytest.approx(20 / 1420)
    assert a.loc["a", "sessions_per_day_12m"] == pytest.approx(36 / (1000 / 24))
    assert "b" not in a.index and "c" not in a.index   # months without enough known time do not count


def test_archive_unknown_share_pools_available_months(capsys):
    s = archive_unknown_share(_history(), ["2026-09", "2026-10", "2026-11"])
    assert s["a"] == pytest.approx(400 / 700)
    assert s["b"] == pytest.approx(800 / 800)    # pooled by hours, not mean of monthly shares
    assert "lacks ['2026-11']" in capsys.readouterr().out


def test_archive_unknown_share_stops_without_the_months():
    with pytest.raises(SystemExit):
        archive_unknown_share(_history(), ["2027-01"])


def test_wattradar_months_follow_the_weeks():
    assert wattradar_months(pd.Series([41, 42, 45])) == ["2026-10", "2026-11"]   # 5 Oct – 8 Nov 2026
    assert wattradar_months(pd.Series([48])) == ["2026-11"]


def test_competition_leaves_out_own_station():
    cp = pd.DataFrame({
        "evse_id": ["s1a", "s1b", "s2a", "s3a"],
        "station_id": ["s1", "s1", "s2", "s3"],
        "E": [2600000.0, 2600000.0, 2600300.0, 2600900.0],
        "N": [1200000.0, 1200000.0, 1200000.0, 1200000.0],
        "dc": [True, True, False, True],
    })
    points = cp.set_index("evse_id").loc[["s1a"]]
    c = competition(points, cp).iloc[0]
    assert c["cp_other_500m"] == 1            # s2a only, not the second point of s1
    assert c["cp_other_1000m"] == 2           # s2a and s3a
    assert c["cp_dc_other_1000m"] == 1        # s3a
    assert c["station_points"] == 2
    assert c["station_dc_points"] == 2
    assert c["dist_nearest_other_dc_km"] == pytest.approx(0.9)   # own DC points are skipped


def test_competition_without_other_dc_gives_nan():
    cp = pd.DataFrame({"evse_id": ["a", "b"], "station_id": ["s1", "s2"],
                       "E": [0.0, 100.0], "N": [0.0, 0.0], "dc": [True, False]})
    c = competition(cp.set_index("evse_id").loc[["a"]], cp).iloc[0]
    assert np.isnan(c["dist_nearest_other_dc_km"])


def test_check_raises_before_writing():
    ok = pd.DataFrame({"evse_id": ["a"], "cp_other_cell": [0], "cp_other_3x3": [3], "kanton": ["ZH"]})
    check(ok)
    with pytest.raises(ValueError, match="own station"):
        check(ok.assign(cp_other_3x3=[-1]))
