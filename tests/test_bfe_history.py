import ssl
from urllib.error import HTTPError, URLError

import numpy as np
import pandas as pd
import pytest

import scripts.bfe_status_history as bh
from scripts.bfe_status_history import (CertificateError, download, feed_gaps, interval_hours, parse_months,
                                        point_overview, seen, summarise_month)

T0 = pd.Timestamp("2026-10-01 00:00", tz="UTC")


def intervals(evse, spells, operator="CH*TEST"):
    """spells: list of (status, hours); consecutive and without holes, starting at T0."""
    rows, t = [], T0
    for status, h in spells:
        rows.append({"evse_id": evse, "operator_id": operator, "status": status,
                     "valid_from": t, "valid_to": t + pd.Timedelta(hours=h)})
        t += pd.Timedelta(hours=h)
    return pd.DataFrame(rows)


def snapshots(hours, hole=None):
    """A snapshot every 15 min for `hours`, optionally without snapshots in hole=(from_h, to_h)."""
    t = pd.date_range(T0, T0 + pd.Timedelta(hours=hours), freq="15min")
    if hole:
        t = t[(t <= T0 + pd.Timedelta(hours=hole[0])) | (t >= T0 + pd.Timedelta(hours=hole[1]))]
    return pd.DataFrame({"observed_at": t})


def test_occupied_share_refers_to_known_time_only():
    iv = intervals("A", [("AVAILABLE", 30), ("OCCUPIED", 10), ("OUT_OF_SERVICE", 20), ("UNKNOWN", 5)])
    p, row = summarise_month(iv, snapshots(65), "2026-10")
    a = p.set_index("evse_id").loc["A"]
    assert a["hours_known"] == pytest.approx(40)
    assert a["occupied_share"] == pytest.approx(10 / 40)          # out of service and unknown do not count as free
    assert a["out_of_service_share"] == pytest.approx(20 / 65)
    assert a["unknown_share"] == pytest.approx(5 / 65)
    assert row["pooled_occupied_share"] == pytest.approx(0.25)


def test_sessions_count_only_changes_from_available_to_occupied():
    iv = intervals("A", [("AVAILABLE", 10), ("OCCUPIED", 2), ("AVAILABLE", 10), ("OCCUPIED", 3),
                         ("UNKNOWN", 1), ("OCCUPIED", 2), ("AVAILABLE", 20)])
    p, _ = summarise_month(iv, snapshots(48), "2026-10")
    a = p.set_index("evse_id").loc["A"]
    assert a["sessions"] == 2                                      # UNKNOWN -> OCCUPIED is not a new session
    assert a["sessions_per_day"] == pytest.approx(2 / (47 / 24))


def test_session_needs_contiguous_intervals():
    iv = intervals("A", [("AVAILABLE", 30)])
    later = intervals("A", [("OCCUPIED", 5)])
    later[["valid_from", "valid_to"]] += pd.Timedelta(hours=31)    # one hour without the point in between
    p, _ = summarise_month(pd.concat([iv, later], ignore_index=True), snapshots(36), "2026-10")
    assert p.set_index("evse_id").loc["A", "sessions"] == 0


def test_feed_gaps_are_left_out():
    iv = intervals("A", [("AVAILABLE", 40), ("OCCUPIED", 8)])
    sn = snapshots(48, hole=(10, 20))                              # 10 h without any snapshot
    gaps = feed_gaps(sn, max_gap_hours=2)
    assert len(gaps) == 1
    assert interval_hours(iv, gaps).tolist() == pytest.approx([30, 8])
    p, row = summarise_month(iv, sn, "2026-10", max_gap_hours=2)
    assert row["feed_gap_hours"] == pytest.approx(10)
    assert row["feed_hours"] == pytest.approx(38)
    assert p.loc[0, "occupied_share"] == pytest.approx(8 / 38)
    assert p.loc[0, "coverage_share"] == pytest.approx(1.0)


def test_little_known_time_gives_no_share():
    iv = pd.concat([intervals("A", [("AVAILABLE", 10), ("OCCUPIED", 5), ("OUT_OF_SERVICE", 30)]),
                    intervals("B", [("AVAILABLE", 40), ("OCCUPIED", 5)])], ignore_index=True)
    p, row = summarise_month(iv, snapshots(45), "2026-10", min_known_hours=24)
    p = p.set_index("evse_id")
    assert np.isnan(p.loc["A", "occupied_share"]) and np.isnan(p.loc["A", "sessions_per_day"])
    assert p.loc["B", "occupied_share"] == pytest.approx(5 / 45)
    assert row["evses"] == 2 and row["evses_with_share"] == 1


def test_point_overview_marks_points_present_at_the_start():
    m1 = intervals("A", [("AVAILABLE", 24)])
    m2 = pd.concat([intervals("A", [("AVAILABLE", 24)]), intervals("B", [("AVAILABLE", 24)])])
    m2[["valid_from", "valid_to"]] += pd.Timedelta(days=31)
    out = point_overview([seen(m1), seen(m2)], archive_start=T0).set_index("evse_id")
    assert bool(out.loc["A", "first_seen_censored"]) and out.loc["A", "months_present"] == 2
    assert not bool(out.loc["B", "first_seen_censored"]) and out.loc["B", "months_present"] == 1


def _fake_urlopen(error):
    def fake(*args, **kwargs):
        raise error
    return fake


def test_certificate_error_stops_at_once(monkeypatch, tmp_path):
    calls = []
    def fake(*args, **kwargs):
        calls.append(1)
        raise URLError(ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed"))
    monkeypatch.setattr(bh, "urlopen", fake)
    monkeypatch.setattr(bh, "RAW", tmp_path)
    log = []
    with pytest.raises(CertificateError):
        download("snapshots_2026-10.parquet", force=True, log=log, ctx=ssl.create_default_context(), waits=(0, 0))
    assert len(calls) == 1                                         # no retries for certificate problems
    assert log[-1][4] == "failed: certificate"


def test_download_reports_reason_and_404(monkeypatch, tmp_path):
    monkeypatch.setattr(bh, "RAW", tmp_path)
    ctx = ssl.create_default_context()
    monkeypatch.setattr(bh, "urlopen", _fake_urlopen(HTTPError("u", 404, "Not Found", {}, None)))
    assert download("snapshots_2025-08.parquet", True, [], ctx, waits=()) == ("missing", "")
    monkeypatch.setattr(bh, "urlopen", _fake_urlopen(URLError("timed out")))
    result, err = download("snapshots_2026-10.parquet", True, [], ctx, waits=(0, 0))
    assert result == "failed" and "timed out" in err


def test_parse_months():
    assert parse_months("2025-11:2026-02") == ["2025-11", "2025-12", "2026-01", "2026-02"]
    assert parse_months("2026-10") == ["2026-10"]
    assert parse_months(None)[0] == "2022-06"
