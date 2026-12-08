import numpy as np
import pandas as pd
import pytest

from scripts.bfe_locations import (build_tables, cluster_sites, coverage, flatten_geojson, flatten_oicp,
                                   select_captures, snapshot_date)


def oicp(records):
    return {"EVSEData": [{"OperatorID": "CH*TEST", "OperatorName": "Test", "EVSEDataRecord": records}]}


def record(evse, lat, lon, power=22, plugs="Type 2 Outlet", station="S1"):
    return {"EvseID": evse, "ChargingStationId": station, "GeoCoordinates": {"Google": f"{lat} {lon}"},
            "ChargingFacilities": [{"Power": power}], "Plugs": [plugs]}


def test_flatten_oicp_places_points_and_fixes_swapped_coordinates():
    df = flatten_oicp(oicp([record("A", 47.37, 8.54), record("B", 8.54, 47.37, power=150, plugs="CCS")]))
    a, b = df.set_index("evse_id").loc["A"], df.set_index("evse_id").loc["B"]
    assert a["in_switzerland_box"] and b["in_switzerland_box"]           # B had lat/lon swapped
    assert abs(a["E"] - b["E"]) < 1 and abs(a["N"] - b["N"]) < 1
    assert not a["dc"] and b["dc"] and b["max_power_kw"] == 150
    assert a["cell_id"] == f"{int(a['E'] // 1000)}_{int(a['N'] // 1000)}"


def test_flatten_geojson_counts_charging_points_per_site():
    desc = '<table class="evse-overview status-available"> CCS 300kW </table>' * 2 + \
           '<table class="evse-overview status-occupied"> Type 2 22kW </table>'
    js = {"features": [{"id": 1, "geometry": {"coordinates": [8.54, 47.37]},
                        "properties": {"location_id": "77", "description": desc}}]}
    row = flatten_geojson(js).iloc[0]
    assert row["location_id"] == "77" and row["n_points"] == 3 and row["max_power_kw"] == 300
    assert row["in_switzerland_box"]


def test_select_captures_keeps_largest_per_quarter_in_range():
    caps = [("20220709120000", 300_000), ("20220801120000", 350_000), ("20220925120000", 2_000),
            ("20221019120000", 310_000), ("20210101000000", 900_000), ("20251101000000", 900_000)]
    assert select_captures(caps, start="20210701", end="20251023") == ["20220801120000", "20221019120000"]


def test_snapshot_date_from_file_names():
    from pathlib import Path
    assert snapshot_date(Path("wayback_oicp_20221019.json")) == pd.Timestamp("2022-10-19", tz="UTC")
    assert snapshot_date(Path("git_2026-11-25_f1641df.json")) == pd.Timestamp("2026-11-25", tz="UTC")


def test_cluster_sites_joins_close_points_only():
    labels = cluster_sites(np.array([0.0, 10, 30, 200]) + 2_600_000, np.full(4, 1_200_000.0), radius=25)
    assert labels[0] == labels[1] == labels[2]                            # 10 m apart, chained via the middle point
    assert labels[3] != labels[0]


def _snaps():
    base = dict(operator_id="CH*TEST", station_id="S", cell_id="2600_1200", max_power_kw=22.0, dc=False,
                in_switzerland_box=True)
    rows = [
        dict(evse_id="old", E=2_600_000.0, N=1_200_000.0, snapshot=pd.Timestamp("2022-07-09", tz="UTC"),
             source="wayback_oicp"),
        dict(evse_id="new", E=2_600_005.0, N=1_200_000.0, snapshot=pd.Timestamp("2026-11-01", tz="UTC"),
             source="git"),
        dict(evse_id="far", E=2_601_000.0, N=1_200_000.0, snapshot=pd.Timestamp("2026-11-01", tz="UTC"),
             source="git"),
    ]
    ev = pd.DataFrame([{**base, **r} for r in rows])
    geo = pd.DataFrame([dict(location_id="g", E=2_601_010.0, N=1_200_000.0, in_switzerland_box=True, n_points=2,
                             max_power_kw=50.0, snapshot=pd.Timestamp("2024-04-14", tz="UTC"))])
    return ev, geo


def test_build_tables_links_old_and_new_ids_by_site_and_dates_openings():
    ev, geo = _snaps()
    archive = pd.DataFrame({"evse_id": ["far"], "first_seen": [pd.Timestamp("2025-03-01", tz="UTC")],
                            "last_seen": [pd.Timestamp("2026-10-31", tz="UTC")]})
    t = build_tables(ev, geo, archive, radius=25)
    loc = t["evse_locations"].set_index("evse_id")
    assert loc.loc["old", "site_id"] == loc.loc["new", "site_id"]          # same place, new ID
    sites = t["sites"].set_index("site_id")
    s_old, s_far = sites.loc[loc.loc["old", "site_id"]], sites.loc[loc.loc["far", "site_id"]]
    assert s_old["n_evse_ids"] == 2 and bool(s_old["first_seen_censored"])  # already there in the first snapshot
    # far site: GeoJSON 2024 is earlier than the archive's first appearance (2025) of its EvseID
    assert s_far["first_seen"] == pd.Timestamp("2024-04-14", tz="UTC") and not bool(s_far["first_seen_censored"])
    assert s_far["first_seen_source"] == "snapshot"
    snaps = t["site_snapshots"]
    assert snaps.loc[snaps["source"].eq("wayback_geojson"), "n_points"].tolist() == [2]


def test_coverage_counts_ids_with_a_position():
    pm = pd.DataFrame({"month": ["2022-10"] * 4, "evse_id": ["a", "b", "c", "d"]})
    row = coverage(pm, located={"a", "b", "c"}, today={"a"}).iloc[0]
    assert row["evse_ids"] == 4 and row["share_today"] == pytest.approx(0.25) and row["share_located"] == 0.75
