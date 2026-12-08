#!/usr/bin/env python3
"""
Historical locations of the Swiss public charging points (SFOE / ich-tanke-strom.ch), so that the status
archive 2022–2026 (scripts/bfe_status_history.py) can be placed on the map for earlier months as well.
Column documentation: docs/bfe_locations_schema.md.

Sources (all public, stored unchanged in data/bfe_locations/raw/):
  wayback  captures of the SFOE files in the Internet Archive (web.archive.org), mid 2021 – Oct 2025,
           at most one per quarter and file:
             data/oicp/ch.bfe.ladestellen-elektromobilitaet.json   one record per charging point (EvseID)
             data/ch.bfe.ladestellen-elektromobilitaet_de.json     GeoJSON, one feature per site (no EvseID)
  git      one version per month of the OICP file in the git history of the status archive
           github.com/ebp-group/225469-BFE-Ladeinfrastruktur-Data (since 24 Oct 2025)

Writes  data/bfe_locations/evse_snapshots.parquet   one row per charging point and EVSE-level snapshot
        data/bfe_locations/evse_locations.parquet   one row per EvseID: last known position, snapshots, site
        data/bfe_locations/sites.parquet            one row per site (positions within 25 m): first seen
        data/bfe_locations/site_snapshots.parquet   one row per site and snapshot: number of charging points
        data/bfe_locations/coverage.csv             per archive month: share of active EvseIDs with a position

Run:   python3 scripts/bfe_locations.py                    # downloads what is missing (~500 MB), ~3 min
       python3 scripts/bfe_locations.py --skip-download    # only rebuild the tables
Needs pandas, numpy, pyarrow, scipy (pyproj optional, as in to_lv95.py; download with the standard library).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

_HERE = Path(__file__).resolve().parent
ROOT = (_HERE.parent if _HERE.name == "scripts" else _HERE) / "data"
sys.path.insert(0, str(_HERE))

from bfe_status_history import (SSL_HELP, CertificateError, _is_certificate_error, ssl_context,  # noqa: E402
                                write_manifest)
from to_lv95 import _dc, _get, _latlon, _text, add_cells  # noqa: E402

OUT = ROOT / "bfe_locations"
RAW = OUT / "raw"
HISTORY = ROOT / "bfe_history"

REPO = "ebp-group/225469-BFE-Ladeinfrastruktur-Data"
GIT_PATH = "data/ch.bfe.ladestellen-elektromobilitaet.json"
GIT_START = "2025-10"
WAYBACK_FILES = {
    "oicp": "data.geo.admin.ch/ch.bfe.ladestellen-elektromobilitaet/data/oicp/ch.bfe.ladestellen-elektromobilitaet.json",
    "geojson": "data.geo.admin.ch/ch.bfe.ladestellen-elektromobilitaet/data/ch.bfe.ladestellen-elektromobilitaet_de.json",
}
WAYBACK_FROM, WAYBACK_TO = "20210701", "20251023"  # the git history covers the time afterwards
MIN_CAPTURE_BYTES = 100_000  # smaller captures are redirects or empty records
SITE_RADIUS_M = 25.0
UA = {"User-Agent": "HSG-BADS-student-project/1.0 (EV charging gap analysis)"}
LICENCE = "BFE open data (ich-tanke-strom.ch), source required; via Internet Archive / EBP archive"

EVSE_TABLE = re.compile(r'class="evse-overview')
KW = re.compile(r"(\d+(?:\.\d+)?)\s*kW")
POSITION_COLS = ["lat", "lon", "E", "N", "cell_e", "cell_n", "cell_id", "in_switzerland_box"]


# ------------------------------------------------------------------ download
def fetch(url: str, ctx, headers: dict | None = None, waits: tuple[float, ...] = (5, 20)) -> bytes:
    """GET with retries. Raises CertificateError at once, HTTPError 404 as is, OSError after the retries."""
    last: Exception | None = None
    for attempt in range(len(waits) + 1):
        try:
            with urlopen(Request(url, headers={**UA, **(headers or {})}), timeout=300, context=ctx) as r:
                return r.read()
        except HTTPError as e:
            if e.code == 404 or (e.code < 500 and e.code != 429):
                raise
            last = e
        except (URLError, TimeoutError, OSError) as e:
            if _is_certificate_error(e):
                raise CertificateError(str(e)) from e
            last = e
        if attempt < len(waits):
            time.sleep(waits[attempt])
    raise OSError(f"{type(last).__name__}: {last}")


def select_captures(captures: list[tuple[str, int]], start: str = WAYBACK_FROM, end: str = WAYBACK_TO,
                    min_bytes: int = MIN_CAPTURE_BYTES) -> list[str]:
    """Largest capture per calendar quarter between start and end (timestamps 'YYYYMMDD...')."""
    best: dict[str, tuple[int, str]] = {}
    for ts, size in captures:
        if not (start <= ts[:8] < end) or size < min_bytes:
            continue
        q = f"{ts[:4]}Q{(int(ts[4:6]) - 1) // 3 + 1}"
        if q not in best or size > best[q][0]:
            best[q] = (size, ts)
    return sorted(ts for _, ts in best.values())


def wayback_captures(url: str, ctx) -> list[tuple[str, int]]:
    cdx = f"https://web.archive.org/cdx/search/cdx?url={quote(url)}&fl=timestamp,length&filter=statuscode:200"
    out = []
    for line in fetch(cdx, ctx).decode().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            out.append((parts[0], int(parts[1])))
    return out


def git_versions(ctx, months: list[str]) -> list[tuple[str, str]]:
    """(commit date, sha) of the last commit of the archive in each month (one GitHub API call per month).
    Any commit holds GIT_PATH as it was at that time; filtering the commits by path would be the same
    but times out (HTTP 500) on this large repository."""
    headers = {"Accept": "application/vnd.github+json"}
    if os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    seen, out = set(), []
    for m in months:
        until = (pd.Period(m, freq="M") + 1).start_time.strftime("%Y-%m-%dT00:00:00Z")
        api = f"https://api.github.com/repos/{REPO}/commits?sha=main&until={until}&per_page=1"
        try:
            commits = json.loads(fetch(api, ctx, headers))
        except (HTTPError, OSError, ValueError) as e:
            print(f"  git {m}: no commit list ({e}); month left out")
            continue
        if not commits:
            continue
        sha, day = commits[0]["sha"], commits[0]["commit"]["committer"]["date"][:10]
        if sha not in seen and day[:7] == m:
            seen.add(sha)
            out.append((day, sha))
    return out


def save(name: str, url: str, ctx, force: bool, log: list[list], headers: dict | None = None) -> bool:
    dest = RAW / name
    if dest.exists() and dest.stat().st_size > 0 and not force:
        log.append(["bfe_locations", f"bfe_locations/raw/{name}", url, dest.stat().st_size, "ok (existing)", LICENCE])
        print(f"  skip  {name}")
        return True
    try:
        blob = fetch(url, ctx, headers)
        json.loads(_unzip(blob))  # a truncated or broken file must not be stored
    except CertificateError:
        raise
    except (HTTPError, OSError, ValueError) as e:
        log.append(["bfe_locations", f"bfe_locations/raw/{name}", url, 0, f"failed: {e}"[:300], LICENCE])
        print(f"  FAIL  {name}: {e}"[:300])
        return False
    RAW.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(blob)
    log.append(["bfe_locations", f"bfe_locations/raw/{name}", url, len(blob), "ok", LICENCE])
    print(f"  ok    {name}  ({len(blob) / 1e6:.1f} MB)")
    return True


def download(force: bool) -> None:
    ctx, log = ssl_context(), []
    try:
        for kind, url in WAYBACK_FILES.items():
            caps = select_captures(wayback_captures(url, ctx))
            print(f"wayback {kind}: {len(caps)} captures {[c[:8] for c in caps]}")
            for ts in caps:
                save(f"wayback_{kind}_{ts[:8]}.json", f"https://web.archive.org/web/{ts}id_/https://{url}", ctx,
                     force, log)
                time.sleep(1)  # be gentle with the Internet Archive
        months = [p.strftime("%Y-%m") for p in pd.period_range(GIT_START, datetime.now(timezone.utc).strftime("%Y-%m"),
                                                                freq="M")]
        versions = git_versions(ctx, months)
        print(f"git: {len(versions)} monthly versions of {GIT_PATH}")
        for day, sha in versions:
            save(f"git_{day}_{sha[:7]}.json", f"https://raw.githubusercontent.com/{REPO}/{sha}/{GIT_PATH}", ctx,
                 force, log)
    except CertificateError as e:
        write_manifest(log)
        raise SystemExit(f"\nSTOP: {e}\n{SSL_HELP}") from None
    write_manifest(log)


# ------------------------------------------------------------------ parsing
def _unzip(blob: bytes) -> bytes:
    return gzip.decompress(blob) if blob[:2] == b"\x1f\x8b" else blob


def read_json(path: Path) -> dict:
    return json.loads(_unzip(path.read_bytes()))


def place(df: pd.DataFrame) -> pd.DataFrame:
    """LV95 position and 1 km cell (to_lv95.add_cells). Swapped lat/lon of Swiss points are fixed first (as in
    to_lv95.py); points far outside Europe get no position, because LV95 is not defined there (the projection
    returns infinity)."""
    if df.empty:
        return df.reindex(columns=[*df.columns, *[c for c in POSITION_COLS if c not in df]])
    df = df.copy()
    lat, lon = pd.to_numeric(df["lat"], errors="coerce"), pd.to_numeric(df["lon"], errors="coerce")
    swap = ~(lat.between(45.5, 48.0) & lon.between(5.5, 10.8)) & lon.between(45.5, 48.0) & lat.between(5.5, 10.8)
    lat, lon = lat.where(~swap, lon), lon.where(~swap, lat)
    europe = lat.between(35, 60) & lon.between(-10, 25)
    df["lat"], df["lon"] = lat.where(europe), lon.where(europe)
    return add_cells(df)


def flatten_oicp(js: dict) -> pd.DataFrame:
    """One row per charging point of an OICP EVSEData file: EvseID, operator, station, position, power, DC."""
    rows = []
    for op in js.get("EVSEData", []):
        for r in op.get("EVSEDataRecord", []):
            lat, lon = _latlon(r.get("GeoCoordinates"))
            fac = _get(r, "ChargingFacilities") or []
            fac = [f for f in (fac if isinstance(fac, list) else [fac]) if isinstance(f, dict)]
            powers = []
            for f in fac:
                try:
                    powers.append(float(_get(f, "Power") or 0))
                except (TypeError, ValueError):
                    pass
            types = sorted({str(_get(f, "PowerType")) for f in fac if _get(f, "PowerType")})
            max_kw = max(powers) if powers and max(powers) > 0 else np.nan
            rows.append({"evse_id": r.get("EvseID"), "operator_id": op.get("OperatorID"),
                         "station_id": r.get("ChargingStationId"), "lat": lat, "lon": lon,
                         "max_power_kw": max_kw, "dc": _dc(types, _text(_get(r, "Plugs")), max_kw)[0]})
    cols = ["evse_id", "operator_id", "station_id", "lat", "lon", "max_power_kw", "dc"]
    df = pd.DataFrame(rows, columns=cols)
    return place(df[df["evse_id"].notna()].reset_index(drop=True))


def flatten_geojson(js: dict) -> pd.DataFrame:
    """One row per site of the SFOE GeoJSON (WGS84): location_id, position, number of charging points
    (EVSE tables in the HTML description), highest power in kW."""
    rows = []
    for f in js.get("features", []):
        c = (f.get("geometry") or {}).get("coordinates") or [None, None]
        p = f.get("properties") or {}
        desc = p.get("description") or ""
        kw = [float(x) for x in KW.findall(desc)]
        rows.append({"location_id": str(p.get("location_id") or f.get("id") or ""), "lon": c[0], "lat": c[1],
                     "n_points": max(len(EVSE_TABLE.findall(desc)), 1),
                     "max_power_kw": max(kw) if kw else np.nan})
    return place(pd.DataFrame(rows, columns=["location_id", "lon", "lat", "n_points", "max_power_kw"]))


def snapshot_date(path: Path) -> pd.Timestamp:
    """wayback_<kind>_YYYYMMDD.json or git_YYYY-MM-DD_<sha>.json -> date (UTC)."""
    m = re.search(r"(\d{4})-?(\d{2})-?(\d{2})", path.stem)
    return pd.Timestamp(f"{m.group(1)}-{m.group(2)}-{m.group(3)}", tz="UTC")


# ------------------------------------------------------------------ tables
def cluster_sites(E: np.ndarray, N: np.ndarray, radius: float = SITE_RADIUS_M) -> np.ndarray:
    """Site label per position: positions closer than radius (directly or via others) form one site."""
    xy = np.column_stack([E, N]).astype(float)
    pairs = cKDTree(xy).query_pairs(radius, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(xy), len(xy)))
    return connected_components(graph, directed=False)[1]


def build_tables(evse_snaps: pd.DataFrame, geo_snaps: pd.DataFrame, archive_points: pd.DataFrame | None = None,
                 radius: float = SITE_RADIUS_M) -> dict[str, pd.DataFrame]:
    """
    evse_snaps: snapshot, source, evse_id, operator_id, station_id, E, N, cell_id, max_power_kw, dc
    geo_snaps:  snapshot, location_id, E, N, n_points, max_power_kw  (sites without EvseID)
    archive_points: evse_id, first_seen, last_seen from bfe_status_history.py (optional)
    """
    ev = evse_snaps[evse_snaps["E"].notna() & evse_snaps["in_switzerland_box"]].copy()
    geo = geo_snaps[geo_snaps["E"].notna() & geo_snaps["in_switzerland_box"]].copy()
    ev = ev.sort_values(["evse_id", "snapshot"])
    g = ev.groupby("evse_id")
    loc = g.tail(1).set_index("evse_id")[["operator_id", "station_id", "E", "N", "cell_id", "max_power_kw", "dc"]]
    loc = loc.join(g.agg(first_snapshot=("snapshot", "min"), last_snapshot=("snapshot", "max"),
                         n_snapshots=("snapshot", "nunique")))
    spread = g.agg(e0=("E", "min"), e1=("E", "max"), n0=("N", "min"), n1=("N", "max"))
    loc["moved_m"] = np.hypot(spread["e1"] - spread["e0"], spread["n1"] - spread["n0"]).round(1)  # bounding box

    # sites: last position of every EvseID plus every GeoJSON site position, clustered within `radius`
    pos = pd.concat([loc[["E", "N"]].assign(kind="evse", key=loc.index.astype(str)),
                     geo[["E", "N"]].assign(kind="geo", key=np.arange(len(geo)).astype(str))], ignore_index=True)
    pos["site"] = cluster_sites(pos["E"].to_numpy(), pos["N"].to_numpy(), radius)
    loc["site_id"] = pos.loc[pos["kind"].eq("evse"), "site"].to_numpy()
    geo["site_id"] = pos.loc[pos["kind"].eq("geo"), "site"].to_numpy()
    ev["site_id"] = ev["evse_id"].map(loc["site_id"])

    s_ev = ev.groupby(["site_id", "snapshot", "source"]).agg(n_points=("evse_id", "nunique")).reset_index()
    s_geo = geo.groupby(["site_id", "snapshot"]).agg(n_points=("n_points", "sum")).reset_index().assign(
        source="wayback_geojson")
    site_snaps = pd.concat([s_ev, s_geo], ignore_index=True).sort_values(["site_id", "snapshot"])

    sites = pos.groupby("site").agg(E=("E", "mean"), N=("N", "mean")).rename_axis("site_id")
    sites["cell_id"] = (np.floor(sites["E"] / 1000).astype(int).astype(str) + "_"
                        + np.floor(sites["N"] / 1000).astype(int).astype(str))
    sites["n_evse_ids"] = loc.groupby("site_id").size().reindex(sites.index, fill_value=0)
    sites["operators"] = (loc.groupby("site_id")["operator_id"].agg(lambda s: "|".join(sorted(set(s.dropna()))))
                          .reindex(sites.index, fill_value=""))
    snap_span = site_snaps.groupby("site_id")["snapshot"].agg(["min", "max", "nunique"])
    sites["first_snapshot"], sites["last_snapshot"], sites["n_snapshots"] = (
        snap_span["min"], snap_span["max"], snap_span["nunique"])
    # first appearance in the status archive of any EvseID at the site (finer in time than the snapshots)
    has_archive = archive_points is not None and len(archive_points) > 0
    if has_archive:
        first = pd.to_datetime(loc.index.map(archive_points.set_index("evse_id")["first_seen"]), utc=True)
        fa = loc.assign(fa=first).groupby("site_id")["fa"].min().reindex(sites.index)
        sites["first_archive"] = pd.to_datetime(fa, utc=True)
    else:
        sites["first_archive"] = pd.Series(pd.NaT, index=sites.index, dtype="datetime64[ns, UTC]")
    sites["first_snapshot"] = pd.to_datetime(sites["first_snapshot"], utc=True)
    sites["first_seen"] = sites[["first_snapshot", "first_archive"]].min(axis=1)
    # 'archive': month of the first status of an EvseID at the site; 'snapshot': only known to lie between the
    # previous snapshot and this one (several months in 2023/24)
    from_archive = sites["first_archive"].notna() & (sites["first_archive"] <= sites["first_snapshot"])
    sites["first_seen_source"] = np.where(from_archive, "archive", "snapshot")
    # a site seen at the very start of the data existed before: its real opening date is unknown
    starts = [pd.Timestamp(site_snaps["snapshot"].min())]
    if has_archive:
        starts.append(pd.Timestamp(archive_points["first_seen"].min()))
    sites["first_seen_censored"] = sites["first_seen"] <= min(starts) + pd.Timedelta(days=7)
    sites = sites.reset_index()
    loc = loc.reset_index()
    return {"evse_snapshots": ev.reset_index(drop=True), "evse_locations": loc, "sites": sites,
            "site_snapshots": site_snaps.reset_index(drop=True)}


def coverage(point_month: pd.DataFrame, located: set[str], today: set[str]) -> pd.DataFrame:
    """Per archive month: active EvseIDs, share with a position today only and with any historical position."""
    pm = point_month[["month", "evse_id"]].drop_duplicates()
    pm = pm.assign(today=pm["evse_id"].isin(today), any=pm["evse_id"].isin(located))
    out = pm.groupby("month").agg(evse_ids=("evse_id", "size"), share_today=("today", "mean"),
                                  share_located=("any", "mean")).reset_index()
    return out.round({"share_today": 3, "share_located": 3})


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-download", action="store_true", help="use only the files in data/bfe_locations/raw/")
    ap.add_argument("--force", action="store_true", help="download again even if a file exists")
    ap.add_argument("--radius", type=float, default=SITE_RADIUS_M, help="metres within which points form one site")
    args = ap.parse_args()
    t0 = time.time()
    if not args.skip_download:
        download(args.force)

    ev_parts, geo_parts = [], []
    for f in sorted(RAW.glob("*.json")):
        try:
            js = read_json(f)
        except (OSError, ValueError) as e:
            print(f"  skip broken file {f.name}: {e}")
            continue
        day = snapshot_date(f)
        if f.name.startswith("wayback_geojson_"):
            d = flatten_geojson(js)
            geo_parts.append(d.assign(snapshot=day))
        else:
            d = flatten_oicp(js)
            ev_parts.append(d.assign(snapshot=day, source="git" if f.name.startswith("git_") else "wayback_oicp"))
        print(f"  {f.name:48s} {len(d):>6,} rows, {time.time() - t0:5.0f} s")
    if not ev_parts:
        raise SystemExit("no EVSE-level snapshot in data/bfe_locations/raw/ (run without --skip-download)")
    evse_snaps = pd.concat(ev_parts, ignore_index=True)
    geo_snaps = (pd.concat(geo_parts, ignore_index=True) if geo_parts else
                 pd.DataFrame(columns=["snapshot", "location_id", *POSITION_COLS, "n_points", "max_power_kw"]))
    archive = (pd.read_parquet(HISTORY / "points.parquet", columns=["evse_id", "first_seen", "last_seen"])
               if (HISTORY / "points.parquet").exists() else None)
    tables = build_tables(evse_snaps, geo_snaps, archive, args.radius)

    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(OUT / f"{name}.parquet", index=False)

    # ---- checks
    print("\n" + "=" * 72 + "\nCHECKS\n" + "=" * 72)
    snaps = tables["site_snapshots"].groupby(["snapshot", "source"])["n_points"].sum().reset_index()
    print(snaps.assign(snapshot=snaps["snapshot"].dt.strftime("%Y-%m-%d")).to_string(index=False))
    loc, sites = tables["evse_locations"], tables["sites"]
    print(f"\nEvseIDs with a position: {len(loc):,} | sites (points within {args.radius:g} m): {len(sites):,} "
          f"| EvseIDs that moved more than 100 m between snapshots: {(loc['moved_m'] > 100).sum():,}")
    new = sites[~sites["first_seen_censored"]]
    print(f"sites first seen after the start of the data: {len(new):,} "
          f"{new['first_seen'].dt.year.value_counts().sort_index().to_dict()}")
    if (HISTORY / "point_month.parquet").exists():
        cp = ROOT / "lv95" / "charging_points.csv"
        today = set(pd.read_csv(cp, usecols=["evse_id"])["evse_id"]) if cp.exists() else set()
        cov = coverage(pd.read_parquet(HISTORY / "point_month.parquet", columns=["month", "evse_id"]),
                       set(loc["evse_id"]), today)
        cov.to_csv(OUT / "coverage.csv", index=False)
        show = cov[cov["month"].str[5:].isin(["01", "04", "07", "10"])]
        print("\narchive months: share of active EvseIDs with a position (today only -> with history)")
        print(show.to_string(index=False))
    print(f"\nruntime {time.time() - t0:.0f} s | data/bfe_locations/")


if __name__ == "__main__":
    main()
