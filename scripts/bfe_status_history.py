#!/usr/bin/env python3
"""
Historical status of every Swiss public charging point (BFE / ich-tanke-strom.ch), June 2022 onwards,
from the public git-scraper archive github.com/ebp-group/225469-BFE-Ladeinfrastruktur-Data
(formerly metaodi/bfe-emob). The archive stores a snapshot of the BFE status feed about every 15 min and
publishes one Parquet file per month with status intervals per EVSE. Column documentation:
docs/bfe_history_schema.md.

Downloads  data/bfe_history/raw/status_intervals_YYYY-MM.parquet, snapshots_YYYY-MM.parquet (unchanged)
Writes     data/bfe_history/point_month.parquet   one row per charging point and month
           data/bfe_history/months.csv            one row per month: coverage and national averages
           data/bfe_history/points.parquet        one row per charging point: first and last seen

Occupancy refers to the time with a known status (available or occupied), like the wattradar rates:
out-of-service and unknown time do not count as free. Times in which the archive has no snapshot for
longer than --max-gap-hours are left out.

Run:   python3 scripts/bfe_status_history.py                       # all months, downloads what is missing
       python3 scripts/bfe_status_history.py --months 2025-01:2026-10
       python3 scripts/bfe_status_history.py --skip-download       # only rebuild the tables
Needs pandas, numpy, pyarrow (download with the standard library).
"""
from __future__ import annotations

import argparse
import csv
import ssl
import time
from datetime import date
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
ROOT = (_HERE.parent if _HERE.name == "scripts" else _HERE) / "data"
OUT = ROOT / "bfe_history"
RAW = OUT / "raw"

REPO = "ebp-group/225469-BFE-Ladeinfrastruktur-Data"
RAW_URL = f"https://raw.githubusercontent.com/{REPO}/main/parquet/{{name}}"
FIRST_MONTH = "2022-06"
UA = {"User-Agent": "HSG-BADS-student-project/1.0 (EV charging gap analysis)"}
LICENCE = "BFE open data (ich-tanke-strom.ch), source required; archive by EBP (code MIT)"

STATUSES = ["AVAILABLE", "OCCUPIED", "OUT_OF_SERVICE", "UNKNOWN", "REMOVED"]
NS_PER_HOUR = 3_600 * 10**9


# ------------------------------------------------------------------ months and download
def month_range(start: str, end: str) -> list[str]:
    """All months 'YYYY-MM' from start to end (both included)."""
    return [p.strftime("%Y-%m") for p in pd.period_range(start, end, freq="M")]


def parse_months(spec: str | None) -> list[str]:
    """'2025-01:2026-10', '2025-03' or None (= archive start until the current month)."""
    if not spec:
        return month_range(FIRST_MONTH, date.today().strftime("%Y-%m"))
    start, _, end = spec.partition(":")
    return month_range(start, end or start)


SSL_HELP = ("Python cannot verify HTTPS certificates. python.org Python on macOS: run "
            "'Install Certificates.command' in the Python folder under Applications, or "
            "'python3 -m pip install certifi', then start the script again.")


def ssl_context() -> ssl.SSLContext:
    """Default certificates; if Python has none (python.org Python on macOS without 'Install
    Certificates.command'), fall back to certifi or the system file. Verification is never turned off."""
    ctx = ssl.create_default_context()
    if ctx.cert_store_stats().get("x509_ca", 0):
        return ctx
    try:
        import certifi  # optional
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    for f in ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt"):
        if Path(f).exists():
            return ssl.create_default_context(cafile=f)
    return ctx


class CertificateError(RuntimeError):
    """HTTPS certificate cannot be verified: retrying or trying the next file will not help."""


def _is_parquet(blob: bytes) -> bool:
    return len(blob) > 8 and blob[:4] == b"PAR1" and blob[-4:] == b"PAR1"


def _is_certificate_error(e: Exception) -> bool:
    reason = getattr(e, "reason", e)
    return isinstance(reason, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(e)


def download(name: str, force: bool, log: list[list], ctx: ssl.SSLContext | None = None,
             waits: tuple[float, ...] = (5, 15)) -> tuple[str, str]:
    """Download one archive file into RAW. Returns (result, error) with result 'ok', 'existing',
    'missing' (404, month not in the archive) or 'failed'. Raises CertificateError at once."""
    dest = RAW / name
    url = RAW_URL.format(name=name)
    if dest.exists() and not force and _is_parquet(dest.read_bytes()):
        log.append(["bfe_history", f"bfe_history/raw/{name}", url, dest.stat().st_size, "ok (existing)", LICENCE])
        return "existing", ""
    ctx = ctx or ssl_context()
    last = ""
    for attempt in range(len(waits) + 1):
        try:
            with urlopen(Request(url, headers=UA), timeout=120, context=ctx) as r:
                blob = r.read()
            if not _is_parquet(blob):
                raise OSError("response is not a Parquet file")
            RAW.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(blob)
            log.append(["bfe_history", f"bfe_history/raw/{name}", url, len(blob), "ok", LICENCE])
            return "ok", ""
        except HTTPError as e:
            if e.code == 404:
                return "missing", ""
            last = f"HTTP {e.code} {e.reason}"
            if e.code < 500 and e.code != 429:
                break  # client error: retrying will not help
        except (URLError, TimeoutError, OSError) as e:
            if _is_certificate_error(e):
                log.append(["bfe_history", f"bfe_history/raw/{name}", url, 0, "failed: certificate", LICENCE])
                raise CertificateError(str(e)) from e
            last = f"{type(e).__name__}: {e}"[:300]
        if attempt < len(waits):
            time.sleep(waits[attempt])
    log.append(["bfe_history", f"bfe_history/raw/{name}", url, 0, f"failed: {last}", LICENCE])
    return "failed", last


def write_manifest(log: list[list]) -> None:
    """Merge this run into data/_manifest.csv (same format as download_ev_data.py, newest attempt wins)."""
    if not log:
        return
    path = ROOT / "_manifest.csv"
    header = ["source", "file", "url", "bytes", "status", "licence"]
    rows: dict[tuple[str, str], list[str]] = {}
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            for r in csv.reader(fh):
                if r and r != header and len(r) == 6:
                    rows[(r[0], r[1])] = r
    for r in log:
        rows[(r[0], r[1])] = [str(x) for x in r]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(sorted(rows.values()))


# ------------------------------------------------------------------ one month
def feed_gaps(snapshots: pd.DataFrame, max_gap_hours: float) -> pd.DataFrame:
    """Periods between two consecutive snapshots that are longer than max_gap_hours (start, end in UTC)."""
    t = pd.to_datetime(snapshots["observed_at"], utc=True).sort_values().reset_index(drop=True)
    start, end = t.shift(), t
    long = (end - start) > pd.Timedelta(hours=max_gap_hours)
    return pd.DataFrame({"start": start[long], "end": end[long]}).reset_index(drop=True)


def interval_hours(intervals: pd.DataFrame, gaps: pd.DataFrame) -> np.ndarray:
    """Duration of each status interval in hours, without the parts that fall into feed gaps."""
    vf = pd.to_datetime(intervals["valid_from"], utc=True).to_numpy("datetime64[ns]").astype(np.int64)
    vt = pd.to_datetime(intervals["valid_to"], utc=True).to_numpy("datetime64[ns]").astype(np.int64)
    overlap = np.zeros(len(vf), dtype=np.int64)
    for gs, ge in zip(pd.to_datetime(gaps["start"], utc=True), pd.to_datetime(gaps["end"], utc=True)):
        gs_ns, ge_ns = gs.value, ge.value
        overlap += np.clip(np.minimum(vt, ge_ns) - np.maximum(vf, gs_ns), 0, None)
    return np.clip(vt - vf - overlap, 0, None) / NS_PER_HOUR


def session_starts(intervals: pd.DataFrame) -> pd.Series:
    """True where a charging point changes directly from AVAILABLE to OCCUPIED (a lower bound for
    sessions: with snapshots every ~15 min, short sessions and short breaks between sessions are missed)."""
    d = intervals.sort_values(["evse_id", "valid_from"])
    same = d["evse_id"].eq(d["evse_id"].shift())
    contiguous = pd.to_datetime(d["valid_from"], utc=True).eq(pd.to_datetime(d["valid_to"], utc=True).shift())
    start = same & contiguous & d["status"].eq("OCCUPIED") & d["status"].shift().eq("AVAILABLE")
    return start.reindex(intervals.index)


def summarise_month(intervals: pd.DataFrame, snapshots: pd.DataFrame, month: str, max_gap_hours: float = 2.0,
                    min_known_hours: float = 24.0) -> tuple[pd.DataFrame, dict]:
    """
    Per charging point: hours per status, occupied share of the known time, sessions per known day,
    out-of-service and unknown share, coverage. Plus one summary row for the month.
    intervals: evse_id, operator_id, status, valid_from, valid_to (one source); snapshots: observed_at.
    """
    gaps = feed_gaps(snapshots, max_gap_hours)
    obs = pd.to_datetime(snapshots["observed_at"], utc=True)
    gap_h = float(((gaps["end"] - gaps["start"]).dt.total_seconds() / 3600).sum()) if len(gaps) else 0.0
    feed_h = float((obs.max() - obs.min()).total_seconds() / 3600) - gap_h if len(obs) else 0.0

    d = intervals[["evse_id", "operator_id", "status", "valid_from", "valid_to"]].copy()
    d["hours"] = interval_hours(d, gaps)
    d["session"] = session_starts(d)
    hours = (d.pivot_table(index="evse_id", columns="status", values="hours", aggfunc="sum", fill_value=0.0)
             .reindex(columns=STATUSES, fill_value=0.0))
    hours.columns = [f"hours_{s.lower()}" for s in STATUSES]
    p = hours.join(d.groupby("evse_id").agg(operator_id=("operator_id", "last"), sessions=("session", "sum")))
    observed = hours.sum(axis=1)
    known = p["hours_available"] + p["hours_occupied"]
    enough = known >= min_known_hours
    p["hours_known"] = known
    p["hours_observed"] = observed
    p["occupied_share"] = (p["hours_occupied"] / known).where(enough)
    p["sessions_per_day"] = (p["sessions"] / (known / 24)).where(enough)
    p["out_of_service_share"] = (p["hours_out_of_service"] / observed).where(observed > 0)
    p["unknown_share"] = (p["hours_unknown"] / observed).where(observed > 0)
    p["coverage_share"] = (observed / feed_h).clip(upper=1) if feed_h > 0 else np.nan
    p = p.reset_index()
    p.insert(0, "month", month)

    gap_min = obs.sort_values().diff().dt.total_seconds().div(60)
    ok = p[p["occupied_share"].notna()]
    row = {
        "month": month,
        "snapshots": int(len(obs)),
        "median_snapshot_gap_min": round(float(gap_min.median()), 1) if len(obs) > 1 else np.nan,
        "feed_gaps": int(len(gaps)),
        "feed_gap_hours": round(gap_h, 1),
        "feed_hours": round(feed_h, 1),
        "evses": int(len(p)),
        "evses_with_share": int(len(ok)),
        "pooled_occupied_share": float(ok["hours_occupied"].sum() / ok["hours_known"].sum()) if len(ok) else np.nan,
        "mean_occupied_share": float(ok["occupied_share"].mean()) if len(ok) else np.nan,
        "median_occupied_share": float(ok["occupied_share"].median()) if len(ok) else np.nan,
        "mean_sessions_per_day": float(ok["sessions_per_day"].mean()) if len(ok) else np.nan,
        "mean_out_of_service_share": float(p["out_of_service_share"].mean()) if len(p) else np.nan,
    }
    return p, row


def seen(intervals: pd.DataFrame) -> pd.DataFrame:
    """First and last time each charging point appears in this month's intervals."""
    return intervals.groupby("evse_id").agg(operator_id=("operator_id", "last"),
                                            first_seen=("valid_from", "min"), last_seen=("valid_to", "max"))


def point_overview(per_month: list[pd.DataFrame], archive_start: pd.Timestamp) -> pd.DataFrame:
    """One row per charging point over all months. first_seen_censored: already there when the archive
    (or the processed range) starts, so the real start of operation is earlier."""
    s = pd.concat(per_month).reset_index()
    s["first_seen"] = pd.to_datetime(s["first_seen"], utc=True)
    s["last_seen"] = pd.to_datetime(s["last_seen"], utc=True)
    out = s.groupby("evse_id").agg(operator_id=("operator_id", "last"), first_seen=("first_seen", "min"),
                                   last_seen=("last_seen", "max"), months_present=("first_seen", "size"))
    out["first_seen_censored"] = out["first_seen"] < archive_start + pd.Timedelta(days=7)
    return out.reset_index()


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--months", help="range 'YYYY-MM:YYYY-MM' or one month (default: archive start until now)")
    ap.add_argument("--skip-download", action="store_true", help="use only the files in data/bfe_history/raw/")
    ap.add_argument("--force", action="store_true", help="download again even if the file exists")
    ap.add_argument("--source", choices=["oicp", "ocpi", "all"], default="oicp",
                    help="feed format to use (OICP until Nov 2026, OCPI afterwards; default oicp)")
    ap.add_argument("--max-gap-hours", type=float, default=2.0, help="leave out longer periods without snapshot")
    ap.add_argument("--min-known-hours", type=float, default=24.0,
                    help="minimum hours with known status for occupied_share and sessions_per_day")
    args = ap.parse_args()
    t0 = time.time()
    months = parse_months(args.months)

    log: list[list] = []
    failed = 0
    if not args.skip_download:
        print(f"download {months[0]} … {months[-1]} from github.com/{REPO}")
        ctx = ssl_context()
        try:
            for m in months:
                res = [download(f"{kind}_{m}.parquet", args.force, log, ctx)
                       for kind in ("status_intervals", "snapshots")]
                print(f"  {m}  {' / '.join(r for r, _ in res)}")
                for r, err in res:
                    if r == "failed":
                        failed += 1
                        print(f"         error: {err}")
        except CertificateError as e:
            write_manifest(log)
            raise SystemExit(f"\nSTOP: {e}\n{SSL_HELP}") from None
        write_manifest(log)

    per_point, rows, seen_parts = [], [], []
    for m in months:
        fi, fs = RAW / f"status_intervals_{m}.parquet", RAW / f"snapshots_{m}.parquet"
        if not (fi.exists() and fs.exists()):
            continue
        iv = pd.read_parquet(fi, columns=["source", "evse_id", "operator_id", "status", "valid_from", "valid_to"])
        sn = pd.read_parquet(fs)
        if args.source != "all":
            iv, sn = iv[iv["source"].eq(args.source)], sn[sn["source"].eq(args.source)]
        if iv.empty or sn.empty:
            continue
        p, row = summarise_month(iv, sn, m, args.max_gap_hours, args.min_known_hours)
        per_point.append(p)
        rows.append(row)
        seen_parts.append(seen(iv))
        print(f"  {m}  {row['evses']:>6,} points, occupied {row['pooled_occupied_share']:.3f}, "
              f"gaps {row['feed_gap_hours']:>6.1f} h, {time.time() - t0:5.0f} s")
    if not rows:
        hint = (f"{failed} downloads failed, see the errors above and data/_manifest.csv" if failed
                else "run without --skip-download" if args.skip_download else "no month of the range is in the archive")
        raise SystemExit(f"no month with data in data/bfe_history/raw/ ({hint})")
    if failed:
        print(f"\nNOTE: {failed} downloads failed (errors above); the tables leave these months out.")

    OUT.mkdir(parents=True, exist_ok=True)
    pm = pd.concat(per_point, ignore_index=True)
    pm.to_parquet(OUT / "point_month.parquet", index=False)
    mt = pd.DataFrame(rows)
    mt.to_csv(OUT / "months.csv", index=False)
    start = pd.Timestamp(f"{months[0]}-01", tz="UTC")
    pts = point_overview(seen_parts, start)
    pts.to_parquet(OUT / "points.parquet", index=False)

    # ---- checks
    print("\n" + "=" * 72 + "\nCHECKS\n" + "=" * 72)
    show = ["month", "snapshots", "median_snapshot_gap_min", "feed_gap_hours", "evses_with_share",
            "pooled_occupied_share", "mean_sessions_per_day"]
    print(mt[show].round(3).to_string(index=False))
    print(f"\npoint-months {len(pm):,} | charging points {len(pts):,} "
          f"(first seen after the start of the range: {(~pts['first_seen_censored']).sum():,})")
    print(f"runtime {time.time() - t0:.0f} s | data/bfe_history/point_month.parquet "
          f"{(OUT / 'point_month.parquet').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
