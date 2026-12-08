#!/usr/bin/env python3
"""
Download the public data for the EV charging gap project into ./data

Run:   python3 scripts/download_ev_data.py              (everything below except extra; files already there
                                                         are skipped)
       python3 scripts/download_ev_data.py --only extra (STATENT jobs, in the model since B-v2.3, and public
                                                         transport classes for scripts/extra_features.py)
       python3 scripts/download_ev_data.py --only geo   (one source)
       python3 scripts/download_ev_data.py --force      (download again even if the file exists)
OpenStreetMap comes from scripts/extract_osm.py (local filter of the Geofabrik file).

Sources: bfe (charging stations, SFOE charging demand), traffic (NPVM), geo (boundaries, STATPOP),
costs (reference PDFs for the business case), elcom (electricity prices per municipality), extra.
Only the Python standard library is needed.
Every attempt is logged in data/_manifest.csv (source, file, url, size, status, licence).
A failed source does not stop the others; rerun the script or use the manual link in README.md.
"""
import argparse
import csv
import gzip
import json
import re
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

_HERE = Path(__file__).resolve().parent
ROOT = (_HERE.parent if _HERE.name == "scripts" else _HERE) / "data"  # project/data, also from scripts/
UA = {"User-Agent": "HSG-BADS-student-project/1.0 (EV charging gap analysis)"}
BROWSER_UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/605.1.15 "
                            "(KHTML, like Gecko) Version/17.0 Safari/605.1.15"}
LOG = []
FORCE = False


# ---------------------------------------------------------------- helpers
class _NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, new_url):
        return None


def fetch(url, timeout=180, data=None, headers=UA, follow_redirects=True):
    req = Request(url, headers=headers, data=data)
    if not follow_redirects:
        opener = build_opener(_NoRedirectHandler)
        with opener.open(req, timeout=timeout) as r:
            return r.read()
    with urlopen(req, timeout=timeout) as r:
        return r.read()


def gunzip_if_needed(blob, dest):
    """Some servers send gzip-compressed bodies; store the plain file (except real archives)."""
    if blob[:2] == b"\x1f\x8b" and not dest.name.endswith((".gz", ".tgz")):
        try:
            return gzip.decompress(blob)
        except OSError:
            pass
    return blob


def problem(blob, dest):
    """Reason why a downloaded body is not the expected file (error page, empty file), else None."""
    head = blob[:3000].lstrip().lower()
    if len(blob) == 0:
        return "empty response"
    if dest.suffix not in (".html", ".htm", ".json") and head.startswith((b"<!doctype", b"<html", b"<?xml")) \
            and dest.suffix not in (".xml", ".xtf"):
        return "server sent a web page instead of the file"
    if dest.suffix == ".px" and not any(k in blob[:3000] for k in (b"CHARSET", b"AXIS-VERSION", b"MATRIX", b"STUB")):
        return "not a PC-Axis file: " + blob[:80].decode("utf-8", "ignore").replace("\n", " ")
    if dest.suffix == ".zip" and not blob.startswith(b"PK"):
        return "not a zip archive"
    return None


def log(source, file, url, size, status, licence):
    LOG.append([source, str(file), url, size, status, licence])


def save(source, urls, dest, licence, headers=UA):
    """Download the first URL that works. urls: one URL or a list of alternatives."""
    urls = [urls] if isinstance(urls, str) else list(urls)
    dest = ROOT / dest
    rel = dest.relative_to(ROOT)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not FORCE and problem(
            gunzip_if_needed(dest.read_bytes(), dest), dest) is None:
        blob = dest.read_bytes()
        fixed = gunzip_if_needed(blob, dest)
        if fixed is not blob:
            dest.write_bytes(fixed)
            print(f"  fix   {rel}  (was gzip-compressed, now {len(fixed) / 1e6:.1f} MB)")
        else:
            print(f"  skip  {rel}  (already there)")
        log(source, rel, urls[0], len(fixed), "ok (existing)", licence)
        return True
    last = None
    for url in urls:
        for hdr in (headers, BROWSER_UA) if headers is UA else (headers,):
            try:
                blob = gunzip_if_needed(fetch(url, headers=hdr), dest)
                bad = problem(blob, dest)
                if bad:
                    raise OSError(f"{bad} ({url})")
                dest.write_bytes(blob)
                log(source, rel, url, len(blob), "ok", licence)
                print(f"  ok    {rel}  ({len(blob) / 1e6:.1f} MB)")
                return True
            except (HTTPError, URLError, TimeoutError, OSError) as e:
                last = e
    log(source, rel, urls[0], 0, f"failed: {last}", licence)
    print(f"  FAIL  {urls[0]}\n        {last}")
    return False


def stac_asset(collection, pattern):
    """Latest asset of a geo.admin.ch STAC collection whose key matches pattern."""
    for ver in ("v1", "v0.9"):
        url = f"https://data.geo.admin.ch/api/stac/{ver}/collections/{collection}/items?limit=100"
        try:
            items = json.loads(fetch(url))["features"]
        except Exception:  # noqa: BLE001
            continue
        items.sort(key=lambda f: (f.get("properties", {}).get("datetime") or "", f["id"]))
        for item in reversed(items):
            for key, asset in item.get("assets", {}).items():
                if re.search(pattern, key, re.I):
                    return asset["href"], key
    return None, None


def bfs_assets(order_nr):
    """FSO asset numbers for an FSO order number (e.g. ag-b-00.03-vz2025statpop), newest first."""
    try:
        raw = fetch(f"https://dam-api.bfs.admin.ch/hub/api/dam/assets?orderNr={order_nr}", timeout=60)
        ids = re.findall(r'"(?:asset|id)"\s*:\s*"?(\d{7,9})', raw.decode("utf-8", "ignore"))
        return sorted(set(ids), key=int, reverse=True)
    except Exception:  # noqa: BLE001
        return []


# ---------------------------------------------------------------- sources
def bfe():
    print("\n[bfe] Charging stations (SFOE / ich-tanke-strom.ch)")
    lic = "opendata.swiss terms_by_ask: reference required, commercial use with permission"
    base = "https://data.geo.admin.ch/ch.bfe.ladestellen-elektromobilitaet"
    save("bfe", f"{base}/data/oicp/ch.bfe.ladestellen-elektromobilitaet.json",
         "bfe_charging/stations_static.json", lic)

    print("\n[bfe] Charging demand scenarios per municipality (incl. home-charging availability)")
    lic2 = "opendata.swiss terms_by"
    base2 = "https://data.geo.admin.ch/ch.bfe.ladebedarfswelt/ladebedarfswelt/ladebedarfswelt-{}_2056.csv.zip"
    for part, title in (("fahrzeuge", "Fahrzeuge"), ("energie", "Energie"), ("verfuegbarkeit", "Ladeverf_gbarkeit"),
                        ("ladepunkte", "Ladepunkte"), ("weitere", "Weitere")):
        save("bfe", base2.format(part),
             f"bfe_demand_scenarios/Weiterf_hrende_Informationen_{title}.csv.zip", lic2)


def zenodo(record, pattern, folder, lic, source):
    try:
        files = json.loads(fetch(f"https://zenodo.org/api/records/{record}"))["files"]
    except Exception as e:  # noqa: BLE001
        log(source, folder, f"https://zenodo.org/records/{record}", 0, f"failed: {e}", lic)
        print(f"  FAIL  zenodo record {record}: {e}")
        return False
    hit = False
    for f in files:
        if re.search(pattern, f["key"], re.I):
            hit |= save(source, f["links"]["self"], Path(folder) / f["key"], lic)
    return hit


def traffic():
    print("\n[traffic] Modelled daily traffic on every road segment (ARE, NPVM 2017+)")
    lic = "free use, source required (ARE, VM-UVEK)"
    dest = ROOT / "traffic_npvm" / "Belastungswerte_Strasse_Schweiz_NPVM_2017+.gpkg"
    if dest.exists() and dest.stat().st_size > 0 and not FORCE:
        print(f"  skip  {dest.relative_to(ROOT)}  (already there)")
        log("traffic", dest.relative_to(ROOT), "https://zenodo.org/records/7649359", dest.stat().st_size,
            "ok (existing)", lic)
    elif not zenodo("7649359", r"Strasse.*\.gpkg$", "traffic_npvm", lic, "traffic"):
        href, key = stac_asset("ch.are.belastung-personenverkehr-strasse", r"gpkg|zip|shp")
        if href:
            save("traffic", href, Path("traffic_npvm") / key, lic)

def geo():
    print("\n[geo] Municipal boundaries (swissBOUNDARIES3D, GeoPackage)")
    href, key = stac_asset("ch.swisstopo.swissboundaries3d", r"2056.*gpkg")
    if href:
        save("geo", href, Path("boundaries") / key, "swisstopo open data, reference required")
    else:
        log("geo", "boundaries", "ch.swisstopo.swissboundaries3d", 0, "failed: STAC lookup", "swisstopo")
        print("  note  manual: https://www.swisstopo.admin.ch/de/landschaftsmodell-swissboundaries3d")

    print("\n[geo] Population per hectare (FSO STATPOP geodata, newest available)")
    ids = []
    for year in (2025, 2024, 2023):
        ids += bfs_assets(f"ag-b-00.03-vz{year}statpop")
    ids.append("27965868")  # STATPOP geodata 2022 (known asset number)
    urls = [f"https://dam-api.bfs.admin.ch/hub/api/dam/assets/{i}/master" for i in dict.fromkeys(ids)]
    save("geo", urls, Path("population_statpop") / "statpop_hectare.zip", "FSO, terms by ask (free for study)")


def costs():
    print("\n[costs] Reference documents for the business case")
    save("costs", "https://agora-verkehrswende.de/fileadmin/Projekte/2022/Ladeinfrastruktur/Tab_1/74_Ladeinfrastruktur_Tab-1.pdf",
         "costs/agora_cost_per_charging_point.pdf", "Agora Verkehrswende, cite as source")
    nidau = "https://www.nidau.ch/politik/stadtrat/protokolle-des-stadrats/"
    for path, name in (
        ("stadtrat-2022/ftw-simplelayout-filelistingblock-2/a-sr-20220616-oeffentliche-schnellladestation.pdf",
         "nidau_2022_approved_project.pdf"),
        ("stadtrat-2025/ftw-simplelayout-filelistingblock-1/2-offentliche-schnellladestation-kreditabrechnung.pdf",
         "nidau_2025_final_cost_and_2024_usage.pdf"),
    ):
        u = nidau + path
        save("costs", [u + "/at_download/file", u + "/@@download/file", u + "/download", u],
             f"costs/{name}", "public council document, cite as source", headers=BROWSER_UA)


def elcom():
    """Download the latest ElCom municipality tariffs for commercial C2-C5 categories."""
    print("\n[elcom] Electricity tariffs per municipality / network operator")
    lic = "ElCom, Open-Use terms (LINDAS dataset electricityprice@elcom)"
    endpoint = "https://lindas.admin.ch/query"
    graph = "https://lindas.admin.ch/elcom/electricityprice"
    dimension = "https://energy.ld.admin.ch/elcom/electricityprice/dimension/"
    categories = {
        f"https://energy.ld.admin.ch/elcom/electricityprice/category/C{n}"
        for n in range(2, 6)
    }

    def sparql(query):
        url = endpoint + "?" + urlencode({
            "query": query,
            "format": "application/sparql-results+json",
        })
        body = fetch(url, timeout=180, headers={
            "Accept": "application/sparql-results+json",
            "User-Agent": "HSG-BADS-student-project/1.0 (EV charging gap analysis)",
        })
        return json.loads(body)["results"]["bindings"]

    try:
        year_query = f"""
            PREFIX cube: <https://cube.link/>
            PREFIX d: <{dimension}>
            SELECT DISTINCT ?period
            FROM <{graph}>
            WHERE {{ ?observation a cube:Observation; d:period ?period }}
        """
        years = sorted(
            int(row["period"]["value"])
            for row in sparql(year_query)
            if row["period"]["value"].isdigit()
            and int(row["period"]["value"]) <= time.gmtime().tm_year
        )
    except Exception as e:  # noqa: BLE001
        log("elcom", "business/energy_price_municipality.csv", endpoint, 0,
            f"failed: LINDAS year lookup: {e}", lic)
        print(f"  FAIL  ElCom LINDAS year lookup: {e}")
        return

    if not years:
        log("elcom", "business/energy_price_municipality.csv", endpoint, 0,
            "failed: no ElCom tariff years at or before current year", lic)
        print("  FAIL  no ElCom tariff years at or before current year")
        return

    year = years[-1]
    values = " ".join(f"<{category}>" for category in sorted(categories))
    query = f"""
        PREFIX cube: <https://cube.link/>
        PREFIX d: <{dimension}>
        SELECT ?municipality ?period ?category ?total
        FROM <{graph}>
        WHERE {{
            ?observation a cube:Observation;
                d:municipality ?municipality;
                d:period ?period;
                d:category ?category;
                d:total ?total.
            VALUES ?category {{ {values} }}
            FILTER(STR(?period) = "{year}")
        }}
    """
    try:
        bindings = sparql(query)
        if not bindings:
            raise ValueError(f"no C2-C5 tariff rows returned for {year}")

        grouped = {}
        omitted_zero_prices = 0
        for row in bindings:
            bfs_text = row["municipality"]["value"].rsplit("/", 1)[-1]
            category = row["category"]["value"].rsplit("/", 1)[-1]
            if not bfs_text.isdigit() or category not in {f"C{n}" for n in range(2, 6)}:
                continue
            # ElCom's total tariff measure is in rappen/kWh and excludes VAT.
            price_chf = float(row["total"]["value"]) / 100.0
            if price_chf <= 0:
                omitted_zero_prices += 1
                continue
            grouped.setdefault((int(bfs_text), int(row["period"]["value"]), category), []).append(price_chf)

        rows_out = []
        for (bfs, tariff_year, category), prices in grouped.items():
            prices.sort()
            middle = len(prices) // 2
            median_price = (prices[middle] if len(prices) % 2
                            else (prices[middle - 1] + prices[middle]) / 2.0)
            rows_out.append((bfs, tariff_year, category, round(median_price, 6)))
        rows_out.sort()
        if not rows_out:
            raise ValueError("SPARQL results did not contain usable municipality/category rows")

        raw_dir = ROOT / "elcom"
        raw_dir.mkdir(parents=True, exist_ok=True)
        raw_path = raw_dir / f"electricityprice_{year}_C2-C5.json"
        raw_path.write_text(json.dumps({"results": {"bindings": bindings}}, ensure_ascii=False),
                            encoding="utf-8")
        log("elcom", raw_path.relative_to(ROOT), endpoint, raw_path.stat().st_size, "ok", lic)

        normalized = ROOT / "business" / "energy_price_municipality.csv"
        normalized.parent.mkdir(parents=True, exist_ok=True)
        with normalized.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["bfs_nummer", "jahr", "kategorie", "chf_per_kwh_excl_vat"])
            writer.writerows(rows_out)
        log("elcom", normalized.relative_to(ROOT), endpoint, normalized.stat().st_size,
            f"ok ({len(rows_out)} municipality/category rows; median over {len(bindings)} tariff records; "
            f"excluded {omitted_zero_prices} zero-price records; year {year})",
            lic)
        print(f"  ok    {normalized.relative_to(ROOT)}  "
              f"({len(rows_out)} municipality/category rows; tariff year {year}; "
              f"excluded {omitted_zero_prices} zero-price records)")
    except Exception as e:  # noqa: BLE001
        log("elcom", "business/energy_price_municipality.csv", endpoint, 0,
            f"failed: LINDAS tariff query/normalization: {e}", lic)
        print(f"  FAIL  ElCom LINDAS tariff query/normalization: {e}")


def extra():
    """STATENT (model since B-v2.3) and public transport classes (scripts/extra_features.py); only with --only."""
    print("\n[extra] Jobs per hectare (FSO STATENT geodata, newest available)")
    ids = []
    for year in (2025, 2024, 2023):
        ids += bfs_assets(f"ag-b-00.03-22-STATENT{year}")
    ids.append("36073031")  # STATENT geodata 2023 (known asset number)
    urls = [f"https://dam-api.bfs.admin.ch/hub/api/dam/assets/{i}/master" for i in dict.fromkeys(ids)]
    save("extra", urls, Path("statent") / "statent_hectare.zip", "FSO, terms by ask (free for study)")

    print("\n[extra] Public transport quality classes (ARE, GeoPackage)")
    href, key = stac_asset("ch.are.gueteklassen_oev", r"2056.*gpkg")
    if href:
        save("extra", href, Path("oev_gueteklassen") / key, "ARE open data, reference required")
    else:
        log("extra", "oev_gueteklassen", "ch.are.gueteklassen_oev", 0, "failed: STAC lookup", "ARE")


SOURCES = {"bfe": bfe, "traffic": traffic, "geo": geo, "costs": costs, "elcom": elcom, "extra": extra}
ON_REQUEST = {"extra"}  # only with --only


def write_manifest():
    """Merge this run into data/_manifest.csv: one row per file, newest attempt wins."""
    path = ROOT / "_manifest.csv"
    header = ["source", "file", "url", "bytes", "status", "licence"]
    rows = {}
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            for r in csv.reader(fh):
                if r and r != header and len(r) == 6:
                    rows[(r[0], r[1])] = r
    for r in LOG:
        rows[(r[0], r[1])] = [str(x) for x in r]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(sorted(rows.values()))
    return path


def main():
    global FORCE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=SOURCES, help="download only these sources")
    ap.add_argument("--force", action="store_true", help="download again even if a file already exists")
    args = ap.parse_args()
    FORCE = args.force

    chosen = args.only or [s for s in SOURCES if s not in ON_REQUEST]
    ROOT.mkdir(exist_ok=True)
    for name in chosen:
        SOURCES[name]()

    manifest = write_manifest()
    failed = [r for r in LOG if str(r[4]).startswith("failed")]
    print(f"\nDone: {len(LOG) - len(failed)} ok, {len(failed)} failed. Log: {manifest}")
    for r in failed:
        print(f"  failed: {r[0]:8} {r[1]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
