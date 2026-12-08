#!/usr/bin/env python3
"""
OpenStreetMap layers without the (often overloaded) Overpass servers:
downloads the Switzerland extract from Geofabrik once and filters it locally.

Run:   pip install osmium
       python3 scripts/extract_osm.py

Writes data/osm/<layer>.csv with the same columns as download_ev_data.py:
parking_public, parking_customers, supermarkets, fuel_stations, charging_stations_osm.
Nodes and ways are included (ways as the centre of their points); multipolygon relations
are skipped, which affects only a few large car parks.
"""
import csv
import hashlib
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

try:
    import osmium
except ImportError:
    sys.exit("Please install pyosmium first:  pip install osmium")

_HERE = Path(__file__).resolve().parent
ROOT = (_HERE.parent if _HERE.name == "scripts" else _HERE) / "data"  # project/data, also from scripts/
OSM = ROOT / "osm"
PBF = OSM / "switzerland-latest.osm.pbf"
URL = "https://download.geofabrik.de/europe/switzerland-latest.osm.pbf"
UA = {"User-Agent": "HSG-BADS-student-project/1.0 (EV charging gap analysis)"}
HEADER = ["osm_type", "osm_id", "lat", "lon", "name", "operator", "brand", "capacity", "access",
          "parking", "fee", "opening_hours"]


def layer_of(tags):
    """Which output file a feature belongs to (or None)."""
    amenity, shop = tags.get("amenity"), tags.get("shop")
    if amenity == "parking":
        access = tags.get("access", "")
        if access == "customers":
            return "parking_customers"
        if access not in ("private", "no"):
            return "parking_public"
    elif amenity == "fuel":
        return "fuel_stations"
    elif amenity == "charging_station":
        return "charging_stations_osm"
    elif shop == "supermarket":
        return "supermarkets"
    return None


class Extract(osmium.SimpleHandler):
    def __init__(self, writers):
        super().__init__()
        self.writers = writers
        self.counts = {k: 0 for k in writers}

    def _write(self, layer, kind, oid, lat, lon, tags):
        self.writers[layer].writerow([kind, oid, f"{lat:.7f}", f"{lon:.7f}"] +
                                     [tags.get(t, "") for t in HEADER[4:]])
        self.counts[layer] += 1

    def node(self, n):
        if not len(n.tags):
            return
        layer = layer_of(n.tags)
        if layer and n.location.valid():
            self._write(layer, "node", n.id, n.location.lat, n.location.lon, n.tags)

    def way(self, w):
        layer = layer_of(w.tags)
        if not layer:
            return
        pts = [(nd.lat, nd.lon) for nd in w.nodes if nd.location.valid()]
        if len(pts) > 1 and pts[0] == pts[-1]:
            pts = pts[:-1]  # closed way: first point repeated at the end
        if pts:
            self._write(layer, "way", w.id, sum(p[0] for p in pts) / len(pts),
                        sum(p[1] for p in pts) / len(pts), w.tags)


def download():
    OSM.mkdir(parents=True, exist_ok=True)
    if PBF.exists():
        print(f"using existing {PBF.relative_to(ROOT)} ({PBF.stat().st_size / 1e6:.0f} MB)")
        return
    part = PBF.with_suffix(".part")
    print(f"downloading {URL}")
    md5 = hashlib.md5()
    with urlopen(Request(URL, headers=UA), timeout=120) as r, part.open("wb") as fh:
        total = int(r.headers.get("Content-Length") or 0)
        done, last = 0, time.time()
        while chunk := r.read(1 << 20):
            fh.write(chunk)
            md5.update(chunk)
            done += len(chunk)
            if time.time() - last > 5:
                print(f"  {done / 1e6:.0f} / {total / 1e6:.0f} MB")
                last = time.time()
    try:
        with urlopen(Request(URL + ".md5", headers=UA), timeout=60) as r:
            expected = r.read().decode().split()[0]
        if expected != md5.hexdigest():
            part.unlink()
            sys.exit("download corrupted (MD5 mismatch); please run again")
        print("  checksum ok")
    except OSError:
        print("  (could not fetch checksum, skipping the check)")
    part.rename(PBF)


def main():
    download()
    layers = ["parking_public", "parking_customers", "supermarkets", "fuel_stations", "charging_stations_osm"]
    files = {k: (OSM / f"{k}.csv").open("w", newline="", encoding="utf-8") for k in layers}
    writers = {k: csv.writer(f) for k, f in files.items()}
    for w in writers.values():
        w.writerow(HEADER)
    print("filtering (a few minutes, needs about 2 GB of memory)...")
    t = time.time()
    h = Extract(writers)
    h.apply_file(str(PBF), locations=True)
    for f in files.values():
        f.close()
    print(f"done in {time.time() - t:.0f} s")
    for k, n in h.counts.items():
        print(f"  osm/{k}.csv: {n:,} features")


if __name__ == "__main__":
    main()
