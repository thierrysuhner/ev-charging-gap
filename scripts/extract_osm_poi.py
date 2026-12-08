#!/usr/bin/env python3
"""Extract comparable food and beverage POIs from Switzerland's OSM PBF."""
import csv
import sys
from pathlib import Path

import osmium
import pandas as pd
from pyproj import Transformer

_HERE = Path(__file__).resolve().parent
ROOT = (_HERE.parent if _HERE.name == "scripts" else _HERE) / "data"
OUT = ROOT / "lv95"
PBF = ROOT / "osm" / "switzerland-latest.osm.pbf"
OUTFILE = OUT / "osm_poi_food_and_beverage_services.csv"
CH_BOX = (2_480_000, 2_840_000, 1_070_000, 1_300_000)
FOOD_AMENITIES = {
    "bar", "biergarten", "cafe", "fast_food", "food_court", "ice_cream",
    "pub", "restaurant",
}
FOOD_SHOPS = {
    "bakery", "beverages", "butcher", "cheese", "chocolate", "coffee",
    "confectionery", "deli", "pastry", "tea",
}
HEADER = ["osm_type", "osm_id", "E", "N", "cell_e", "cell_n", "cell_id"]
TO_LV95 = Transformer.from_crs("EPSG:4326", "EPSG:2056", always_xy=True)


def is_food(tags):
    """Use explicit OSM tags with a close food-service or food-retail meaning."""
    return (
        tags.get("amenity") in FOOD_AMENITIES
        or tags.get("shop") in FOOD_SHOPS
    )


def _cell_fields(e, n):
    cell_e, cell_n = int(e // 1000), int(n // 1000)
    return cell_e, cell_n, f"{cell_e}_{cell_n}"


class PoiExtractor(osmium.SimpleHandler):
    def __init__(self, writer):
        super().__init__()
        self.writer = writer
        self.count = 0

    def _write(self, kind, oid, lon, lat):
        e, n = TO_LV95.transform(lon, lat)
        if not (CH_BOX[0] <= e <= CH_BOX[1] and CH_BOX[2] <= n <= CH_BOX[3]):
            return
        cell_e, cell_n, cell_id = _cell_fields(e, n)
        self.writer.writerow([kind, oid, round(e, 1), round(n, 1), cell_e, cell_n, cell_id])
        self.count += 1

    def node(self, node):
        if node.location.valid() and is_food(node.tags):
            self._write("node", node.id, node.location.lon, node.location.lat)

    def way(self, way):
        if not is_food(way.tags):
            return
        points = [(node.lon, node.lat) for node in way.nodes if node.location.valid()]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        if points:
            lon = sum(point[0] for point in points) / len(points)
            lat = sum(point[1] for point in points) / len(points)
            self._write("way", way.id, lon, lat)


def extract():
    if not PBF.exists():
        if __package__:
            from . import extract_osm
        else:
            import extract_osm
        extract_osm.download()
    if not PBF.exists():
        raise FileNotFoundError(f"OSM download did not create {PBF}")

    OUT.mkdir(parents=True, exist_ok=True)
    with OUTFILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(HEADER)
        handler = PoiExtractor(writer)
        handler.apply_file(str(PBF), locations=True)
    if handler.count == 0:
        raise ValueError(f"No mapped OSM food POIs were found in {PBF}")
    check = pd.read_csv(OUTFILE, usecols=["E", "N", "cell_id"])
    if check[["E", "N", "cell_id"]].isna().any().any():
        raise ValueError(f"Invalid LV95 coordinates written to {OUTFILE}")
    return handler.count


def main():
    count = extract()
    print(f"{OUTFILE.relative_to(ROOT)}: {count:,} mapped food/beverage POIs")


if __name__ == "__main__":
    main()
