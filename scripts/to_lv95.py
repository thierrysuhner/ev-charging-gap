#!/usr/bin/env python3
"""
Put every point data set into the Swiss coordinate system LV95 (EPSG:2056) and give each point
its 1 km cell: cell_e = floor(E / 1000), cell_n = floor(N / 1000), cell_id = "<cell_e>_<cell_n>".
STATPOP, the NPVM traffic file and swissBOUNDARIES3D are already in LV95 (STATPOP's E_KOORD/N_KOORD
are the south-west corners of the hectares, so floor(E_KOORD / 1000) gives the same cells).

Output in data/lv95/
  charging_points.csv   one row per charging point (EVSE) from the SFOE data, flattened:
                        operator, station, address, max power kW, AC/DC, plugs, E, N, cell
  osm_<layer>.csv       the five OpenStreetMap layers with E, N, cell

Run:   python3 scripts/to_lv95.py
Needs pandas. Uses pyproj if installed (exact); otherwise the swisstopo approximation (about 1 m).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
ROOT = (_HERE.parent if _HERE.name == "scripts" else _HERE) / "data"  # project/data, also from scripts/
OUT = ROOT / "lv95"
CH_BOX = (2_480_000, 2_840_000, 1_070_000, 1_300_000)  # E min, E max, N min, N max of Switzerland

try:
    from pyproj import Transformer
    _T = Transformer.from_crs("EPSG:4326", "EPSG:2056", always_xy=True)

    def to_lv95(lat, lon):
        e, n = _T.transform(np.asarray(lon, float), np.asarray(lat, float))
        return np.asarray(e), np.asarray(n)
    METHOD = "pyproj (exact)"
except ImportError:
    def to_lv95(lat, lon):
        """swisstopo approximation formulas WGS84 -> LV95 (accuracy about 1 m)."""
        p = (np.asarray(lat, float) * 3600 - 169028.66) / 10000
        l = (np.asarray(lon, float) * 3600 - 26782.5) / 10000
        e = 2600072.37 + 211455.93 * l - 10938.51 * l * p - 0.36 * l * p ** 2 - 44.54 * l ** 3
        n = (1200147.07 + 308807.95 * p + 3745.25 * l ** 2 + 76.63 * p ** 2
             - 194.56 * l ** 2 * p + 119.79 * p ** 3)
        return e, n
    METHOD = "swisstopo approximation (about 1 m)"


def add_cells(df, lat="lat", lon="lon"):
    df = df.copy()
    ok = df[lat].notna() & df[lon].notna()
    e, n = to_lv95(df.loc[ok, lat], df.loc[ok, lon])
    df.loc[ok, "E"], df.loc[ok, "N"] = np.round(e, 1), np.round(n, 1)
    df["cell_e"] = np.floor(df["E"] / 1000).astype("Int64")
    df["cell_n"] = np.floor(df["N"] / 1000).astype("Int64")
    df["cell_id"] = df["cell_e"].astype(str) + "_" + df["cell_n"].astype(str)
    df.loc[~ok, "cell_id"] = pd.NA
    inside = df["E"].between(CH_BOX[0], CH_BOX[1]) & df["N"].between(CH_BOX[2], CH_BOX[3])
    df["in_switzerland_box"] = inside
    return df


# ------------------------------------------------------------- SFOE charging points
def _latlon(geo):
    """OICP GeoCoordinates in Google ("lat lon"), DecimalDegree or plain lat/lon form."""
    if not isinstance(geo, dict):
        return None, None
    try:
        if "Google" in geo:
            lat, lon = str(geo["Google"]).replace(",", " ").split()[:2]
            return float(lat), float(lon)
        dd = geo.get("DecimalDegree") or geo
        return float(dd.get("Latitude") or dd.get("latitude")), float(dd.get("Longitude") or dd.get("longitude"))
    except (TypeError, ValueError, AttributeError):
        return None, None


def _text(v):
    if isinstance(v, dict):
        if "value" in v:  # OICP multilingual text: {"lang": "de", "value": "..."}
            return str(v["value"])
        return v.get("de") or v.get("en") or next((x for x in v.values() if isinstance(x, str)), "")
    if isinstance(v, list):
        return "|".join(_text(x) for x in v if x)
    return "" if v is None else str(v)


def _get(d, name):
    """Field of a dict regardless of spelling (PowerType, powertype, power_type ...)."""
    if not isinstance(d, dict):
        return None
    key = name.lower().replace("_", "")
    return next((v for k, v in d.items() if k.lower().replace("_", "") == key), None)


DC_PLUGS = ("CCS", "CHADEMO", "COMBO", "DC", "TESLA SUPERCHARGER")


def _dc(types, plugs, power):
    """DC charging point? Power type first, then plug names, then power above 43 kW (AC maximum)."""
    if types:
        return any("DC" in t.upper() for t in types), "power type"
    if plugs:
        return any(k in plugs.upper() for k in DC_PLUGS), "plug"
    if power == power:  # not NaN
        return power > 43, "power > 43 kW"
    return False, "unknown"


def charging_points():
    src = ROOT / "bfe_charging" / "stations_static.json"
    if not src.exists():
        print("  missing data/bfe_charging/stations_static.json (run python3 scripts/download_ev_data.py --only bfe)")
        return
    js = json.loads(src.read_bytes())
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
            plugs = _text(_get(r, "Plugs"))
            max_kw = max(powers) if powers and max(powers) > 0 else np.nan
            is_dc, dc_source = _dc(types, plugs, max_kw)
            addr = r.get("Address") or {}
            rows.append({
                "evse_id": r.get("EvseID"),
                "station_id": r.get("ChargingStationId"),
                "pool_id": r.get("ChargingPoolID"),
                "operator_id": op.get("OperatorID"),
                "operator": op.get("OperatorName"),
                "name": _text(r.get("ChargingStationNames")),
                "street": " ".join(x for x in (_text(addr.get("Street")), _text(addr.get("HouseNum"))) if x),
                "postal_code": _text(addr.get("PostalCode")),
                "city": _text(addr.get("City")),
                "max_power_kw": max_kw,
                "dc": is_dc,
                "dc_from": dc_source,
                "power_types": "|".join(types),
                "plugs": plugs,
                "accessibility": _text(r.get("Accessibility")),
                "open_24h": r.get("IsOpen24Hours"),
                "delta_type": r.get("deltaType"),
                "lat": lat, "lon": lon,
            })
    df = pd.DataFrame(rows)
    df = add_cells(df)
    out = df["E"].notna() & ~df["in_switzerland_box"]
    if out.any():
        swapped = add_cells(df.loc[out].rename(columns={"lat": "lon", "lon": "lat"}))
        fix = swapped["in_switzerland_box"]
        df.loc[swapped.index[fix], ["lat", "lon"]] = swapped.loc[fix, ["lat", "lon"]].to_numpy()
        df = add_cells(df.drop(columns=["E", "N", "cell_e", "cell_n", "cell_id", "in_switzerland_box"]))
        print(f"  {out.sum()} points outside Switzerland; {fix.sum()} fixed by swapping lat/lon")
        rest = df[df["E"].notna() & ~df["in_switzerland_box"]]
        if len(rest):
            print(f"  still outside ({len(rest)}), filter with in_switzerland_box == True:")
            print(rest[["operator", "city", "lat", "lon"]].head(10).to_string(index=False))
    df.to_csv(OUT / "charging_points.csv", index=False)
    no_xy = df["E"].isna().sum()
    print(f"  charging_points.csv: {len(df):,} points at {df['station_id'].nunique():,} stations, "
          f"{df['cell_id'].nunique():,} cells; without coordinates: {no_xy}; "
          f"outside Switzerland box: {(~df['in_switzerland_box'] & df['E'].notna()).sum()}")
    q = df["max_power_kw"].quantile([0, .25, .5, .75, .95, 1]).round(1).to_dict()
    print(f"  power kW: {df['max_power_kw'].notna().sum():,} with value; quantiles {q}")
    print(f"  DC points: {df['dc'].sum():,}; decided by: {df['dc_from'].value_counts().to_dict()}")
    print(f"  power types: {df['power_types'].replace('', np.nan).value_counts().head(6).to_dict()}")
    plug_counts = df["plugs"].str.split("|").explode().replace("", np.nan).value_counts().head(8).to_dict()
    print(f"  plugs: {plug_counts}")


# ------------------------------------------------------------- OSM
def osm_layers():
    for f in sorted((ROOT / "osm").glob("*.csv")):
        df = add_cells(pd.read_csv(f, low_memory=False))
        name = "osm_" + f.stem.replace("_osm", "") + ".csv"
        df.to_csv(OUT / name, index=False)
        print(f"  {name}: {len(df):,} features in {df['cell_id'].nunique():,} cells; "
              f"outside Switzerland box: {(~df['in_switzerland_box']).sum()}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"conversion: {METHOD}")
    print("[charging points]")
    charging_points()
    print("[OpenStreetMap]")
    osm_layers()


if __name__ == "__main__":
    main()
