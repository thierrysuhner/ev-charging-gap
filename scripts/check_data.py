#!/usr/bin/env python3
"""
Quick look at what download_ev_data.py fetched: size, rows, columns, time span.
Run from the project folder:  python3 scripts/check_data.py  > check_output.txt
Needs pandas.
"""
import json
import zipfile
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
ROOT = (_HERE.parent if _HERE.name == "scripts" else _HERE) / "data"  # project/data, also from scripts/
pd.set_option("display.width", 160, "display.max_columns", 20)


def head(title):
    print("\n" + "=" * 80 + f"\n{title}\n" + "=" * 80)


head("SFOE charging stations")
static = ROOT / "bfe_charging" / "stations_static.json"
if static.exists():
    raw = static.read_bytes()
    print(f"stations_static.json: {len(raw) / 1e6:.1f} MB, starts with {raw[:20]!r}")
    try:
        js = json.loads(raw)
        ops = js.get("EVSEData", [])
        recs = [r for o in ops for r in o.get("EVSEDataRecord", [])]
        print(f"operators: {len(ops)}, charging points (EVSE records): {len(recs):,}")
        if recs:
            print("fields of one record:", sorted(recs[0].keys()))
    except Exception as e:  # noqa: BLE001
        print("could not parse JSON:", e)

head("SFOE charging demand scenarios (zip contents)")
for z in sorted((ROOT / "bfe_demand_scenarios").glob("*.zip")):
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist()[:3]:
            with zf.open(n) as fh:
                first = fh.readline().decode("utf-8", "ignore").strip()
            print(f"{z.name} -> {n}\n    header: {first[:300]}")
        for n in zf.namelist():
            if n.endswith("_Gemeinden.csv"):
                with zf.open(n) as fh:
                    df = pd.read_csv(fh)
                vals = {c: sorted(df[c].dropna().unique().tolist())[:12] for c in ("Jahr", "Ladewelt", "Antrieb")
                        if c in df.columns}
                print(f"    {n}: {len(df):,} rows, {df['Region_ID'].nunique() if 'Region_ID' in df else '?'} regions, {vals}")

head("Other files")
for sub in ("traffic_npvm", "boundaries", "population_statpop", "osm", "costs"):
    for f in sorted((ROOT / sub).glob("*")):
        extra = ""
        if f.suffix == ".csv":
            extra = f", {sum(1 for _ in f.open(encoding='utf-8', errors='ignore')) - 1:,} rows"
        print(f"{sub}/{f.name}: {f.stat().st_size / 1e6:.1f} MB{extra}")

for z in sorted((ROOT / "population_statpop").glob("*.zip")):
    with zipfile.ZipFile(z) as zf:
        print(f"{z.name} contains: {zf.namelist()[:10]}")

head("Failed downloads (from _manifest.csv)")
man = ROOT / "_manifest.csv"
if man.exists():
    m = pd.read_csv(man)
    bad = m[m["status"].astype(str).str.startswith("failed")]
    print(bad[["source", "file", "url", "status"]].to_string(index=False, max_colwidth=90) if len(bad) else "none")
