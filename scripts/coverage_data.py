#!/usr/bin/env python3
"""
EVs per hectare that cannot charge at home, and those that can charge neither at home nor at work, for the
"Coverage" view of the app (app/backend/coverage.py, docs/methodology.md).

The SFOE charging demand data give both shares per municipality (scenario Flexibel, 2025):
  Anteil_BEV_kein_Heim_Gemeinden.csv                 no home charging (also in cells.parquet)
  Anteil_BEV_weder_Heim_noch_Arbeit_Gemeinden.csv    neither home nor workplace charging
EVs are split over the inhabited hectares of a municipality by residents, exactly as in build_cells.py
(same municipality per hectare, same mergers, same BEV stock), so ev_no_home matches data/cells/hectares.parquet.

Reads   data/population_statpop/statpop_hectare.zip, data/boundaries/swissboundaries3d_*.gpkg.zip,
        data/bfe_demand_scenarios/*.zip
Writes  data/app/coverage_hectares.parquet   one row per hectare with EVs: E, N (hectare centre, LV95),
                                             ev_no_home, ev_no_home_work

Run:   python3 -I scripts/coverage_data.py      (a few seconds; geopandas for the municipality of each hectare)
"""
from __future__ import annotations

import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
PROJECT = _HERE.parent if _HERE.name == "scripts" else _HERE
sys.path.insert(0, str(PROJECT / "scripts"))
sys.path.insert(0, str(PROJECT / "app" / "backend"))

from build_cells import (AVAILABILITY_ZIP, YEAR, hectare_values, hectares, log,  # noqa: E402
                         read_municipalities, sfoe_municipal_values)
from municipalities import BASELINE_SCENARIO, BFS_PREDECESSORS, SCENARIO_COLUMNS  # noqa: E402
from charging_data import ROOT  # noqa: E402

OUT = ROOT / "app" / "coverage_hectares.parquet"
NEITHER_FILE = "Anteil_BEV_weder_Heim_noch_Arbeit_Gemeinden.csv"


def neither_share(stock_bev: pd.Series, current_bfs: set[int]) -> pd.Series:
    """
    Share of BEVs that can charge neither at home nor at work per current (2026) municipality, scenario as in
    the model (Flexibel). Merged municipalities: BEV-weighted over their predecessors, as in build_cells.py.
    """
    scenario = next(k for k, v in SCENARIO_COLUMNS.items() if v == BASELINE_SCENARIO)
    with zipfile.ZipFile(AVAILABILITY_ZIP) as z, z.open(NEITHER_FILE) as f:
        df = pd.read_csv(f)
    s = df[df["Jahr"].eq(YEAR) & df["Ladewelt"].eq(scenario)].set_index("Region_ID")["Anteil_weder_Heim_noch_Arbeit"]
    src = pd.DataFrame({"share": s}).join(stock_bev.rename("BEV").astype(float), how="outer")
    src["BEV"] = src["BEV"].fillna(0.0)
    missing = src[(src["BEV"] > 0) & src["share"].isna()]
    if len(missing):  # a missing share must not silently become 0
        raise ValueError(f"no home-or-work shares for Region_IDs with BEV stock: {missing.index.tolist()}")
    to_current = {s: cur for cur, srcs in BFS_PREDECESSORS.items() for s in srcs}
    src["bfs_nummer"] = [to_current.get(int(i), int(i)) for i in src.index]
    src["w"] = src["BEV"].where(src["BEV"] > 0, 1e-9)
    src["ws"] = src["share"].fillna(0) * src["w"]
    g = src[src["bfs_nummer"].isin(current_bfs)].groupby("bfs_nummer")[["ws", "w"]].sum()
    return (g["ws"] / g["w"]).rename("share_no_home_work")


def bev_stock() -> pd.Series:
    """BEV stock per SFOE Region_ID (the weights of the merger step)."""
    from build_cells import VEHICLES_ZIP
    with zipfile.ZipFile(VEHICLES_ZIP) as z, z.open("Fahrzeugbestand_PW_Gemeinden.csv") as f:
        veh = pd.read_csv(f)
    veh = veh[veh["Jahr"].eq(YEAR) & veh["Antrieb"].eq("BEV")]
    return veh.set_index("Region_ID")["Anzahl_Fahrzeugbestand_Personenwagen"]


def build() -> pd.DataFrame:
    """Hectares with EVs without home charging, and without home or work charging."""
    t0 = time.time()
    munis = read_municipalities()
    current = set(munis["bfs_nummer"])
    mv, _ = sfoe_municipal_values(current)
    mv = mv.merge(neither_share(bev_stock(), current), on="bfs_nummer", how="left")
    log(f"SFOE shares for {len(mv):,} municipalities", t0)
    h, _ = hectares(munis)
    h = hectare_values(h, mv)
    log(f"{len(h):,} inhabited hectares", t0)
    no_home = h["ev_bev"] * h["share_no_home_charging"].fillna(0)
    # the neither-share can never exceed the no-home share (a car that charges at home is not counted)
    neither = h["ev_bev"] * np.minimum(h["share_no_home_work"].fillna(0), h["share_no_home_charging"].fillna(0))
    out = pd.DataFrame({"E": (h["E_KOORD"] + 50).astype("int32"), "N": (h["N_KOORD"] + 50).astype("int32"),
                        "ev_no_home": no_home.astype("float32"), "ev_no_home_work": neither.astype("float32")})
    return out[out["ev_no_home"] > 0].sort_values(["E", "N"]).reset_index(drop=True)


def main() -> None:
    out = build()
    ref = ROOT / "cells" / "hectares.parquet"
    if ref.exists():  # same allocation as the cell table
        r = pd.read_parquet(ref, columns=["ev_no_home"])
        print(f"check: ev_no_home {out['ev_no_home'].sum():,.0f} here, {r['ev_no_home'].sum():,.0f} in {ref.name}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT, index=False, compression="zstd")
    print(f"wrote {OUT.relative_to(ROOT.parent)}: {len(out):,} hectares, "
          f"{out['ev_no_home'].sum():,.0f} EVs without home charging, "
          f"{out['ev_no_home_work'].sum():,.0f} without home or work charging, "
          f"{OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
