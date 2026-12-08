"""
Small readers shared by build_cells.py and build_points.py that need only pandas (no geopandas,
pyogrio, shapely or the app config), so build_points.py and its tests run without the geo stack.

  charging_points()   SFOE charging points in the Swiss box, one row per evse_id
  read_wattradar()    wattradar measurement per charging point and week (zip from data/wattradar/)
  wattradar_rates(g)  occupied share, charges per day and out-of-service share of grouped point-weeks
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
ROOT = (_HERE.parent if _HERE.name == "scripts" else _HERE) / "data"
LV95 = ROOT / "lv95"
WATTRADAR = ROOT / "wattradar"


def charging_points() -> pd.DataFrame:
    """
    SFOE charging points with in_switzerland_box. A few evse_id are reported by two operators
    (6 of 17'978 rows, e.g. CH*SCH*EG1V1583931SCH); the first row is kept so each point counts once.
    """
    cp = pd.read_csv(LV95 / "charging_points.csv", low_memory=False)
    cp = cp[cp["in_switzerland_box"].astype(bool)]
    cp = cp.drop_duplicates("evse_id").copy()
    cp["dc"] = cp["dc"].astype(str).str.lower().eq("true")
    return cp


def read_wattradar() -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """
    wattradar.ch measurement per charging point and calendar week (zip as received by e-mail,
    data/wattradar/wattradar_ladepunkte_je_woche_kw*.zip). Returns (points, weeks):
      points  evse_id, bfs_nr, ladeart (AC/DC/HPC)
      weeks   evse_id, kw, messtage, belegte_stunden, ladungen, stunden_ausser_betrieb
    belegte_stunden = hours with a car at the point (polled every 3 min), summed over the week;
    ladungen = changes free -> occupied (lower bound). See LIESMICH.txt in the zip.
    """
    files = sorted(WATTRADAR.glob("wattradar_ladepunkte_je_woche_kw*.zip"))
    if not files:
        print("  wattradar: no zip in data/wattradar/, columns left out")
        return None
    with zipfile.ZipFile(files[-1]) as z:
        points = pd.read_csv(z.open("ladepunkte.csv"), encoding="utf-8-sig")
        weeks = pd.read_csv(z.open("ladepunkte_je_woche.csv"), encoding="utf-8-sig")
    print(f"  wattradar {files[-1].name}: {len(points):,} points, weeks {sorted(weeks['kw'].unique())}")
    return points, weeks


def wattradar_rates(g) -> pd.DataFrame:
    """
    Rates for a grouped frame of point-weeks. Occupancy and charges refer to the time the point was
    in service (measured hours minus hours out of service), so a broken point does not look free. Points never in service get NaN. Out-of-service share refers to
    all measured hours.
    """
    s = g[["messtage", "belegte_stunden", "ladungen", "stunden_ausser_betrieb"]].sum()
    hours = s["messtage"] * 24
    available = (hours - s["stunden_ausser_betrieb"]).where(lambda h: h > 0, np.nan)
    return pd.DataFrame({"occupied_share": (s["belegte_stunden"] / available).clip(upper=1),
                         "charges_per_day": s["ladungen"] / (available / 24),
                         "out_of_service_share": s["stunden_ausser_betrieb"] / hours})
