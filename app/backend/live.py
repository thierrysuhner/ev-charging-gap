"""
Live prediction for the user's own sites: reading a list of sites (CSV text or JSON records) and the fitted model
of scripts/live_model.py (bundle data/app/live/, written by scripts/export_app_data.py).

A site needs coordinates: lat/lon (WGS84) or E/N (LV95; LV03 is recognised by its size). Optional columns: name,
charger (ac_22, dc_50, dc_150, dc_350, or e.g. "DC 150 kW"; default from the request, "all" = every type), points
(charging points of the station), open_24h, access (free, paying, restricted), and the operator's own assumptions
capex_chf (investment per point), selling_price_chf_kwh, energy_price_chf_kwh. Column names are matched loosely
(ALIASES), so German headers and Excel exports with semicolons and decimal commas work too.

Problems are reported per row with a code (ROW_ERRORS); the frontend turns the codes into text.
"""
from __future__ import annotations

import importlib.util
import io
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
from pyproj import Transformer

from config import CHARGER_TYPES, PROJECT_DIR

log = logging.getLogger("app.live")

MAX_SITES = 1000          # input rows per request
MAX_CSV_CHARS = 1_000_000
ALL = "all"               # charger: one row per charger type
ACCESS = {"free": "Free publicly accessible", "paying": "Paying publicly accessible",
          "restricted": "Restricted access"}
OVERRIDES = ("capex_chf", "selling_price_chf_kwh", "energy_price_chf_kwh")
ROW_ERRORS = ("no_coordinates", "outside_switzerland", "outside_cells", "bad_charger", "bad_points", "bad_access",
              "bad_number")

# canonical column -> accepted names (lower case, other characters as "_")
ALIASES: dict[str, tuple[str, ...]] = {
    "name": ("name", "site", "site_name", "label", "id", "standort", "bezeichnung", "ort"),
    "lat": ("lat", "latitude", "breite", "breitengrad", "lat_wgs84"),
    "lon": ("lon", "lng", "long", "longitude", "laenge", "länge", "laengengrad", "längengrad", "lon_wgs84"),
    "e": ("e", "east", "easting", "x", "e_lv95", "x_lv95", "ost", "ostwert", "y_lv03"),
    "n": ("n", "north", "northing", "y", "n_lv95", "y_lv95", "nord", "nordwert", "x_lv03"),
    "coordinates": ("coordinates", "coords", "koordinaten", "lat_lon", "latlon"),
    "charger": ("charger", "charger_type", "type", "typ", "ladertyp", "power", "power_kw", "leistung",
                "leistung_kw", "kw"),
    "points": ("points", "station_points", "n_points", "charging_points", "ladepunkte", "anzahl_ladepunkte"),
    "open_24h": ("open_24h", "24h", "open24h", "rund_um_die_uhr"),
    "access": ("access", "accessibility", "zugang"),
    "capex_chf": ("capex_chf", "capex", "investment", "investment_chf", "investition", "investition_chf"),
    "selling_price_chf_kwh": ("selling_price_chf_kwh", "selling_price", "sale_price", "price", "price_chf_kwh",
                              "verkaufspreis", "verkaufspreis_chf_kwh"),
    "energy_price_chf_kwh": ("energy_price_chf_kwh", "energy_price", "electricity_price", "strompreis",
                             "strompreis_chf_kwh"),
}
# plausible coordinates of Switzerland
LAT, LON = (45.7, 47.9), (5.8, 10.6)
E95, N95 = (2.45e6, 2.9e6), (1.05e6, 1.32e6)
E03, N03 = (4.5e5, 9.0e5), (5.0e4, 3.2e5)

_TO_LV95 = Transformer.from_crs("EPSG:4326", "EPSG:2056", always_xy=True)
_TO_WGS84 = Transformer.from_crs("EPSG:2056", "EPSG:4326", always_xy=True)


class SitesError(ValueError):
    """The list of sites cannot be used at all (code for the frontend, e.g. no coordinate columns)."""

    def __init__(self, code: str, **info: Any):
        super().__init__(code)
        self.code, self.info = code, info


@dataclass
class Live:
    model: Any = None                  # live_model.LiveModel
    reason: str = "not loaded"
    meta: dict = field(default_factory=dict)

    @property
    def available(self) -> bool:
        return self.model is not None

    def summary(self) -> dict:
        m = self.meta
        return {"available": self.available, "reason": None if self.available else self.reason,
                "model_version": m.get("model_version"), "created": m.get("created"),
                "training_points": m.get("training_points"), "station_sizes": m.get("station_sizes"),
                "max_sites": MAX_SITES, "chargers": list(CHARGER_TYPES)}


# ------------------------------------------------------------------ loading the model
def _import_live_model(path: Path) -> ModuleType:
    """scripts/live_model.py by path, registered as `live_model` (its dataclasses and joblib look it up)."""
    spec = importlib.util.spec_from_file_location("live_model", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    except Exception:
        sys.modules.pop(spec.name, None)
        raise
    return mod


def load(root: Path, mock: bool = False) -> Live:
    """The live model from data/app/live/ (export_app_data.py); unavailable with test data or without the bundle."""
    if mock:
        return Live(reason="test data: the live model needs the real cells")
    folder = root / "app" / "live"
    if not (folder / "model.joblib").exists():
        return Live(reason="no live model (data/app/live/, written by scripts/export_app_data.py)")
    try:
        mod = _import_live_model(PROJECT_DIR / "scripts" / "live_model.py")
        model = mod.LiveModel.load(folder)
    except Exception as e:  # noqa: BLE001  (missing scikit-learn, other version, unreadable files)
        log.error("live model: cannot load %s (%s)", folder, e)
        return Live(reason=f"live model cannot be loaded: {e}")
    log.info("live model: %s, %d cells", model.model_version, len(model.cells))
    return Live(model=model, reason="", meta=dict(model.meta))


# ------------------------------------------------------------------ reading the sites
def _key(name: Any) -> str:
    return re.sub(r"[^a-z0-9äöü]+", "_", str(name).strip().lower()).strip("_")


def _columns(frame: pd.DataFrame) -> dict[str, str]:
    """canonical name -> column of the frame (first match)."""
    keys = {_key(c): c for c in frame.columns}
    out = {}
    for canon, names in ALIASES.items():
        for n in names:
            if n in keys:
                out[canon] = keys[n]
                break
    return out


def _text(s: pd.Series) -> pd.Series:
    """Cells as stripped text, "" for missing values (pandas 2 turns them into "nan" with astype(str), pandas 3
    keeps them missing; both must give the same answer)."""
    return s.astype(object).where(s.notna(), "").astype(str).str.strip()


def _numbers(s: pd.Series) -> pd.Series:
    """Numbers as typed by people: 2'600'000, 2 600 000, 46,95 (decimal comma) -> float; else NaN."""
    t = _text(s).str.replace(r"['’\s]", "", regex=True)
    comma = t.str.count(",").eq(1) & ~t.str.contains(".", regex=False)
    t = t.where(~comma, t.str.replace(",", ".", regex=False))
    return pd.to_numeric(t.replace({"": None, "nan": None, "None": None}), errors="coerce")


def _blank(s: pd.Series) -> pd.Series:
    """Empty cells (also missing keys of JSON records, which pandas fills with NaN or None)."""
    return _text(s).isin(["", "nan", "NaN", "None", "<NA>", "null"])


def parse_charger(value: Any) -> str | None:
    """ac_22 | dc_50 | dc_150 | dc_350 | "all" from free text ("DC 150 kW", "HPC", "22", ...); None if unknown."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip().lower()
    s = re.sub(r"[^a-z0-9]", "", text)
    if not s:
        return None
    if s in ("all", "alle", "any"):
        return ALL
    if s in {c.replace("_", "") for c in CHARGER_TYPES}:
        return f"{s[:2]}_{s[2:]}"
    kw = re.search(r"\d+(?:[.,]\d+)?", text)  # first number with its decimals: "22.0", "7,4 kW"
    if kw:
        k = float(kw.group().replace(",", "."))
        return "ac_22" if k < 44 else "dc_50" if k < 100 else "dc_150" if k < 250 else "dc_350"
    if s.startswith("hpc"):
        return "dc_150"
    if s.startswith("dc"):
        return "dc_50"
    if s.startswith("ac"):
        return "ac_22"
    return None


def _bool(value: Any) -> bool | None:
    s = str(value).strip().lower()
    if s in ("1", "true", "yes", "ja", "y", "x", "24h", "24/7"):
        return True
    if s in ("0", "false", "no", "nein", "n"):
        return False
    return None


def _inside(v: np.ndarray, lo_hi: tuple[float, float]) -> np.ndarray:
    return (v >= lo_hi[0]) & (v <= lo_hi[1])


def _coordinates(df: pd.DataFrame, cols: dict[str, str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
                                                                  np.ndarray]:
    """E, N (LV95), lat, lon and an error code per row ('' = fine). Swapped axes and LV03 are recognised."""
    n = len(df)
    lat = _numbers(df[cols["lat"]]).to_numpy(float) if "lat" in cols else np.full(n, np.nan)
    lon = _numbers(df[cols["lon"]]).to_numpy(float) if "lon" in cols else np.full(n, np.nan)
    e = _numbers(df[cols["e"]]).to_numpy(float) if "e" in cols else np.full(n, np.nan)
    nn = _numbers(df[cols["n"]]).to_numpy(float) if "n" in cols else np.full(n, np.nan)
    if "coordinates" in cols:  # "46.9490, 7.4395" in one column (as copied from a web map)
        parts = _text(df[cols["coordinates"]]).str.extract(r"^\s*([-\d.']+)\s*[,;/ ]\s*([-\d.']+)\s*$")
        a, b = _numbers(parts[0]).to_numpy(float), _numbers(parts[1]).to_numpy(float)
        big = np.abs(a) > 1000
        lat, lon = np.where(np.isnan(lat) & ~big, a, lat), np.where(np.isnan(lon) & ~big, b, lon)
        e, nn = np.where(np.isnan(e) & big, a, e), np.where(np.isnan(nn) & big, b, nn)
    # WGS84 first; swapped lat/lon (Switzerland has no overlap of the two ranges)
    swap = _inside(lat, LON) & _inside(lon, LAT)
    lat, lon = np.where(swap, lon, lat), np.where(swap, lat, lon)
    has_wgs = np.isfinite(lat) & np.isfinite(lon)
    ok_wgs = has_wgs & _inside(lat, LAT) & _inside(lon, LON)
    # LV95 / LV03, either order
    swap = (_inside(e, N95) & _inside(nn, E95)) | (_inside(e, N03) & _inside(nn, E03))
    e, nn = np.where(swap, nn, e), np.where(swap, e, nn)
    lv03 = _inside(e, E03) & _inside(nn, N03)
    e, nn = np.where(lv03, e + 2e6, e), np.where(lv03, nn + 1e6, nn)
    has_lv = np.isfinite(e) & np.isfinite(nn)
    ok_lv = has_lv & _inside(e, E95) & _inside(nn, N95)

    E, N = np.full(n, np.nan), np.full(n, np.nan)
    if ok_wgs.any():
        E[ok_wgs], N[ok_wgs] = _TO_LV95.transform(lon[ok_wgs], lat[ok_wgs])
    lv = ok_lv & ~ok_wgs
    if lv.any():
        E[lv], N[lv] = e[lv], nn[lv]
        lon[lv], lat[lv] = _TO_WGS84.transform(e[lv], nn[lv])
    err = np.where(ok_wgs | lv, "", np.where(has_wgs | has_lv, "outside_switzerland", "no_coordinates"))
    return E, N, lat, lon, err


def _read_csv(csv: str) -> pd.DataFrame:
    if len(csv) > MAX_CSV_CHARS:
        raise SitesError("too_large", max_chars=MAX_CSV_CHARS)
    text = csv.lstrip("\ufeff")
    if not text.strip():
        return pd.DataFrame()
    lines = text.splitlines()
    first = next(i for i, line in enumerate(lines) if line.strip())  # blank lines above the header
    header = lines[first]
    sep = max(";,\t|", key=header.count) if any(d in header for d in ";,\t|") else ","
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, skipinitialspace=True, keep_default_na=False,
                         skiprows=first, skip_blank_lines=False)
    except Exception as e:  # noqa: BLE001
        raise SitesError("unreadable", detail=str(e)[:200]) from e
    # index = line in the file as a spreadsheet numbers it (header on line first + 1, blank lines count)
    return df.set_axis(np.arange(len(df)) + first + 2, axis=0)


def _canonical(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Only the recognised columns, renamed to their canonical names (ALIASES)."""
    cols = _columns(df)
    return df[list(cols.values())].set_axis(list(cols), axis=1).astype(object), cols


def _frame(csv: str | None, records: list[dict] | None
           ) -> tuple[pd.DataFrame, np.ndarray, dict[str, str], list[str]]:
    """
    Rows of the CSV text, then the records (both may be given), with canonical column names; also the line of
    each row in the file (NaN for records).
    """
    parts, lines, columns, header = [], [], {}, []
    if csv is not None:
        raw = _read_csv(csv)
        header = [str(c) for c in raw.columns][:30]
        part, columns = _canonical(raw)
        parts.append(part)
        lines.append(raw.index.to_numpy(float))
    if records:
        part, cols = _canonical(pd.DataFrame.from_records(records))
        parts.append(part)
        lines.append(np.full(len(part), np.nan))
        columns = columns or cols
    names = list(dict.fromkeys(c for x in parts for c in x.columns))
    filled = [x for x in parts if len(x)]
    df = (pd.concat(filled, ignore_index=True) if filled else pd.DataFrame()).reindex(columns=names)
    line = np.concatenate([x for x, part in zip(lines, parts) if len(part)]) if filled else np.empty(0)
    keep = df.notna().any(axis=1).to_numpy() if names else np.zeros(len(df), bool)
    if keep.any():
        keep = keep & ~df.apply(_blank).all(axis=1).to_numpy()  # not in place: pandas 3 arrays are read-only
    df, line = df[keep], line[keep]
    if df.empty and not header and not records:
        raise SitesError("no_rows")
    if len(df) > MAX_SITES:
        raise SitesError("too_many_rows", rows=int(len(df)), max_rows=MAX_SITES)
    return df.reset_index(drop=True), line, columns, header


def read_sites(csv: str | None = None, records: list[dict] | None = None,
               default_charger: str = "dc_150") -> tuple[pd.DataFrame, list[dict], dict]:
    """
    csv: the uploaded file as text; records: further sites (e.g. added one by one), numbered after the file.
    Sites to predict (one row per site and charger type) with: row (1-based row of the input), line (line in
    the file as a spreadsheet numbers it, NaN for records), name, E, N, lat, lon, charger, station_points,
    open_24h, accessibility and the own assumptions own_<name> for OVERRIDES (NaN = default). Also the rows that
    cannot be used ({row, line, code, field, value}) and the columns recognised.
    """
    df, line, found, header = _frame(csv, records)
    cols = {c: c for c in df.columns}
    if not ({"lat", "lon"} <= set(cols) or {"e", "n"} <= set(cols) or "coordinates" in cols):
        raise SitesError("no_coordinate_columns", columns=header)
    if df.empty:
        raise SitesError("no_rows")
    E, N, lat, lon, err = _coordinates(df, cols)
    rows = pd.DataFrame({"row": np.arange(1, len(df) + 1), "line": line, "E": E, "N": N, "lat": lat, "lon": lon})
    rows["name"] = (_text(df[cols["name"]]) if "name" in cols else pd.Series("", index=df.index))
    rows["name"] = rows["name"].where(~_blank(rows["name"]), "Site " + rows["row"].astype(str))
    errors = [{"row": int(r), "code": c} for r, c in zip(rows["row"], err) if c]

    default = parse_charger(default_charger) or "dc_150"
    if "charger" in cols:
        raw = df[cols["charger"]]
        charger = raw.map(parse_charger)
        blank = _blank(raw)
        bad = charger.isna() & ~blank
        errors += [{"row": int(r), "code": "bad_charger", "field": "charger", "value": str(v)}
                   for r, v in zip(rows["row"][bad], raw[bad])]
        charger = charger.where(~blank, default)
    else:
        charger, bad = pd.Series(default, index=df.index), pd.Series(False, index=df.index)
    rows["charger"] = charger
    keep = (err == "") & ~bad.to_numpy()

    if "points" in cols:
        pts = _numbers(df[cols["points"]])
        given = ~_blank(df[cols["points"]])
        badp = given & (pts.isna() | (pts < 1) | (pts > 100))
        errors += [{"row": int(r), "code": "bad_points", "field": "points", "value": str(v)}
                   for r, v in zip(rows["row"][badp], df[cols["points"]][badp])]
        rows["station_points"] = pts.round().where(~badp)
        keep &= ~badp.to_numpy()
    if "open_24h" in cols:
        rows["open_24h"] = df[cols["open_24h"]].map(_bool).astype(object)
    if "access" in cols:
        acc = _text(df[cols["access"]]).str.lower()
        mapped = acc.map(lambda a: next((v for k, v in ACCESS.items() if a.startswith(k) or a == v.lower()), None))
        bada = ~_blank(df[cols["access"]]) & mapped.isna()
        errors += [{"row": int(r), "code": "bad_access", "field": "access", "value": str(v)}
                   for r, v in zip(rows["row"][bada], df[cols["access"]][bada])]
        rows["accessibility"] = mapped
        keep &= ~bada.to_numpy()
    for name in OVERRIDES:
        if name in cols:
            v = _numbers(df[cols[name]])
            given = ~_blank(df[cols[name]])
            badv = given & (v.isna() | (v < 0))
            errors += [{"row": int(r), "code": "bad_number", "field": name, "value": str(x)}
                       for r, x in zip(rows["row"][badv], df[cols[name]][badv])]
            rows[f"own_{name}"] = v.where(~badv)
            keep &= ~badv.to_numpy()

    line_of = dict(zip(rows["row"], rows["line"]))
    for e in errors:  # the line in the file, so the user finds the row in the spreadsheet (None for records)
        e["line"] = int(line_of[e["row"]]) if np.isfinite(line_of[e["row"]]) else None
    rows = rows[keep]
    every = rows["charger"].eq(ALL)
    if every.any():
        expanded = pd.concat([rows[every].assign(charger=ch) for ch in CHARGER_TYPES])
        # stable: within a row the types stay in the order of CHARGER_TYPES (by power)
        rows = pd.concat([rows[~every], expanded]).sort_values("row", kind="stable")
    info = {"columns": {k: str(v) for k, v in found.items()}, "input_rows": int(len(df))}
    return rows.reset_index(drop=True), sorted(errors, key=lambda x: x["row"]), info
