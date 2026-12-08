"""
Gap definition of the app: the chance that a new charging point breaks even. Also the distance to the nearest
public charging point of the same kind (shown in the ranking, on the site page and for own sites).

Chance. The model predicts the mean 12-month occupancy; measured occupancy scatters around it and lies below
it more often than above (skewed). The scatter is taken from the out-of-fold predictions of the training
points (folds by site, scripts/predict_v2.py), first found of
  data/model/v2_band_oof.parquet           written by scripts/predict_v2.py
  data/app/prediction_errors.parquet       slim copy from scripts/export_app_data.py (production)
with columns ladeart, pred_occupancy, y. Per charger type (ladeart) and prediction level (quantile bins),
the ratio measured / predicted is kept; the chance of a cell is the share of these points whose ratio would
have reached the cell's break-even occupancy:  P(y >= be) ~ share(ratio >= be / prediction).
Without the file, the chance falls back to 1 if the prediction reaches break-even, else 0 (= NPV > 0).

Distance. Nearest public charging point from the cell centre: AC points for AC 22 kW, DC points for DC 50 kW,
DC points of at least 150 kW for DC 150 and 350 kW (same split as ladeart in scripts/build_points.py).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("app.gaps")

LADEART = {"ac_22": "AC", "dc_50": "DC", "dc_150": "HPC", "dc_350": "HPC"}
ERROR_COLUMNS = ("ladeart", "pred_occupancy", "y")
MIN_PER_BIN = 300   # training points per prediction bin
MAX_BINS = 5
MIN_IN_BIN = 100    # a bin with fewer points (ties in the prediction) uses all points of the charger type
HPC_KW = 150
KM_PER_DEG_LAT = 110.57
_EPS = 1e-4


@dataclass
class ChanceModel:
    edges: dict[str, np.ndarray] = field(default_factory=dict)          # ladeart -> inner bin edges of the prediction
    ratios: dict[str, list[np.ndarray]] = field(default_factory=dict)   # ladeart -> sorted ratios per bin
    pooled: dict[str, np.ndarray] = field(default_factory=dict)         # ladeart -> all sorted ratios
    path: str | None = None

    @property
    def available(self) -> bool:
        return bool(self.ratios)

    def chance(self, charger: str, occ: np.ndarray, be: np.ndarray) -> np.ndarray:
        """P(measured occupancy >= break-even) per cell; NaN where there is no prediction."""
        occ = np.asarray(occ, dtype=float)
        be = np.broadcast_to(np.asarray(be, dtype=float), occ.shape)
        out = np.full(occ.shape, np.nan)
        ok = np.isfinite(occ)
        lad = LADEART.get(charger)
        if lad not in self.ratios:
            out[ok] = (occ[ok] >= np.nan_to_num(be[ok], nan=np.inf)).astype(float)
            return out
        need = np.where(np.isfinite(be), be / np.maximum(occ, _EPS), np.inf)
        bins = np.searchsorted(self.edges[lad], occ, side="right")
        for b, r in enumerate(self.ratios[lad]):
            m = ok & (bins == b)
            r = r if len(r) >= MIN_IN_BIN else self.pooled[lad]
            out[m] = 1.0 - np.searchsorted(r, need[m], side="left") / len(r)
        return out

    def reachable(self, charger: str, occ: np.ndarray, min_chance: float) -> np.ndarray:
        """
        Highest break-even occupancy a cell can have and still reach `min_chance` (inverse of chance()): the
        occupancy that measured points with this prediction reached at least that often. NaN without prediction.
        """
        occ = np.asarray(occ, dtype=float)
        out = np.full(occ.shape, np.nan)
        ok = np.isfinite(occ)
        lad = LADEART.get(charger)
        if lad not in self.ratios:
            out[ok] = occ[ok]   # fallback rule: chance 1 if the prediction reaches break-even
            return out
        bins = np.searchsorted(self.edges[lad], occ, side="right")
        for b, r in enumerate(self.ratios[lad]):
            m = ok & (bins == b)
            r = r if len(r) >= MIN_IN_BIN else self.pooled[lad]
            j = min(len(r) - 1, max(0, int(np.floor(len(r) * (1.0 - min_chance) + 1e-9))))
            out[m] = occ[m] * r[j]
        return out

    def ratios_for(self, charger: str, occ: float) -> np.ndarray | None:
        """Ratios measured / predicted of the points in the prediction bin of `occ` (for the crash test)."""
        lad = LADEART.get(charger)
        if lad not in self.ratios or not np.isfinite(occ):
            return None
        r = self.ratios[lad][int(np.searchsorted(self.edges[lad], occ, side="right"))]
        return r if len(r) >= MIN_IN_BIN else self.pooled[lad]

    def summary(self) -> dict:
        return {"available": self.available, "path": self.path,
                "points": {k: int(len(v)) for k, v in self.pooled.items()},
                "bins": {k: len(v) for k, v in self.ratios.items()}}


def chance_model(errors: pd.DataFrame, path: str | None = None) -> ChanceModel:
    """Sorted ratios measured / predicted per ladeart and prediction bin (bins of equal size)."""
    m = ChanceModel(path=path)
    e = errors.dropna(subset=list(ERROR_COLUMNS))
    for lad, g in e.groupby(e["ladeart"].astype(str)):
        if g.empty:
            continue
        pred, y = g["pred_occupancy"].to_numpy(float), g["y"].to_numpy(float)
        k = int(np.clip(len(g) // MIN_PER_BIN, 1, MAX_BINS))
        edges = np.unique(np.quantile(pred, np.arange(1, k) / k)) if k > 1 else np.array([])
        bins = np.searchsorted(edges, pred, side="right")
        ratio = y / np.maximum(pred, _EPS)
        m.edges[lad] = edges
        m.ratios[lad] = [np.sort(ratio[bins == b]) for b in range(len(edges) + 1)]
        m.pooled[lad] = np.sort(ratio)
    return m


def read_errors(root: Path) -> tuple[pd.DataFrame | None, str | None]:
    for path in (root / "model" / "v2_band_oof.parquet", root / "app" / "prediction_errors.parquet"):
        if not path.exists():
            continue
        try:
            df = pd.read_parquet(path)
        except Exception as e:  # noqa: BLE001
            log.warning("chance: cannot read %s (%s)", path, e)
            continue
        missing = [c for c in ERROR_COLUMNS if c not in df]
        if missing:
            log.warning("chance: %s lacks %s", path, missing)
            continue
        return df, str(path)
    return None, None


def load_chance(root: Path, mock: bool = False) -> ChanceModel:
    """Chance model from the out-of-fold errors; empty (NPV > 0 rule) for test data or without the file."""
    if mock:
        return ChanceModel()
    df, path = read_errors(root)
    if df is None:
        log.warning("chance: no out-of-fold errors found, the chance falls back to NPV > 0")
        return ChanceModel()
    m = chance_model(df, path)
    log.info("chance: %s (%s)", path, m.summary()["points"])
    return m


def _xy_km(lat: np.ndarray, lon: np.ndarray, lat0: float = 46.8) -> np.ndarray:
    """Local plane in km (equirectangular around Switzerland; error well below 1 % at these distances)."""
    return np.c_[np.asarray(lon, float) * KM_PER_DEG_LAT * np.cos(np.deg2rad(lat0)),
                 np.asarray(lat, float) * KM_PER_DEG_LAT]


def _nearest(cells_xy: np.ndarray, pts_xy: np.ndarray, block: int = 2_000_000) -> np.ndarray:
    """Brute force in chunks of about `block` cell-point pairs (float32, a few MB at a time)."""
    if len(pts_xy) == 0:
        return np.full(len(cells_xy), np.nan)
    c, p = cells_xy.astype(np.float32), pts_xy.astype(np.float32)
    step = max(1, block // len(p))
    out = np.empty(len(c))
    for s in range(0, len(c), step):
        dx = c[s:s + step, 0:1] - p[None, :, 0]
        dy = c[s:s + step, 1:2] - p[None, :, 1]
        out[s:s + step] = np.sqrt((dx * dx + dy * dy).min(axis=1))
    return out


def nearest_km(cells: pd.DataFrame, points: pd.DataFrame | None) -> dict[str, np.ndarray]:
    """Distance in km from each cell centre to the nearest charging point of the charger's kind (NaN: unknown)."""
    n = len(cells)
    if points is None or not {"lat", "lon", "dc"} <= set(points):
        return {ch: np.full(n, np.nan) for ch in LADEART}
    p = points.dropna(subset=["lat", "lon"])
    dc = p["dc"].astype(bool).to_numpy()
    kw = (pd.to_numeric(p["max_power_kw"], errors="coerce").fillna(0).to_numpy() if "max_power_kw" in p
          else np.zeros(len(p)))
    pts = _xy_km(p["lat"], p["lon"])
    cxy = _xy_km(cells["lat"], cells["lon"])
    kinds = {"AC": ~dc, "DC": dc, "HPC": dc & (kw >= HPC_KW)}
    dist = {k: _nearest(cxy, pts[m]) for k, m in kinds.items()}
    return {ch: dist[lad] for ch, lad in LADEART.items()}
