"""
Electricity price per cell from the ElCom tariffs of its municipality.

Tariff table (bfs_nummer, jahr, kategorie, chf_per_kwh_excl_vat), first found of
  data/business/energy_price_municipality.csv   written by scripts/download_ev_data.py --only elcom
  data/app/energy_prices.parquet                slim copy from scripts/export_app_data.py (production)
The category per charger type comes from ELCOM_CATEGORY in scripts/business_case.py.

Missing tariffs are not replaced silently: a cell without a tariff for its municipality gets the median
of the municipalities in its canton, then the Swiss median, and the source says which (SOURCES).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("app.energy")

TARIFF_COLUMNS = ("bfs_nummer", "jahr", "kategorie", "chf_per_kwh_excl_vat")
SOURCES = ("municipality", "canton", "switzerland")  # index = value in CellPrices.source


@dataclass
class CellPrices:
    price: dict[str, np.ndarray]               # charger -> CHF/kWh excl. VAT, aligned with the cells
    source: dict[str, np.ndarray]              # charger -> index into SOURCES
    category: dict[str, str]
    year: int
    path: str
    median: dict[str, float] = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "available": True,
            "path": self.path,
            "year": self.year,
            "categories": self.category,
            "median_chf_kwh": {ch: round(v, 4) for ch, v in self.median.items()},
            "fallback_cells": {ch: {SOURCES[k]: int((src == k).sum()) for k in (1, 2)}
                               for ch, src in self.source.items()},
        }


def read_tariffs(root: Path) -> tuple[pd.DataFrame | None, str | None]:
    """Latest tariff year of the first readable tariff file, or (None, None)."""
    for path in (root / "business" / "energy_price_municipality.csv", root / "app" / "energy_prices.parquet"):
        if not path.exists():
            continue
        try:
            df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        except Exception as e:  # noqa: BLE001
            log.warning("energy prices: cannot read %s (%s)", path, e)
            continue
        missing = [c for c in TARIFF_COLUMNS if c not in df]
        if missing:
            log.warning("energy prices: %s lacks %s", path, missing)
            continue
        df = df.dropna(subset=list(TARIFF_COLUMNS))
        df = df[df["chf_per_kwh_excl_vat"] > 0]
        if df.empty:
            continue
        df = df[df["jahr"] == df["jahr"].max()]
        try:
            rel = str(path.relative_to(root.parent))
        except ValueError:
            rel = str(path)
        return df, rel
    return None, None


def cell_prices(cells: pd.DataFrame, tariffs: pd.DataFrame, categories: dict[str, str],
                path: str = "") -> CellPrices:
    """Tariff of each cell's municipality per charger type; canton median, then Swiss median if missing."""
    bfs = pd.to_numeric(cells["bfs_nummer"], errors="coerce")
    munis = (pd.DataFrame({"bfs_nummer": bfs, "kanton": cells["kanton"]})
             .dropna(subset=["bfs_nummer"]).drop_duplicates("bfs_nummer"))
    by_cat = tariffs.assign(bfs_nummer=pd.to_numeric(tariffs["bfs_nummer"], errors="coerce"))
    price, source, median = {}, {}, {}
    for charger, cat in categories.items():
        tariff = by_cat[by_cat["kategorie"] == cat].groupby("bfs_nummer")["chf_per_kwh_excl_vat"].median()
        muni_price = munis["bfs_nummer"].map(tariff)
        canton = muni_price.groupby(munis["kanton"]).median()
        swiss = float(muni_price.median()) if muni_price.notna().any() else float(tariff.median())
        own = bfs.map(tariff)
        from_canton = cells["kanton"].map(canton)
        price[charger] = own.fillna(from_canton).fillna(swiss).to_numpy(dtype=float)
        source[charger] = np.select([own.notna().to_numpy(), from_canton.notna().to_numpy()], [0, 1], 2).astype(np.int8)
        median[charger] = swiss
    year = int(tariffs["jahr"].max())
    out = CellPrices(price=price, source=source, category=dict(categories), year=year, path=path, median=median)
    for ch, src in source.items():
        if (src > 0).any():
            log.info("energy prices %s (%s): %d cells use a canton or Swiss median", ch, categories[ch],
                     int((src > 0).sum()))
    return out


def load(root: Path, cells: pd.DataFrame, categories: dict[str, str] | None) -> CellPrices | None:
    """Municipal prices for the app, or None (then every cell uses the uniform price)."""
    if not categories:
        log.info("energy prices: business module has no ELCOM_CATEGORY, uniform price only")
        return None
    tariffs, path = read_tariffs(root)
    if tariffs is None:
        log.info("energy prices: no ElCom tariff file, uniform price only")
        return None
    prices = cell_prices(cells, tariffs, categories, path or "")
    log.info("energy prices: ElCom %d from %s, medians %s", prices.year, path,
             {ch: round(v, 3) for ch, v in prices.median.items()})
    return prices
