#!/usr/bin/env python3
"""
Write the slim data copy the app reads in production: data/app/ (target below 20 MB, allowed in git).

Reads   data/cells/cells.parquet, data/model/predictions.parquet (team deliverables)
        data/lv95/charging_points.csv (optional, single charging points for the site page)
        data/business/energy_price_municipality.csv (optional, ElCom tariffs per municipality)
        data/model/v2_band_oof.parquet (optional, out-of-fold errors for the break-even chance, predict_v2.py)
        data/model/live_model.joblib, data/cells/hectares.parquet, data/lv95/osm_*.csv, data/traffic_npvm/,
        data/statent/ (optional, live model)
Writes  data/app/cells.parquet, predictions.parquet, charging_points.parquet, energy_prices.parquet,
        prediction_errors.parquet, meta.json
        (data/app/coverage_hectares.parquet comes from scripts/coverage_data.py; removed with --mock)
        data/app/live/ (optional): fitted model and feature inputs for the live prediction of own sites
        (scripts/live_model.py); checked against predictions.parquet before it is kept

Only the contract columns are kept, floats as float32, zstd compression. Every file is checked
against the contract first (same check as the app).

Run:   python3 scripts/export_app_data.py            (real files; stops if they are missing)
       python3 scripts/export_app_data.py --mock     (test data, so the deployed app runs today)
       python3 scripts/export_app_data.py --cells data/app/cells.parquet
                                                     (only the model changed: keep the exported cells)
Needs pandas, pyarrow, pyproj; for the live model also scipy and scikit-learn.
"""
import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
PROJECT = _HERE.parent if _HERE.name == "scripts" else _HERE
sys.path.insert(0, str(PROJECT / "app" / "backend"))

from config import (CELL_COLUMNS, CELL_KEY_COLUMNS, PRED_COLUMNS, PRED_KEY_COLUMNS,  # noqa: E402
                    data_dir)
from schema import check  # noqa: E402

LIMIT_MB = 20


def slim(df: pd.DataFrame, columns: dict) -> pd.DataFrame:
    out = df[list(columns)].copy()
    for c, kind in columns.items():
        if kind == "float":
            out[c] = out[c].astype("float32")
        elif kind == "int":
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("Int32")
        else:
            out[c] = out[c].astype(str)
    return out


def export_energy_prices(root: Path, out_dir: Path) -> Path | None:
    """Latest ElCom tariff year per municipality and category (written by download_ev_data.py --only elcom)."""
    src = root / "business" / "energy_price_municipality.csv"
    if not src.exists():
        print(f"  no {src.relative_to(root)}: the app uses the uniform electricity price")
        return None
    df = pd.read_csv(src)
    df = df[df["chf_per_kwh_excl_vat"] > 0]
    df = df[df["jahr"] == df["jahr"].max()]
    out = pd.DataFrame({
        "bfs_nummer": df["bfs_nummer"].astype("int32"),
        "jahr": df["jahr"].astype("int16"),
        "kategorie": df["kategorie"].astype(str),
        "chf_per_kwh_excl_vat": df["chf_per_kwh_excl_vat"].astype("float32"),
    }).sort_values(["bfs_nummer", "kategorie"])
    path = out_dir / "energy_prices.parquet"
    out.to_parquet(path, index=False, compression="zstd")
    return path


def export_prediction_errors(root: Path, out_dir: Path) -> Path | None:
    """Out-of-fold prediction and measured occupancy per training point (gaps.py: break-even chance)."""
    src = root / "model" / "v2_band_oof.parquet"
    if not src.exists():
        print(f"  no {src.relative_to(root)}: the app falls back to NPV > 0 for gaps")
        return None
    df = pd.read_parquet(src, columns=["ladeart", "pred_occupancy", "y"]).dropna()
    out = pd.DataFrame({"ladeart": df["ladeart"].astype(str),
                        "pred_occupancy": df["pred_occupancy"].astype("float32"),
                        "y": df["y"].astype("float32")})
    path = out_dir / "prediction_errors.parquet"
    out.to_parquet(path, index=False, compression="zstd")
    return path


def export_live(root: Path, out_dir: Path) -> Path | None:
    """
    Bundle of the live model (scripts/live_model.py) in out_dir/live, then the live prediction at the locations
    of the candidates table must equal predictions.parquet; otherwise the bundle is removed again.
    """
    live_dir = out_dir / "live"
    model = root / "model" / "live_model.joblib"
    needed = [model, model.with_suffix(".json"), root / "cells" / "cells.parquet", root / "cells" / "hectares.parquet",
              root / "lv95" / "charging_points.csv", root / "candidates" / "candidates.parquet",
              root / "traffic_npvm" / "Belastungswerte_Strasse_Schweiz_NPVM_2017+.gpkg",
              root / "statent" / "statent_hectare.zip"]
    missing = [str(f.relative_to(root)) for f in needed if not f.exists()]
    if missing:
        print(f"  live model skipped, missing {missing} (predict_v2.py, build_cells.py, build_candidates.py, "
              "download_ev_data.py)")
        if live_dir.exists():
            shutil.rmtree(live_dir)  # an older bundle would not match the predictions exported now
            print("  removed the older data/app/live: the app runs without the live prediction")
        return None
    sys.path.insert(0, str(_HERE))
    from charging_data import charging_points
    from live_model import LiveModel, check_against_snapshot, export_bundle
    from site_features import read_hectares, read_jobs, read_pois, read_roads

    export_bundle(live_dir, model, pd.read_parquet(root / "cells" / "cells.parquet"), charging_points(),
                  read_hectares(), read_pois(), read_roads(), read_jobs())
    check = check_against_snapshot(LiveModel.load(live_dir), pd.read_parquet(root / "candidates" / "candidates.parquet"),
                                   pd.read_parquet(root / "model" / "predictions.parquet"))
    print(f"  live model vs predictions.parquet: {check['rows']:,} of {check['expected']:,} rows found, "
          f"{check['share_equal']:.2%} equal, max difference {check['max_abs_diff']:.2e}")
    if not check["ok"]:
        shutil.rmtree(live_dir)
        sys.exit("live model does not reproduce predictions.parquet; data/app/live removed. Rebuild the candidates "
                 "table and run predict_v2.py again, then export")
    return live_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mock", action="store_true", help="export the app's test data instead of real files")
    ap.add_argument("--cells", type=Path, default=None,
                    help="cell table to export (default data/cells/cells.parquet)")
    args = ap.parse_args()
    root = data_dir()
    out_dir = root / "app"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mock:
        import mock_data
        cells, pred = mock_data.make_cells(), None
        pred = mock_data.make_predictions(cells)
        source = "mock"
        print("exporting TEST DATA (mock_data.py)")
    else:
        fc, fp = args.cells or root / "cells" / "cells.parquet", root / "model" / "predictions.parquet"
        missing = [str(f) for f in (fc, fp) if not f.exists()]
        if missing:
            sys.exit(f"missing {missing}; deliver them first or use --mock")
        cells, pred = pd.read_parquet(fc), pd.read_parquet(fp)
        source = "real"

    problems = []
    for df, cols, keys, name in ((cells, CELL_COLUMNS, CELL_KEY_COLUMNS, "cells"),
                                 (pred, PRED_COLUMNS, PRED_KEY_COLUMNS, "predictions")):
        fixed, rep = check(df, cols, keys, name)
        if rep["fatal"]:
            sys.exit(f"{name}: key column(s) missing: {rep['missing']}")
        if not rep["ok"]:
            problems.append(rep)
            print(f"WARNING {name}: missing {rep['missing']}, renamed? {rep['renamed']}, types {rep['type_errors']}")
        if name == "cells":
            cells = fixed
        else:
            pred = fixed

    pred = pred[pred["cell_id"].isin(set(cells["cell_id"]))]
    slim(cells, CELL_COLUMNS).to_parquet(out_dir / "cells.parquet", index=False, compression="zstd")
    slim(pred, PRED_COLUMNS).to_parquet(out_dir / "predictions.parquet", index=False, compression="zstd")

    cp_src = root / "lv95" / "charging_points.csv"
    if cp_src.exists() and source == "real":
        cp = pd.read_csv(cp_src, low_memory=False)
        if "in_switzerland_box" in cp:
            cp = cp[cp["in_switzerland_box"].astype(bool)]
        keep = [c for c in ("cell_id", "operator", "name", "street", "city", "max_power_kw", "dc", "lat", "lon")
                if c in cp]
        cp = cp[keep]
        for c in ("max_power_kw", "lat", "lon"):
            if c in cp:
                cp[c] = cp[c].astype("float32" if c == "max_power_kw" else "float64").round(6)
        cp.to_parquet(out_dir / "charging_points.parquet", index=False, compression="zstd")
    elif (out_dir / "charging_points.parquet").exists() and source == "mock":
        (out_dir / "charging_points.parquet").unlink()  # test cells must not be mixed with real points

    if source == "real":
        export_energy_prices(root, out_dir)
        export_prediction_errors(root, out_dir)
        export_live(root, out_dir)
    else:
        for name in ("energy_prices.parquet", "prediction_errors.parquet", "coverage_hectares.parquet"):
            if (out_dir / name).exists():
                (out_dir / name).unlink()  # tariffs, model errors and coverage belong to real data only
        if (out_dir / "live").exists():
            shutil.rmtree(out_dir / "live")  # the live model belongs to real data only

    versions = sorted(set(pred["model_version"].astype(str))) if len(pred) else []
    meta = {"source": source, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "cells": int(len(cells)), "predictions": int(len(pred)), "model_version": versions,
            "schema_problems": problems}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    total = 0
    for f in sorted(x for x in out_dir.rglob("*") if x.is_file()):
        size = f.stat().st_size
        total += size
        print(f"  {f.relative_to(root)}  {size / 1e6:.2f} MB")
    print(f"total {total / 1e6:.2f} MB (limit {LIMIT_MB} MB)")
    if total > LIMIT_MB * 1e6:
        sys.exit("data/app is larger than the limit; drop columns or cells before committing")
    print("ok" if not problems else "written, but see the warnings above")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
