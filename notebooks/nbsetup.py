"""
Shared setup for the documentation notebooks: paths, loading saved results, figure style.

The notebooks do not repeat the pipeline. They load what the scripts in scripts/ wrote to data/ and
evaluation/, and say which script made each file. `recompute()` reruns those scripts when wanted.
"""
from __future__ import annotations

import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
DATA = PROJECT / "data"
SCRIPTS = PROJECT / "scripts"
FIGURES = HERE / "figures"
EVALUATION = "evaluation/critical_evaluation/20261208_003521_324539"   # run of the published model B-v2.3

# The scripts import each other by module name (e.g. `import model_v2`); data/ is never put on the path.
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

# Which command writes which file (paths relative to data/, or to the project for evaluation/).
# Commands as in docs/pipeline.md.
MADE_BY = {
    "cells/cells.parquet": "python3 scripts/build_cells.py",
    "bfe_history/months.csv": "python3 scripts/bfe_status_history.py",
    "bfe_history/point_month.parquet": "python3 scripts/bfe_status_history.py",
    "points/points.parquet": "python3 -I scripts/build_points.py",
    "candidates/candidates.parquet": "python3 -I scripts/build_candidates.py",
    "model/v2_cv_metrics.csv": "python3 -I scripts/model_v2.py",
    "model/v2_oof.parquet": "python3 -I scripts/model_v2.py",
    "model/v2_importance.csv": "python3 -I scripts/model_v2.py",
    "model/predictions.parquet": "python3 -I scripts/predict_v2.py",
    "model/v2_band_check.csv": "python3 -I scripts/predict_v2.py",
    "model/v2_band_oof.parquet": "python3 -I scripts/predict_v2.py",
    "model/model_choice_cv_metrics.csv": "python3 -I scripts/model_choice.py",
    "model/model_choice_gain.csv": "python3 -I scripts/model_choice.py",
    "model/model_choice_tuning.csv": "python3 -I scripts/model_choice.py",
    "model/variants_cv_metrics.csv": "python3 -I scripts/model_variants.py",
    "model/extra_features_cv_metrics.csv": "python3 -I scripts/extra_features.py",
    "model/extra_features_cv_gain.csv": "python3 -I scripts/extra_features.py",
    "model/occupancy_growth.csv": "python3 scripts/occupancy_growth.py",
    "model/ramp_up.csv": "python3 -I scripts/ramp_up.py",
    "model/competition_effect.csv": "python3 -I scripts/competition_effect.py",
    "model/backtest_new_sites.csv": "python3 -I scripts/backtest_new_sites.py",
    "model/backtest_new_sites_summary.csv": "python3 -I scripts/backtest_new_sites.py",
}
EVALUATION_COMMAND = "python3 scripts/critical_evaluation.py"   # writes a new evaluation/ folder per run

# Colours: the first three categorical slots of the reference palette (validated for colour-blind
# readers, all pairs). Text and chrome in neutral inks; data colours never on text.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
KIND = {"AC": BLUE, "DC": ORANGE, "HPC": AQUA}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _path(name: str) -> Path:
    return PROJECT / name if name.startswith("evaluation/") else DATA / name


def _command(name: str) -> str:
    return EVALUATION_COMMAND if name.startswith("evaluation/") else MADE_BY.get(name, "see docs/pipeline.md")


def load(name: str, **kwargs) -> pd.DataFrame:
    """Read a saved result (CSV or Parquet) and print where it comes from."""
    path = _path(name)
    if not path.exists():
        raise FileNotFoundError(
            f"{path.relative_to(PROJECT)} is missing. Unpack the data package into data/ (notebooks/README.md) "
            f"or run: {_command(name)}")
    df = pd.read_parquet(path, **kwargs) if path.suffix == ".parquet" else pd.read_csv(path, **kwargs)
    when = ""
    if not name.startswith("evaluation/"):   # files in git get the checkout time; the run folder dates them
        when = " " + datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    print(f"{path.relative_to(PROJECT)}: {len(df):,} rows, written{when} by `{_command(name)}`")
    return df


def recompute(*names: str) -> None:
    """Rerun the scripts that write these files, each command once, in the given order."""
    done: list[str] = []
    for name in names:
        cmd = _command(name)
        if cmd in done or not cmd.startswith("python3"):
            continue
        print(f"running: {cmd}")
        args = shlex.split(cmd)
        subprocess.run([sys.executable, *args[1:]], cwd=PROJECT, check=True)
        done.append(cmd)


def style() -> None:
    """Quiet chart style: thin marks, light grid, neutral text."""
    mpl.rcParams.update({
        "figure.figsize": (7.0, 3.6), "figure.dpi": 110, "savefig.dpi": 200,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "sans-serif", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": 9.5,
        "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "lines.linewidth": 2.0, "lines.markersize": 6,
        "legend.frameon": False, "legend.fontsize": 9,
    })


def save(fig: plt.Figure, name: str) -> Path:
    """Save a figure as notebooks/figures/<name>.png and return the path."""
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    return path


def pct(x: float, digits: int = 1) -> str:
    """0.1234 -> '12.3 %'."""
    return f"{100 * x:.{digits}f} %"
