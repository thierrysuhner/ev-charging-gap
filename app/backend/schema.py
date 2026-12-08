"""Check a data file against its contract and explain what does not fit."""
from __future__ import annotations

import difflib
import logging

import numpy as np
import pandas as pd

log = logging.getLogger("app.schema")


def _norm(name: str) -> str:
    return name.lower().replace("_", "").replace("-", "").replace(" ", "")


def check(df: pd.DataFrame, columns: dict[str, str], keys: tuple[str, ...], name: str) -> tuple[pd.DataFrame, dict]:
    """
    Returns the frame with every contract column present (missing ones filled with NaN and
    cast to the expected type) and a report:
      ok        True if nothing is missing
      fatal     True if a key column is missing (file cannot be used)
      missing   contract columns not in the file
      renamed   {expected: found} guesses for missing columns (similar names in the file)
      extra     columns in the file that are not in the contract (kept, not an error)
      type_errors {column: message} for columns that could not be converted
    """
    present = list(df.columns)
    missing = [c for c in columns if c not in df.columns]
    extra = [c for c in present if c not in columns]
    renamed: dict[str, str] = {}
    for c in missing:
        same = [e for e in extra if _norm(e) == _norm(c)]
        close = same or difflib.get_close_matches(c, extra, n=1, cutoff=0.75)
        if close:
            renamed[c] = close[0]
    fatal = [c for c in keys if c in missing]
    out = df.copy()
    type_errors: dict[str, str] = {}
    for c, kind in columns.items():
        if c not in out.columns:
            out[c] = "" if kind == "str" else np.nan
            continue
        try:
            if kind == "str":
                out[c] = out[c].astype("string").fillna("").astype(str)
            elif kind == "int":
                out[c] = pd.to_numeric(out[c], errors="raise").astype("Int64")
            else:
                out[c] = pd.to_numeric(out[c], errors="raise").astype(float)
        except (ValueError, TypeError) as e:
            type_errors[c] = f"expected {kind}: {e}"[:200]
            if kind != "str":
                out[c] = pd.to_numeric(out[c], errors="coerce")
    report = {
        "file": name, "rows": int(len(df)), "ok": not missing and not type_errors,
        "fatal": bool(fatal), "missing": missing, "renamed": renamed, "extra": extra,
        "type_errors": type_errors,
    }
    if missing:
        hint = "; ".join(f"'{k}' looks like '{v}'" for k, v in renamed.items())
        log.warning("%s: missing columns %s%s", name, missing, f" ({hint})" if hint else "")
    if fatal:
        log.error("%s: key column(s) %s missing, file not used", name, fatal)
    if type_errors:
        log.warning("%s: type problems %s", name, type_errors)
    if extra:
        log.info("%s: extra columns kept: %s", name, extra)
    return out, report
