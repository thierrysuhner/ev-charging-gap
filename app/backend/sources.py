"""Sources and licences, read from docs/SOURCES.md (sections "Sources" and "Licences in the final app")."""
from __future__ import annotations

import re
from functools import lru_cache

from config import PROJECT_DIR

LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")

# Always shown, independent of the README
ATTRIBUTIONS = [
    "© OpenStreetMap contributors (ODbL)",
    "© swisstopo (basemap, swissBOUNDARIES3D)",
    "Swiss Federal Office of Energy SFOE (charging stations, charging demand)",
    "Federal Statistical Office FSO (STATPOP, STATENT)",
    "Federal Office for Spatial Development ARE (NPVM traffic model)",
]


def _plain(cell: str) -> str:
    return LINK.sub(r"\1", cell).replace("**", "").replace("`", "").strip()   # Markdown -> plain text


def _section(text: str, title: str) -> str:
    m = re.search(rf"^##\s+{re.escape(title)}\s*$(.*?)(?=^##\s|\Z)", text, flags=re.M | re.S)
    return m.group(1).strip() if m else ""


@lru_cache(maxsize=1)
def load() -> dict:
    readme = PROJECT_DIR / "docs" / "SOURCES.md"
    text = readme.read_text(encoding="utf-8") if readme.exists() else ""
    rows = []
    for line in _section(text, "Sources").splitlines():
        if not line.startswith("|") or line.startswith("|---") or line.startswith("| #"):
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) < 6:
            continue
        rows.append({
            "id": cols[0], "dataset": _plain(cols[1]), "use": _plain(cols[2]), "granularity": _plain(cols[3]),
            "links": [{"label": t, "url": u} for t, u in LINK.findall(cols[4])], "terms": _plain(cols[5]),
        })
    licence = _plain(_section(text, "Licences in the final app"))
    return {"sources": rows, "licence_note": licence, "attributions": ATTRIBUTIONS,
            "readme_found": readme.exists()}  # key name kept for the API; true if docs/SOURCES.md was found
