#!/usr/bin/env python3
"""
Shared municipality definitions for the cell table (`build_cells.py`) and the coverage data (`coverage_data.py`).

- `BFS_PREDECESSORS`: the SFOE charging-demand files still use municipality numbers from before recent mergers; this
  maps each current (2026) FSO number to the source numbers it absorbed.
- `SCENARIO_COLUMNS`, `BASELINE_SCENARIO`: the three SFOE charging scenarios («Ladewelt»); the app and the model use
  «Flexibel» throughout.
- `boundary_uri()`: path to the swissBOUNDARIES3D GeoPackage inside its zip, readable by geopandas / pyogrio.

Moved here from the retired `build_demand_features.py` (model v1); the values are unchanged.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
ROOT = (_HERE.parent if _HERE.name == "scripts" else _HERE) / "data"
BOUNDARY_ZIP = ROOT / "boundaries" / "swissboundaries3d_2026-01_2056_5728.gpkg.zip"

BASELINE_SCENARIO = "flexibel"

SCENARIO_COLUMNS = {
    "Bequem": "bequem",
    "Flexibel": "flexibel",
    "Geplant": "geplant",
}

# SFOE source IDs grouped by their current FSO successor. This includes both new
# successor IDs and mergers where the successor retained its own predecessor ID.
# Verified against the FSO mutation register through 01.01.2026.
BFS_PREDECESSORS = {
    329: (329, 334),  # Langenthal
    409: (409, 416),  # Hindelbank
    546: (546, 536),  # Münchenbuchsee
    767: (767, 947),  # Reutigen
    879: (879, 881),  # Riggisberg
    992: (992, 993),  # Wangen an der Aare
    1030: (1030, 1022),  # Hitzkirch
    1065: (1065, 1057),  # Root
    1151: (1151, 1130),  # Willisau
    1214: (1214, 1204),  # Seedorf (UR)
    2044: (2044, 2009),  # Surpierre
    2097: (2097, 2061, 2066, 2072),  # Rue
    2102: (2102, 2089),  # Ursy
    2262: (2262, 2278),  # Gurmels
    2275: (2275, 2259, 2260, 661),  # Murten
    2306: (2306, 2291, 2302),  # Tafers
    2465: (2465, 2456),  # Buchegg
    2499: (2499, 2498),  # Stüsslingen
    2525: (2525, 2520, 2529),  # Kriegstetten
    3901: (3901, 3932, 3941),  # Chur
    4021: (4021, 4042),  # Baden
    4095: (4095, 4122),  # Brugg
    4139: (4139, 4133),  # Menziken
    5073: (5073, 5064),  # Giornico
    5079: (5079, 5078),  # Quinto
    5422: (5422, 5432),  # Aubonne
    5511: (5511, 5513),  # Assens
    5805: (5805, 5788),  # Oron
    6136: (6136, 6132),  # Martigny
    6436: (6436, 6431),  # Le Locle
    6458: (6458, 6407, 6412, 6485),  # Neuchâtel
    6743: (6743, 6744),  # Les Breuleux
    6037: (6031, 6036),  # Val de Bagnes
    5240: (5197, 5195, 5219),  # Val Mara
    5239: (5202, 5222, 5213, 5178),  # Tresa
    5395: (5181, 5146, 5149, 5200, 5207),  # Lema
    5399: (5135, 5129, 5102, 5095, 5105),  # Verzasca
    6254: (6249, 6250, 6241),  # Noble-Contrée
    5892: (5888, 5881),  # Blonay - Saint-Légier
    5656: (5625, 5494, 5500, 5644, 5421, 5478),  # Hautemorges
    3715: (3703, 3707, 3708, 3705),  # Muntogna da Schons
    2238: (2171, 2225, 2189),  # Bois-d'Amont
    2056: (2016, 2027),  # Fétigny-Ménières
    2239: (2217, 2200),  # Grolley-Ponthaux
    6513: (6453, 6454, 6459, 6461),  # Laténa
    6831: (700,),  # Moutier
    2430: (2423, 2429),  # Welschenrohr-Gänsbrunnen
    3112: (3103, 3105),  # Schwende-Rüte
    3396: (3372, 3375, 3378),  # Neckertal
    6811: (6787, 6793),  # Damphreux-Lugnez
    6812: (6773, 6775),  # Basse-Vendline
    4186: (4179, 4166),  # Herznach-Ueken
    4185: (4094, 4096, 4167, 4097),  # Bözberg
    4324: (4322, 4301, 4302, 4308, 4317, 4316, 4315, 4323),  # Zurzach
    291: (21, 32, 30),  # Andelfingen
}


def boundary_uri() -> str:
    """GDAL path of the swissBOUNDARIES3D GeoPackage inside its zip (`zip://…!file.gpkg`)."""
    if not BOUNDARY_ZIP.exists():
        raise FileNotFoundError(f"Swiss boundaries are missing: {BOUNDARY_ZIP}")
    with zipfile.ZipFile(BOUNDARY_ZIP) as archive:
        gpkg = next((name for name in archive.namelist() if name.lower().endswith(".gpkg")), None)
    if gpkg is None:
        raise ValueError(f"No GeoPackage was found inside {BOUNDARY_ZIP}")
    return f"zip://{BOUNDARY_ZIP.resolve()}!{gpkg}"
