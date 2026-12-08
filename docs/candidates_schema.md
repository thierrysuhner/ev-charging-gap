# Bewertungstabelle pro Zelle und Ladertyp (`scripts/build_candidates.py`)

Das Modell v2 lernt auf `points.parquet`, also auf bestehenden Ladepunkten. Die App braucht aber eine
Vorhersage für einen neuen Ladepunkt in jeder Zelle und für jeden Ladertyp. Die Bewertungstabelle
beschreibt diesen gedachten Punkt mit denselben Spalten und denselben Funktionen wie die
Trainingstabelle. `predict_v2.py` wendet das Modell Zeile für Zeile an und schreibt `predictions.parquet`
(Datenvertrag 9.2 im Projektkontext).

- Ausgabe: `data/candidates/candidates.parquet` (nicht in Git), eine Zeile pro Zelle und Ladertyp:
  23'414 Zellen × 4 = 93'656 Zeilen, 57 Spalten, rund 6 s
- Alle Spalten ausser `charger` und `site_method` gibt es gleichnamig in `points.parquet`, und umgekehrt
  fehlt kein Merkmal von `points.parquet` (ohne Ziele, Filter, IDs und Fold-Gruppen). Das Skript prüft
  beide Richtungen vor dem Schreiben.
- Die Standort-Merkmale (Abschnitt C) rechnet eine einzige Funktion, `site_features()` in
  `scripts/site_features.py`. Sie wird von `build_points.py`, `build_candidates.py` und der Live-Vorhersage
  der App (`scripts/live_model.py`) aufgerufen.
- Kein Vertrag mit der App, sondern Eingabe für das Modell (wie `points.parquet`).

```bash
python3 scripts/download_ev_data.py --only extra   # STATENT (Arbeitsplätze); NPVM kommt mit dem normalen Download
python3 scripts/build_cells.py          # schreibt auch data/cells/hectares.parquet
python3 scripts/bfe_status_history.py
python3 -I scripts/build_points.py
python3 -I scripts/build_candidates.py
```

## Wichtig: Die Nachbarn fehlen genau dort, wo wir vorhersagen

Trainingspunkte (Hauptziel) gegenüber Bewertungszeilen. Nachbarn sind andere Standorte:

| Ladeart | mit Nachbar gleicher Ladeart in 1 km | Median-Distanz der 5 nächsten | Median Einwohner in 1 km |
|---|---|---|---|
| AC | 83 % / 29 % | 1.0 km / 3.0 km | 4'501 / 365 |
| DC | 54 % / 10 % | 3.1 km / 6.6 km | 5'640 / 365 |
| HPC | 29 % / 4 % | 6.3 km / 10.8 km | 3'324 / 365 |

Bestehende Ladepunkte stehen in Orten, wo schon andere stehen. Die meisten Zellen sind ländlich und haben
keine Nachbarn. Ein Modell, das sich vor allem auf die Nachbar-Belegung stützt, sieht in der
Kreuzvalidierung gut aus und rät ausgerechnet für die Lücken. Die Tabelle führt die Nachbar-Belegung deshalb
zweimal: im Umkreis von 1 km (fehlt oft, dann leer) und über die 5 nächsten Standorte mit ihrer Distanz (immer
vorhanden). Das Modell der App nutzt beide nicht. Ohne den eigenen Standort bringen sie nichts dazu
([model_v2.md](model_v2.md)). Sie bleiben für die Nachbar-Regel und die Kreuzvalidierung.

Kontrolle in den Trainingspunkten: Nachbar-Regel gegen die eigene Belegung über 12 Monate Spearman 0.18
(Punkte mit Nachbar), Mittel der 5 nächsten 0.21. Mit «ohne eigene Station» statt «ohne eigenen Standort»
waren es 0.38 und 0.42. Der Grossteil kam also von Nachbarsäulen am selben Ort (siehe unten).

## Spalten

### A. Schlüssel und Ort des gedachten Punkts

| Spalte | Inhalt |
|---|---|
| `cell_id`, `charger` | Zelle, `ac_22` \| `dc_50` \| `dc_150` \| `dc_350` (wie Vertrag 9.2) |
| `ladeart` | `ac_22` → AC, `dc_50` → DC, `dc_150`/`dc_350` → HPC |
| `E`, `N` | Ort, an dem die Merkmale gerechnet werden (LV95) |
| `site_method` | `pop_centroid`: nach Einwohnern gewichteter Schwerpunkt der bewohnten Hektaren (20'699 Zellen); `cell_centre`: Zellmittelpunkt, wenn niemand dort wohnt (2'715) |

### B. Wie in `points.parquet` (gleiche Namen)

| Spalte | Wert für den neuen Punkt |
|---|---|
| `pop` … `fuel_stations`, `parking_*_capacity`, `bfs_nummer`, `gemeinde`, `kanton` | aus `cells.parquet` |
| `max_power_kw` | 22 / 50 / 150 / 350 |
| `dc` | False für `ac_22`, sonst True |
| `station_points`, `station_dc_points` | angenommene Stationsgrösse = Median über die Stationen (nicht die Punkte) mit Trainingspunkten pro Ladeart: AC 1, DC 2, HPC 2. 86 % der HPC-Stationen haben höchstens 4 Punkte. Der Median über Punkte (HPC 4) würde jeden neuen HPC-Standort wie einen grossen Hub bewerten, weil grosse Hubs einmal pro Punkt zählen. DC-Punkte: 0 bei AC |
| `accessibility`, `open_24h` | `Free publicly accessible`, True (häufigste Werte) |
| `cp_other_500m`, `cp_other_1000m`, `cp_dc_other_*` | alle heutigen BFE-Punkte im Umkreis (ein neuer Punkt hat keine eigene Station). Dieselbe Funktion `competition()` wie im Training |
| `cp_other_cell`, `cp_other_3x3`, `cp_dc_other_cell`, `cp_dc_other_3x3` | `cp_total`, `cp_total_3x3`, `cp_dc`, `cp_dc_3x3` der Zelle |
| `dist_nearest_other_dc_km` | Distanz zum nächsten heutigen DC-Punkt |
| `ev_per_cp_3x3` | `ev_bev / (cp_other_3x3 + 1)` (Vergleichswert D) |

Nicht in der Tabelle: `operator` (für neue Standorte unbekannt), Ziele, Filter und Fold-Gruppen.
`dc_150` und `dc_350` unterscheiden sich nur in `max_power_kw`.

### C. Standort-Merkmale, in beiden Tabellen (`site_features.py`)

Für die Nachbar-Belegung zählen nur Punkte, die für das jeweilige Ziel brauchbar sind (`use_for_training` bzw.
`use_for_charges`), und nie der eigene Standort. Gezählt wird pro Standort (Mittel seiner Punkte), damit
ein Hub mit 20 Punkten nicht mehr zählt als eine Einzelsäule.

Ein Standort (`site_id`, `site_features.site_ids`) umfasst alle BFE-Punkte, die verkettet höchstens 50 m
auseinander liegen, plus alle Punkte derselben Station. Eine BFE-«Station» ist oft nur eine Säule einer
grösseren Anlage: In `points.parquet` gab es 8'296 Paare von Trainingspunkten verschiedener Stationen am
selben Ort (unter 1 m, immer derselbe Betreiber), deren Belegung zu 0.76 übereinstimmt. Liesse man nur die
eigene Station aus, sähe ein Punkt die Belegung seiner Nachbarsäule. Ein neuer Punkt am
Einwohner-Schwerpunkt hat diese Information nicht. 11'393 Stationen bilden 5'725 Standorte mit Punkten in
der Tabelle. Der grösste hat 75 Punkte und ist 191 m breit.

| Spalte | Berechnung |
|---|---|
| `nb_occ_1km_same` | Mittel von `occupied_share_12m` der Standorte gleicher Ladeart im Umkreis von 1 km, leer, wenn keine (das ist die Nachbar-Regel) |
| `nb_n_1km_same` | Anzahl dieser Standorte |
| `nb_occ_1km_all` | dasselbe über alle Ladearten |
| `nb_occ_knn_same` | Mittel der 5 nächsten Standorte gleicher Ladeart, gewichtet mit 1 / Distanz (mindestens 100 m). Immer vorhanden |
| `nb_dist_knn_km` | mittlere Distanz dieser 5 Standorte |
| `nb_charges_1km_same` | wie `nb_occ_1km_same`, für `charges_per_day` (wattradar) |

Die Nachfrage im Umkreis von 1 km kommt aus `data/cells/hectares.parquet` (Hektarenmittelpunkte aus STATPOP,
E-Autos wie in `build_cells.py` nach Einwohnern verteilt, Summen wie in `cells.parquet`):

| Spalte | Berechnung |
|---|---|
| `pop_1km` | Einwohner |
| `ev_bev_1km` | BEV |
| `ev_no_home_1km` | Σ BEV × `share_no_home_charging` (Szenario Flexibel) |
| `ev_no_home_per_cp_1km` | `ev_no_home_1km / (cp_other_1000m + 1)` |

Die Points of Interest im Umkreis von 300 m kommen aus OpenStreetMap (`data/lv95/osm_*.csv`):

| Spalte | Berechnung |
|---|---|
| `poi_parking_public_300m`, `poi_parking_customers_300m` | Anzahl Parkplätze |
| `poi_supermarkets_300m`, `poi_fuel_stations_300m` | Anzahl |
| `poi_food_300m` | Restaurants, Cafés usw. Nur wenn `scripts/extract_osm_poi.py` gelaufen ist, in der heutigen Tabelle nicht dabei |

Die Strassen an der genauen Lage (im Modell seit `B-v2.3`) stammen aus dem NPVM 2017+ (`data/traffic_npvm/`). Wir lesen
sie mit `site_features.read_roads` und nehmen die Linien alle 50 m als Punkte, in ganzen Metern und Fahrzeugen.

| Spalte | Berechnung |
|---|---|
| `dist_motorway_km` | Distanz zur nächsten Autobahn-Fahrbahn (Streckentyp unter 20, Kapazität ab 3'500 Fahrzeugen pro Stunde) |
| `dist_ramp_km` | Distanz zum nächsten Autobahn-Abschnitt mit kleinerer Kapazität (Rampen und Verzweigungen, als Näherung für die nächste Ausfahrt) |
| `dwv_max_300m` | höchster Verkehr (`DWV_PW`, Personenwagen pro Werktag) auf einem Abschnitt, dessen Mitte höchstens 300 m entfernt ist, sonst 0 |

Die Arbeitsplätze im Umkreis (im Modell seit `B-v2.3`) stammen aus BFS STATENT 2023 pro Hektare (`data/statent/`),
gelesen mit `site_features.read_jobs` am Hektarenmittelpunkt. Werte unter 4 weist das BFS als 4 aus.

| Spalte | Berechnung |
|---|---|
| `jobs_300m`, `jobs_1km` | Beschäftigte im Umkreis von 300 m und 1 km |
| `retail_jobs_1km` | Beschäftigte im Detailhandel (NOGA 47) im Umkreis von 1 km |

### Nachbar-Merkmale in der Kreuzvalidierung

Die gespeicherten `nb_*`-Spalten in `points.parquet` rechnen mit allen brauchbaren Punkten, immer ohne den
eigenen Standort (alle Punkte im Umkreis von 50 m, siehe oben). «Ohne die eigene Station» reicht auch für
die Prüfung nach Standort nicht. Folds nach Standort sollten dieselbe `site_id` als Gruppe nehmen. So gerechnet passen die Spalten für die
Prüfung nach Standort und das finale Training, denn bei der Vorhersage für eine neue Zelle sind alle heutigen
Messungen bekannt.

Für die Prüfung «neue Region» (Folds nach `fold_block_10km` oder `fold_kanton`) müssen wir die Nachbarn
pro Fold aus den Trainingspunkten neu rechnen. Sonst liegen die Nachbarn eines Testpunkts
fast immer im selben Testblock, und das Modell sieht die Belegung der Testregion. Grössenordnung (lokaler
Lauf Modell v2, 5 Folds nach 10-km-Block): Spearman 0.38 mit Nachbarn aus allen Punkten, 0.19 mit
Nachbarn nur aus den Trainingsblöcken. Dafür gibt es `site_features.fold_neighbour_features()`:

```python
from site_features import NEIGHBOUR_COLUMNS, fold_neighbour_features
train = points["fold_block_10km"] != test_block
X[NEIGHBOUR_COLUMNS] = fold_neighbour_features(points, train)
```

Die Nachfrage- und POI-Merkmale hängen nicht von gemessenen Zielen ab und bleiben gleich.

## Annahmen

Alle stehen als Konstanten oben in den Skripten.

1. Der gedachte Punkt liegt am Einwohner-Schwerpunkt der bewohnten Hektaren der Zelle (88 % der Zellen),
   sonst am Zellmittelpunkt.
2. Die Stationsgrösse ist der Median über die Stationen pro Ladeart: AC 1 Punkt, DC 2, HPC 2.
3. Die Umkreise sind 1 km für Nachbarn und Nachfrage, 300 m für POIs, Verkehr und die nahen Arbeitsplätze und 1 km
   für die weiteren Arbeitsplätze (`site_features.py`).
4. Es gibt je ein Modell für AC und für DC + HPC (`model_v2.GROUPS`, seit `B-v2.3`). Im Modell für DC + HPC
   unterscheidet `ladeart` die beiden Arten.

## Was die Tabelle nicht macht

- Keine Vorhersage und keine Auswahl der Merkmale: Das entscheidet das Modell.
- Keine Änderung an den Verträgen 9.1 und 9.2.
