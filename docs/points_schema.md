# Trainingstabelle pro Ladepunkt (`scripts/build_points.py`)

Eine Zeile pro gemessenem Ladepunkt (Archiv des BFE-Status Nov 2025 – Okt 2026 und/oder wattradar KW41–45
2026) mit Zielgrössen, eigenen Merkmalen, den Merkmalen seiner 1-km-Zelle und Konkurrenz ohne die eigene
Station. Grundlage für das Schweizer Belegungsmodell (Version 2). Ausgabe: `data/points/points.parquet`
(nicht im Git).

```bash
python3 scripts/build_cells.py          # einmal, schreibt data/cells/
python3 scripts/bfe_status_history.py   # einmal, schreibt data/bfe_history/ (Pflicht: Hauptziel)
python3 scripts/build_points.py         # rund 3 s, braucht nur pandas, numpy, pyarrow, scipy
```

## Zwei Zielgrössen, zwei Filter

| Ziel | Quelle | Filter |
|---|---|---|
| `occupied_share_12m` (Hauptziel) | Archiv, Nov 2025 – Okt 2026 | `use_for_training`, `exclude_reason` |
| `charges_per_day` (zweites Ziel) | wattradar KW41–45, 3-Minuten-Takt | `use_for_charges`, `exclude_reason_charges` |

Ausgeschlossene Punkte bleiben in der Tabelle. Der Grund nennt jeweils die erste zutreffende Regel. Die
Grenzwerte stehen oben im Skript.

## Welche Punkte

- Alle Punkte mit wattradar-Messung oder mit Archivdaten im 12-Monats-Fenster, die heute einen Standort im
  BFE-Bestand haben und in einer Schweizer Zelle liegen: 17'860. Davon sind 40 nur im Archiv.
  Die übrigen IDs sind heute nicht mehr in den BFE-Daten (keine Koordinaten) oder liegen in Liechtenstein.

Für das Hauptziel schliessen wir Punkte aus diesen Gründen aus (`exclude_reason`):

| `exclude_reason` | Regel | Punkte |
|---|---|---|
| `no_archive_data` | kein Monat mit genug bekanntem Status im Fenster (u. a. alle 444 Tesla-Punkte) | 1'016 |
| `too_few_months` | weniger als 6 von 12 Monaten mit Belegung (neue Stationen, neue EvseIDs; AC 1'539, DC 465, HPC 775) | 2'779 |
| `out_of_service` | mehr als 50 % der beobachteten Zeit ausser Betrieb (12 Monate) | 201 |
| `long_term_parker` | Belegung über 40 % bei weniger als 0.2 Ladungen pro Tag (wattradar, sonst Archiv) | 139 |
| `test_station` | BFE `accessibility = Test Station` | 0 |

Es bleiben 13'725 Punkte (AC 10'684, DC 2'083, HPC 958) an 8'780 Stationen, alle 26 Kantone, 364 Blöcke
à 10 km. Im Median 12 Monate pro Punkt. HPC ist dünn: Tesla meldet keinen Status, und viele
Schnelllader sind jünger als 6 Monate. Gegenüber der wattradar-Belegung (Herbst) Spearman 0.76.

Für die Ladungen pro Tag gelten eigene Gründe (`exclude_reason_charges`):

| `exclude_reason_charges` | Regel | Punkte |
|---|---|---|
| `not_in_wattradar` | Punkt nur im Archiv | 40 |
| `too_few_days` | weniger als 28 von 35 Messtagen | 345 |
| `out_of_service` | mehr als 50 % der gemessenen Zeit ausser Betrieb | 850 |
| `no_status` | im Archiv mindestens 30 % der Zeit «unbekannt», in den Monaten der wattradar-Wochen (KW41–45: Oktober und November 2026) | 1'924 |
| `long_term_parker` | Belegung über 40 % bei weniger als 0.2 Ladungen pro Tag | 77 |
| `test_station` | BFE `accessibility = Test Station` | 0 |

Es bleiben 14'624 Punkte (AC 10'766, DC 2'267, HPC 1'591).

Den Grund `no_status` braucht es, weil wattradar nur die Zeit «ausser Betrieb» abzieht; unbekannter Status zählt dort als frei.
Ein Punkt, der nie einen Status meldet, erscheint deshalb mit 0 Ladungen und 0 belegten Stunden, obwohl
niemand weiss, ob er benutzt wird (falsche Nullen, z. B. alle 444 Tesla-Punkte). Ein Punkt, der nur zeitweise
meldet, erscheint zu wenig belegt. Verhältnis wattradar-Belegung zu Archiv-Belegung (bekannte Zeit, Oktober
2026) im Median: unter 10 % unbekannt 0.99, 10–30 % 0.86, 30–90 % 0.50. Darum die Schwelle 30 %.
Betroffen sind vor allem Energie 360° (828), Tesla (444), PLUG N ROLL (134), Saascharge (107), swisscharge (107)
und Power Up (70). 1'388 der 1'924 Punkte haben 0 Ladungen. Die Monate leitet das Skript aus den Wochen im
wattradar-Zip ab (`wattradar_months`). Hat das Archiv keinen davon, bricht es ab. Beim Hauptziel stellt sich
das Problem nicht: Das Archiv rechnet nur mit bekannter Zeit.

Punkte ohne Ladung, die ihren Status melden, bleiben in beiden Filtern: Sie sind echte Information.

## Ohne wattradar

Die wattradar-Daten sind nur für das Projekt lizenziert und fehlen deshalb im öffentlichen Repo. Ohne das Zip in
`data/wattradar/` läuft das Skript trotzdem: `charges_per_day` bleibt leer, die Ladeart kommt aus Gleichstrom und
Leistung, die Gemeinde aus dem Zellmittelpunkt, und der Filter `long_term_parker` nimmt die Ladungen aus dem
Archiv. Das Hauptziel ist dasselbe, aber die Tabelle weicht leicht ab (geprüft am 8.12.): 13'790 statt 13'725
Trainingspunkte (78 Punkte gelten nicht mehr als Dauerparker, 13 fallen weg), 17 Punkte sind HPC statt DC, 130 liegen
in einem anderen Kanton. Die Kreuzvalidierung des Modells der App bleibt
innerhalb der Streuung über die Folds: Spearman nach Standort 0.308 statt 0.313, neue Region 0.248 statt 0.242,
Kantone 0.218 statt 0.223. Genau die veröffentlichten Zahlen gibt es nur mit dem Datenpaket.

## Spalten

| Spalte | Einheit | Berechnung |
|---|---|---|
| `evse_id`, `station_id` | Text | BFE; `station_id` als Gruppe, damit Punkte einer Station im selben Fold bleiben |
| `site_id` | Text | Standort: alle BFE-Punkte verkettet innerhalb von 50 m plus dieselbe Station (`site_features.site_ids`, Label = kleinste `evse_id`). Nachbar-Merkmale lassen den eigenen Standort aus. Gruppe für die Folds nach Standort |
| `cell_id`, `cell_e`, `cell_n`, `E`, `N`, `lat`, `lon` | | Lage aus `lv95/charging_points.csv` |
| `ladeart` | AC / DC / HPC | wattradar (HPC = Gleichstrom ab 150 kW); fehlt sie, aus `dc` und `max_power_kw` abgeleitet |
| `use_for_training`, `exclude_reason` | | Filter für das Hauptziel, siehe oben |
| `occupied_share_12m` | Anteil 0–1 | Hauptziel. Archiv: Σ belegte Stunden / Σ bekannte Stunden (frei + belegt) über die Monate Nov 2025 – Okt 2026 mit mindestens 24 h bekanntem Status |
| `months_12m` | Monate | Anzahl dieser Monate (0–12) |
| `hours_known_12m` | Stunden | Σ bekannte Stunden; Gewicht im Modell |
| `out_of_service_share_12m` | Anteil 0–1 | Σ Stunden ausser Betrieb / Σ beobachtete Stunden, dieselben Monate |
| `sessions_per_day_12m` | Ladungen pro Tag | Archiv, Untergrenze (Schnappschuss alle 15–50 min); nur für den Filter `long_term_parker` ohne wattradar |
| `use_for_charges`, `exclude_reason_charges` | | Filter für `charges_per_day`, siehe oben |
| `charges_per_day` | Ladungen pro Tag | Σ `ladungen` / verfügbare Tage (Σ (`messtage` × 24 − `stunden_ausser_betrieb`) / 24). Zweites Ziel. Untergrenze (Wechsel frei → besetzt im 3-Minuten-Takt). Leer für Punkte nur im Archiv. |
| `occupied_share` | Anteil 0–1 | Σ `belegte_stunden` / Σ verfügbare Stunden (`messtage` × 24 − `stunden_ausser_betrieb`). Herbstwert zur Prüfung. Das Hauptziel ist `occupied_share_12m`. Belegt heisst: ein Auto steht dort. Ausfallzeit zählt nicht als frei, wie in der eigenen Aufzeichnung (`n_occupied / n_known`). Nie in Betrieb → leer. |
| `out_of_service_share` | Anteil 0–1 | Σ `stunden_ausser_betrieb` / (Σ `messtage` × 24) |
| `archive_unknown_share` | Anteil 0–1 | Archiv des BFE-Status: Σ Stunden «unbekannt» / Σ beobachtete Stunden in den Monaten der wattradar-Wochen; leer, wenn der Punkt nicht im Archiv ist. Nur für den Filter, kein Merkmal |
| `days_measured`, `weeks`, `hours_occupied`, `charges`, `hours_out_of_service` | | Summen über KW41–45 |
| `operator` | Text | BFE. Für neue Standorte unbekannt: im Modell weglassen oder nur als Kontrolle. |
| `max_power_kw` | kW | BFE; fehlt bei 1'154 Punkten |
| `dc`, `accessibility`, `open_24h` | | BFE |
| `pop` … `fuel_stations`, `parking_*_capacity` | | Werte der Zelle, siehe [cells_schema.md](cells_schema.md) |
| `bfs_nummer`, `gemeinde`, `kanton` | | Gemeinde des Punkts selbst (wattradar, nach Koordinate; sonst die des Zellmittelpunkts), Name und Kanton dazu aus `municipalities.parquet`. 169 Punkte liegen so in einem anderen Kanton als ihr Zellmittelpunkt. |
| `station_points`, `station_dc_points` | Ladepunkte | Punkte (davon DC) der eigenen Station |
| `cp_other_500m`, `cp_other_1000m` | Ladepunkte | BFE-Ladepunkte anderer Stationen im Umkreis (Luftlinie, LV95) |
| `cp_dc_other_500m`, `cp_dc_other_1000m` | Ladepunkte | davon DC |
| `cp_other_cell`, `cp_dc_other_cell` | Ladepunkte | `cp_total` bzw. `cp_dc` der Zelle minus eigene Station (Stationen liegen nie in zwei Zellen; beide zählen jede `evse_id` einmal) |
| `cp_other_3x3`, `cp_dc_other_3x3` | Ladepunkte | dasselbe im 3×3-Umfeld |
| `dist_nearest_other_dc_km` | km | Luftlinie zum nächsten DC-Punkt einer anderen Station |
| `ev_per_cp_3x3` | E-Autos pro Ladepunkt | `ev_bev / (cp_other_3x3 + 1)`, Baseline aus dem Proposal. Vergleichswert D, wie früher `demand_baseline` im Modell v1, aber ohne eigene Station |
| `fold_kanton` | Kürzel | Gruppe für die räumliche Kreuzvalidierung |
| `fold_block_10km` | Text | `floor(E/10000)_floor(N/10000)`, Gruppe für die Robustheitsprüfung |

Dazu kommen die Standort-Merkmale `nb_*`, `pop_1km`, `ev_bev_1km`, `ev_no_home_1km`, `ev_no_home_per_cp_1km`,
`poi_*_300m`, die Strassen `dist_motorway_km`, `dist_ramp_km`, `dwv_max_300m` (NPVM) und die Arbeitsplätze
`jobs_300m`, `jobs_1km`, `retail_jobs_1km` (STATENT) aus `scripts/site_features.py`, gleich wie in der
Bewertungstabelle. Die Berechnung steht in [candidates_schema.md](candidates_schema.md), Abschnitt C.

## Warum «andere Stationen»

`cp_total` der Zelle enthält den Punkt selbst und die anderen Punkte seiner Station. Ein Modell
würde dann lernen, dass «viele Ladepunkte» mit der eigenen Stationsgrösse zusammenhängt, und für einen
neuen Standort in einer leeren Zelle falsch rechnen. Für die Vorhersage gilt: Ein neuer Punkt hat keine
eigene Station, also sind `cp_other_*` dort einfach die heutigen Ladepunkte der Umgebung. Dasselbe gilt für `ev_per_cp_3x3`: Mit `cp_total_3x3` im
Nenner hätte ein Hub mit 75 Punkten in einer Zelle mit 2'000 BEV im Training rund 25, ein neuer
Standort ohne Hub aber rund 400.

Das Skript prüft die Tabelle vor dem Schreiben (doppelte `evse_id`, negative `cp_other_*`, fehlender
Kanton) und schreibt bei einem Fehler nichts.
