# Zelltabelle und Gemeindetabelle (`scripts/build_cells.py`)

Erzeugt `data/cells/cells.parquet` (eine Zeile pro 1-km-Zelle), `data/cells/municipalities.parquet`
(eine Zeile pro Gemeinde) und `data/cells/hectares.parquet` (eine Zeile pro bewohnter Hektare: Mittelpunkt `E`, `N`, `cell_id`, `pop`,
`ev_bev`, `ev_no_home` = BEV × Anteil ohne Heimladen, Szenario Flexibel; für die Umkreis-Merkmale in
`scripts/site_features.py`).
Die Spalten von `cells.parquet` erfüllen den Datenvertrag `CELL_COLUMNS` in
[app/backend/config.py](../app/backend/config.py).

```bash
python3 scripts/build_cells.py        # ca. 10 s, ca. 1.5 GB RAM
```

## Raster und Auswahl der Zellen

- LV95 (EPSG:2056). Zelle eines Punkts: `cell_e = floor(E/1000)`, `cell_n = floor(N/1000)`,
  `cell_id = "<cell_e>_<cell_n>"`.
- Aufgenommen wird jede Zelle mit Einwohnern, Verkehr (`car_km_weekday > 0`), Ladepunkten oder
  Parkplätzen, sofern sie Schweizer Gemeindegebiet berührt. Zellen nur ausserhalb der Schweiz
  (Liechtenstein, Ausland) fallen weg. Dadurch fehlen 2 Ladepunkte von Eponet in Liechtenstein, die in
  `charging_points.csv` als `in_switzerland_box == True` markiert sind.
- Ergebnis: 23'414 Zellen.

## Gemeinden

- Gemeindegrenzen: swissBOUNDARIES3D 2026-01, Layer `tlm_hoheitsgebiet`, nur `icc == "CH"` und
  `objektart == "Gemeindegebiet"` (ohne Liechtenstein, ohne Seeflächen der Kantone): 2'110 Gemeinden.
- Die BFE-Daten verwenden ältere Gemeindenummern. Fusionierte Gemeinden werden über `BFS_PREDECESSORS`
  aus [municipalities.py](../scripts/municipalities.py) ihren Nachfolgern zugeordnet
  (dieselbe Zuordnung wie im Modell). Alle 354'875 BEV der BFE-Datei sind zugeordnet.

## Spalten von `cells.parquet`

| Spalte | Einheit | Quelle | Berechnung |
|---|---|---|---|
| `cell_id` | Text | Raster | `"<cell_e>_<cell_n>"` |
| `cell_e`, `cell_n` | km | Raster | `floor(E/1000)`, `floor(N/1000)` der Südwest-Ecke |
| `x_center`, `y_center` | m, LV95 | Raster | `cell_e × 1000 + 500`, `cell_n × 1000 + 500` |
| `lat`, `lon` | Grad, WGS84 | Raster | Zellmittelpunkt mit pyproj umgerechnet (für die Karte) |
| `bfs_nummer` | BFS-Nummer | swissBOUNDARIES3D 2026 | Gemeinde, die den Zellmittelpunkt enthält; liegt er ausserhalb (See, Grenze), die Gemeinde mit der grössten Fläche in der Zelle |
| `gemeinde` | Text | swissBOUNDARIES3D | Name zu `bfs_nummer` |
| `kanton` | Kürzel | swissBOUNDARIES3D | `kantonsnummer` → Kürzel in BFS-Reihenfolge (`KANTONE` in config.py) |
| `pop` | Personen | BFS STATPOP 2022 (`B22BTOT`) | Summe der Hektaren, deren Südwest-Ecke in der Zelle liegt |
| `ev_bev` | Fahrzeuge | BFE Ladebedarfswelt, `Fahrzeugbestand_PW_Gemeinden.csv`, Jahr 2025, `Antrieb = BEV` | Pro Hektare: Gemeindewert × Einwohner der Hektare / Einwohner der Gemeinde, dann pro Zelle summiert. Zellen über Gemeindegrenzen erhalten so Anteile beider Gemeinden. Das sind Modellwerte des BFE, keine Zählung. |
| `ev_phev` | Fahrzeuge | wie `ev_bev`, `Antrieb = PHEV` | wie `ev_bev` |
| `share_no_home_charging` | Anteil 0–1 | BFE, `Anteil_BEV_kein_Heim_Gemeinden.csv`, Jahr 2025 | Szenario Flexibel, dieselbe Definition wie im Modell (`BASELINE_SCENARIO` in `municipalities.py`); pro Zelle mit `ev_bev` der Hektaren gewichtet. Zellen ohne Einwohner: Wert der Gemeinde. Bei fusionierten Gemeinden mit dem BEV-Bestand gewichtet. Fehlt für eine Gemeinde mit BEV-Bestand ein Szenariowert, bricht das Skript ab (statt 0 anzunehmen). |
| `car_km_weekday` | Fahrzeug-km pro Werktag | ARE NPVM 2017+, `DWV_PW`, `LENGTH` (m) | Σ `DWV_PW × LENGTH/1000 × Längenanteil in der Zelle`. Abschnitte werden exakt am Raster geschnitten (Längenanteil aus der Geometrie). Beide Fahrtrichtungen zählen, weil jede Richtung eigene Fahrten sind. |
| `max_dwv_pw` | Autos pro Werktag | NPVM | Höchster Querschnittswert eines Abschnitts in der Zelle. Das NPVM speichert jede Strasse zweimal (eine Zeile pro Richtung, gleiche Nummer `NO`); der Querschnitt ist die Summe beider Richtungen. |
| `parking_public` | Anzahl | OSM (Geofabrik), `osm_parking_public.csv` | Anzahl Objekte in der Zelle (Flächen als Mittelpunkt) |
| `parking_customers` | Anzahl | OSM, `osm_parking_customers.csv` | wie oben |
| `supermarkets` | Anzahl | OSM, `osm_supermarkets.csv` | wie oben |
| `fuel_stations` | Anzahl | OSM, `osm_fuel_stations.csv` | wie oben |
| `cp_total` | Ladepunkte | BFE ich-tanke-strom, `lv95/charging_points.csv`, `in_switzerland_box == True` | Anzahl Ladepunkte (EVSE) in der Zelle; jede `evse_id` einmal (6 von zwei Betreibern gemeldete Punkte nicht doppelt) |
| `cp_ac` | Ladepunkte | wie oben | `cp_total − cp_dc` |
| `cp_dc` | Ladepunkte | wie oben | Ladepunkte mit `dc == True` |
| `cp_kw_sum` | kW | wie oben | Summe `max_power_kw`; fehlende Leistung (6 % der Punkte) zählt als 0 |
| `cp_total_3x3` | Ladepunkte | wie oben | `cp_total` der Zelle und ihrer 8 Nachbarn |
| `cp_dc_3x3` | Ladepunkte | wie oben | `cp_dc` der Zelle und ihrer 8 Nachbarn |
| `dist_nearest_dc_km` | km | wie oben | Luftlinie vom Zellmittelpunkt zum nächsten DC-Ladepunkt (KD-Baum, LV95) |

Zusatzspalten (nicht im Vertrag, erlaubt):

| Spalte | Einheit | Berechnung |
|---|---|---|
| `share_no_home_charging_mean`, `_min`, `_max` | Anteil 0–1 | Mittelwert, kleinster und grösster Wert der drei Szenarien (Bequem, Flexibel, Geplant), gleich gewichtet wie `share_no_home_charging`. So gilt auch an Gemeindegrenzen `_min` ≤ `share_no_home_charging` ≤ `_max`. |
| `parking_public_capacity`, `parking_customers_capacity` | Parkfelder | Summe OSM-`capacity`, wo vorhanden und > 0; leer, wenn kein Objekt eine Kapazität hat. Nur 20–25 % der Objekte haben eine Angabe, deshalb nur als Untergrenze verwenden. |
| `cp_stations` | Stationen | Anzahl verschiedener `station_id` in der Zelle |

## Spalten von `municipalities.parquet`

| Spalte | Berechnung |
|---|---|
| `bfs_nummer`, `gemeinde`, `kanton` | swissBOUNDARIES3D 2026 |
| `pop` | Summe STATPOP 2022 der Hektaren in der Gemeinde (Hektarmittelpunkt; 289 Hektaren am Rand der nächsten Gemeinde zugeordnet) |
| `ev_bev`, `ev_phev` | BFE 2025, nach Fusionen summiert |
| `share_no_home_charging` (+ `_mean`, `_min`, `_max`) | Szenario Flexibel; Mittelwert und Spannweite der drei Szenarien |
| `cp_total`, `cp_dc` | Ladepunkte, deren Koordinate in der Gemeinde liegt; nur Punkte in Schweizer Zellen (ohne Liechtenstein), die knapp neben jeder Gemeindefläche liegen, gehen an die nächste Gemeinde. Summe gleich wie in der Zelltabelle. |

## Prüfungen (Ausgabe am Ende jedes Laufs)

| Prüfung | Ergebnis |
|---|---|
| Summe `pop` = STATPOP 2022 | 8'887'962 = 8'887'962 |
| Summe `cp_total` = Ladepunkte mit `in_switzerland_box` | Zellen 17'970 = Gemeinden 17'970 von 17'972 eindeutigen `evse_id` (2 in Liechtenstein, siehe oben) |
| `share_no_home_charging` innerhalb `[_min, _max]` derselben Zeile | 0 Zellen ausserhalb |
| Summe `ev_bev` (Zellen, Gemeinden) = BFE-Datei 2025 | 354'875 = 354'875 = 354'875 |
| Summe `ev_phev` = BFE-Datei | 168'569 = 168'569 |
| Fahrzeug-km in Zellen = NPVM total | 158.46 Mio. (Abweichung 3'300 km in Zellen ausserhalb der Schweiz) |
| Laufzeit, Speicher | rund 10 s, rund 1.5 GB |

## Grenzen

- E-Autos und Heimladen sind Modellwerte des BFE pro Gemeinde, auf Hektaren nach Einwohnern verteilt.
  Innerhalb einer Gemeinde hat jede Person also gleich viele E-Autos.
- Verkehr ist das Modelljahr 2017. Parkplatz-Kapazitäten in OSM sind lückenhaft.
