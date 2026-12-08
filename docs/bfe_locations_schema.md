# Historische Standorte der Ladepunkte (`scripts/bfe_locations.py`)

Wo stand welcher öffentliche Ladepunkt der Schweiz wann? Die Monatsdateien des Status-Archivs
(`docs/bfe_history_schema.md`) enthalten nur EvseID und Status. Dieses Skript liefert die Standorte dazu,
auch für IDs, die es heute nicht mehr gibt, und fasst Ladepunkte zu Standorten (Sites) zusammen.
Damit lassen sich das Alter einer Station, Neueröffnungen und die Konkurrenz zu früheren Zeitpunkten bestimmen.

```bash
python3 scripts/bfe_locations.py                    # lädt Fehlendes (~380 MB), einige Minuten
python3 scripts/bfe_locations.py --skip-download    # nur Tabellen neu rechnen
```

## Quellen

| Quelle | Inhalt | Zeitraum |
|---|---|---|
| Wayback Machine (web.archive.org), BFE-Datei `data/oicp/ch.bfe.ladestellen-elektromobilitaet.json` | ein Eintrag pro Ladepunkt mit EvseID und Koordinaten | Kopien von Mitte 2021 bis Oktober 2025, höchstens eine pro Quartal |
| Wayback Machine, BFE-GeoJSON `data/ch.bfe.ladestellen-elektromobilitaet_de.json` | ein Feature pro Standort mit Koordinaten und HTML-Beschreibung (Anzahl Ladepunkte, Leistung), aber ohne EvseID | wie oben |
| Git-Historie des Archivs `ebp-group/225469-BFE-Ladeinfrastruktur-Data`, Datei `data/ch.bfe.ladestellen-elektromobilitaet.json` | wie die OICP-Datei oben | eine Version pro Monat ab 24.10.2025 |

Ausgewählt werden pro Datei und Quartal die grösste Kopie über 100 kB (kleinere sind Weiterleitungen oder leer).
Rohdateien unverändert in `data/bfe_locations/raw/`, jeder Download in `data/_manifest.csv`. Quellenangabe: BFE
(ich-tanke-strom.ch), über Internet Archive bzw. EBP-Archiv. Fehlen HTTPS-Zertifikate, gilt dasselbe wie bei
`bfe_status_history.py` (certifi oder Systemdatei, sonst Abbruch mit Anleitung).

## Ausgaben (`data/bfe_locations/`)

### `evse_snapshots.parquet`: eine Zeile pro Ladepunkt und Schnappschuss (OICP und Git)

| Spalte | Bedeutung |
|---|---|
| `snapshot`, `source` | Datum der Kopie (UTC), `wayback_oicp` oder `git` |
| `evse_id`, `operator_id`, `station_id` | wie in `charging_points.csv` |
| `lat`, `lon`, `E`, `N`, `cell_e`, `cell_n`, `cell_id` | Position wie in `to_lv95.py` (inklusive Korrektur vertauschter Koordinaten); nur Punkte in der Schweiz-Box |
| `max_power_kw`, `dc` | wie in `to_lv95.py` |
| `site_id` | Standort (siehe unten) |

### `evse_locations.parquet`: eine Zeile pro EvseID

Letzte bekannte Position und Eigenschaften, `first_snapshot`, `last_snapshot`, `n_snapshots`,
`moved_m` (Ausdehnung aller Positionen der ID; grosse Werte = ID an einem anderen Ort wiederverwendet), `site_id`.

### `sites.parquet`: eine Zeile pro Standort

Ladepunkte, deren Positionen weniger als 25 m auseinanderliegen (direkt oder über andere), bilden einen
Standort (`--radius`). Dazu kommen GeoJSON-Standorte ohne EvseID.

| Spalte | Bedeutung |
|---|---|
| `site_id`, `E`, `N`, `cell_id` | Mittelpunkt der Positionen |
| `n_evse_ids`, `operators` | alle EvseIDs, die je an diesem Standort waren, und ihre Betreiber |
| `first_snapshot`, `last_snapshot`, `n_snapshots` | erster und letzter Schnappschuss mit dem Standort |
| `first_archive` | frühestes Auftreten einer EvseID des Standorts im Status-Archiv (`data/bfe_history/points.parquet`, falls vorhanden) |
| `first_seen` | früheres der beiden, also das beste Eröffnungsdatum |
| `first_seen_source` | `archive`: auf den Monat genau (erster Status einer EvseID am Standort); `snapshot`: nur bekannt, dass der Standort zwischen der vorherigen und dieser Kopie eröffnet wurde |
| `first_seen_censored` | `True`, wenn der Standort schon zu Beginn der Daten da war; das echte Eröffnungsdatum ist dann früher |

### `site_snapshots.parquet`: eine Zeile pro Standort und Schnappschuss

`site_id`, `snapshot`, `source` (`wayback_oicp`, `git`, `wayback_geojson`), `n_points` (Ladepunkte an diesem
Standort zu diesem Zeitpunkt). Grundlage für die Konkurrenz zu einem früheren Zeitpunkt.

### `coverage.csv`: eine Zeile pro Archiv-Monat

`evse_ids` (aktive IDs im Archiv), `share_today` (Anteil mit Position nur aus `charging_points.csv`),
`share_located` (Anteil mit einer Position aus allen Schnappschüssen).

## Prüfungen

| Prüfung | Ergebnis |
|---|---|
| Schnappschüsse | 4 OICP-Kopien (9.7.2022, 19.10.2022, 30.8.2025, 16.10.2025), 3 GeoJSON-Kopien (24.8.2021, 27.3.2023, 14.4.2024), 13 Monatsversionen aus der Git-Historie (30.11.2025 – 25.11.2026). Die GeoJSON-Kopie vom 22.6.2025 ist bei 5 MiB abgeschnitten und wird verworfen. Download 376 MB, danach Laufzeit rund 4 s |
| Ladepunkte pro Schnappschuss (in der Schweiz-Box) | 6'324 (8/2021), 8'282 (7/2022), 9'662 (3/2023), 13'395 (4/2024), 17'189 (8/2025), 19'399 (11/2026); passt zur Zahl der IDs im Status-Archiv |
| EvseIDs mit Position | 34'918 (heute in `charging_points.csv`: 17'864) |
| Anteil der aktiven Archiv-IDs mit Position (nur heute → mit Historie) | 7/2022: 16 % → 94 %; 10/2023: 20 % → 73 %; 7/2024: 27 % → 70 %; 7/2025: 40 % → 96 %; ab 10/2025: 52 % → 99 % (`coverage.csv`) |
| Standorte (Punkte innerhalb 25 m) | 8'603, davon 6'397 im letzten Schnappschuss; Median 2 EvseIDs pro Standort |
| Neue Standorte (nicht schon zu Beginn der Daten da) | 5'972: 2022 1'184, 2023 942, 2024 1'364, 2025 1'220, 2026 1'262; davon 4'802 über das Archiv auf den Monat datiert, 1'170 nur über Schnappschüsse |
| EvseIDs, die mehr als 100 m «umgezogen» sind | 348 (ID an einem anderen Ort wiederverwendet oder Koordinaten korrigiert) |

## Grenzen

- Für 2023 und 2024 gibt es nur je eine GeoJSON-Kopie, ohne EvseID. Ladepunkte, die zwischen zwei
  Kopien eröffnet und wieder verschwunden sind, fehlen.
- Das Eröffnungsdatum ist nur so genau wie die Daten: im Archiv auf den Monat, sonst auf den Abstand zwischen Kopien.
  Standorte mit `first_seen_source = snapshot` häufen sich deshalb an den Kopien-Daten (z. B. 2023 Q1, 2024 Q2).
  922 neue Standorte liegen vor August 2022, also in der Lücke zwischen der Kopie vom August 2021 und dem Start des
  Archivs; sie können schon Ende 2021 eröffnet haben. Für Auswertungen zur Anlaufzeit nur Standorte mit
  `first_seen_source = archive` ab August 2022 verwenden.
- Sprünge wie im 1. Quartal 2026 (658 neue Standorte) vor der Verwendung prüfen: Neue IDs an leicht verschobenen
  Koordinaten (mehr als 25 m) erscheinen als neuer Standort.
- Ein Standort fasst Positionen innerhalb von 25 m zusammen. In dichten Parkhäusern können zwei Betreiber zu einem Standort
  zusammenfallen; Koordinaten einzelner Betreiber sind ungenau.
- GeoJSON-Standorte werden über die Position zugeordnet, nicht über eine ID.
