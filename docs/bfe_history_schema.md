# Historischer Status der Ladepunkte (`scripts/bfe_status_history.py`)

Belegung jedes öffentlichen Ladepunkts der Schweiz pro Monat von Juni 2022 bis Oktober 2026, aus dem
öffentlichen Archiv [`ebp-group/225469-BFE-Ladeinfrastruktur-Data`](https://github.com/ebp-group/225469-BFE-Ladeinfrastruktur-Data)
(früher `metaodi/bfe-emob`). Das Archiv speichert den BFE-Statusfeed (ich-tanke-strom.ch) etwa alle 15 Minuten
und veröffentlicht pro Monat eine Parquet-Datei mit Statusphasen pro Ladepunkt (EVSE). PyArrow 19.0.0
enthält einen Parquet-Lesefehler, der diese Dateien als inkompatibel erscheinen lassen kann; der Fehler
wurde in PyArrow 19.0.1 behoben. Die Anforderungen schliessen deshalb nur Version 19.0.0 aus.

```bash
python3 scripts/bfe_status_history.py                         # alle Monate, lädt Fehlendes (~130 MB, ~1 min)
python3 scripts/bfe_status_history.py --months 2025-01:2026-10
python3 scripts/bfe_status_history.py --skip-download         # nur Tabellen neu rechnen
```

Fehlen Python die HTTPS-Zertifikate (häufig bei Python von python.org auf dem Mac), nimmt das Skript `certifi`
oder die Zertifikatsdatei des Systems; geht beides nicht, bricht es sofort mit einer Anleitung ab
(`Install Certificates.command` oder `python3 -m pip install certifi`). Andere Fehler stehen pro Datei auf dem Bildschirm.

Rohdateien unverändert in `data/bfe_history/raw/` (`status_intervals_YYYY-MM.parquet`, `snapshots_YYYY-MM.parquet`);
jeder Download steht in `data/_manifest.csv`. Quelle: BFE-Daten, Quellenangabe nötig; Archiv von EBP (Code MIT).

## Ausgaben

### `data/bfe_history/point_month.parquet`: eine Zeile pro Ladepunkt und Monat

| Spalte | Einheit | Berechnung |
|---|---|---|
| `month`, `evse_id`, `operator_id` | | Monat `YYYY-MM`, EvseID wie in `charging_points.csv`, Betreiber |
| `hours_available`, `hours_occupied`, `hours_out_of_service`, `hours_unknown`, `hours_removed` | h | Dauer der Statusphasen im Monat, ohne die Zeiten ohne Schnappschuss (Lücke länger als `--max-gap-hours`, Standard 2 h) |
| `hours_known` | h | `hours_available + hours_occupied` |
| `hours_observed` | h | Summe aller Status |
| `occupied_share` | Anteil 0–1 | `hours_occupied / hours_known`, also wie die eigene Aufzeichnung (`n_occupied / n_known`) und wattradar auf die Zeit in Betrieb bezogen; leer unter 24 bekannten Stunden (`--min-known-hours`) |
| `sessions` | Anzahl | direkte Wechsel AVAILABLE → OCCUPIED, also eine Untergrenze (siehe unten) |
| `sessions_per_day` | pro Tag | `sessions / (hours_known / 24)` |
| `out_of_service_share`, `unknown_share` | Anteil 0–1 | bezogen auf `hours_observed` |
| `coverage_share` | Anteil 0–1 | `hours_observed` / Stunden mit Schnappschüssen im Monat |

Statusabbildung des Archivs: OICP `Occupied` und `Reserved` → `OCCUPIED`; `OutOfService` → `OUT_OF_SERVICE`;
`EvseNotFound` → `REMOVED`. Standard ist die Quelle `oicp` (bis November 2026); `--source ocpi|all` für später.

### `data/bfe_history/months.csv`: eine Zeile pro Monat

Anzahl Schnappschüsse, Median-Abstand, ausgelassene Lückenstunden, Ladepunkte, gepoolte und mittlere Belegung,
mittlere Ladungen pro Tag, mittlerer Ausfallanteil. Damit Monate mit schlechter Abdeckung erkennbar sind.

### `data/bfe_history/points.parquet`: eine Zeile pro Ladepunkt

`first_seen`, `last_seen`, `months_present`; `first_seen_censored = True`, wenn der Punkt schon zu Beginn des
gerechneten Zeitraums da war.

## Prüfungen

| Prüfung | Ergebnis |
|---|---|
| Umfang | 52 Monate (Juni 2022 – November 2026), 811'041 Zeilen, 47'187 verschiedene EvseIDs, Laufzeit rund 1 min |
| Oktober 2026 gegen wattradar KW41–44 (pro Ladepunkt, Belegung auf Zeit in Betrieb) | 18'216 Punkte, Pearson 0.98, Spearman 0.99 |
| Belegung Schweiz (gepoolt) | 8.3 % (Mai 2023) bis 13.3 % (Juni 2022). Winter höher als Frühling und Herbst. Oktober 2026: 10.9 %, November 2026: 11.9 % |
| Heutige BFE-Punkte im Archiv | 17'833 von 17'972 |

## Verwendung im Modell

Hauptziel des Modells ist die Belegung jedes heutigen Ladepunkts über die letzten 12 Monate
(Nov 2025 – Okt 2026): `occupied_share_12m = Σ hours_occupied / Σ hours_known` über die Monate mit
`occupied_share`, nur Punkte mit mindestens 6 Monaten. `build_points.py` schreibt diese Spalten in
`points.parquet`. Begründung: `docs/model_v2.md`.

| Prüfung | Ergebnis |
|---|---|
| Heutige Punkte (17'972) mit Archivdaten in Nov 2025 – Okt 2026 | 16'846, mindestens 6 Monate: 14'066, mindestens 9: 8'886, alle 12: 7'678 |
| Rangfolge Nov–Apr gegenüber Mai–Okt (gleiche 13'907 Punkte) | Spearman 0.76 |
| Rangfolge 12 Monate Archiv gegenüber 5 Wochen wattradar (gleiche 14'064 Punkte) | Spearman 0.77, Mittel 10.9 % gegenüber 10.6 % |

Die älteren Jahre dienen für das Wachstum und die Prüfung über die Zeit, nicht für das Training: Die Merkmale
beschreiben den heutigen Stand, und die Monatsdateien enthalten keine Standorte.

## Grenzen

- August bis Mitte Oktober 2025 fehlen ganz. Lange Lücken ohne Schnappschuss: November 2024 (343 h),
  Mai 2026 (97 h), August 2026 (95 h). Diese Zeiten sind herausgerechnet. Die Monate sind trotzdem unvollständig.
- Der Takt ist meist 15 min, von Februar bis Juli 2026 nur 20–53 min. Die Belegung hängt kaum vom Takt ab,
  `sessions` aber stark, weil kurze Ladungen und kurze Pausen wegfallen. Ladungen pro Tag deshalb nur zwischen
  Monaten mit ähnlichem Takt vergleichen und nicht mit wattradar (3-min-Takt) gleichsetzen.
- EvseIDs wechseln, weil Betreiber neue IDs vergeben. Von 17'830 IDs im Oktober 2025 sind im Oktober 2026 noch
  11'520 da, von Oktober 2024 noch 6'723. `first_seen` ist deshalb kein verlässliches Inbetriebnahmedatum.
  Lange Reihen pro Ladepunkt gibt es nur für IDs, die gleich geblieben sind. Das Alter einer Station kommt über
  den Standort aus [bfe_locations_schema.md](bfe_locations_schema.md), weil die Monatsdateien keine Koordinaten
  enthalten.
- Die Abdeckung wächst: Juni 2022 rund 7'600 Punkte mit Belegung, Oktober 2026 rund 18'200. Frühe Monate sind
  nicht repräsentativ für das heutige Netz.
- Tesla meldet immer `Unknown` und hat deshalb keine Belegung. «Occupied» heisst eingesteckt, nicht ladend.
- Seit November 2026 stellt das BFE auf OCPI um. Die alten OICP-Dateien werden eingestellt. Im Archiv enthält
  OCPI im November 2026 erst rund 5'000 statt 20'000 EVSE.
