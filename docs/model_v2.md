# Modell v2 (`scripts/model_v2.py`, `scripts/predict_v2.py`)

Das ist unser Schweizer Belegungsmodell (Variante B). Es lernt an der gemessenen Belegung bestehender Ladepunkte,
welche Umgebung einen Standort gut auslastet, und sagt damit die Belegung eines neuen Ladepunkts in jeder Zelle
vorher. In der App läuft die Version `B-v2.3`. Die Notiz beschreibt zuerst den heutigen Stand und danach, wie wir
dahin kamen. Eine Zusammenfassung auf Englisch steht in [methodology.md](methodology.md).

```bash
python3 scripts/build_cells.py && python3 scripts/bfe_status_history.py
python3 scripts/download_ev_data.py --only extra            # STATENT (Arbeitsplätze)
python3 -I scripts/build_points.py && python3 -I scripts/build_candidates.py
python3 -I scripts/model_v2.py       # Kreuzvalidierung, rund 11 min
python3 -I scripts/predict_v2.py     # Vorhersage für die App, rund 6.5 min
```

Ausgaben in `data/model/`:
- `v2_cv_metrics.csv`: Kennzahlen der Kreuzvalidierung
- `v2_oof.parquet`: Vorhersagen ausserhalb des Trainings pro Punkt
- `v2_importance.csv`: Wichtigkeit der Merkmale
- `predictions.parquet`: Vorhersage pro Zelle und Ladertyp
- `v2_band_*.csv`, `v2_band_oof.parquet`: Fehler ausserhalb des Trainings für die Chance auf Break-even

## Daten und Zielgrösse

Wir trainieren auf 13'725 Ladepunkten aus `points.parquet` mit `use_for_training` (AC 10'684, DC 2'083, HPC 958)
an 4'786 Standorten. Ein Standort (`site_id`) umfasst alle Punkte, die innerhalb von 50 m verkettet sind.

Das Ziel ist `occupied_share_12m`, die Belegung von November 2025 bis Oktober 2026 über die Zeit mit bekanntem
Status: im Mittel 10.4 %, im Median 7.1 %. Jeder Punkt zählt mit seinen bekannten Stunden (`hours_known_12m`),
geteilt durch die Zahl der Trainingspunkte am Standort und normiert auf Mittel 1 (`model_v2.sample_weights`).

Das Modell hat 42 Merkmale (Spalten in [points_schema.md](points_schema.md) und
[candidates_schema.md](candidates_schema.md)). Keines davon ist eine Messung des Punkts selbst; das Skript prüft das
gegen `POINTS_ONLY` in `build_candidates.py`.

- *Zelle:* Einwohner, E-Autos, Anteil ohne Heimladen, Verkehr, Parkplätze und weitere OSM-Objekte.
- *Um den Punkt:* Einwohner, E-Autos und E-Autos ohne Heimladen in 1 km, OSM-Objekte in 300 m.
- *Konkurrenz ohne eigene Station:* Ladepunkte in 500 m, 1 km, in der Zelle und im 3×3, Distanz zum nächsten
  DC-Punkt einer anderen Station, Vergleichswert D (E-Autos pro Ladepunkt).
- *Strasse:* Distanz zur Autobahn, Distanz zur nächsten Rampe oder Verzweigung, höchster Verkehr in 300 m.
- *Arbeitsplätze:* Beschäftigte in 300 m und in 1 km, Beschäftigte im Detailhandel in 1 km.
- *Eigene Eigenschaften:* Ladeart, Leistung, Stationsgrösse, DC-Punkte der Station, 24-h-Betrieb, Zugänglichkeit.

Die Belegung gemessener Nachbarn ist nicht im Modell der App. Sie bringt nichts dazu, sobald der eigene Standort
nicht mitzählt (Abschnitt «Leck: eigener Standort»).

## Modell

Es gibt je ein Gradient Boosting für AC und für DC + HPC (`model_v2.GROUPS`). AC steht für Laden am Ziel und im
Quartier, DC + HPC für Laden unterwegs. DC 50, 150 und 350 kW teilen sich das zweite Modell; Ladeart und Leistung
unterscheiden sie.

Beide Modelle nutzen den Poisson-Verlust mit Lernrate 0.05, 400 Bäumen, höchstens 31 Blättern, mindestens 40
Punkten pro Blatt und L2 1. Wir haben diese Einstellungen einmal gesetzt und danach nur geprüft, wie empfindlich das
Ergebnis auf sie reagiert (Abschnitt «Modellwahl und Hyperparameter»). Das Band kommt aus Quantil-Modellen derselben
Art bei 10 % und 90 %, die wir pro Ladeart konform verbreitern (Abschnitt «Vorhersage für die Zellen»).

In der Kreuzvalidierung heisst das Modell `gbm_app_w_hs`, in `predict_v2.py` `MODEL = "gbm_app"`.

## Prüfung

Wir prüfen zwei Fragen mit zwei Aufteilungen zu je 5 Folds. Die Kennzahlen sind pro Fold gerechnet und dann
gemittelt.

| Aufteilung | Frage | Nachbarn |
|---|---|---|
| **Standort** (Folds nach Standort) | Wie gut ist die Vorhersage für einen neuen Standort, wo in der Nähe schon gemessen wird? | Testpunkte: aus allen übrigen Standorten, wie im Einsatz. Trainingspunkte: nur aus dem Training |
| **Neue Region** (10-km-Blöcke, Kontrolle: Kantone) | Wie gut ist sie in einer Region, aus der das Modell nichts gelernt hat? | nur aus den Trainingsregionen |

Die Kennzahlen sind Spearman (stimmt die Rangfolge?), MAE, R² und der Lift, also die Belegung der 10 % Punkte mit
der höchsten Vorhersage geteilt durch die mittlere Belegung. Wir messen pro Punkt und zusätzlich pro Standort; pro
Standort zählt jeder Ort einmal, wie bei der Frage der App.

Die 10 km sind eine runde Wahl. Die Trainingspunkte liegen in 364 Blöcken, was für 5 Folds reicht, und ein Block ist
deutlich gröber als ein Standort und feiner als ein Kanton. Wie weit ein Testpunkt dabei vom Training entfernt ist, steht im Abschnitt
«Prüfung nach Distanz zum Training».

Das Modell muss drei Vergleichswerte schlagen:
- den Mittelwert je Ladeart;
- Vergleichswert D, also E-Autos ohne Heimladen pro Ladepunkt im Umkreis, die Faustregel aus unserem Proposal;
- die Nachbar-Regel, die mittlere Belegung der gemessenen Standorte gleicher Ladeart in 1 km (sonst der 5
  nächsten, nie des eigenen Standorts).

### Leck: eigener Standort

Eine BFE-«Station» ist oft nur eine Ladesäule eines grösseren Standorts. 8'296 Paare von Trainingspunkten
verschiedener Stationen stehen am selben Ort (unter 1 m, immer derselbe Betreiber). Ihre Belegung stimmt
untereinander zu 0.76 überein. Lassen die Nachbar-Merkmale nur die eigene Station aus, sieht ein Punkt die Belegung
seiner Nachbarsäule. Ein gedachter neuer Punkt in einer Zelle hat diese Information nicht.

| Folds nach Standort, Spearman (`B-v2.1`) | eigene Station ausgelassen | eigener Standort ausgelassen |
|---|---|---|
| Nachbar-Regel | 0.36 | 0.18 |
| Gradient Boosting mit allen Merkmalen | 0.46 (Lift 2.2, R² 0.24) | 0.30 (Lift 1.7, R² 0.08) |
| Gradient Boosting nur mit Umgebung | 0.32 | 0.31 |

Die Umgebung ist kaum betroffen, die Nachbarn fast vollständig. Ihr Signal kam zum grössten Teil vom eigenen
Standort. `site_features.py` lässt deshalb den ganzen eigenen Standort aus. `site_ids` fasst dafür alle BFE-Ladepunkte
im Umkreis von 50 m (verkettet) und alle Punkte derselben Station zusammen. Der grösste Standort hat 75 Punkte.
`model_v2.py` gruppiert die Folds nach `site_id` und rechnet die Nachbarn in jedem Fold neu. In einem Block-Fold
haben die Testpunkte so in 14 % der Fälle einen Nachbarn in 1 km statt in 86 % mit den gespeicherten Spalten.

Ebenfalls geprüft: Keine Station ist auf mehrere Folds verteilt (Standort, 10-km-Block, Kanton). Ziel- und
Messspalten des Punkts sind keine Merkmale. Nicht behoben, aber kein Leck des Ziels: Die Merkmale beschreiben das
Netz von November 2026, die Belegung das Jahr davor.

## Ergebnisse

Spearman, Mittel über die Folds. `B-v2.2` ist das Modell davor, eines für alle Ladearten und ohne Strasse und
Arbeitsplätze.

| Aufteilung | Teilmenge | Nachbar-Regel | `B-v2.2` | **`B-v2.3`** |
|---|---|---|---|---|
| Standort | alle Punkte | 0.184 | 0.285 | **0.313** |
| Standort | pro Standort | 0.234 | 0.310 | **0.331** |
| Standort | AC | 0.154 | 0.245 | **0.272** |
| Standort | DC + HPC | 0.275 | 0.412 | **0.451** |
| Standort | nächste Stationen über 3 km | 0.201 | 0.352 | **0.389** |
| Neue Region (10 km) | alle Punkte | 0.136 | 0.217 | **0.242** |
| Neue Region (10 km) | pro Standort | 0.176 | 0.287 | **0.302** |
| Neue Region (10 km) | AC | 0.107 | 0.156 | **0.178** |
| Neue Region (10 km) | DC + HPC | 0.196 | 0.396 | **0.454** |
| Neue Region (Kanton) | alle Punkte | 0.101 | 0.198 | **0.223** |
| Neue Region (Kanton) | DC + HPC | 0.183 | 0.408 | **0.437** |

- Nach Standort erreichen die besten 10 % einen Lift von 1.74, bei MAE 6.9 Prozentpunkten und R² 0.09. In neuen
  Regionen ist der Lift 1.43.
- Der Mittelwert je Ladeart kommt auf Spearman 0.10, Vergleichswert D auf −0.04 (nach Standort) bis −0.06
  (Kantone).
- Über die Zeit: Für 4'795 Punkte mit gleicher EvseID gibt es die Belegung ein Jahr früher (November 2024 bis
  Juli 2025). Sie stimmt mit den gemessenen 12 Monaten zu 0.68 überein. Das ist die Obergrenze dessen, was am Ort
  stabil ist. Die Vorhersage stimmt mit dem Vorjahr zu 0.204 überein (`B-v2.2`: 0.153).
- Neue Standorte (Backtest 2023–2025, Projektkontext 5.4): DC 0.38 (`B-v2.2`: 0.34), wo es Nachbarn gibt 0.38
  gegenüber 0.11 der Nachbar-Regel. DC ab 150 kW 0.29. AC 0.18, gleich wie die Nachbar-Regel (0.16).
- Gegen unsere eigene Aufzeichnung vom 18.–25.11.2026: 0.26 in der finalen Evaluation vom 8.12. (`B-v2.2`: 0.21).
- Ländliche Schnelllader ohne Konkurrenz (höchstens 1'000 Einwohner und kein anderer Ladepunkt in 1 km,
  88 Punkte): nach Standort 0.45 (`B-v2.2`: 0.20), in neuen Regionen 0.49 (0.04). Im Mittel sagt `B-v2.3` dort
  4.1 % vorher, gemessen sind 4.9 %.

Am wichtigsten sind diese Merkmale (`v2_importance.csv`: Rückgang von R², wenn das Merkmal auf den Testpunkten
gemischt wird, Folds nach Standort):
- AC: Stationsgrösse (0.030), Arbeitsplätze in 300 m (0.012), Anteil ohne Heimladen (0.012), E-Autos in 1 km
  (0.012), 24-h-Betrieb (0.010), Detailhandels-Arbeitsplätze in 1 km (0.010), Konkurrenz in 500 m (0.007).
- DC + HPC: Leistung (0.245, trennt DC 50 kW von den Schnellladern ab 150 kW), Arbeitsplätze in 300 m (0.050),
  Verkehr in 300 m (0.049), Detailhandels-Arbeitsplätze (0.038), 24-h-Betrieb (0.032), Stationsgrösse (0.013).

## Was das bedeutet

1. Das Signal ist schwach, aber echt. Die Rangfolge für einen neuen Standort erreicht Spearman 0.31. Die besten
   10 % der Vorhersagen sind 1.7-mal so stark belegt wie der Durchschnitt. Für genaue Belegungszahlen reicht es
   nicht (R² 0.09). Was am Ort über die Jahre stabil ist (0.68), erklären die Merkmale grösstenteils nicht. Es
   hängt am Ort selbst: Parkplatz, Sichtbarkeit, Kundschaft. Diese Angaben fehlen in den Daten.
2. Schnelllader lassen sich deutlich besser vorhersagen als AC: 0.45 gegenüber 0.27, in neuen Regionen 0.45
   gegenüber 0.18. Für Schnelllader ist die Rangfolge brauchbar, für AC nur grob.
3. Nachbarn helfen kaum, sobald der eigene Standort nicht mitzählt. Die Nachbar-Regel ist schwächer als das
   Modell. Mit der Nachbar-Belegung als Merkmal wurde das Modell nicht besser.
4. Vergleichswert D funktioniert nicht. Viele E-Autos pro Ladepunkt bedeuten eher eine ländliche Gegend mit
   wenig öffentlichem Laden.
5. Am meisten zählen Stationsgrösse, Leistung, 24-h-Betrieb und Arbeitsplätze. Für einen neuen Standort sind die
   ersten drei Annahmen der Bewertungstabelle (AC 1, DC 2, HPC 2 Punkte, 24 h, öffentlich). Sie verschieben
   die Vorhersage direkt.
6. Das Leck ist selbst ein Befund: Wer die Nachbar-Belegung naiv verwendet, kommt auf 0.46 statt 0.30.

## Grenzen

- Gelernt wird nur an bestehenden Ladepunkten. Sie stehen viel öfter in dichten Gegenden als die Zellen, für die
  vorhergesagt wird (Einwohner in 1 km im Median 4'500 gegenüber 365).
- HPC: nur 958 Punkte an wenigen Standorten.
- Die Vorhersage für Schnelllader hängt stark an den Arbeitsplätzen in 1 km. In Zellen mit wenig Arbeitsplätzen
  abseits der Autobahn gibt es kaum gemessene Schnelllader. Die tiefe Vorhersage dort ist eine Übertragung von
  anderen Orten (Abschnitt «Getrennte Modelle, Strasse und Arbeitsplätze»).
- Annahmen der Bewertungstabelle: Einwohner-Schwerpunkt der Zelle, Stationsgrösse als Median über die Stationen.

## Vorhersage für die Zellen (`scripts/predict_v2.py`)

```bash
python3 -I scripts/predict_v2.py                  # rund 6.5 min, mit Prüfung des Bands
python3 -I scripts/predict_v2.py --no-band-check  # nimmt die gespeicherten Zuschläge
```

Die Eingabe ist die Bewertungstabelle `data/candidates/candidates.parquet` von `build_candidates.py`: 23'414
Zellen × 4 Ladertypen = 93'656 gedachte neue Ladepunkte mit denselben Spalten und Funktionen wie die
Trainingstabelle (Annahmen: [candidates_schema.md](candidates_schema.md)). Fehlt ein Merkmal des Modells, bricht
das Skript ab.

Das Modell ist dasselbe wie oben, auf allen 13'725 Punkten trainiert und in allen Zellen angewendet.

Das Band (`pred_low`, `pred_high`) kommt aus Quantil-Boosting bei 10 % und 90 % auf denselben Merkmalen. Danach wird
es pro Ladeart konform verbreitert (AC +0.015, DC +0.015, HPC +0.021), sodass ausserhalb des Trainings (Folds nach
Standort) 80 % der gemessenen Punkte im Band liegen. Ohne Verbreiterung waren es 65 %. Mittlere Breite:
AC 0.21, DC 0.11, HPC 0.14. Messwerte liegen häufiger über als unter dem Band (12.8 % gegenüber
7.3 %), weil die Belegung schief verteilt ist. Umgekehrt liegt die gemessene Belegung meist unter der
Vorhersage, weil diese ein Mittelwert ist: AC 42 %, DC 48 %, HPC 46 % der Punkte erreichen sie.

Für die App schreibt `predict_v2.py` die Vorhersagen ausserhalb des Trainings (Folds nach Standort) mit
der gemessenen Belegung nach `data/model/v2_band_oof.parquet`. `export_app_data.py` kopiert die Spalten `ladeart`,
`pred_occupancy` und `y` nach `data/app/prediction_errors.parquet`. Daraus rechnet die App die Chance auf
Break-even (`app/backend/gaps.py`): pro Ladeart und Höhe der Vorhersage (bis 5 Klassen mit je mindestens 300
Punkten) der Anteil der Punkte, deren Verhältnis gemessen / vorhergesagt die Break-even-Belegung der Zelle erreicht
hätte.

Die Ausgabe ist `data/model/predictions.parquet` nach Vertrag 9.2 (`model_version = B-v2.3`). Dazu kommen
`n_sites_1km` (gemessene Standorte gleicher Ladeart in 1 km), `nb_dist_knn_km` (mittlere Distanz der 5 nächsten)
und `model_used`.

| Ladertyp | Mittel | Median | 90 %-Quantil | Bandbreite | Zellen mit Standort in 1 km |
|---|---|---|---|---|---|
| ac_22 | 8.1 % | 7.5 % | 12.3 % | 0.20 | 29 % |
| dc_50 | 2.5 % | 2.1 % | 4.1 % | 0.06 | 10 % |
| dc_150 | 3.7 % | 3.0 % | 6.6 % | 0.09 | 4 % |
| dc_350 | 4.4 % | 3.6 % | 7.6 % | 0.11 | 4 % |

So viele Lücken zeigt die App (Chance auf Break-even, Strompreis der Gemeinde, Kosten, Wachstum und Anlaufphase wie
in der App; `B-v2.2` in Klammern):

| Ladertyp | ab 50 % | ab 60 % (Standard) | ab 70 % | ab 60 % ohne Wachstum | Einwohner in Lücken ab 60 % |
|---|---|---|---|---|---|
| ac_22 | 11 (4) | 2 (1) | 0 (0) | 0 | 0 % |
| dc_50 | 45 (37) | 26 (9) | 13 (3) | 9 | 2 % |
| dc_150 | 2'761 (6'426) | **1'330** (3'572) | 579 (1'113) | 277 | 39 % (53 %) |
| dc_350 | 142 (203) | 52 (22) | 11 (2) | 9 | 3 % |

Die Zahl der Lücken hängt stärker an den Annahmen der Kostenrechnung (Wachstum, Investition) als am Modell, weil
viele Vorhersagen nahe am Break-even liegen. Dass es kaum AC-Lücken gibt, heisst: Gute AC-Standorte sind nicht
sicher erkennbar. Das Modell zieht die Vorhersagen zum Mittel und erkennt die besten AC-Standorte schlecht.
Gemessen erreicht ein Teil der AC-Punkte den Break-even trotzdem.

## Live-Vorhersage für eigene Standorte (`scripts/live_model.py`)

Die Karte zeigt die Vorhersage für einen gedachten neuen Punkt am Einwohner-Schwerpunkt jeder Zelle. Für eine
Lage, die der Nutzer angibt (Seite «Your sites»), rechnet das Backend dasselbe Modell live:

- `predict_v2.py` speichert nach dem Training das Modell, die beiden Quantil-Modelle und die Zuschläge des Bands
  (`data/model/live_model.joblib`). Dazu kommt eine Beschreibung mit Merkmalen, Annahmen eines neuen Punkts und
  Versionen der Bibliotheken (`live_model.json`).
- `export_app_data.py` legt beides mit den Eingaben der Merkmale nach `data/app/live/` (11 MB): Zellmerkmale,
  Einwohner und E-Autos pro Hektare, die OSM-Objekte des Modells, die heutigen Ladepunkte (nur Lage und AC/DC), die
  Strassen (`roads.parquet`, 1.8 MB) und die Beschäftigten pro Hektare (`jobs.parquet`, 0.5 MB).
- Die Merkmale entstehen mit denselben Funktionen wie die Bewertungstabelle (`build_candidates.location_features`,
  `new_point_attributes`, `site_features.site_features`). Der Export rechnet die Live-Vorhersage an allen 93'656
  Orten der Bewertungstabelle und bricht ab, wenn sie von `predictions.parquet` abweicht. Ein Test im Backend prüft
  dasselbe an 40 zufälligen Zellen über die API.
- Ein eigener Standort ist ein neuer Punkt. Alle bestehenden Ladepunkte zählen als Konkurrenz, auch die am
  selben Ort. Die Stationsgrösse kommt aus der Datei, sonst gilt der Median der Ladeart (AC 1, DC und HPC 2).
- Einwohner, E-Autos und Beschäftigte in 1 km, OSM-Objekte in 300 m, die Strasse und die Konkurrenz in 500 m und
  1 km hängen an der genauen Lage. Verkehr, Parkplätze und Einwohner der Zelle sowie die Konkurrenz in der Zelle
  und im 3×3 hängen an der 1-km-Zelle. Darum weicht die Vorhersage an einer anderen Lage in derselben Zelle vom
  Wert der Karte ab. Die App zeigt beide.

Laufzeit: 1'000 Standorte × 4 Ladertypen in etwa 0.4 s inklusive Kostenrechnung.

## Prüfung nach Distanz zum Training (`B-v2.2`)

Hier wollten wir zwei Dinge wissen: Sind die 10-km-Blöcke zu streng oder die Folds nach Standort zu optimistisch für
die Zellen der App? Und ist die Chance auf Break-even in Zellen weit weg von gemessenen Standorten zu optimistisch? Gerechnet aus
`v2_oof.parquet` und den Koordinaten in `points.parquet`: pro Aufteilung und Fold die Distanz jedes Testpunkts zum
nächsten Punkt der übrigen Folds. Für die App die Distanz vom Zellmittelpunkt zum nächsten gemessenen Punkt.

Distanz zum nächsten Trainingspunkt bzw. gemessenen Punkt:

| | Median | 90 %-Quantil | über 1 km | über 3 km |
|---|---|---|---|---|
| Folds nach Standort | 0.4 km | 1.5 km | 17 % | 3 % |
| 10-km-Blöcke | 2.9 km | 6.0 km | 86 % | 49 % |
| Kantone | 10.0 km | 24 km | 98 % | 88 % |
| App: alle Zellen (23'414) | 1.7 km | 4.2 km | 72 % | 21 % |
| App: Lücken DC 150 kW ab 50 % (6'426) | 1.0 km | 3.0 km | 50 % | 10 % |

Ein 10-km-Block heisst also nicht 10 km Abstand. Viele Testpunkte liegen am Blockrand, und der Nachbarblock ist im
Training. Die Zellen der App liegen zwischen den beiden Prüfungen. Die Lücken liegen näher bei den Folds nach
Standort.

Genauigkeit nach Distanz, alle drei Aufteilungen zusammen, eine Zeile pro Standort und Aufteilung. Spearman
über alle Folds zusammen. «Gemessen / vorhergesagt» ist das Verhältnis, mit dem die App die Chance rechnet
(P10–P90):

| Distanz | AC: Standorte | Spearman | gemessen / vorhergesagt | DC + HPC: Standorte | Spearman | gemessen / vorhergesagt |
|---|---|---|---|---|---|---|
| unter 1 km | 3'670 | 0.32 | 0.20–2.27 | 775 | 0.45 | 0.34–2.04 |
| 1–3 km | 2'545 | 0.25 | 0.20–2.55 | 499 | 0.44 | 0.30–2.11 |
| 3–5 km | 1'964 | 0.22 | 0.19–2.43 | 396 | 0.43 | 0.32–1.93 |
| über 5 km | 3'761 | 0.17 | 0.18–2.47 | 748 | 0.42 | 0.32–2.03 |

Der Anteil der Punkte, die ihre Vorhersage erreichen, hängt nicht von der Distanz ab (AC 40–43 %, DC + HPC
41–47 %).

Was wir daraus lesen:
- Für DC und HPC spielt die Distanz zum Training keine Rolle, weder für die Rangfolge noch für die Streuung.
- Für AC wird die Rangfolge mit der Distanz deutlich schlechter (0.32 → 0.17). Die Streuung von gemessen /
  vorhergesagt wird nur wenig breiter. Weit weg von gemessenen Standorten ist also unsicherer, *welche* AC-Zelle
  besser ist. Die Chance selbst ist dort kaum verzerrt.
- Die Chance bleibt deshalb bei den Fehlern aus den Folds nach Standort. Folds nach Standort und 10-km-Blöcke
  bilden zusammen die Spanne, in der die Zellen der App liegen.

Vorbehalt: Die Klassen über 3 km stammen vor allem aus den Kantons-Folds, die unter 1 km aus den Folds nach
Standort. Unterschiede zwischen den Aufteilungen mischen sich also mit der Distanz.

## Wie wir dahin kamen

### Leck und Nachbarn (`B-v2.0`, `B-v2.1`)

`B-v2.0` lernte mit eigenen Merkmalen und hatte das Leck «eigener Standort». Seine Zahlen gelten nicht mehr.
`B-v2.1` lief auf den gemeinsamen Tabellen `points.parquet` und `candidates.parquet` mit den Standort-Merkmalen
aus `site_features.py`, ohne Leck. Ergebnis nach Standort: Gradient Boosting nur mit Umgebung 0.31, mit allen
Merkmalen inklusive Nachbarn 0.30, nur mit Nachbarn 0.22, Nachbar-Regel 0.18. In neuen Regionen 0.24, 0.22, 0.13
und 0.14. Die Vorhersage nutzt deshalb seither keine Nachbar-Belegung.

### Gewichtung (`B-v2.2`)

Bis `B-v2.1` zählte jeder Ladepunkt gleich. Damit war ein Punkt mit 6 Monaten Daten so wichtig wie einer mit 12,
und ein Standort mit 20 Säulen zählte zwanzigmal. `B-v2.2` gewichtet mit den bekannten Stunden und teilt durch die
Zahl der Trainingspunkte am Standort (`WEIGHTING = "hs"`).

Ergebnis: keine messbare Verbesserung. Pro Standort ist es ein Unentschieden (nach Standort 0.313 ungewichtet,
0.310 gewichtet, Streuung über die Folds 0.02). Für Schnelllader pro Standort ist es leicht besser (0.447 → 0.466).
Pro Punkt ist es schlechter (0.314 → 0.285), weil grosse Standorte bewusst weniger zählen. Die Gewichte blieben,
weil sie der Frage der App entsprechen (ein neuer Standort) und Punkte mit wenig Daten weniger zählen. Zurück zu
ungewichtet: `WEIGHTING = None` in `model_v2.py`, dann `predict_v2.py` neu laufen lassen.

Punkte mit 12 Monaten Daten sind im Mittel stärker belegt als solche mit 6–8 Monaten (Anlaufphase). Das Gewicht der
bekannten Stunden zieht die Vorhersage deshalb leicht zu etablierten Stationen.

### Getrennte Modelle, Strasse und Arbeitsplätze (`B-v2.3`)

`B-v2.3` unterscheidet sich von `B-v2.2` in drei Punkten. Gewichte, Ziel, Folds und Band bleiben gleich.

- Es gibt je ein Modell für AC und für DC + HPC. Hauptmodell und Quantil-Modelle gibt es pro Gruppe. Die Gewichte sind
  pro Gruppe auf Mittel 1 normiert.
- Dazu kommt die Strasse an der genauen Lage (`site_features.road_features`, Eingabe `read_roads()` aus dem NPVM):
  `dist_motorway_km` (Autobahn-Fahrbahn: Typ unter 20, Kapazität ab 3'500), `dist_ramp_km` (Rampen und
  Verzweigungen: Typ unter 20, Kapazität darunter, als Näherung für die nächste Ausfahrt) und `dwv_max_300m`
  (höchster Verkehr eines Abschnitts mit Mittelpunkt in 300 m). Die Fahrbahnen sind alle 50 m abgetastet.
- Und die Arbeitsplätze (`site_features.job_features`, Eingabe `read_jobs()` aus BFS STATENT 2023 pro Hektare):
  `jobs_300m`, `jobs_1km`, `retail_jobs_1km`.

Varianten und weitere Merkmale wurden vorher in `model_variants.py` und `extra_features.py` getestet (Projektkontext
5.3). Hotels, Gastronomie und ÖV-Güteklasse helfen nicht und sind nicht dabei. Die Ergebnisse stehen oben.

In der App hat sich vor allem eines geändert: Für Zellen mit wenig Arbeitsplätzen sagt `B-v2.3` viel weniger
vorher. Für
DC 150 kW liegt der Median über alle Zellen bei 3.0 % statt 5.3 %. In Zellen mit weniger als 500 Beschäftigten in
1 km (73 % der Zellen) sind es 2.3–3.0 % statt 5.0 %. In Zellen mit mehr als 3'000 Beschäftigten bleibt die
Vorhersage fast gleich. Für DC stimmen die Vorhersagen beider Versionen über alle Zellen nur zu 0.34 überein.

Grund: Gemessene Schnelllader an solchen Orten gibt es kaum. In Zellen mit weniger als 500 Beschäftigten 1–10 km
von der Autobahn (48 % der Zellen) liegen nur 12 gemessene HPC-Punkte. `B-v2.2` setzte dort ungefähr einen
Durchschnitt ein. `B-v2.3` überträgt, was es an den übrigen Punkten über wenig Arbeitsplätze gelernt hat. Ob das
dort stimmt, lässt sich mit gemessenen Punkten kaum prüfen.

Lücken DC 150 kW ab 60 %: 1'330 statt 3'572 (39 % statt 53 % der Einwohner). 984 davon waren auch mit `B-v2.2`
Lücken. Sie liegen in dichteren Gegenden: Median 6'900 Einwohner und 3'800 Beschäftigte in 1 km, Autobahn 1.3 km
(`B-v2.2`: 2'300, 1'000, 2.6 km).

### Modellwahl und Hyperparameter

`scripts/model_choice.py` vergleicht das Modell der App mit anderen Modellen. Merkmale, Folds, Gewichte und
Kennzahlen sind gleich, je ein Modell für AC und für DC + HPC. Die lineare Regression (Ridge, Strafterm im
Trainingsteil gewählt) bekommt fehlende Werte als Median des Trainings mit Kennzeichen. Zählwerte und Distanzen
gehen als log(1 + x) ein, alle Spalten standardisiert. Spearman, Mittel über die Folds (in Klammern: Differenz zum
Modell der App auf denselben Testpunkten und Folds besser von 5):

| | nach Standort | neue Region | Kantone | nach Standort, DC + HPC |
|---|---|---|---|---|
| Gradient Boosting, Poisson (App) | **0.313** | **0.242** | **0.223** | 0.451 |
| Gradient Boosting, quadratischer Fehler | 0.311 (−0.001, 2/5) | 0.219 (−0.023, 1/5) | 0.209 (−0.014, 1/5) | 0.421 |
| Random Forest (300 Bäume, mind. 20 Punkte pro Blatt) | 0.315 (+0.003, 1/5) | 0.226 (−0.016, 3/5) | 0.212 (−0.011, 2/5) | 0.455 |
| Poisson-Regression (linear) | 0.222 (−0.091, 0/5) | 0.201 (−0.041, 0/5) | 0.179 (−0.044, 1/5) | 0.350 |
| Lineare Regression (Ridge) | 0.217 (−0.095, 0/5) | 0.196 (−0.046, 1/5) | 0.176 (−0.047, 1/5) | 0.351 |

- Lineare Modelle sind klar schlechter, vor allem für Schnelllader (−0.10 in allen Aufteilungen). Der Lift der
  besten 10 % nach Standort liegt bei 1.48 gegenüber 1.74. Die Poisson-Regression ist nicht besser als Ridge. Der
  Gewinn kommt also von den Bäumen und nicht vom Verlust.
- Der Poisson-Verlust hilft wenig, aber immer in dieselbe Richtung. Mit quadratischem Fehler sinkt die
  Rangfolge in neuen Regionen, Kantonen und für Schnelllader um 0.01–0.03.
- Random Forest ist etwa gleich gut. Pro Punkt nach Standort gleich, in neuen Regionen und Kantonen leicht
  schlechter, pro Standort besser (+0.017, 5/5), bei den besten 10 % schwächer (Lift 1.64 gegenüber 1.74). Das
  Modell der App bleibt Gradient Boosting. Das Band kommt aus Quantil-Modellen derselben Art, und ein Wechsel würde
  Band, Chance und alle Zahlen der App ändern.

Bei den Hyperparametern haben wir jeden einzeln kleiner und grösser gesetzt, die übrigen wie in der App. Nach Standort liegen alle Varianten
bei 0.301–0.322 (App 0.313), in neuen Regionen bei 0.230–0.248 (App 0.242). Kein Wechsel gewinnt mehr als 0.01.
Das ist weniger als die Streuung über die Folds (±0.04 bzw. ±0.07), und keiner gewinnt in beiden Aufteilungen. Den
besten Wert aus denselben Folds zu wählen, würde ihn schönen. Dafür bräuchte es eine verschachtelte
Kreuzvalidierung. Die Einstellungen bleiben.
