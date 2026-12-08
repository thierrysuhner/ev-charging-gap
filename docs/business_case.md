# Business Case: EV-Ladepunkte

Diese Notiz beschreibt die Kostenrechnung in `scripts/business_case.py`: wie wir aus einer Belegung NPV,
Amortisation und Break-even rechnen, woher die Annahmen stammen und wie robust das Ergebnis ist.

## Rechenweg

Wir rechnen für einen Ladertyp und die Belegung \(o\) eines eingespielten Standorts, also die Vorhersage aus
`predictions.parquet`. Die ersten zwei Jahre berücksichtigen die Anlaufphase:

- Energie pro Jahr bei Belegung 1: \(K = 365\times24\times charging\_share\times avg\_kw\)
- Marge pro kWh: \(m = Verkaufspreis/(1+MWST)\times(1-payment\_fee)-Strompreis\)
- Anlauf \(a_t\): Jahr 1 und 2 nach der Eröffnung \(a_t = 1-s\,(1-\text{ramp\_up\_year}_t)\) (nie unter 0),
  ab Jahr 3 \(a_t=1\); \(s\) = `ramp_up_scale` (1 = gemessen, 0 = ohne Anlauf)
- Belegung im Jahr \(t\): \(o_t=\min\big(o\,a_t\,(1+g)^{t-1},\ 0.6\big)\) mit \(g\) = `occupancy_growth`
  (Werte über 0.6 bleiben, wie sie sind)
- Cashflow im Jahr \(t\): \(o_t\,K\,m - OPEX\)
- Investition netto: CAPEX minus Förderbeitrag
- **NPV:** \(-Investition+\sum_{t=1}^{L}\frac{o_tKm-OPEX}{(1+r)^t}\) über die Lebensdauer \(L\) mit Zinssatz \(r\)
- **Amortisation:** erstes Jahr, in dem die aufsummierten (nicht abgezinsten) Cashflows die Investition
  decken, linear im Jahr interpoliert, höchstens 50 Jahre
- `kwh_per_day`, Umsatz, Energiekosten und `profit_chf_y` (Cashflow minus Annuität) gelten bei der
  Belegung \(o\), ohne Anlauf und Wachstum

Der Break-even ist die Belegung \(o\) des eingespielten Standorts, bei der der NPV null ist
(analytisch, ohne die Obergrenze 0.6):

\[
o^*=\frac{Investition+OPEX\sum_t (1+r)^{-t}}{K\,m\sum_t a_t\,(1+g)^{t-1}(1+r)^{-t}}
\]

Ohne Anlauf und Wachstum (\(a_t=1\), \(g=0\)) ist das \((OPEX+Annuität)/(K\,m)\).

Die analytische Formel hat eine Grenze: Sie lässt die Obergrenze der Belegung von 60 % aus. Die
[finale Evaluation](../evaluation/critical_evaluation/20261208_003521_324539/REPORT.md) fand 5'199 Szenariofälle,
in denen der NPV am Break-even um mehr als CHF 1 von null abweicht, und 73, die nur analytisch erreichbar sind. In
den geprüften Szenarien ändert das keine Einstufung als Lücke. Eine numerische Lösung würde das beheben; die App
rechnet vorerst weiter analytisch.

## Annahmen und Quellen

### Investition

Pro Ladepunkt in CHF ohne MWST, inklusive Netzanschluss, Tiefbau und Installation:

| Ladertyp | Agora 2021 × 0.94 × 1.216 | Schweizer Quellen | **Standard** | Spanne |
|---|---:|---|---:|---:|
| AC 22 kW | 5,150 | BFE-Richtwerte 7,500–15,000; BFE-Beispielnetz (85 Punkte) 12,600; Pilotprojekte Basel und St. Gallen auf öffentlichem Grund 15,000–20,000; Wangen an der Aare 24,800 | **12,000** | 7,500–25,000 |
| DC 50 kW | 45,740 | BFE-Richtwerte 15,000–30,000 ohne Netzbeitrag; Wangen an der Aare (eine 75-kW-Station) 109,805 | **45,740** | 15,000–55,000 |
| DC 150 kW | 91,470 | Nidau 91,474; Basel (IWB) 107,000; BFE 40,000–50,000 plus Netzanschluss (Nidau: 46,000 pro Punkt) | **91,470** | 75,000–107,000 |
| DC 350 kW | 217,250 | keine Schweizer Quelle; Fastned investiert pro neuem Standort im Mittel €892,000 inklusive Netz und Dach (Zahl der Punkte nicht angegeben) | **217,250** | unsicher, eher tiefer |

Quellen:
- **BFE-Richtwerte:** BFE/EnergieSchweiz, LadenPunkt-Fachtreffen «Laden im Quartier», 7.5.2024, Tabelle «Kostenelemente einer Ladelösung für allgemein zugängliches Laden» (typische Anbieterwerte pro Station mit 2 Punkten: AC 2 × 22 kW 15,000–30,000, DC 50 kW 30,000–60,000, DC 150 kW 80,000–100,000 ohne Zuleitung), https://pubdb.bfe.admin.ch/de/publication/download/12476
- **BFE-Beispielnetz:** BFE/EnergieSchweiz, «Allgemein zugängliche Ladeinfrastruktur realisieren», 17.6.2025: Gemeinde mit 85 AC-Punkten, Basisinfrastruktur CHF 500,000 (Gemeinde) und Ladestationen CHF 570,000 (Betreiber), https://pubdb.bfe.admin.ch/de/publication/download/12472
- **Basel und St. Gallen:** INFRAS für die Stadt Winterthur, Schlussbericht «eCity Charge», 19.9.2023: mindestens CHF 30,000 pro AC-Station mit 2 Punkten (Netzanschluss 7,000, Tiefbau 15,000–20,000, Station 6,000–15,000); St. Gallen 31,000–40,000; Basel (IWB) 30,000 (22 kW) bis 214,000 (150 kW) pro Station mit 2 Punkten, https://pubdb.bfe.admin.ch/de/publication/download/11893
- **Wangen an der Aare:** Arnold AG für die Gemeinde, 30.8.2023: zwei AC-Stationen 2 × 22 kW CHF 99,051, eine DC-Station 75 kW CHF 109,805 (je inkl. Netzanschluss 14,550 und Reserve für Erweiterungen), https://pubdb.bfe.admin.ch/de/publication/download/12233
- **Fastned:** Geschäftsbericht 2025 und electrive, 20.3.2026.

Für AC liegt der Agora-Wert (Prognose für Deutschland 2030, billiger Anschluss) unter allen Schweizer
Quellen. Der Standard 12,000 liegt in den BFE-Richtwerten und beim BFE-Beispielnetz. Auf öffentlichem
Grund mit eigenem Tiefbau wird es teurer. Die Pilotprojekte in Winterthur und Basel kamen bei rund 14–15 %
Auslastung nicht auf einen kostendeckenden Betrieb. Das passt zum Break-even von rund 22 %.

Für DC 150 kW stützen drei Schweizer Quellen den Wert. Nidau 2 × 150 kW kostete CHF 197,766 inkl. MWST,
netto CHF 182,947 oder CHF 91,474 pro Punkt, davon CHF 91,965 Netzanschluss, vor einem Förderbeitrag von
CHF 20,000. Daraus stammt der Schweizer Faktor 1.216 gegenüber Agora (CHF 75,200), der für DC 50 und 350 kW
weiter gilt. `capex_eur` und `eur_chf` bleiben als Agora-Referenz in `DEFAULTS`.

DC 350 kW ist die unsicherste Investition, und die Zahl der Lücken für diesen Typ hängt stark daran.

In Nidau wurden 2024 39,551 kWh (durchschnittlich 108 kWh/Tag) geliefert.

Für die Nidau-Prüfung (Test `test_nidau_energy_and_loss_with_measured_occupancy`) nutzen wir, dass die Station
(eCarUp, Schulgasse 2) im Status-Archiv ist. 2024 waren beide Punkte im Mittel zu 4.0 % belegt. Mit den
Standardwerten für DC 150 kW ergibt das 2 × 50.4 = 100.8 kWh/Tag, gemessen waren 108 (−7 %). Mit dem Preis
von Nidau (CHF 0.45/kWh) und dem Förderbeitrag ist der NPV klar negativ (Amortisation 18 Jahre), wie
in der Planung der Gemeinde.

### Betriebskosten

Pro Ladepunkt und Jahr, ohne Strom (der Strompreis enthält die Netznutzung). Regel nach Lanz et al. 2022
(Nature Communications 13:5277, öffentliches Laden): 4 % der Hardwarekosten plus €180 (rund CHF 170) für
Abrechnung und Backend. Die Hardware pro Punkt stammt aus den BFE-Richtwerten.

| Ladertyp | Hardware pro Punkt | nach der Regel | **Standard** | Vergleich |
|---|---:|---:|---:|---|
| AC 22 kW | 2,000–3,500 | 250–310 | **300** | Winterthur: 400–800 pro Station mit 2 Punkten; NPM 2020 (Agora): €250 |
| DC 50 kW | 7,500–17,500 | 470–870 | **700** | NPM 2020: €600 |
| DC 150 kW | 17,500–40,000 | 870–1,770 | **1,300** | NPM 2020: €600 |
| DC 350 kW | etwa 50,000–75,000 (Annahme) | 2,170–3,170 | **2,500** | Fastned 2025: €22,600 pro Ladesäule inkl. Netzgebühren, Miete und Personal |

Die NPM-Werte aus der Agora-Tabelle (CHF 235 für AC, 564 für alle DC-Typen) sind für Schnelllader zu tief.
Nicht enthalten sind Standortmiete (BFE-Beispiel: CHF 50 pro AC-Punkt) und Leistungspreise der Netzbetreiber für
DC. Agora rechnet für die Netznutzung bei DC mit 5–12 ct/kWh.

Die Zahl der Lücken reagiert stark auf Investition und Betriebskosten, weil viele Vorhersagen nahe am Break-even
liegen. Wie robust ein einzelner Standort ist, zeigt der Crash-Test (unten).

### Leistung und Ladeanteil

Für den Umsatz zählt nur das Produkt `avg_kw × charging_share`, also die Energie pro belegte Stunde:

| Ladertyp | `avg_kw` | `charging_share` | Energie pro belegte Stunde | Prüfung |
|---|---:|---:|---:|---|
| AC 22 kW | 7.4 | 0.5 | 3.7 kWh | Annahme (lange Standzeiten nach dem Laden) |
| DC 50 kW | 35 | 0.7 | 24.5 kWh | Annahme |
| DC 150 kW | 75 | 0.7 | 52.5 kWh | **Nidau 2024: 56–62 kWh** (39,551 kWh bei 4.0 % Belegung) |
| DC 350 kW | **100** | 0.7 | **70 kWh** | Nidau × 1.25: Ladungen an Punkten ab 300 kW dauern 31 min, an 150-kW-Punkten 39 min (wattradar KW41–45) → 70–77 kWh; Spanne `avg_kw` 90–110 (Issue #7) |

Der Ladeanteil (eingesteckt gegenüber ladend) ist eine Annahme mit Spanne 0.5–0.9. Die Schweizer
Statusdaten unterscheiden das nicht.

### Preise

Als Verkaufspreise nehmen wir AC CHF 0.53/kWh, DC 50 kW CHF 0.60/kWh und DC 150 und 350 kW CHF 0.67/kWh. Das sind
die Mediane der öffentlichen OCPI-Tarife Schweizer Betreiber im Status-Archiv von EBP (`data/ocpi/tariffs.json`,
November 2026, 4'211 Ladepunkte mit Tarif von 8 Betreibern). Spannen 10–90 %: AC 0.40–0.61, DC unter 150 kW
0.50–0.69, DC ab 150 kW 0.60–0.75. Gezählt wird nur der Energiepreis. Zeit- und Standgebühren (in 48 % der AC-
und 80 % der HPC-Tarife) sind nicht enthalten, die Rechnung ist also vorsichtig. Die Preise gelten als
Bruttopreise und werden intern mit 8.1 % MWST netto gerechnet. Die Nidau-Annahme beträgt CHF 0.45/kWh.

Herkunft: Die Mediane sind einmal von Hand aus `data/ocpi/tariffs.json` und `data/ocpi/locations.json` im
Repository von EBP gerechnet (Tarife über die Standorte den Ladepunkten zugeordnet); dafür gibt es kein Skript. Eine Nachrechnung mit dem Stand vom 25.11.2026 (Commit `c7ba25f`, 4'642 Ladepunkte von
8 Betreibern) ergibt AC 0.53, DC unter 150 kW 0.59 und DC ab 150 kW 0.69 CHF/kWh. Die Standardwerte bleiben;
die Abweichung liegt innerhalb der Spannen im Crash-Test.

### Strompreis pro Gemeinde

Die App rechnet den Strompreis jeder Zelle aus dem ElCom-Tarif 2026 ihrer Gemeinde (Gesamtpreis
exkl. MWST: Energie, Netznutzung, Abgaben). Der Downloader (`download_ev_data.py --only elcom`) liest
das LINDAS-Dataset `electricityprice` und schreibt `data/business/energy_price_municipality.csv`
(`bfs_nummer`, `jahr`, `kategorie`, `chf_per_kwh_excl_vat`). Bei mehreren Netzbetreibern in einer
Gemeinde gilt der Median. Tarife mit Preis null fallen weg. `export_app_data.py` legt die Tabelle als
`data/app/energy_prices.parquet` (30 KB) für die veröffentlichte App ab.

Die Kategorie richtet sich nach der Anschlussleistung (`ELCOM_CATEGORY` in `business_case.py`):

| Ladertyp | ElCom-Kategorie | Median 2026, CHF/kWh exkl. MWST (10–90 %) | Break-even bei Median (10–90 %) |
|---|---|---|---|
| AC 22 kW | C2 (bis 15 kW, 30'000 kWh/Jahr) | 0.251 (0.224–0.297) | 21.8 % (19.4–27.4 %) |
| DC 50 kW | C3 (bis 50 kW, 150'000 kWh/Jahr) | 0.241 (0.214–0.285) | 8.7 % (7.9–10.2 %) |
| DC 150 kW | C4 (bis 150 kW, Niederspannung, 500'000 kWh/Jahr) | 0.233 (0.209–0.277) | 6.5 % (6.1–7.4 %) |
| DC 350 kW | C4 (C5 = Mittelspannung gibt es nur für 57 % der Gemeinden) | 0.233 (0.209–0.277) | 11.3 % (10.6–12.9 %) |

Fehlende Tarife ersetzen wir nicht still: Hat eine Gemeinde für die Kategorie keinen Tarif (C2: 9,
C3: 13, C4: 26 Gemeinden, z. B. Moutier nach dem Kantonswechsel oder Gemeinden, deren Netzbetreiber
nur Haushaltstarife melden), gilt der Median der Gemeinden im selben Kanton (C4: 248 Zellen), sonst der
Schweizer Median. Die Standortseite nennt die Quelle (`energy_price_source`: `municipality`, `canton`,
`switzerland`). Die Logik steht in `app/backend/energy.py`, die Tests in
`app/backend/tests/test_energy.py`.

In der App schaltet «Electricity price: Per municipality | Uniform» zwischen den Gemeindetarifen
(Standard) und einem Einheitspreis für alle Zellen um (Regler, Standard aus `DEFAULTS`: CHF 0.22/kWh). Der Median
der Gemeindetarife liegt über diesem Einheitspreis.

Eine Grenze bleibt: Die Kategorien rechnen mit mehr Verbrauch, als ein neuer Ladepunkt hat (C4: 500'000 kWh
pro Jahr, Nidau 2024: 40'000). Leistungspreise verteilen sich bei wenig Verbrauch auf weniger kWh. Der
echte Preis pro kWh liegt deshalb höher.

Aufruf mit einem Preis pro Zelle:

```python
result = evaluate(occupancy_array, "dc_150", energy_price_chf_kwh=municipality_price_array)
```

### Wachstum der Belegung

`occupancy_growth` = +6 % pro Jahr (Regler in der App: −5 bis +20 %), aus `scripts/occupancy_growth.py`
(Archiv des BFE-Status, nur Monate mit normalen 15-min-Schnappschüssen und ohne den Bruch nach der
Archivlücke):

| Mass | AC | DC | alle |
|---|---|---|---|
| **Durchschnittlicher Punkt im Netz** (alle Punkte, saisonbereinigt, Aug 2022 – Okt 2026) | +5 % | +11 % | **+6 %** |
| Derselbe Punkt im selben Monat ein Jahr später (Aug 2022 – Jan 2025, 10–90 % über die Startmonate) | +15 % (+4 … +31 %) | +21 % (+5 … +42 %) | +18 % |

Der Standard ist der Wert für den durchschnittlichen Punkt: Er enthält, dass laufend neue Stationen
dazukommen (mehr Konkurrenz). Bestehende Punkte wachsen schneller, aber das schliesst ihre Anlaufphase
ein und hielte zehn Jahre lang nicht (× 4–6). Die Belegung wächst höchstens bis 0.6 (`MAX_OCCUPANCY`).
Break-even mit und ohne Wachstum (Median-Strompreis der Kategorie): AC 21.8 % / 28.3 %, DC 50 kW 8.7 % /
11.2 %, DC 150 kW 6.5 % / 8.4 %, DC 350 kW 11.3 % / 14.6 %. Ohne Wachstum bleiben 21 % der Lücken DC 150 kW
ab 60 % Chance (Projektkontext 5.4).

### Anlaufphase neuer Standorte

Das Modell sagt die Belegung eines typischen gemessenen Punkts voraus. Die meisten sind seit Jahren in
Betrieb. Ein neuer Standort startet tiefer. `scripts/ramp_up.py` misst das im Archiv des BFE-Status an
Standorten, die seit August 2022 auf den Monat genau neu eröffnet wurden (`data/bfe_locations/sites.parquet`,
ohne Betreiber, die mit vielen Standorten auf einmal in den Datensatz kamen, und ohne Oktober 2025 nach der
Archivlücke): 2,458 AC- und 599 DC-Einheiten (Standort × Ladeart). Gemessen wird die Belegung relativ zum
Netz im selben Monat, nur in Monaten mit normalen 15-min-Schnappschüssen. So fallen Saison und Trend
heraus. Das Wachstum des Netzes rechnet die Kostenrechnung separat mit \(g\).

| Alter (Monate nach Eröffnung) | AC | DC (alle DC-Punkte) |
|---|---|---|
| 0–11 (Jahr 1) | **0.64** (10–90 %: 0.59–0.69) | **0.79** (0.74–0.84) |
| 12–23 (Jahr 2) | **0.87** (0.79–0.95) | **0.97** (0.91–1.03) |
| 24–35 (Jahr 3) | 1.04 (0.88–1.20) | 1.18 (0.99–1.38) |
| 36–47 (Jahr 4) | 0.99 (0.93–1.05) | 1.06 (0.87–1.27) |
| Halbjahre 0–5 / 6–11 / 12–17 / 18–23 | 0.59 / 0.68 / 0.86 / 0.89 | 0.75 / 0.84 / 0.95 / 1.00 |
| Dieselben Einheiten ein Jahr später: Jahr 1 / Jahr 2 | 0.74 (0.72–0.77) | 0.83 (0.79–0.87) |

Bänder: 10–90 % über 300 Bootstrap-Stichproben der Einheiten. In `DEFAULTS` stehen Jahr 1 und 2
(`ramp_up_year1`, `ramp_up_year2`: AC 0.64 und 0.87, alle DC-Typen 0.79 und 0.97). Ab Jahr 3 gilt 1.
`ramp_up_scale` (0–2 ×, Standard 1) skaliert den Rückstand: 0 heisst ohne Anlauf, 2 doppelt so viel Rückstand
wie gemessen.

- Querschnitt und Längsschnitt passen für die ersten zwei Jahre zusammen: Jahr 1 / Jahr 2 im Querschnitt ergibt
  AC 0.73 und DC 0.82. Dieselben Einheiten ein Jahr später 0.74 und 0.83. Unterschiedliche Jahrgänge
  (Kohorten) verzerren das Ergebnis also kaum.
- Ab Jahr 3 steigen dieselben Einheiten weiter (Jahr 2 / Jahr 3: AC 0.79, Jahr 3 / Jahr 4: 0.85), im
  Querschnitt bleiben sie bei etwa 1. Das entspricht dem schnelleren Wachstum bestehender Punkte (+15 bis
  +21 % pro Jahr gegenüber +6 % im Netz, siehe oben), das die Kostenrechnung bewusst nicht übernimmt.
- 1 heisst Belegung wie das Netz im Mittel. Die Vorhersage stammt aus Punkten mit mindestens
  6 Monaten Daten, liegt also etwa auf diesem Niveau.

Wirkung auf den Break-even (Median-Strompreis): DC 150 kW 6.3 % ohne Anlauf, 6.5 % mit. AC 20.7 % und 21.8 %.

### Finanzen

- Lebensdauer: 10 Jahre
- Zinssatz: 6 %
- Zahlungs- und Roaming-Gebühr: 3 % (Arbeitsannahme)
- MWST 8.1 % und EUR/CHF 0.94
- Förderbeitrag: CHF 0
- Wachstum der Belegung: +6 % pro Jahr (siehe oben)
- Anlaufphase: gemessen (siehe oben)

Alle Werte stehen mit Quelle und Datum in `DEFAULTS`. In der App lassen sich Strompreis, Wachstum und Zinssatz
verstellen. Die übrigen Werte gelten fest. Die Belegung ist der einzige Input aus dem Modell. Kosten und
Break-even rechnen für jede Belegung gleich.

## Sensitivität

`sensitivity(occupancy, charger, **overrides)` ändert jede Annahme um −20 % und +20 % und gibt den NPV zurück.
App und Backend nutzen die Funktion nicht mehr. Die Kipppunkte (unten) rechnen mit den Spannen der Quellen.

## Crash-Test: Kipppunkte und Monte Carlo

Die Chance auf Break-even (Projektkontext 4) behandelt nur den Fehler des Modells als unsicher. Investition,
Preise und Wachstum gelten dort als sicher. Der Crash-Test fragt, wie robust ein Standort ist, wenn die
Annahmen nicht stimmen. Grundlage sind die Spannen der Quellen in `RANGES` (`business_case.py`):

| Annahme | AC 22 kW | DC 50 kW | DC 150 kW | DC 350 kW | Quelle |
|---|---|---|---|---|---|
| Verkaufspreis (CHF/kWh) | 0.40–0.61 | 0.50–0.69 | 0.60–0.75 | 0.60–0.75 | OCPI-Tarife, 10–90 % |
| Strompreis | × 0.89–1.18 | × 0.89–1.18 | × 0.90–1.19 | × 0.90–1.19 | ElCom 2026, alle Gemeinden der Kategorie, 10–90 % relativ zum Median, auf den Preis der Zelle angewandt |
| Investition pro Punkt (CHF) | 7,500–25,000 | 15,000–55,000 | 75,000–107,000 | 150,000–268,000 | Schweizer Quellen (oben); DC 350 kW Annahme: Agora × 0.94 × Faktor 1.0–1.5, unten tiefer (Fastned) |
| Betriebskosten pro Jahr (CHF) | 200–400 | 470–870 | 870–1,770 | 2,170–3,170 | Regel nach Lanz et al. 2022; AC Winterthur |
| Ladeanteil | 0.36–0.64 | 0.5–0.9 | 0.5–0.9 | 0.5–0.9 | Projekt-Spanne 0.5–0.9; AC dieselbe relative Spanne um 0.5 (Annahme) |
| Wachstum der Belegung | 0–12 % | 0–12 % | 0–12 % | 0–12 % | ohne Wachstum bis DC-Netz (+11 %) |
| Stärke der Anlaufphase | × 0.86–1.14 | × 0.76–1.24 | × 0.76–1.24 | × 0.76–1.24 | 10–90 %-Band des gemessenen Jahres 1 (`ramp_up.py`) |

Die Spannen gelten relativ zum Wert in Gebrauch (Faktor bzw. Verschiebung): Wer in der App zum Beispiel das
Wachstum auf 10 % stellt, prüft 4–16 %. Lebensdauer, Zinssatz und Förderbeitrag sind Entscheide des
Investors und keine unsicheren Annahmen. Sie bleiben fest.

Die Kipppunkte (`tipping_points(occupancy, charger, energy_price_chf_kwh=None, occupancy_range=None,
**overrides)`) geben pro Annahme den Wert, bei dem der NPV das Vorzeichen wechselt; alle übrigen Annahmen bleiben wie
in Gebrauch.
Gesucht wird mit Bisektion, weil der NPV in jeder Annahme monoton ist. Für die Belegung ist der Kipppunkt die
Break-even-Belegung, die Spanne das Band des Modells. Einstufung:

| NPV heute | Kipppunkt in der Spanne | Kipppunkt ausserhalb oder keiner |
|---|---|---|
| ≥ 0 | **At risk**: ein Wert in der Spanne macht den Standort unrentabel | **Robust** |
| < 0 | **Reachable**: ein Wert in der Spanne macht ihn rentabel | **Out of reach** |

Das Monte Carlo (`crash_test(occupancy, charger, energy_price_chf_kwh=None, occupancy_ratios=None,
n_draws=5000, seed=0, **overrides)`) rechnet 5,000 Szenarien, in denen alle Annahmen der Tabelle gleichzeitig und
unabhängig voneinander gezogen werden (Dreiecksverteilung zwischen tiefem und hohem Wert, Spitze beim Wert in
Gebrauch). Die Belegung ist die Vorhersage mal ein zufällig gezogenes Verhältnis gemessen / vorhergesagt aus
denselben Fehlern ausserhalb des Trainings wie die Chance auf Break-even (gleiche Ladeart und Höhe der
Vorhersage, `gaps.ChanceModel.ratios_for`). Ergebnis: Anteil der Szenarien mit NPV > 0 und der NPV im
schlechten, mittleren und guten Fall (P10, P50, P90). Der NPV pro Szenario rechnet wie `evaluate()`
(vektorisiert in `_npv_draws`, gegen `evaluate()` getestet). Fester Seed: gleicher Standort, gleiches Ergebnis.
Rechenzeit für alle vier Ladertypen eines Standorts rund 50 ms.

Ein Beispiel ist Schwarzenburg mit DC 150 kW (mit `B-v2.2`: Vorhersage 6.9 %, Break-even 6.3 %, NPV CHF 9,969).
Die Chance nur mit dem Modellfehler beträgt 56 %, im Crash-Test ebenfalls 56 %. NPV P10 CHF −65,000, P50 11,000, P90
205,000. Kipppunkte «at risk»: Verkaufspreis 0.63 (Spanne 0.60–0.75), Strompreis 0.26 (0.20–0.26), Investition
101,000 (75,000–107,000), Ladeanteil 64 %, Wachstum 3.8 %. Robust: Betriebskosten (2,655) und Anlaufphase. Für AC am selben Ort sinkt die
Chance von 20 % auf 12 %, weil die Spanne der AC-Investition nach oben schief ist.

Über alle Lücken gerechnet (mit `B-v2.2`, Chance ab 50 %, Strompreis der Gemeinde, je bis 800 Zellen, 2,000
Szenarien):

| Ladertyp | Lücken | Chance Modell (Median) | Crash-Test (Median) | Crash-Test ≥ 50 % | ≥ 70 % |
|---|---|---|---|---|---|
| AC 22 kW | 4 | 0.58 | 0.48 | 1 von 4 | 0 |
| DC 50 kW | 37 | 0.53 | 0.60 | 100 % | 8 % |
| DC 150 kW | 6,426 | 0.62 | 0.60 | 98 % | 18 % |
| DC 350 kW | 203 | 0.53 | 0.52 | 79 % | 1 % |

Die Lücken für DC 150 kW halten also auch, wenn die Kostenannahmen streuen. Der Modellfehler dominiert die
Unsicherheit. Bei AC drückt die schiefe Investitionsspanne die Chance, bei DC 50 kW hebt die Preisspanne sie.

Der Crash-Test hat Grenzen. Die Annahmen werden unabhängig gezogen. In Wirklichkeit hängen etwa Verkaufs- und Strompreis
zusammen (ein Betreiber gibt teureren Strom weiter), dann wäre die Streuung kleiner. Die Spannen sind teils dünn
belegt (DC 350 kW Investition, Ladeanteil AC). Die Lücken-Regel der Karte nutzt nur die Chance mit dem
Modellfehler. Der Crash-Test steht auf der Standortseite.

## Datenstatus

Die ElCom-Abfrage läuft in `scripts/download_ev_data.py` mit `--only elcom` (Tarifjahr 2026, abgerufen am
2.12.2026, 7'541 Zeilen Gemeinde × Kategorie). Sie nutzt den offiziellen LINDAS-SPARQL-Endpunkt,
speichert die rohe SPARQL-Antwort unter `data/elcom/` und normalisiert sie nach
`data/business/energy_price_municipality.csv`. Ein fehlgeschlagener Abruf wird im Projektmanifest
protokolliert und erzeugt keine erfundenen Tarife.
