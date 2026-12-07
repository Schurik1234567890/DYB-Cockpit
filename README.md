# Risiko-Szenarien für Aktien, ETFs und Krypto

Ein Python-Programm, das für eine Geldanlage eine **ehrliche Wahrscheinlichkeitsverteilung** von Gewinn und
Verlust berechnet: *In welcher Spanne liegt mein Ergebnis nach X Handelstagen, und wie wahrscheinlich ist was?*

> **Wichtig:** Das ist eine statistische Simulation auf Basis vergangener Kursdaten – **keine Kursvorhersage
> und keine Anlageberatung**. Nachrichten, Gewinnwarnungen und andere Ereignisse kann das Modell nicht vorhersehen.

Was das Programm kann:

- Kurse von Yahoo Finance laden (Aktien, ETFs, Krypto), lokal zwischenspeichern, Fremdwährungen in Euro umrechnen
- Kennzahlen: Volatilität, Drift, Schiefe, Kurtosis, maximaler Drawdown
- Monte-Carlo-Simulation mit 10.000+ Pfaden, zwei Methoden im Vergleich: **GBM** und **Block-Bootstrap**
- Stop-Loss und Take-Profit entlang jedes Pfades, Ordergebühren
- Perzentile, Verlust-/Gewinnwahrscheinlichkeiten, Value at Risk und Expected Shortfall
- **Kalibrierungs-Test**: rückwirkende Prüfung, wie oft das Modell in der Vergangenheit richtig lag
- HTML-Bericht mit Grafiken (öffnet sich automatisch), Vergleichsmodus für mehrere Ticker
- Browser-Oberfläche mit Streamlit (optional)

---

## 1. Installation auf dem Mac

### Schritt 1: Python installieren

1. Öffne <https://www.python.org/downloads/macos/> und lade den aktuellen **macOS-Installer** herunter
   (Python 3.12 oder neuer).
2. Öffne die heruntergeladene `.pkg`-Datei und klicke dich durch die Installation.
3. Öffne das **Terminal** (Programme → Dienstprogramme → Terminal, oder `⌘ + Leertaste` und „Terminal“ tippen)
   und prüfe:

```bash
python3 --version
```

Es sollte etwas wie `Python 3.13.1` erscheinen.

### Schritt 2: Projekt herunterladen

Auf GitHub im Repository den Branch mit dem Programm auswählen, dann **Code → Download ZIP**. Die ZIP-Datei
entpacken, z. B. nach `Dokumente/DYB-Cockpit`. Im Terminal in den Ordner wechseln:

```bash
cd ~/Documents/DYB-Cockpit
```

(Tipp: `cd ` tippen und den Ordner aus dem Finder ins Terminal ziehen.)

### Schritt 3: Virtuelle Umgebung anlegen und Pakete installieren

Eine **virtuelle Umgebung** ist ein eigener Ordner (`.venv`), in dem die Pakete nur für dieses Projekt
installiert werden – dein restliches System bleibt unberührt. Löschst du den Ordner, ist alles wieder weg.

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

Nach `source …` steht `(.venv)` vor der Eingabezeile. Das `source`-Kommando musst du **in jedem neuen
Terminal-Fenster** wieder ausführen, bevor du das Programm startest.

Installiert werden nur vier Pakete: `numpy` und `pandas` (Rechnen), `requests` (Daten laden), `pytest` (Tests).

---

## 2. Benutzung

### Kommandozeile

```bash
python analyse.py --ticker SAP.DE --betrag 1000 --tage 20 --stop 8 --ziel 15
```

Danach erscheinen die Ergebnisse im Terminal, und der HTML-Bericht öffnet sich im Browser
(gespeichert im Ordner `berichte/`).

Vergleich mehrerer Werte:

```bash
python analyse.py --ticker SAP.DE AAPL BTC-USD --tage 60
```

| Option | Bedeutung | Standard |
|---|---|---|
| `--ticker` | ein oder mehrere Ticker (`SAP.DE`, `AAPL`, `BTC-USD`, `VWRL.L`, …) | – |
| `--betrag` | investierter Betrag in Euro (inkl. Kaufgebühr) | 1000 |
| `--tage` | Haltedauer in Handelstagen (5 ≈ Woche, 20 ≈ Monat, 250 ≈ Jahr) | 20 |
| `--stop` | Stop-Loss in Prozent (`8` = Verkauf bei −8 %) | aus |
| `--ziel` | Take-Profit in Prozent (`15` = Verkauf bei +15 %) | aus |
| `--gebuehr` | Ordergebühr je Kauf und je Verkauf in Euro | 1 |
| `--jahre` | Länge der Historie, aus der gelernt wird | 5 |
| `--pfade` | Anzahl simulierter Pfade (mindestens 10.000) | 10000 |
| `--seed` | fester Zufalls-Startwert → bei jedem Lauf exakt gleiche Ergebnisse | aus |
| `--ohne-drift` | vergangenen Trend **nicht** fortschreiben (vorsichtige Annahme) | aus |
| `--block` | Blocklänge beim Bootstrapping in Tagen | 10 |
| `--ohne-kalibrierung` | Backtest überspringen (schneller) | – |
| `--kein-browser` / `--kein-bericht` | Bericht nicht öffnen / gar nicht erzeugen | – |

Ticker findest du auf <https://finance.yahoo.com>: deutsche Aktien an Xetra enden auf `.DE`, Londoner Werte auf
`.L`, Krypto heißt z. B. `BTC-USD` oder `ETH-USD`.

### Browser-Oberfläche (optional)

Die Oberfläche braucht zusätzlich das Paket **Streamlit** (größer, mit vielen Abhängigkeiten):

```bash
pip install -r requirements-oberflaeche.txt
```

```bash
streamlit run app.py
```

Es öffnet sich eine Seite im Browser mit Eingabefeldern links und den Ergebnissen rechts. Beenden mit `Ctrl + C`
im Terminal.

### Tests

```bash
python -m pytest
```

Die Tests prüfen die Rechenlogik (ohne Internet), z. B. dass ein Stop-Loss am richtigen Tag auslöst, Gebühren
korrekt abgezogen werden und der Backtest nicht „in die Zukunft schaut“.

---

## 3. Was die Zahlen bedeuten

**Perzentile.** Das 5-%-Perzentil von −100 € heißt: In 5 von 100 simulierten Fällen war das Ergebnis schlechter
als −100 €, in 95 besser. Der **Median** (50 %) ist das „typische“ Ergebnis. Zwischen dem 5- und dem
95-%-Perzentil liegen 90 % aller simulierten Ergebnisse (die „90-%-Spanne“).

**Wahrscheinlichkeiten.** Anteil der simulierten Pfade mit Verlust, mit mehr als 10 % Verlust bzw. Gewinn, und
bei welchem Anteil zuerst der Stop-Loss bzw. zuerst der Take-Profit erreicht wurde.

**Value at Risk 95 % (VaR).** Dieser Verlust wird in 95 von 100 Fällen nicht überschritten.
**Expected Shortfall 95 % (ES).** Der durchschnittliche Verlust in den schlechtesten 5 von 100 Fällen – also
„wenn es schiefgeht, wie schlimm im Schnitt?“. ES ist immer mindestens so groß wie der VaR und der ehrlichere
Wert für Crash-Risiken.

**Die zwei Methoden.**

- **GBM (Geometrische Brownsche Bewegung):** Tagesrenditen werden aus einer Normalverteilung gezogen. Einfach und
  lehrbuchhaft, unterschätzt aber Extremtage.
- **Block-Bootstrap:** Es werden echte Abschnitte (z. B. 10 aufeinanderfolgende Handelstage) aus der Vergangenheit
  gezogen und aneinandergehängt. So bleiben echte Crash-Tage und unruhige Phasen erhalten.

Liegen beide Methoden weit auseinander, ist das ein Hinweis, dass „dicke Ränder“ (Kurtosis) eine große Rolle spielen.

**Kennzahlen.** *Volatilität* = wie stark der Kurs schwankt (pro Jahr). *Drift* = durchschnittlicher Trend.
*Schiefe < 0* = große Verlusttage häufiger als große Gewinntage. *Kurtosis > 0* = Extremtage häufiger als bei
einer Normalverteilung. *Max. Drawdown* = größter Rückgang vom Höchststand.

**Gebühren und Ausführung.** Vom Betrag geht die Kaufgebühr ab, der Rest wird investiert; beim Verkauf fällt
die Verkaufsgebühr an. Ohne Kursbewegung ergibt 1000 € bei 1 € Gebühr also −2 €. Stop-Loss und Take-Profit werden
zum **Tagesschlusskurs** ausgeführt: Fällt ein Kurs über Nacht von −5 % auf −12 %, wird bei −12 % verkauft,
nicht bei −8 %. Ein Stop-Loss ist also **kein garantierter Maximalverlust**.

### Kalibrierungs-Test

Das Programm stellt sich an viele Zeitpunkte der Vergangenheit, rechnet die 90-%-Spanne **nur mit den damals
bekannten Daten** und prüft, wo der Kurs nach der Haltedauer wirklich stand. Die geprüften Zeiträume überlappen
nicht. Ein gutes Modell trifft in etwa 90 % der Fälle.

- **„passt“**: die Abweichung von 90 % ist durch Zufall erklärbar (Binomialtest, p ≥ 5 %).
- **„zu optimistisch“**: deutlich weniger Treffer – echte Ausschläge waren häufiger als vorhergesagt.
- **„kein klares Urteil“**: weniger als 50 Tests (z. B. bei 250 Tagen Haltedauer) – zu wenig, um ein
  schlechtes Modell sicher zu erkennen.

Achte besonders auf die Zeile **„schlechter als 5-%-Perzentil“**: Liegt sie deutlich über 5 %, unterschätzt das
Modell Verluste.

Beispielergebnisse (Stand Dezember 2026, 20 Handelstage, 5 Jahre Lernfenster, Tests seit 2008 bzw. 2016):

| Ticker | Tests | Treffer GBM | Treffer Bootstrap | schlechter als 5-%-Perzentil (GBM) | … (Bootstrap) |
|---|---|---|---|---|---|
| SAP.DE | 228 | 90,4 % | 87,7 % | 5,3 % | 7,0 % |
| AAPL | 226 | 93,4 % | 92,0 % | 4,0 % | 4,0 % |
| BTC-USD | 198 | 88,4 % | 87,4 % | 7,1 % | 7,1 % |

Heißt: Für einen Monat Haltedauer war die 90-%-Spanne in der Vergangenheit ungefähr richtig (keine Abweichung ist
statistisch auffällig). Bei SAP und Bitcoin lag das tatsächliche Ergebnis aber in ca. 7 % statt 5 % der Fälle
unter der Spanne – der untere Rand war also eher etwas zu optimistisch. Bei 250 Tagen Haltedauer gibt es nur
15–18 unabhängige Tests; dort ist kein verlässliches Urteil möglich.

---

## 4. Grenzen des Modells

- **Vergangenheit ≠ Zukunft.** Beide Methoden nehmen an, dass die Zukunft statistisch so aussieht wie die gewählte
  Historie. Neue Krisen, Zinswenden, Übernahmen, Pleiten sind nicht enthalten.
- **Keine Ereignisse.** Quartalszahlen, Gewinnwarnungen, Nachrichten kennt das Modell nicht.
- **Drift ist sehr unsicher.** Ein starker Anstieg der letzten Jahre wird fortgeschrieben. Für längere
  Haltedauern ist `--ohne-drift` oft die ehrlichere Wahl.
- **Bootstrap kennt nur bekannte Crashs.** Ein schlimmerer Tag als der schlimmste der Historie kommt darin nicht vor.
- **Vereinfachte Ausführung.** Tagesschlusskurse, Bruchstücke erlaubt; Steuern, Spreads und Dividendenzahlungen
  sind nicht gesondert enthalten (die Kurse sind dividendenbereinigt).
- **Datenquelle.** Yahoo Finance ist eine inoffizielle, kostenlose Quelle; Daten können Lücken oder Fehler haben.

---

## 5. Projektstruktur

```
analyse.py                  Kommandozeilen-Programm
app.py                      Browser-Oberfläche (Streamlit)
risikosim/
  daten.py                  Kurse laden, Cache (Ordner cache/), Umrechnung in Euro, Fehlermeldungen
  kennzahlen.py             Log-Renditen, Volatilität, Drift, Schiefe, Kurtosis, Drawdown
  simulation.py             GBM, Block-Bootstrap, Stop-Loss/Take-Profit, Gebühren, VaR/ES
  kalibrierung.py           rollierender Backtest der 90-%-Spanne
  ablauf.py                 kompletter Ablauf für einen Ticker (von CLI und Oberfläche genutzt)
  grafik.py                 Diagramme als SVG (ohne matplotlib)
  bericht.py                HTML-Bericht
  format.py                 deutsche Zahlenformate
tests/                      automatische Tests (pytest)
requirements.txt            benötigte Pakete
requirements-oberflaeche.txt  zusätzlich für die Oberfläche
```
