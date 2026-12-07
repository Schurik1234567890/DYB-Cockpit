"""HTML-Bericht: eine einzige Datei mit Tabellen, Grafiken und Erklärungen."""

from __future__ import annotations

import html
import re
import webbrowser
from datetime import datetime
from pathlib import Path

import numpy as np

from . import format as fmt
from . import grafik
from .ablauf import Analyse
from .kalibrierung import ZIEL_QUOTE, Trefferquote

BERICHT_ORDNER = Path(__file__).resolve().parent.parent / "berichte"
METHODEN = ("GBM", "Bootstrap")
METHODEN_NAME = {"GBM": "GBM (Normalverteilung)", "Bootstrap": "Bootstrap (historische Blöcke)"}

HINWEIS = ("Das ist eine statistische Simulation auf Basis vergangener Kursdaten – keine Kursvorhersage "
           "und keine Anlageberatung. Nachrichten, Gewinnwarnungen, Zinsentscheide und andere Ereignisse "
           "kann das Modell nicht vorhersehen. Die Zukunft kann deutlich schlechter (oder besser) verlaufen "
           "als jede hier gezeigte Spanne.")


def _e(text) -> str:
    return html.escape(str(text))


# ---------------------------------------------------------------------------
# Bausteine
# ---------------------------------------------------------------------------

def _kachel(titel: str, wert: str, notiz: str = "") -> str:
    return (f'<div class="kachel"><div class="kachel-titel">{_e(titel)}</div>'
            f'<div class="kachel-wert">{_e(wert)}</div><div class="kachel-notiz">{_e(notiz)}</div></div>')


def _einstellungen_text(a: Analyse) -> str:
    e = a.einstellungen
    teile = [f"{fmt.euro(e.betrag)} investiert", f"{e.tage} Handelstage Haltedauer",
             f"Gebühr {fmt.euro(e.gebuehr)} je Kauf/Verkauf"]
    teile.append(f"Stop-Loss −{fmt.zahl(e.stop, 1)} %" if e.stop else "kein Stop-Loss")
    teile.append(f"Take-Profit +{fmt.zahl(e.ziel, 1)} %" if e.ziel else "kein Take-Profit")
    teile.append(f"{fmt.zahl(e.pfade, 0)} Pfade je Methode")
    teile.append("Drift = 0 (vorsichtig)" if e.ohne_drift else "Drift aus der Historie")
    teile.append(f"Bootstrap-Blocklänge {e.blocklaenge} Tage")
    if e.seed is not None:
        teile.append(f"Seed {e.seed}")
    return " · ".join(teile)


def _ergebnis_tabelle(a: Analyse) -> str:
    e = a.einstellungen
    r = a.ergebnisse
    kopf = "".join(f"<th>{_e(METHODEN_NAME[m])}</th>" for m in METHODEN)
    zeilen = []

    def zeile(name, werte, klasse=""):
        zeilen.append(f'<tr class="{klasse}"><td>{_e(name)}</td>' + "".join(f"<td>{_e(w)}</td>" for w in werte) + "</tr>")

    for p in (5, 25, 50, 75, 95):
        name = f"{p}-%-Perzentil" + (" (Median)" if p == 50 else "")
        zeile(name, [f"{fmt.euro(r[m].perzentile_euro[p], True)} ({fmt.prozent(r[m].perzentile_prozent[p], 1, True)})"
                     for m in METHODEN], "hervor" if p == 50 else "")
    zeile("Wahrscheinlichkeit für Verlust", [fmt.prozent(r[m].p_verlust) for m in METHODEN], "trenner")
    zeile("… für mehr als 10 % Verlust", [fmt.prozent(r[m].p_verlust_ueber_10) for m in METHODEN])
    zeile("… für mehr als 10 % Gewinn", [fmt.prozent(r[m].p_gewinn_ueber_10) for m in METHODEN])
    if e.stop:
        zeile("Stop-Loss zuerst erreicht", [fmt.prozent(r[m].p_stop_zuerst) for m in METHODEN])
    if e.ziel:
        zeile("Take-Profit zuerst erreicht", [fmt.prozent(r[m].p_ziel_zuerst) for m in METHODEN])
    if e.stop or e.ziel:
        zeile("Ø Haltedauer in Tagen", [fmt.zahl(r[m].mittlere_haltedauer, 1) for m in METHODEN])
    zeile("Value at Risk (95 %)", [fmt.euro(r[m].var95) for m in METHODEN], "trenner")
    zeile("Expected Shortfall (95 %)", [fmt.euro(r[m].es95) for m in METHODEN])
    zeile("Mittelwert", [fmt.euro(r[m].mittelwert, True) for m in METHODEN])
    return f'<table class="zahlen"><thead><tr><th></th>{kopf}</tr></thead><tbody>{"".join(zeilen)}</tbody></table>'


def _kennzahlen_tabelle(a: Analyse) -> str:
    k = a.kennzahlen
    werte = [
        ("Letzter Kurs", fmt.euro(k.letzter_kurs)),
        ("Volatilität (annualisiert)", fmt.prozent(k.vola_jahr)),
        ("Drift (Log-Rendite, annualisiert)", fmt.prozent(k.drift_jahr, 1, True)),
        ("Ø Rendite pro Jahr (historisch)", fmt.prozent(k.rendite_jahr_historisch, 1, True)),
        ("Schiefe der Tagesrenditen", fmt.zahl(k.schiefe)),
        ("Überschuss-Kurtosis (dicke Ränder)", fmt.zahl(k.kurtosis)),
        ("Max. Drawdown", f"{fmt.prozent(k.max_drawdown)} ({fmt.datum(k.drawdown_hoch)} → {fmt.datum(k.drawdown_tief)})"),
        ("Schlechtester Tag", fmt.prozent(k.schlechtester_tag, 1, True)),
        ("Bester Tag", fmt.prozent(k.bester_tag, 1, True)),
        ("Historie", f"{fmt.datum(k.start)} – {fmt.datum(k.ende)} ({k.anzahl_tage} Kurstage)"),
    ]
    zeilen = "".join(f"<tr><td>{_e(n)}</td><td>{_e(w)}</td></tr>" for n, w in werte)
    return f'<table class="zahlen schmal"><tbody>{zeilen}</tbody></table>'


def _status(q: Trefferquote) -> tuple[str, str, str]:
    """(CSS-Klasse, Symbol, Kurzwort) – Status nie nur über Farbe."""
    if q.n < 50:
        return "status-warnung", "!", "unsicher"
    if q.stimmig:
        return "status-gut", "✓", "passt"
    return "status-kritisch", "✗", "zu optimistisch" if q.quote < ZIEL_QUOTE else "zu vorsichtig"


def _kalibrierung_abschnitt(a: Analyse) -> str:
    kal = a.kalibrierung
    if kal is None:
        return ('<section><h3>Modell-Überprüfung (Kalibrierung)</h3>'
                '<p class="leise">Für diesen Wert war kein Kalibrierungs-Test möglich (siehe Hinweise).</p></section>')
    t = kal.tabelle
    kacheln = []
    for m in METHODEN:
        q = kal.quoten[m]
        klasse, symbol, wort = _status(q)
        kacheln.append(
            f'<div class="kachel"><div class="kachel-titel">{_e(METHODEN_NAME[m])}</div>'
            f'<div class="kachel-wert">{_e(fmt.prozent(q.quote))}</div>'
            f'<div class="kachel-notiz">Treffer in {q.treffer} von {q.n} Tests (Ziel: 90 %)<br>'
            f'95-%-Unsicherheit: {_e(fmt.prozent(q.ki_unten, 0))} bis {_e(fmt.prozent(q.ki_oben, 0))}<br>'
            f'schlechter als 5-%-Perzentil: <b>{_e(fmt.prozent(q.darunter / q.n))}</b> (Ziel 5 %)<br>'
            f'besser als 95-%-Perzentil: {_e(fmt.prozent(q.darueber / q.n))} (Ziel 5 %)</div>'
            f'<div class="status {klasse}"><span class="status-symbol">{symbol}</span> {_e(q.urteil)}</div></div>')
    diagramm = grafik.kalibrierung(f"Backtest {METHODEN_NAME['Bootstrap']}", t, "boot_unten", "boot_oben")
    return (
        '<section><h3>Modell-Überprüfung (Kalibrierung)</h3>'
        f'<p>Das Modell wurde an <b>{len(t)}</b> Zeitpunkten zwischen {fmt.datum(t.index[0])} und '
        f'{fmt.datum(t.index[-1])} rückwirkend angewendet – jeweils <b>nur mit den Daten, die damals bekannt waren</b> '
        f'(bis zu {kal.fenster_tage} Kurstage Historie). Geprüft wird, wie oft die tatsächliche Kursänderung nach '
        f'{kal.horizont} Handelstagen in der vorhergesagten 90-%-Spanne lag. Die Zeiträume überlappen nicht. '
        f'Getestet wird die reine Kursänderung (ohne Stop-Loss und Gebühren), {kal.pfade_pro_test} Pfade je Zeitpunkt.</p>'
        f'<div class="kacheln zwei">{"".join(kacheln)}</div>{diagramm}'
        '<p class="leise">Lesehilfe: Ein gutes Modell trifft in etwa 90 % der Fälle. Liegen deutlich mehr als 5 % der '
        'Ergebnisse <i>unter</i> der Spanne, unterschätzt das Modell Verluste. Auch ein bestandener Test heißt nicht, '
        'dass es in Zukunft so bleibt: Krisen, die in der Historie nicht vorkommen, kann kein Backtest prüfen.</p>'
        '</section>')


def _analyse_abschnitt(a: Analyse, nummer: int) -> str:
    d, k, e, r = a.daten, a.kennzahlen, a.einstellungen, a.ergebnisse
    boot = r["Bootstrap"]
    kacheln = "".join([
        _kachel("Median-Ergebnis", fmt.euro(boot.perzentile_euro[50], True), "typischer Fall (Bootstrap)"),
        _kachel("90-%-Spanne", f"{fmt.euro(boot.perzentile_euro[5], True)} bis {fmt.euro(boot.perzentile_euro[95], True)}",
                "5- bis 95-%-Perzentil (Bootstrap)"),
        _kachel("Verlust-Wahrscheinlichkeit", fmt.prozent(boot.p_verlust), "Ergebnis unter 0 € (Bootstrap)"),
        _kachel("Expected Shortfall 95 %", fmt.euro(boot.es95), "Ø Verlust in den schlechtesten 5 %"),
    ])
    hinweise = "".join(f"<li>{_e(h)}</li>" for h in a.hinweise)

    # Fächer: gleiche y-Achse für beide Methoden -> direkt vergleichbar
    h = int(min(max(2 * e.tage, 40), 120))
    historie = d.kurse_eur.iloc[-h:]
    werte = [historie.min(), historie.max()]
    for m in METHODEN:
        werte += [k.letzter_kurs * r[m].kurs_baender[5].min(), k.letzter_kurs * r[m].kurs_baender[95].max()]
    for grenze in ((-(e.stop or 0)), e.ziel or 0):
        if grenze:
            werte.append(k.letzter_kurs * (1 + grenze / 100))
    lo, hi = min(werte), max(werte)
    y_bereich = (lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo))
    faecher = "".join(grafik.faecher(METHODEN_NAME[m], historie, r[m].kurs_baender, k.letzter_kurs,
                                     e.stop, e.ziel, y_bereich) for m in METHODEN)

    klassen = grafik.gemeinsame_klassen([r[m].gv_euro for m in METHODEN])
    y_max = max(np.histogram(np.clip(r[m].gv_euro, klassen[0], klassen[-1]), klassen)[0].max() / len(r[m].gv_euro)
                for m in METHODEN) * 1.1
    histos = "".join(grafik.histogramm(METHODEN_NAME[m], r[m].gv_euro, klassen, y_max, r[m].var95) for m in METHODEN)

    return f"""
<article class="analyse" id="a{nummer}">
  <h2>{_e(d.name)} <span class="ticker">{_e(d.ticker)}</span></h2>
  <p class="leise">{_e(d.art)} · Originalwährung {_e(d.originalwaehrung)} · alle Beträge in Euro · {_e(_einstellungen_text(a))}</p>
  {f'<ul class="hinweise">{hinweise}</ul>' if hinweise else ''}
  <div class="kacheln">{kacheln}</div>

  <section><h3>Gewinn und Verlust nach {e.tage} Handelstagen</h3>
  {_ergebnis_tabelle(a)}
  <p class="leise">Perzentil: Beim 5-%-Perzentil sind 5 von 100 simulierten Ergebnissen schlechter, 95 besser.
  Value at Risk 95 %: dieser Verlust wird in 95 von 100 Fällen nicht überschritten.
  Expected Shortfall 95 %: der durchschnittliche Verlust in den schlechtesten 5 von 100 Fällen.
  Alle Werte nach Kauf- und Verkaufsgebühr.</p></section>

  <section><h3>Kurspfade (Fächerdiagramm)</h3>
  <p class="leise">Fahre mit der Maus über den Fächer, um die Werte je Tag zu sehen. Stop-Loss und Take-Profit werden
  zum Tagesschlusskurs ausgelöst – bei Kurslücken kann der Verkauf deutlich unter der Stop-Grenze liegen.</p>
  <div class="raster">{faecher}</div></section>

  <section><h3>Verteilung von Gewinn und Verlust</h3><div class="raster">{histos}</div></section>

  {_kalibrierung_abschnitt(a)}

  <section><h3>Kennzahlen aus der Historie</h3>{_kennzahlen_tabelle(a)}
  <p class="leise">Schiefe &lt; 0: große Verlusttage häufiger als große Gewinntage. Kurtosis &gt; 0: Extremtage häufiger
  als bei einer Normalverteilung („dicke Ränder“) – genau das bildet GBM nicht ab, das Bootstrapping schon.</p></section>
</article>"""


def _vergleich(analysen: list[Analyse]) -> str:
    kopf = "".join(f'<th><a href="#a{i}">{_e(a.daten.ticker)}</a></th>' for i, a in enumerate(analysen))
    zeilen_def = [
        ("Volatilität p. a.", lambda a: fmt.prozent(a.kennzahlen.vola_jahr)),
        ("Max. Drawdown", lambda a: fmt.prozent(a.kennzahlen.max_drawdown)),
        ("5-%-Perzentil", lambda a: fmt.euro(a.ergebnisse["Bootstrap"].perzentile_euro[5], True)),
        ("Median", lambda a: fmt.euro(a.ergebnisse["Bootstrap"].perzentile_euro[50], True)),
        ("95-%-Perzentil", lambda a: fmt.euro(a.ergebnisse["Bootstrap"].perzentile_euro[95], True)),
        ("Verlust-Wahrscheinlichkeit", lambda a: fmt.prozent(a.ergebnisse["Bootstrap"].p_verlust)),
        ("> 10 % Verlust", lambda a: fmt.prozent(a.ergebnisse["Bootstrap"].p_verlust_ueber_10)),
        ("> 10 % Gewinn", lambda a: fmt.prozent(a.ergebnisse["Bootstrap"].p_gewinn_ueber_10)),
        ("Value at Risk 95 %", lambda a: fmt.euro(a.ergebnisse["Bootstrap"].var95)),
        ("Expected Shortfall 95 %", lambda a: fmt.euro(a.ergebnisse["Bootstrap"].es95)),
        ("Kalibrierung (Treffer 90-%-Spanne)",
         lambda a: (f"{fmt.prozent(a.kalibrierung.quoten['Bootstrap'].quote)} ({_status(a.kalibrierung.quoten['Bootstrap'])[2]})"
                    if a.kalibrierung else "–")),
    ]
    zeilen = "".join(f"<tr><td>{_e(n)}</td>" + "".join(f"<td>{_e(f(a))}</td>" for a in analysen) + "</tr>"
                     for n, f in zeilen_def)
    return (f'<section class="vergleich"><h2>Vergleich</h2><p class="leise">Werte der Bootstrap-Methode, '
            f'{_e(_einstellungen_text(analysen[0]))}</p>'
            f'<div class="tabelle-scroll"><table class="zahlen"><thead><tr><th></th>{kopf}</tr></thead>'
            f'<tbody>{zeilen}</tbody></table></div></section>')


# ---------------------------------------------------------------------------
# Gesamtdokument
# ---------------------------------------------------------------------------

def bericht_html(analysen: list[Analyse]) -> str:
    ticker = ", ".join(a.daten.ticker for a in analysen)
    jetzt = datetime.now().strftime("%d.%m.%Y %H:%M")
    inhalt = (_vergleich(analysen) if len(analysen) > 1 else "") + "".join(
        _analyse_abschnitt(a, i) for i, a in enumerate(analysen))
    return f"""<!DOCTYPE html>
<html lang="de"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Risiko-Szenarien: {_e(ticker)}</title>
<style>{CSS}</style></head>
<body><main class="viz-root">
<header><h1>Risiko-Szenarien: {_e(ticker)}</h1><p class="leise">Erstellt am {jetzt}</p>
<div class="warnung" role="note"><b>Wichtig:</b> {_e(HINWEIS)}</div></header>
{inhalt}
<footer><h2>Grenzen des Modells</h2><ul>
<li><b>Vergangenheit ≠ Zukunft.</b> Beide Methoden nehmen an, dass die nächsten Wochen statistisch so aussehen wie die
gewählte Historie. Ein Regimewechsel (neue Krise, Zinswende, Übernahme) ist nicht enthalten.</li>
<li><b>Keine Ereignisse.</b> Quartalszahlen, Gewinnwarnungen, Gerichtsurteile oder Nachrichten kennt das Modell nicht.</li>
<li><b>Drift ist unsicher.</b> Ein starker Kursanstieg in der Vergangenheit wird fortgeschrieben, wenn „Drift aus der
Historie“ gewählt ist. Für vorsichtige Schätzungen gibt es die Option „ohne Drift“.</li>
<li><b>GBM</b> unterschätzt Crashs (Normalverteilung). <b>Bootstrap</b> kann nur Crashs wiederholen, die in der
Historie vorkommen – einen schlimmeren als den schlimmsten bisherigen nicht.</li>
<li><b>Ausführung vereinfacht.</b> Stop-Loss/Take-Profit werden zum Tagesschlusskurs ausgeführt, Bruchstücke sind
erlaubt, Steuern, Spreads und Dividendenzahlungen werden nicht gesondert berücksichtigt (Kurse sind dividendenbereinigt).</li>
<li><b>Kein Rat.</b> Dies ist keine Anlageberatung und keine Kaufempfehlung.</li>
</ul><p class="leise">Datenquelle: Yahoo Finance (bereinigte Schlusskurse), Fremdwährungen tagesaktuell in Euro umgerechnet.</p></footer>
<div class="tooltip" hidden></div>
</main><script>{JS}</script></body></html>"""


def bericht_speichern(html_text: str, analysen: list[Analyse], ordner: Path = BERICHT_ORDNER) -> Path:
    ordner.mkdir(exist_ok=True)
    name = "_".join(a.daten.ticker for a in analysen)
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)[:60]
    pfad = ordner / f"bericht_{name}_{datetime.now():%Y%m%d_%H%M%S}.html"
    pfad.write_text(html_text, encoding="utf-8")
    return pfad


def im_browser_oeffnen(pfad: Path) -> None:
    webbrowser.open(pfad.resolve().as_uri())


# ---------------------------------------------------------------------------
# Gestaltung (CSS) und Interaktion (JavaScript)
# ---------------------------------------------------------------------------

_HELL = """
  --surface-1:#ffffff; --page:#f9f9f9; --text-primary:#191919; --text-secondary:#666666;
  --gitter:#e7e7e7; --achse:#c2c2c2; --rahmen:rgba(11,11,11,0.10);
  --series-1:#257de0; --verlust:#ec4647; --gut:#0aac23; --gut-text:#006c10;
  --warnung:#fbb315; --kritisch:#dc3c3d; --warn-flaeche:#fff4dc;"""
_DUNKEL = """
  color-scheme:dark;
  --surface-1:#191919; --page:#0b0b0b; --text-primary:#efefef; --text-secondary:#9c9c9c;
  --gitter:#303030; --achse:#474747; --rahmen:rgba(255,255,255,0.10);
  --series-1:#338ced; --verlust:#eb6263; --gut:#0aac23; --gut-text:#53c556;
  --warnung:#fbb315; --kritisch:#dc3c3d; --warn-flaeche:#3a2f12;"""

CSS = f"""
:root {{ color-scheme: light; {_HELL} }}
@media (prefers-color-scheme: dark) {{ :root {{ {_DUNKEL} }} }}
* {{ box-sizing: border-box; }}
body {{ margin:0; background:var(--page); color:var(--text-primary);
  font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
main {{ max-width: 1180px; margin: 0 auto; padding: 24px 20px 48px; }}
h1 {{ font-size: 26px; margin: 0 0 4px; }} h2 {{ font-size: 21px; margin: 0 0 4px; }}
h3 {{ font-size: 16px; margin: 28px 0 8px; }}
.ticker {{ color: var(--text-secondary); font-weight: 500; }}
.leise {{ color: var(--text-secondary); font-size: 13px; }}
.warnung {{ background: var(--warn-flaeche); border-left: 4px solid var(--warnung); padding: 12px 16px;
  border-radius: 6px; margin: 12px 0 8px; }}
.analyse, .vergleich, footer {{ background: var(--surface-1); border: 1px solid var(--rahmen); border-radius: 12px;
  padding: 20px 24px; margin-top: 20px; }}
.hinweise {{ font-size: 13px; color: var(--text-secondary); padding-left: 18px; }}
.kacheln {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin: 16px 0; }}
.kacheln.zwei {{ grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); }}
.kachel {{ border: 1px solid var(--rahmen); border-radius: 10px; padding: 12px 14px; }}
.kachel-titel {{ font-size: 13px; color: var(--text-secondary); }}
.kachel-wert {{ font-size: 24px; font-weight: 600; margin: 2px 0; }}
.kachel-notiz {{ font-size: 12px; color: var(--text-secondary); }}
.status {{ margin-top: 8px; font-size: 13px; }}
.status-symbol {{ display:inline-block; width:18px; height:18px; border-radius:50%; text-align:center;
  line-height:18px; font-weight:700; color:#fff; font-size:12px; }}
.status-gut .status-symbol {{ background: var(--gut); }}
.status-warnung .status-symbol {{ background: var(--warnung); color:#0b0b0b; }}
.status-kritisch .status-symbol {{ background: var(--kritisch); }}
table.zahlen {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; font-size: 14px; }}
table.zahlen.schmal {{ max-width: 620px; }}
.zahlen th, .zahlen td {{ padding: 6px 10px; border-bottom: 1px solid var(--gitter); text-align: right; white-space: nowrap; }}
.zahlen th:first-child, .zahlen td:first-child {{ text-align: left; white-space: normal; }}
.zahlen th {{ color: var(--text-secondary); font-weight: 600; font-size: 13px; }}
.zahlen tr.hervor td {{ font-weight: 600; }}
.zahlen tr.trenner td {{ border-top: 1px solid var(--achse); }}
.zahlen a {{ color: inherit; }}
.tabelle-scroll {{ overflow-x: auto; }}
.raster {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; }}
figure.diagramm {{ margin: 0; }}
figure.kalibrierung {{ margin-top: 12px; }}
figcaption .titel {{ display:block; font-weight:600; font-size:14px; }}
figcaption .untertitel {{ display:block; font-size:12px; color:var(--text-secondary); }}
svg {{ width: 100%; height: auto; display: block; overflow: visible; }}
svg text {{ font-size: 11px; fill: var(--text-secondary); font-variant-numeric: tabular-nums; }}
svg text.label {{ fill: var(--text-primary); font-weight: 600; }}
.gitter {{ stroke: var(--gitter); stroke-width: 1; }}
.achse {{ stroke: var(--achse); stroke-width: 1; }}
.null {{ stroke: var(--achse); stroke-width: 1; }}
.band-aussen {{ fill: var(--series-1); fill-opacity: .12; }}
.band-innen {{ fill: var(--series-1); fill-opacity: .24; }}
.median {{ fill: none; stroke: var(--series-1); stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }}
.historie {{ fill: none; stroke: var(--text-secondary); stroke-width: 2; stroke-linejoin: round; }}
.beispielpfad {{ fill: none; stroke: var(--series-1); stroke-opacity: .18; stroke-width: 1; }}
.endpunkt {{ fill: var(--series-1); stroke: var(--surface-1); stroke-width: 2; }}
.linie-stop {{ stroke: var(--kritisch); stroke-width: 1.5; }}
.linie-ziel {{ stroke: var(--gut); stroke-width: 1.5; }}
.var-linie {{ stroke: var(--text-primary); stroke-width: 1.5; }}
.balken-verlust {{ fill: var(--verlust); }} .balken-gewinn {{ fill: var(--series-1); }}
.hover {{ fill: transparent; }} .hover:hover {{ fill: var(--text-primary); fill-opacity: .05; }}
.punkt-drin {{ fill: var(--series-1); stroke: var(--surface-1); stroke-width: 2; }}
.punkt-raus {{ fill: var(--verlust); stroke: var(--surface-1); stroke-width: 2; }}
.fadenkreuz {{ stroke: var(--text-secondary); stroke-width: 1; }}
.trefferflaeche {{ fill: transparent; cursor: crosshair; }}
.legende {{ display:flex; flex-wrap:wrap; gap: 4px 14px; font-size: 12px; color: var(--text-secondary); margin-top: 4px; }}
.sw {{ display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:5px; vertical-align:-1px; }}
.sw-historie {{ background: var(--text-secondary); height:3px; vertical-align:3px; }}
.sw-median {{ background: var(--series-1); height:3px; vertical-align:3px; }}
.sw-innen {{ background: var(--series-1); opacity:.4; }} .sw-aussen {{ background: var(--series-1); opacity:.18; }}
.sw-verlust {{ background: var(--verlust); }} .sw-gewinn {{ background: var(--series-1); }}
.sw-punkt-drin {{ background: var(--series-1); border-radius:50%; }}
.sw-punkt-raus {{ background: var(--verlust); border-radius:50%; }}
.tooltip {{ position: fixed; pointer-events: none; background: var(--surface-1); color: var(--text-primary);
  border: 1px solid var(--rahmen); box-shadow: 0 4px 16px rgba(0,0,0,.15); border-radius: 8px;
  padding: 8px 10px; font-size: 12px; font-variant-numeric: tabular-nums; z-index: 10; }}
footer ul {{ padding-left: 18px; }} footer li {{ margin-bottom: 6px; }}
@media print {{ .warnung {{ border: 1px solid #999; }} }}
"""

JS = """
(function () {
  var tip = document.querySelector('.tooltip');
  function euro(v) { return v.toLocaleString('de-DE', {minimumFractionDigits: 2, maximumFractionDigits: 2}) + ' €'; }
  document.querySelectorAll('rect[data-faecher]').forEach(function (flaeche) {
    var svg = flaeche.ownerSVGElement;
    var daten = JSON.parse(document.getElementById(flaeche.dataset.faecher).textContent);
    var kreuz = svg.querySelector('.fadenkreuz');
    function zeigen(ev) {
      var pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
      var p = pt.matrixTransform(svg.getScreenCTM().inverse());
      var tag = Math.max(0, Math.min(daten.tage, Math.round((p.x - daten.x0) / daten.dx)));
      var x = daten.x0 + tag * daten.dx;
      kreuz.setAttribute('x1', x); kreuz.setAttribute('x2', x); kreuz.setAttribute('visibility', 'visible');
      var w = daten.werte;
      tip.innerHTML = '<b>Tag ' + tag + '</b><br>95 %: ' + euro(w['95'][tag]) + '<br>75 %: ' + euro(w['75'][tag]) +
        '<br><b>Median: ' + euro(w['50'][tag]) + '</b><br>25 %: ' + euro(w['25'][tag]) + '<br>5 %: ' + euro(w['5'][tag]);
      tip.hidden = false;
      tip.style.left = Math.min(ev.clientX + 14, window.innerWidth - 170) + 'px';
      tip.style.top = (ev.clientY + 14) + 'px';
    }
    flaeche.addEventListener('pointermove', zeigen);
    flaeche.addEventListener('pointerleave', function () { tip.hidden = true; kreuz.setAttribute('visibility', 'hidden'); });
  });
})();
"""
