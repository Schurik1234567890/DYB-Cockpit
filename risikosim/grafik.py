"""Diagramme als SVG – ohne matplotlib, direkt einbettbar in HTML.

SVG ist ein Textformat für Vektorgrafiken: Wir schreiben Linien, Flächen und
Texte als Code. Vorteil: keine Zusatzpakete, gestochen scharf in jeder Größe,
und der Bericht bleibt eine einzige HTML-Datei.

Farben kommen über CSS-Klassen (siehe bericht.py), damit hell/dunkel
automatisch umschaltet. Interaktive Tooltips liefert ein kleines Skript im Bericht.
"""

from __future__ import annotations

import html
import json
import math
from itertools import count

import numpy as np
import pandas as pd

from . import format as fmt

BREITE, HOEHE = 640, 300
RAND = {"links": 64, "rechts": 16, "oben": 28, "unten": 36}
_ids = count(1)


# ---------------------------------------------------------------------------
# Hilfsfunktionen
# ---------------------------------------------------------------------------

def schoene_ticks(lo: float, hi: float, anzahl: int = 5) -> list[float]:
    """Runde Achsenwerte (z. B. 0, 50, 100 statt 0, 47,3, 94,6)."""
    if hi <= lo:
        hi = lo + 1
    roh = (hi - lo) / anzahl
    zehner = 10 ** math.floor(math.log10(roh))
    schritt = min((m * zehner for m in (1, 2, 2.5, 5, 10) if m * zehner >= roh), default=10 * zehner)
    start = math.ceil(lo / schritt - 1e-9) * schritt
    werte = []
    w = start
    while w <= hi + 1e-9 * schritt:
        werte.append(round(w, 10))
        w += schritt
    return werte


class _Skala:
    """Rechnet Datenwerte in Bildpunkte um (linear)."""

    def __init__(self, d0, d1, p0, p1):
        self.d0, self.d1, self.p0, self.p1 = d0, d1, p0, p1

    def __call__(self, wert):
        return self.p0 + (np.asarray(wert, dtype=float) - self.d0) / (self.d1 - self.d0) * (self.p1 - self.p0)


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _pfad(xs, ys) -> str:
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))


def _rahmen(titel: str, untertitel: str, inhalt: str, klasse: str = "", extra: str = "",
            breite: int = BREITE) -> str:
    return (f'<figure class="diagramm {klasse}">'
            f'<figcaption><span class="titel">{_esc(titel)}</span>'
            f'<span class="untertitel">{_esc(untertitel)}</span></figcaption>'
            f'<svg viewBox="0 0 {breite} {HOEHE}" role="img" aria-label="{_esc(titel)}">{inhalt}</svg>'
            f'{extra}</figure>')


def _y_achse(ticks, sy, beschriftung, breite: int = BREITE) -> str:
    teile = []
    for t in ticks:
        y = float(sy(t))
        teile.append(f'<line class="gitter" x1="{RAND["links"]}" x2="{breite - RAND["rechts"]}" y1="{y:.1f}" y2="{y:.1f}"/>'
                     f'<text class="tick" x="{RAND["links"] - 8}" y="{y + 4:.1f}" text-anchor="end">{_esc(beschriftung(t))}</text>')
    return "".join(teile)


def _x_achse(ticks, sx, beschriftung) -> str:
    y = HOEHE - RAND["unten"]
    teile = [f'<line class="achse" x1="{RAND["links"]}" x2="{BREITE - RAND["rechts"]}" y1="{y}" y2="{y}"/>']
    for t in ticks:
        x = float(sx(t))
        teile.append(f'<text class="tick" x="{x:.1f}" y="{y + 18}" text-anchor="middle">{_esc(beschriftung(t))}</text>')
    return "".join(teile)


# ---------------------------------------------------------------------------
# 1. Fächerdiagramm der Kurspfade
# ---------------------------------------------------------------------------

def faecher(titel: str, historie: pd.Series, baender: dict[int, np.ndarray], start_kurs: float,
            stop: float | None, ziel: float | None, y_bereich: tuple[float, float],
            beispielpfade: np.ndarray | None = None) -> str:
    """Kursverlauf der letzten Wochen plus Fächer der simulierten Zukunft.

    baender: Perzentile (5, 25, 50, 75, 95) des Kursfaktors je zukünftigem Tag.
    """
    tage = len(baender[50])
    h = len(historie)
    sx = _Skala(-h + 1, tage, RAND["links"], BREITE - RAND["rechts"])
    sy = _Skala(y_bereich[0], y_bereich[1], HOEHE - RAND["unten"], RAND["oben"])
    zukunft_x = np.arange(0, tage + 1)
    band = {p: np.concatenate([[start_kurs], start_kurs * v]) for p, v in baender.items()}

    teile = [_y_achse(schoene_ticks(*y_bereich), sy, lambda t: fmt.zahl(t, 0 if y_bereich[1] > 20 else 2))]
    x_ticks = [t for t in schoene_ticks(-h + 1, tage, 6) if -h + 1 <= t <= tage]
    teile.append(_x_achse(x_ticks, sx, lambda t: "heute" if t == 0 else f"{int(t):+d}"))

    # Bänder: 5–95 % als blasse Fläche, 25–75 % etwas kräftiger
    for unten, oben, klasse in ((5, 95, "band-aussen"), (25, 75, "band-innen")):
        xs = np.concatenate([zukunft_x, zukunft_x[::-1]])
        ys = np.concatenate([band[oben], band[unten][::-1]])
        teile.append(f'<path class="{klasse}" d="{_pfad(sx(xs), sy(ys))} Z"/>')
    if beispielpfade is not None:
        for pfad in beispielpfade[:25]:
            ys = np.concatenate([[start_kurs], start_kurs * pfad])
            teile.append(f'<path class="beispielpfad" d="{_pfad(sx(zukunft_x), sy(np.clip(ys, *y_bereich)))}"/>')
    teile.append(f'<path class="median" d="{_pfad(sx(zukunft_x), sy(band[50]))}"/>')
    teile.append(f'<path class="historie" d="{_pfad(sx(np.arange(-h + 1, 1)), sy(historie.to_numpy()))}"/>')

    # Stop-Loss / Take-Profit als waagerechte Linien mit Beschriftung
    for prozent, klasse, name in ((-(stop or 0), "linie-stop", "Stop-Loss"), (ziel or 0, "linie-ziel", "Take-Profit")):
        if not prozent:
            continue
        kurs = start_kurs * (1 + prozent / 100)
        if y_bereich[0] <= kurs <= y_bereich[1]:
            y = float(sy(kurs))
            teile.append(f'<line class="{klasse}" x1="{sx(0):.1f}" x2="{BREITE - RAND["rechts"]}" y1="{y:.1f}" y2="{y:.1f}"/>'
                         f'<text class="label" x="{BREITE - RAND["rechts"] - 4}" y="{y - 6:.1f}" text-anchor="end">'
                         f'{name} {fmt.prozent(prozent / 100, 0, True)} · {fmt.euro(kurs)}</text>')

    # Direkte Beschriftung am Ende des Medians
    teile.append(f'<circle class="endpunkt" cx="{sx(tage):.1f}" cy="{sy(band[50][-1]):.1f}" r="4"/>')
    teile.append(f'<text class="tick" x="{RAND["links"]}" y="16">Kurs in €</text>')

    # Interaktiv: Fadenkreuz + Tooltip (Daten für das Skript im Bericht)
    did = f"f{next(_ids)}"
    daten = {"x0": float(sx(0)), "dx": float(sx(1) - sx(0)), "tage": tage,
             "werte": {str(p): [round(float(v), 4) for v in band[p]] for p in band}}
    teile.append(f'<line class="fadenkreuz" x1="0" x2="0" y1="{RAND["oben"]}" y2="{HOEHE - RAND["unten"]}" visibility="hidden"/>')
    teile.append(f'<rect class="trefferflaeche" data-faecher="{did}" x="{sx(0):.1f}" y="{RAND["oben"]}" '
                 f'width="{sx(tage) - sx(0):.1f}" height="{HOEHE - RAND["oben"] - RAND["unten"]}"/>')
    extra = (f'<script type="application/json" id="{did}">{json.dumps(daten)}</script>'
             '<div class="legende"><span><i class="sw sw-historie"></i>bisheriger Kurs</span>'
             '<span><i class="sw sw-median"></i>Median</span>'
             '<span><i class="sw sw-innen"></i>50 % der Pfade (25–75 %)</span>'
             '<span><i class="sw sw-aussen"></i>90 % der Pfade (5–95 %)</span></div>')
    untertitel = f"letzte {h} Kurstage und {tage} simulierte Handelstage"
    return _rahmen(titel, untertitel, "".join(teile), "faecher", extra)


# ---------------------------------------------------------------------------
# 2. Histogramm der Gewinn/Verlust-Verteilung
# ---------------------------------------------------------------------------

def gemeinsame_klassen(gv_reihen: list[np.ndarray], anzahl: int = 40) -> np.ndarray:
    """Gemeinsame Klassengrenzen für mehrere Histogramme (gleiche x-Achse = vergleichbar).
    Die äußersten 0,5 % auf jeder Seite werden in den Randklassen gesammelt."""
    alle = np.concatenate(gv_reihen)
    lo, hi = np.percentile(alle, [0.5, 99.5])
    return np.linspace(lo, hi, anzahl + 1)


def histogramm(titel: str, gv: np.ndarray, klassen: np.ndarray, y_max: float, var95: float) -> str:
    """Balken = Anteil der Pfade je Gewinn/Verlust-Bereich. Rot = Verlust, Blau = Gewinn."""
    anteile = np.histogram(np.clip(gv, klassen[0], klassen[-1]), bins=klassen)[0] / len(gv)
    sx = _Skala(klassen[0], klassen[-1], RAND["links"], BREITE - RAND["rechts"])
    sy = _Skala(0, y_max, HOEHE - RAND["unten"], RAND["oben"])
    basis = HOEHE - RAND["unten"]

    teile = [_y_achse(schoene_ticks(0, y_max, 4), sy, lambda t: fmt.prozent(t, 0))]
    teile.append(_x_achse(schoene_ticks(klassen[0], klassen[-1], 6), sx, lambda t: fmt.zahl(t, 0) + " €"))

    breite_klasse = float(sx(klassen[1]) - sx(klassen[0]))
    balken = min(24.0, breite_klasse - 2)  # 2 px Lücke zwischen Balken
    for i, anteil in enumerate(anteile):
        links, rechts = klassen[i], klassen[i + 1]
        mitte = (links + rechts) / 2
        x = float(sx(mitte)) - balken / 2
        y = float(sy(anteil))
        hoehe = basis - y
        klasse = "balken-verlust" if mitte < 0 else "balken-gewinn"
        tip = f"{fmt.euro(links)} bis {fmt.euro(rechts)}: {fmt.prozent(anteil)} der Pfade"
        if hoehe > 0.5:
            r = min(4.0, balken / 2, hoehe)  # oben abgerundet, unten eckig
            teile.append(f'<path class="{klasse}" d="M{x:.1f},{basis} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} '
                         f'H{x + balken - r:.1f} Q{x + balken:.1f},{y:.1f} {x + balken:.1f},{y + r:.1f} V{basis} Z"/>')
        # Unsichtbare, volle Höhe als Hover-Fläche (größer als der Balken)
        teile.append(f'<rect class="hover" x="{sx(links):.1f}" y="{RAND["oben"]}" width="{breite_klasse:.1f}" '
                     f'height="{basis - RAND["oben"]}"><title>{_esc(tip)}</title></rect>')

    # Markierungen: Null-Linie und Value at Risk
    if klassen[0] < 0 < klassen[-1]:
        x0 = float(sx(0))
        teile.append(f'<line class="null" x1="{x0:.1f}" x2="{x0:.1f}" y1="{RAND["oben"]}" y2="{basis}"/>')
    if klassen[0] <= -var95 <= klassen[-1]:
        xv = float(sx(-var95))
        teile.append(f'<line class="var-linie" x1="{xv:.1f}" x2="{xv:.1f}" y1="{RAND["oben"]}" y2="{basis}"/>'
                     f'<text class="label" x="{xv:.1f}" y="{RAND["oben"] - 8}" text-anchor="start">'
                     f'◂ schlechteste 5 % · VaR 95 %: {fmt.euro(-var95)}</text>')
    extra = ('<div class="legende"><span><i class="sw sw-verlust"></i>Verlust</span>'
             '<span><i class="sw sw-gewinn"></i>Gewinn</span></div>')
    return _rahmen(titel, "y: Anteil der Pfade · x: Gewinn/Verlust in € nach Gebühren · äußerste 0,5 % je Seite im Randbalken",
                   "".join(teile), "histogramm", extra)


# ---------------------------------------------------------------------------
# 3. Kalibrierung: vorhergesagte Spanne vs. tatsächliches Ergebnis
# ---------------------------------------------------------------------------

def kalibrierung(titel: str, tabelle: pd.DataFrame, unten: str, oben: str) -> str:
    """Je Prognosetag: 90-%-Spanne (Fläche) und tatsächliches Ergebnis (Punkt)."""
    t = tabelle
    B = 1100  # breites Format: eine Zeitachse über viele Jahre
    x_num = (t.index - t.index[0]).days.to_numpy(dtype=float)
    lo = min(t[unten].min(), t["tatsaechlich"].min())
    hi = max(t[oben].max(), t["tatsaechlich"].max())
    puffer = (hi - lo) * 0.05
    sx = _Skala(0, max(x_num[-1], 1), RAND["links"] + 6, B - RAND["rechts"] - 6)
    sy = _Skala(lo - puffer, hi + puffer, HOEHE - RAND["unten"], RAND["oben"])

    teile = [_y_achse(schoene_ticks(lo - puffer, hi + puffer, 5), sy, lambda v: fmt.prozent(v, 0), B)]
    jahre = sorted({d.year for d in t.index})
    schritt = max(1, math.ceil(len(jahre) / 7))
    for jahr in jahre[::schritt]:
        x = float(sx((pd.Timestamp(year=jahr, month=1, day=1) - t.index[0]).days))
        if RAND["links"] <= x <= B - RAND["rechts"]:
            teile.append(f'<text class="tick" x="{x:.1f}" y="{HOEHE - RAND["unten"] + 18}" text-anchor="middle">{jahr}</text>')
    teile.append(f'<line class="achse" x1="{RAND["links"]}" x2="{B - RAND["rechts"]}" '
                 f'y1="{HOEHE - RAND["unten"]}" y2="{HOEHE - RAND["unten"]}"/>')
    if lo < 0 < hi:
        y0 = float(sy(0))
        teile.append(f'<line class="null" x1="{RAND["links"]}" x2="{B - RAND["rechts"]}" y1="{y0:.1f}" y2="{y0:.1f}"/>')

    # Spanne als Fläche (Stufen von Prognosetag zu Prognosetag)
    xs = sx(x_num)
    teile.append(f'<path class="band-aussen" d="{_pfad(xs, sy(t[oben]))} L{_pfad(xs[::-1], sy(t[unten][::-1]))[1:]} Z"/>')
    # Punkte: innerhalb blau, außerhalb rot (+ Legende, nie nur Farbe)
    for (datum, zeile), x in zip(t.iterrows(), xs):
        ist = zeile["tatsaechlich"]
        drin = zeile[unten] <= ist <= zeile[oben]
        tip = (f"{fmt.datum(datum)}: Spanne {fmt.prozent(zeile[unten], 1, True)} bis "
               f"{fmt.prozent(zeile[oben], 1, True)}, tatsächlich {fmt.prozent(ist, 1, True)}"
               + ("" if drin else " – außerhalb"))
        teile.append(f'<circle class="{"punkt-drin" if drin else "punkt-raus"}" cx="{x:.1f}" cy="{sy(ist):.1f}" r="4">'
                     f'<title>{_esc(tip)}</title></circle>')
    extra = ('<div class="legende"><span><i class="sw sw-aussen"></i>vorhergesagte 90-%-Spanne</span>'
             '<span><i class="sw sw-punkt-drin"></i>tatsächlich: innerhalb</span>'
             '<span><i class="sw sw-punkt-raus"></i>tatsächlich: außerhalb</span></div>')
    return _rahmen(titel, "Kursänderung nach der Haltedauer je Prognosetag – nur mit damals bekannten Daten "
                   "berechnet · Punkte überfahren für Details", "".join(teile), "kalibrierung", extra, B)
