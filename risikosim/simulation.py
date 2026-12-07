"""Monte-Carlo-Simulation von Kurspfaden und Gewinn/Verlust.

Zwei Methoden zum Vergleich:

a) GBM (Geometrische Brownsche Bewegung)
   Jede Tages-Log-Rendite wird zufällig aus einer Normalverteilung gezogen,
   mit Mittelwert und Standardabweichung aus der Historie. Einfach und
   lehrbuchhaft – aber Crashs ("dicke Ränder") kommen darin zu selten vor.

b) Block-Bootstrap
   Wir würfeln keine Zahlen aus einer Formel, sondern ziehen *echte* Abschnitte
   (z. B. 10 aufeinanderfolgende Handelstage) aus der Vergangenheit und hängen
   sie aneinander. Dadurch bleiben echte Crash-Tage und unruhige Phasen
   (Tage mit großen Schwankungen folgen oft aufeinander) erhalten.

Danach werden für jeden Pfad Stop-Loss, Take-Profit und Gebühren angewendet.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PERZENTILE = (5, 25, 50, 75, 95)
GRUND_ENDE, GRUND_STOP, GRUND_ZIEL = 0, 1, 2


# ---------------------------------------------------------------------------
# 1. Pfade erzeugen: Ergebnis ist eine Matrix der Form (Pfade, Tage) mit dem
#    Kursfaktor relativ zum Kaufkurs (1.05 = +5 % gegenüber Kaufkurs).
# ---------------------------------------------------------------------------

def pfade_gbm(drift_tag: float, vola_tag: float, tage: int, n_pfade: int,
              rng: np.random.Generator) -> np.ndarray:
    """Kursfaktoren nach dem GBM-Modell."""
    log_r = rng.normal(drift_tag, vola_tag, size=(n_pfade, tage))
    return np.exp(np.cumsum(log_r, axis=1))


def pfade_bootstrap(log_renditen: np.ndarray, tage: int, n_pfade: int,
                    rng: np.random.Generator, blocklaenge: int = 10) -> np.ndarray:
    """Kursfaktoren per Block-Bootstrap aus historischen Log-Renditen.

    Beispiel mit blocklaenge=3: Ziehe zufällig Starttag 117 -> Tage 117, 118, 119,
    dann Starttag 42 -> Tage 42, 43, 44, … bis die Haltedauer gefüllt ist.
    """
    r = np.asarray(log_renditen, dtype=float)
    n = len(r)
    blocklaenge = max(1, min(blocklaenge, n))
    anzahl_bloecke = -(-tage // blocklaenge)  # aufrunden
    starts = rng.integers(0, n - blocklaenge + 1, size=(n_pfade, anzahl_bloecke))
    # Indizes aller Tage in allen Blöcken: Start + 0, 1, …, blocklaenge-1
    idx = (starts[:, :, None] + np.arange(blocklaenge)).reshape(n_pfade, -1)[:, :tage]
    return np.exp(np.cumsum(r[idx], axis=1))


# ---------------------------------------------------------------------------
# 2. Stop-Loss / Take-Profit pfadabhängig anwenden
# ---------------------------------------------------------------------------

def ausstieg_anwenden(faktoren: np.ndarray, stop_prozent: float | None,
                      ziel_prozent: float | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bestimmt für jeden Pfad, wann und warum verkauft wird.

    Gibt zurück:
        endfaktor  Kursfaktor beim Verkauf
        tag        Verkaufstag (1 = erster Handelstag nach dem Kauf)
        grund      0 = Haltedauer zu Ende, 1 = Stop-Loss, 2 = Take-Profit
    """
    n_pfade, tage = faktoren.shape
    nie = tage  # Platzhalter "Grenze nie berührt"

    def erster_treffer(maske: np.ndarray) -> np.ndarray:
        # argmax liefert den ersten True-Index; ohne Treffer setzen wir "nie".
        return np.where(maske.any(axis=1), maske.argmax(axis=1), nie)

    tag_stop = erster_treffer(faktoren <= 1 - stop_prozent / 100) if stop_prozent else np.full(n_pfade, nie)
    tag_ziel = erster_treffer(faktoren >= 1 + ziel_prozent / 100) if ziel_prozent else np.full(n_pfade, nie)

    ausstieg = np.minimum(np.minimum(tag_stop, tag_ziel), tage - 1)
    grund = np.full(n_pfade, GRUND_ENDE)
    grund[tag_stop < np.minimum(tag_ziel, nie)] = GRUND_STOP
    grund[tag_ziel < np.minimum(tag_stop, nie)] = GRUND_ZIEL
    endfaktor = faktoren[np.arange(n_pfade), ausstieg]
    return endfaktor, ausstieg + 1, grund


# ---------------------------------------------------------------------------
# 3. Gebühren und Gewinn/Verlust
# ---------------------------------------------------------------------------

def gewinn_verlust(endfaktor: np.ndarray, betrag: float, gebuehr: float) -> np.ndarray:
    """Gewinn/Verlust in Euro nach Kauf- und Verkaufsgebühr.

    Vom Betrag geht die Kaufgebühr ab, der Rest wird investiert.
    Beim Verkauf fällt die Verkaufsgebühr an.
    """
    if gebuehr >= betrag:
        raise ValueError("Die Gebühr ist größer als der investierte Betrag.")
    endwert = (betrag - gebuehr) * endfaktor - gebuehr
    return endwert - betrag


# ---------------------------------------------------------------------------
# 4. Auswertung
# ---------------------------------------------------------------------------

@dataclass
class Auswertung:
    methode: str
    betrag: float
    gv_euro: np.ndarray              # Gewinn/Verlust je Pfad
    perzentile_euro: dict[int, float]
    p_verlust: float
    p_verlust_ueber_10: float
    p_gewinn_ueber_10: float
    p_stop_zuerst: float
    p_ziel_zuerst: float
    var95: float                     # als positive Verlustzahl in Euro
    es95: float                      # als positive Verlustzahl in Euro
    mittelwert: float
    mittlere_haltedauer: float
    kurs_baender: dict[int, np.ndarray]  # Perzentile des Kursfaktors je Tag (ohne Stop)
    beispielpfade: np.ndarray            # einige Pfade für die Grafik

    @property
    def perzentile_prozent(self) -> dict[int, float]:
        return {p: v / self.betrag for p, v in self.perzentile_euro.items()}


def value_at_risk(gv: np.ndarray, niveau: float = 0.95) -> float:
    """VaR: Dieser Verlust wird in (niveau) aller Fälle NICHT überschritten.
    Positiv angegeben; ist sogar das 5-%-Perzentil ein Gewinn, wird der VaR negativ."""
    return float(-np.percentile(gv, (1 - niveau) * 100))


def expected_shortfall(gv: np.ndarray, niveau: float = 0.95) -> float:
    """ES: durchschnittlicher Verlust in den schlechtesten (1-niveau) aller Fälle."""
    grenze = np.percentile(gv, (1 - niveau) * 100)
    return float(-gv[gv <= grenze].mean())


def auswerten(methode: str, faktoren: np.ndarray, betrag: float, gebuehr: float,
              stop_prozent: float | None, ziel_prozent: float | None,
              anzahl_beispielpfade: int = 60) -> Auswertung:
    endfaktor, tag, grund = ausstieg_anwenden(faktoren, stop_prozent, ziel_prozent)
    gv = gewinn_verlust(endfaktor, betrag, gebuehr)
    return Auswertung(
        methode=methode,
        betrag=betrag,
        gv_euro=gv,
        perzentile_euro={p: float(np.percentile(gv, p)) for p in PERZENTILE},
        p_verlust=float((gv < 0).mean()),
        p_verlust_ueber_10=float((gv < -0.10 * betrag).mean()),
        p_gewinn_ueber_10=float((gv > 0.10 * betrag).mean()),
        p_stop_zuerst=float((grund == GRUND_STOP).mean()),
        p_ziel_zuerst=float((grund == GRUND_ZIEL).mean()),
        var95=value_at_risk(gv),
        es95=expected_shortfall(gv),
        mittelwert=float(gv.mean()),
        mittlere_haltedauer=float(tag.mean()),
        kurs_baender={p: np.percentile(faktoren, p, axis=0) for p in PERZENTILE},
        beispielpfade=faktoren[:anzahl_beispielpfade].copy(),
    )


@dataclass
class Einstellungen:
    betrag: float = 1000.0
    tage: int = 20
    stop: float | None = None
    ziel: float | None = None
    gebuehr: float = 1.0
    pfade: int = 10_000
    blocklaenge: int = 10
    seed: int | None = None
    ohne_drift: bool = False   # True: erwartete Rendite = 0 (vorsichtige Annahme)


def simulieren(log_renditen: np.ndarray, e: Einstellungen) -> dict[str, Auswertung]:
    """Führt beide Methoden aus und gibt {"GBM": …, "Bootstrap": …} zurück."""
    r = np.asarray(log_renditen, dtype=float)
    if e.ohne_drift:
        r = r - r.mean()  # Renditen zentrieren: Schwankungen bleiben, Trend verschwindet
    # Ein gemeinsamer Startwert -> mit gleichem Seed immer identische Ergebnisse.
    rng = np.random.default_rng(e.seed)
    gbm = pfade_gbm(r.mean(), r.std(ddof=1), e.tage, e.pfade, rng)
    boot = pfade_bootstrap(r, e.tage, e.pfade, rng, e.blocklaenge)
    return {
        "GBM": auswerten("GBM", gbm, e.betrag, e.gebuehr, e.stop, e.ziel),
        "Bootstrap": auswerten("Bootstrap", boot, e.betrag, e.gebuehr, e.stop, e.ziel),
    }
