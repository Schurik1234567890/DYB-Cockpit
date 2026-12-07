"""Kalibrierungs-Test: Wie gut hätte das Modell in der Vergangenheit funktioniert?

Vorgehen ("rollierender Backtest"):
    1. Wir stellen uns an einen Tag in der Vergangenheit (den "Prognosetag").
    2. Wir verwenden NUR Kurse bis zu diesem Tag (kein Blick in die Zukunft!)
       und simulieren die 90-%-Spanne für die nächsten X Handelstage.
    3. Wir schauen nach, wo der Kurs X Tage später wirklich stand:
       innerhalb der Spanne (Treffer), darunter oder darüber.
    4. Dann rücken wir X Tage weiter und wiederholen das.

Die Prognosetage liegen genau X Tage auseinander, damit sich die geprüften
Zeiträume nicht überlappen. Sonst würde ein einziger Crash mehrfach gezählt.

Ein gut kalibriertes Modell trifft in ca. 90 % der Fälle. Deutlich weniger
heißt: Das Modell ist zu optimistisch, die echten Ausschläge sind größer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .simulation import pfade_bootstrap, pfade_gbm

ZIEL_QUOTE = 0.90


@dataclass
class Trefferquote:
    n: int                 # Anzahl Tests
    treffer: int           # Ergebnis lag in der 90-%-Spanne
    darunter: int          # schlechter als das 5-%-Perzentil
    darueber: int          # besser als das 95-%-Perzentil
    ki_unten: float        # 95-%-Konfidenzintervall der Trefferquote (Wilson)
    ki_oben: float
    p_wert: float          # Wahrscheinlichkeit für so eine Abweichung, wenn das Modell perfekt wäre

    @property
    def quote(self) -> float:
        return self.treffer / self.n if self.n else float("nan")

    @property
    def stimmig(self) -> bool:
        """True, wenn die Abweichung von 90 % durch Zufall erklärbar ist (p >= 5 %)."""
        return self.p_wert >= 0.05

    @property
    def urteil(self) -> str:
        if self.n < 10:
            return "zu wenige Tests für ein Urteil"
        if self.stimmig and self.n < 50:
            return (f"kein klares Urteil möglich – nur {self.n} Tests; selbst ein schlechtes Modell "
                    "fiele hier kaum auf")
        if self.stimmig:
            return "passt – die Abweichung von 90 % ist durch Zufall erklärbar"
        if self.quote < ZIEL_QUOTE:
            return "zu optimistisch – die echten Ausschläge waren häufiger als vorhergesagt"
        return "zu vorsichtig – die vorhergesagte Spanne war breiter als nötig"


@dataclass
class Kalibrierung:
    horizont: int
    pfade_pro_test: int
    fenster_tage: int
    tabelle: pd.DataFrame          # je Prognosetag: tatsächliche Rendite und Spannen
    quoten: dict[str, Trefferquote]


# ---------------------------------------------------------------------------
# Statistik-Helfer (ohne scipy)
# ---------------------------------------------------------------------------

def wilson_intervall(treffer: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95-%-Konfidenzintervall für eine Trefferquote (Wilson-Methode)."""
    if n == 0:
        return float("nan"), float("nan")
    p = treffer / n
    nenner = 1 + z * z / n
    mitte = (p + z * z / (2 * n)) / nenner
    halb = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / nenner
    return max(0.0, mitte - halb), min(1.0, mitte + halb)


def binomial_p_wert(treffer: int, n: int, p: float = ZIEL_QUOTE) -> float:
    """Exakter zweiseitiger Binomialtest: Wie wahrscheinlich ist ein mindestens so
    ungewöhnliches Ergebnis, wenn die wahre Trefferquote p (90 %) wäre?"""
    if n == 0:
        return float("nan")

    def log_wkeit(k: int) -> float:
        return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                + k * math.log(p) + (n - k) * math.log1p(-p))

    beobachtet = log_wkeit(treffer)
    summe = sum(math.exp(log_wkeit(k)) for k in range(n + 1) if log_wkeit(k) <= beobachtet + 1e-9)
    return min(1.0, summe)


def _quote(tatsaechlich: np.ndarray, unten: np.ndarray, oben: np.ndarray) -> Trefferquote:
    n = len(tatsaechlich)
    darunter = int((tatsaechlich < unten).sum())
    darueber = int((tatsaechlich > oben).sum())
    treffer = n - darunter - darueber
    ki = wilson_intervall(treffer, n)
    return Trefferquote(n, treffer, darunter, darueber, ki[0], ki[1], binomial_p_wert(treffer, n))


# ---------------------------------------------------------------------------
# Der eigentliche Backtest
# ---------------------------------------------------------------------------

def kalibrieren(kurse: pd.Series, horizont: int, fenster_tage: int, blocklaenge: int = 10,
                ohne_drift: bool = False, pfade: int = 2000, min_historie: int = 500,
                seed: int | None = None) -> Kalibrierung:
    """Rollierender Backtest der 90-%-Spanne für die Haltedauer `horizont`.

    kurse        Kursreihe in Euro (möglichst lang, z. B. 20 Jahre)
    fenster_tage wie viele Tage Historie das Modell je Prognosetag verwenden darf
                 (wie im echten Einsatz, z. B. 5 Jahre * 252 Tage)
    min_historie frühester Prognosetag: erst wenn so viele Tage Historie vorliegen
    """
    preise = kurse.to_numpy(dtype=float)
    log_r = np.diff(np.log(preise))     # log_r[k] = ln(P[k+1] / P[k])
    daten = kurse.index
    rng = np.random.default_rng(seed)

    zeilen = []
    # i = Index des Prognosetags. Bekannt sind die Preise P[0..i], also log_r[0..i-1].
    for i in range(min_historie, len(preise) - horizont, horizont):
        r = log_r[max(0, i - fenster_tage):i]
        if ohne_drift:
            r = r - r.mean()
        gbm = pfade_gbm(r.mean(), r.std(ddof=1), horizont, pfade, rng)[:, -1]
        boot = pfade_bootstrap(r, horizont, pfade, rng, blocklaenge)[:, -1]
        zeilen.append({
            "prognosetag": daten[i],
            "tatsaechlich": preise[i + horizont] / preise[i] - 1,
            "gbm_unten": np.percentile(gbm, 5) - 1, "gbm_oben": np.percentile(gbm, 95) - 1,
            "boot_unten": np.percentile(boot, 5) - 1, "boot_oben": np.percentile(boot, 95) - 1,
        })

    if not zeilen:
        raise ValueError("Zu wenig Historie für einen Kalibrierungs-Test.")
    t = pd.DataFrame(zeilen).set_index("prognosetag")
    ist = t["tatsaechlich"].to_numpy()
    quoten = {
        "GBM": _quote(ist, t["gbm_unten"].to_numpy(), t["gbm_oben"].to_numpy()),
        "Bootstrap": _quote(ist, t["boot_unten"].to_numpy(), t["boot_oben"].to_numpy()),
    }
    return Kalibrierung(horizont, pfade, fenster_tage, t, quoten)
