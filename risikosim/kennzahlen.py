"""Kennzahlen aus der Kurshistorie.

Begriffe kurz erklärt:
    Log-Rendite      ln(Kurs heute / Kurs gestern). Vorteil: Log-Renditen mehrerer
                     Tage kann man einfach addieren.
    Volatilität      Standardabweichung der Renditen = "wie stark schwankt der Kurs".
                     Annualisiert: Tageswert * Wurzel(Handelstage pro Jahr).
    Drift            durchschnittliche Log-Rendite, hochgerechnet aufs Jahr.
    Schiefe          < 0: große Verluste kommen häufiger vor als große Gewinne.
    Kurtosis         Überschuss-Kurtosis; > 0 bedeutet "dicke Ränder": Extremtage
                     (Crashs, Kurssprünge) sind häufiger als bei einer Normalverteilung.
    Max. Drawdown    größter Verlust vom bisherigen Höchststand bis zum Tiefpunkt.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Kennzahlen:
    anzahl_tage: int
    start: pd.Timestamp
    ende: pd.Timestamp
    letzter_kurs: float
    drift_tag: float                  # mittlere tägliche Log-Rendite
    vola_tag: float                   # Standardabweichung der täglichen Log-Rendite
    drift_jahr: float                 # annualisierte Log-Drift
    vola_jahr: float                  # annualisierte Volatilität
    rendite_jahr_historisch: float    # tatsächliche durchschnittliche Jahresrendite (CAGR)
    schiefe: float
    kurtosis: float                   # Überschuss-Kurtosis (Normalverteilung = 0)
    max_drawdown: float               # negativ, z. B. -0.35 = -35 %
    drawdown_hoch: pd.Timestamp
    drawdown_tief: pd.Timestamp
    schlechtester_tag: float          # einfache Rendite, z. B. -0.12
    bester_tag: float


def log_renditen(kurse: pd.Series) -> pd.Series:
    """Tägliche Log-Renditen: ln(P_t / P_{t-1})."""
    kurse = kurse.astype("float64")
    if (kurse <= 0).any():
        raise ValueError("Kurse müssen positiv sein.")
    return np.log(kurse / kurse.shift(1)).dropna()


def max_drawdown(kurse: pd.Series) -> tuple[float, pd.Timestamp, pd.Timestamp]:
    """Größter Rückgang vom laufenden Höchststand.

    Gibt (Drawdown als negative Zahl, Datum des Hochs, Datum des Tiefs) zurück.
    """
    laufendes_hoch = kurse.cummax()
    drawdown = kurse / laufendes_hoch - 1.0
    tief = drawdown.idxmin()
    hoch = kurse.loc[:tief].idxmax()
    return float(drawdown.min()), hoch, tief


def berechne_kennzahlen(kurse: pd.Series, handelstage_pro_jahr: int = 252) -> Kennzahlen:
    """Berechnet alle Kennzahlen für eine Kursreihe (Index = Datum)."""
    r = log_renditen(kurse)
    if len(r) < 2:
        raise ValueError("Zu wenige Kurse für Kennzahlen.")

    drift_tag = float(r.mean())
    vola_tag = float(r.std(ddof=1))
    jahre = (kurse.index[-1] - kurse.index[0]).days / 365.25
    cagr = float((kurse.iloc[-1] / kurse.iloc[0]) ** (1 / jahre) - 1) if jahre > 0 else float("nan")
    dd, hoch, tief = max_drawdown(kurse)
    einfache = np.expm1(r)

    return Kennzahlen(
        anzahl_tage=len(kurse),
        start=kurse.index[0],
        ende=kurse.index[-1],
        letzter_kurs=float(kurse.iloc[-1]),
        drift_tag=drift_tag,
        vola_tag=vola_tag,
        drift_jahr=drift_tag * handelstage_pro_jahr,
        vola_jahr=vola_tag * np.sqrt(handelstage_pro_jahr),
        rendite_jahr_historisch=cagr,
        schiefe=float(r.skew()),        # pandas: korrigierte Stichproben-Schiefe
        kurtosis=float(r.kurt()),       # pandas: Überschuss-Kurtosis
        max_drawdown=dd,
        drawdown_hoch=hoch,
        drawdown_tief=tief,
        schlechtester_tag=float(einfache.min()),
        bester_tag=float(einfache.max()),
    )
