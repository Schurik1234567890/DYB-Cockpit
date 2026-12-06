"""Tests für die Kennzahlen. Start: python -m pytest"""

import numpy as np
import pandas as pd
import pytest

from risikosim.kennzahlen import berechne_kennzahlen, log_renditen, max_drawdown


def reihe(werte):
    """Hilfsfunktion: Kursreihe mit Werktagen als Index."""
    return pd.Series(werte, index=pd.bdate_range("2024-01-01", periods=len(werte)), dtype=float)


def test_log_renditen_einfacher_fall():
    r = log_renditen(reihe([100, 110, 99]))
    assert r.iloc[0] == pytest.approx(np.log(1.1))
    assert r.iloc[1] == pytest.approx(np.log(0.9))


def test_log_renditen_sind_addierbar():
    # Summe der Log-Renditen = Log der Gesamtrendite
    kurse = reihe([100, 105, 98, 120, 117])
    assert log_renditen(kurse).sum() == pytest.approx(np.log(117 / 100))


def test_negative_kurse_werden_abgelehnt():
    with pytest.raises(ValueError):
        log_renditen(reihe([100, -5, 10]))


def test_max_drawdown_bekannter_wert():
    # Hoch bei 200, Tief bei 50 -> -75 %. Das spätere Hoch (300) ändert daran nichts.
    kurse = reihe([100, 200, 150, 50, 300, 280])
    dd, hoch, tief = max_drawdown(kurse)
    assert dd == pytest.approx(-0.75)
    assert hoch == kurse.index[1]
    assert tief == kurse.index[3]


def test_max_drawdown_steigende_reihe_ist_null():
    dd, _, _ = max_drawdown(reihe([1, 2, 3, 4]))
    assert dd == 0.0


def test_konstantes_wachstum_hat_keine_volatilitaet():
    kurse = reihe(100 * 1.001 ** np.arange(300))
    k = berechne_kennzahlen(kurse, handelstage_pro_jahr=252)
    assert k.vola_jahr == pytest.approx(0.0, abs=1e-12)
    assert k.drift_jahr == pytest.approx(np.log(1.001) * 252)


def test_annualisierung_mit_wurzel_zeit():
    # Simulierte Normal-Renditen mit bekannter Tagesvola 1 % -> Jahresvola ~ 1 % * sqrt(252)
    rng = np.random.default_rng(42)
    r = rng.normal(0.0, 0.01, 20_000)
    kurse = reihe(100 * np.exp(np.concatenate([[0], np.cumsum(r)])))
    k = berechne_kennzahlen(kurse, handelstage_pro_jahr=252)
    assert k.vola_jahr == pytest.approx(0.01 * np.sqrt(252), rel=0.02)
    # Normalverteilung: Schiefe und Überschuss-Kurtosis nahe 0
    assert abs(k.schiefe) < 0.1
    assert abs(k.kurtosis) < 0.15


def test_dicke_raender_werden_erkannt():
    # Student-t-Verteilung mit 3 Freiheitsgraden hat deutlich dickere Ränder
    rng = np.random.default_rng(1)
    r = 0.01 * rng.standard_t(3, 20_000)
    kurse = reihe(100 * np.exp(np.concatenate([[0], np.cumsum(r)])))
    assert berechne_kennzahlen(kurse).kurtosis > 2
