"""Tests für Grafiken und Bericht – ohne Internet, mit künstlichen Kursdaten."""

import numpy as np
import pandas as pd

from risikosim import grafik
from risikosim.ablauf import Analyse
from risikosim.bericht import HINWEIS, bericht_html
from risikosim.daten import Kursdaten
from risikosim.kalibrierung import kalibrieren
from risikosim.kennzahlen import berechne_kennzahlen, log_renditen
from risikosim.simulation import Einstellungen, simulieren


def test_schoene_ticks():
    assert grafik.schoene_ticks(0, 100, 5) == [0, 20, 40, 60, 80, 100]
    assert grafik.schoene_ticks(-120, 150, 6) == [-100, -50, 0, 50, 100, 150]


def kuenstliche_analyse(ticker="TEST"):
    r = np.random.default_rng(0).normal(0.0003, 0.015, 1500)
    kurse = pd.Series(100 * np.exp(np.concatenate([[0], np.cumsum(r)])),
                      index=pd.bdate_range("2020-01-01", periods=1501))
    daten = Kursdaten(ticker, "Test AG", "EUR", "EQUITY", kurse, kurse, 252)
    e = Einstellungen(tage=20, stop=8, ziel=15, seed=1)
    kal = kalibrieren(kurse, 20, 1000, pfade=300, min_historie=500, seed=2)
    return Analyse(daten, berechne_kennzahlen(kurse), e, simulieren(log_renditen(kurse).to_numpy(), e), kal)


def test_bericht_enthaelt_alles_wichtige():
    html = bericht_html([kuenstliche_analyse()])
    assert html.startswith("<!DOCTYPE html>")
    assert HINWEIS in html                       # Warnhinweis steht im Bericht
    assert "keine Anlageberatung" in html
    assert html.count("<svg") == 5               # 2 Fächer, 2 Histogramme, 1 Kalibrierung
    assert "Stop-Loss zuerst erreicht" in html
    assert "Modell-Überprüfung" in html


def test_vergleichsbericht():
    html = bericht_html([kuenstliche_analyse("AAA"), kuenstliche_analyse("BBB")])
    assert "Vergleich" in html and "AAA" in html and "BBB" in html
