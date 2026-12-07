"""Tests für den Kalibrierungs-Test (Backtest)."""

import numpy as np
import pandas as pd
import pytest

from risikosim.kalibrierung import binomial_p_wert, kalibrieren, wilson_intervall


def kursreihe(log_r):
    preise = 100 * np.exp(np.concatenate([[0], np.cumsum(log_r)]))
    return pd.Series(preise, index=pd.bdate_range("2000-01-03", periods=len(preise)))


def test_wilson_intervall_enthaelt_quote():
    lo, hi = wilson_intervall(90, 100)
    assert lo < 0.9 < hi
    assert 0.82 < lo < 0.85 and 0.94 < hi < 0.96


def test_binomial_p_wert():
    assert binomial_p_wert(90, 100) == pytest.approx(1.0)  # genau erwartet -> unauffällig
    assert binomial_p_wert(70, 100) < 0.001                 # viel zu wenige Treffer -> auffällig
    assert binomial_p_wert(18, 18) > 0.05                   # 18 von 18: zu wenige Tests für ein Urteil


def test_kein_blick_in_die_zukunft():
    """Ändert man Kurse NACH einem Tag, dürfen sich Prognosen VOR diesem Tag nicht ändern."""
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, 1500)
    original = kursreihe(r)
    r_manipuliert = r.copy()
    r_manipuliert[1000:] = rng.normal(0, 0.08, 500)  # wilde Zukunft ab Tag 1000
    manipuliert = kursreihe(r_manipuliert)

    a = kalibrieren(original, horizont=20, fenster_tage=500, pfade=500, min_historie=300, seed=1).tabelle
    b = kalibrieren(manipuliert, horizont=20, fenster_tage=500, pfade=500, min_historie=300, seed=1).tabelle
    vorher = a.index < original.index[1000]
    spalten = ["gbm_unten", "gbm_oben", "boot_unten", "boot_oben"]
    np.testing.assert_allclose(a.loc[vorher, spalten], b.loc[vorher, spalten])
    # … und danach unterscheiden sie sich tatsächlich (sonst wäre der Test wertlos)
    assert not np.allclose(a.loc[~vorher, spalten], b.loc[~vorher, spalten])


def test_zeitraeume_ueberlappen_nicht():
    r = np.random.default_rng(1).normal(0, 0.01, 1200)
    t = kalibrieren(kursreihe(r), horizont=20, fenster_tage=500, pfade=200, min_historie=500).tabelle
    abstaende = np.diff([kursreihe(r).index.get_loc(d) for d in t.index])
    assert set(abstaende) == {20}


def test_richtiges_modell_ist_gut_kalibriert():
    """Sind die Daten wirklich normalverteilt, muss GBM etwa 90 % treffen."""
    r = np.random.default_rng(2).normal(0.0003, 0.012, 5000)
    q = kalibrieren(kursreihe(r), horizont=5, fenster_tage=1000, pfade=2000,
                    min_historie=1000, seed=3).quoten["GBM"]
    assert q.n > 700
    assert 0.87 < q.quote < 0.93


def test_falsches_modell_faellt_auf():
    """2000 ruhige Tage, danach 3x so starke Schwankungen. Das Modell kennt fast nur die
    ruhige Zeit -> es muss als "zu optimistisch" auffallen."""
    rng = np.random.default_rng(4)
    r = np.concatenate([rng.normal(0, 0.01, 2000), rng.normal(0, 0.03, 800)])
    q = kalibrieren(kursreihe(r), horizont=10, fenster_tage=3000, pfade=1000, min_historie=2000, seed=5).quoten["GBM"]
    assert q.quote < 0.85
    assert not q.stimmig
    assert "zu optimistisch" in q.urteil
