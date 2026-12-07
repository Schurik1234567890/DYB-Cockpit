"""Tests für die Simulationslogik."""

import numpy as np
import pytest

from risikosim.simulation import (
    GRUND_ENDE, GRUND_STOP, GRUND_ZIEL, Einstellungen, ausstieg_anwenden, auswerten,
    expected_shortfall, gewinn_verlust, pfade_bootstrap, pfade_gbm, simulieren, value_at_risk,
)


# --- Pfade ------------------------------------------------------------------

def test_gbm_hat_richtige_verteilung():
    rng = np.random.default_rng(0)
    f = pfade_gbm(0.001, 0.02, tage=20, n_pfade=50_000, rng=rng)
    log_ende = np.log(f[:, -1])
    assert f.shape == (50_000, 20)
    assert log_ende.mean() == pytest.approx(0.001 * 20, abs=0.002)
    assert log_ende.std() == pytest.approx(0.02 * np.sqrt(20), rel=0.02)


def test_bootstrap_zieht_zusammenhaengende_bloecke():
    # Renditen 0, 1, 2, … -> man kann an den Werten ablesen, welcher Tag gezogen wurde.
    historie = np.arange(500, dtype=float) * 1e-4
    f = pfade_bootstrap(historie, tage=12, n_pfade=200, rng=np.random.default_rng(1), blocklaenge=4)
    tagesrenditen = np.diff(np.log(np.c_[np.ones(200), f]), axis=1)
    gezogene_tage = np.rint(tagesrenditen / 1e-4).astype(int)
    for pfad in gezogene_tage:
        for block in pfad.reshape(3, 4):
            assert list(np.diff(block)) == [1, 1, 1]  # innerhalb eines Blocks aufeinanderfolgend


def test_bootstrap_nutzt_nur_historische_werte():
    historie = np.array([-0.05, 0.0, 0.03])
    f = pfade_bootstrap(historie, tage=30, n_pfade=100, rng=np.random.default_rng(2), blocklaenge=1)
    tagesrenditen = np.diff(np.log(np.c_[np.ones(100), f]), axis=1)
    assert np.all(np.isclose(tagesrenditen[..., None], historie).any(axis=-1))


def test_seed_macht_ergebnisse_reproduzierbar():
    r = np.random.default_rng(5).normal(0, 0.01, 1000)
    a = simulieren(r, Einstellungen(seed=7, pfade=2000))
    b = simulieren(r, Einstellungen(seed=7, pfade=2000))
    c = simulieren(r, Einstellungen(seed=8, pfade=2000))
    assert np.array_equal(a["Bootstrap"].gv_euro, b["Bootstrap"].gv_euro)
    assert not np.array_equal(a["GBM"].gv_euro, c["GBM"].gv_euro)


def test_ohne_drift_entfernt_den_trend():
    r = np.random.default_rng(3).normal(0.002, 0.01, 2000)  # starker Aufwärtstrend
    erg = simulieren(r, Einstellungen(seed=1, pfade=20_000, tage=50, gebuehr=0, ohne_drift=True))
    median_log = np.log(1 + erg["GBM"].perzentile_euro[50] / 1000)
    assert median_log == pytest.approx(0.0, abs=0.01)


# --- Stop-Loss / Take-Profit ------------------------------------------------

def test_stop_loss_an_tag_3():
    pfad = np.array([[0.97, 0.95, 0.91, 0.85, 1.30]])  # Stop -8 % -> Tag 3 (0.91)
    endfaktor, tag, grund = ausstieg_anwenden(pfad, stop_prozent=8, ziel_prozent=20)
    assert endfaktor[0] == pytest.approx(0.91)  # Verkauf zum Schlusskurs, nicht exakt bei -8 %
    assert tag[0] == 3
    assert grund[0] == GRUND_STOP


def test_take_profit_vor_stop():
    pfad = np.array([[1.05, 1.16, 0.80]])
    endfaktor, tag, grund = ausstieg_anwenden(pfad, stop_prozent=8, ziel_prozent=15)
    assert (endfaktor[0], tag[0], grund[0]) == (1.16, 2, GRUND_ZIEL)


def test_keine_grenze_beruehrt():
    pfad = np.array([[1.01, 0.97, 1.04]])
    endfaktor, tag, grund = ausstieg_anwenden(pfad, stop_prozent=8, ziel_prozent=15)
    assert (endfaktor[0], tag[0], grund[0]) == (1.04, 3, GRUND_ENDE)


def test_ohne_grenzen_bis_zum_ende():
    pfad = np.array([[0.5, 2.0, 0.7]])
    endfaktor, tag, grund = ausstieg_anwenden(pfad, None, None)
    assert (endfaktor[0], tag[0], grund[0]) == (0.7, 3, GRUND_ENDE)


def test_stop_genau_am_letzten_tag():
    pfad = np.array([[1.0, 1.0, 0.90]])
    _, tag, grund = ausstieg_anwenden(pfad, stop_prozent=8, ziel_prozent=None)
    assert (tag[0], grund[0]) == (3, GRUND_STOP)


# --- Gebühren, VaR, ES --------------------------------------------------------

def test_gebuehren_ohne_kursbewegung():
    assert gewinn_verlust(np.array([1.0]), betrag=1000, gebuehr=1)[0] == pytest.approx(-2.0)


def test_gebuehren_bei_kursgewinn():
    # 999 € investiert, +10 % -> 1098,90 €, minus 1 € Verkauf -> 1097,90 € -> +97,90 €
    assert gewinn_verlust(np.array([1.1]), betrag=1000, gebuehr=1)[0] == pytest.approx(97.90)


def test_gebuehr_groesser_als_betrag():
    with pytest.raises(ValueError):
        gewinn_verlust(np.array([1.0]), betrag=1, gebuehr=2)


def test_var_und_es_bekannte_werte():
    gv = np.arange(-50, 50, dtype=float)  # -50, -49, …, 49 (100 Werte)
    assert value_at_risk(gv) == pytest.approx(-np.percentile(gv, 5))  # 45,05
    # Schlechteste 5 %: -50 … -46 (alle <= 5-%-Perzentil -45,05) -> Mittel -48
    assert expected_shortfall(gv) == pytest.approx(48.0)
    assert expected_shortfall(gv) >= value_at_risk(gv)


def test_auswertung_wahrscheinlichkeiten():
    f = np.array([[0.85], [0.95], [1.05], [1.20]])  # vier Pfade, ein Tag
    a = auswerten("Test", f, betrag=100, gebuehr=0, stop_prozent=None, ziel_prozent=None)
    assert a.p_verlust == 0.5
    assert a.p_verlust_ueber_10 == 0.25
    assert a.p_gewinn_ueber_10 == 0.25
    assert a.p_stop_zuerst == 0.0
