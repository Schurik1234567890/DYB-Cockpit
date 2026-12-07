"""Browser-Oberfläche mit Streamlit.

Start (im Projektordner, virtuelle Umgebung aktiv):
    streamlit run app.py

Streamlit baut aus diesem Python-Skript eine Webseite. Bei jeder Eingabe-Änderung
läuft das Skript von oben nach unten neu; teure Rechnungen werden zwischengespeichert.
"""

from __future__ import annotations

from dataclasses import astuple

import streamlit as st
import streamlit.components.v1 as components

from risikosim import format as fmt
from risikosim.ablauf import Analyse, analysieren
from risikosim.bericht import HINWEIS, bericht_html
from risikosim.daten import DatenFehler
from risikosim.simulation import Einstellungen

st.set_page_config(page_title="Risiko-Szenarien", page_icon="📉", layout="wide")
st.title("Risiko-Szenarien für Aktien, ETFs und Krypto")
st.warning(HINWEIS, icon="⚠️")


# ---------------------------------------------------------------------------
# Eingaben (Seitenleiste)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Eingaben")
    ticker_text = st.text_input("Ticker (mehrere mit Komma = Vergleich)", "SAP.DE",
                                help="z. B. SAP.DE, AAPL, BTC-USD, VWRL.L")
    betrag = st.number_input("Investierter Betrag (€)", min_value=10.0, value=1000.0, step=100.0)
    tage = st.select_slider("Haltedauer (Handelstage)", options=[1, 5, 10, 20, 40, 60, 120, 250], value=20)
    mit_stop = st.checkbox("Stop-Loss verwenden", value=False)
    stop = st.number_input("Stop-Loss (%)", 0.5, 99.0, 8.0, 0.5, disabled=not mit_stop)
    mit_ziel = st.checkbox("Take-Profit verwenden", value=False)
    ziel = st.number_input("Take-Profit (%)", 0.5, 1000.0, 15.0, 0.5, disabled=not mit_ziel)
    gebuehr = st.number_input("Ordergebühr je Kauf/Verkauf (€)", min_value=0.0, value=1.0, step=0.5)
    jahre = st.slider("Datenzeitraum der Historie (Jahre)", 1, 20, 5)
    with st.expander("Erweitert"):
        pfade = st.select_slider("Anzahl Pfade", options=[10_000, 20_000, 50_000], value=10_000)
        block = st.slider("Bootstrap-Blocklänge (Tage)", 1, 40, 10)
        ohne_drift = st.checkbox("Ohne Drift (vergangenen Trend nicht fortschreiben)", value=False)
        mit_seed = st.checkbox("Fester Zufalls-Seed (reproduzierbar)", value=True)
        seed = st.number_input("Seed", 0, 10_000_000, 42, disabled=not mit_seed)
        kalibrierung = st.checkbox("Kalibrierungs-Test durchführen", value=True)
    start = st.button("Analyse starten", type="primary", use_container_width=True)


@st.cache_data(show_spinner=False, ttl=3600)
def berechnen(ticker: str, einstellungen: tuple, jahre: int, kalibrierung: bool) -> Analyse:
    """Zwischengespeichert: gleiche Eingaben -> keine neue Rechnung.
    Die Einstellungen kommen als einfaches Tupel, damit Streamlit sie sicher vergleichen kann."""
    return analysieren(ticker, Einstellungen(*einstellungen), jahre=jahre, mit_kalibrierung=kalibrierung)


# ---------------------------------------------------------------------------
# Rechnen und anzeigen
# ---------------------------------------------------------------------------
if not start:
    st.info("Links Eingaben wählen und **Analyse starten** klicken.")
    st.stop()

if gebuehr * 2 >= betrag:
    st.error("Die Gebühren für Kauf und Verkauf sind so hoch wie der Betrag selbst.")
    st.stop()

ticker_liste = [t.strip().upper() for t in ticker_text.replace(";", ",").split(",") if t.strip()]
if not ticker_liste:
    st.error("Bitte mindestens einen Ticker eingeben.")
    st.stop()

e = Einstellungen(betrag=betrag, tage=int(tage), stop=stop if mit_stop else None,
                  ziel=ziel if mit_ziel else None, gebuehr=gebuehr, pfade=int(pfade),
                  blocklaenge=int(block), seed=int(seed) if mit_seed else None, ohne_drift=ohne_drift)

analysen: list[Analyse] = []
for ticker in ticker_liste:
    with st.spinner(f"Lade Daten und simuliere {ticker} …"):
        try:
            analysen.append(berechnen(ticker, astuple(e), int(jahre), kalibrierung))
        except DatenFehler as fehler:
            st.error(f"{ticker}: {fehler}")

if not analysen:
    st.stop()

# Kurzüberblick als Kennzahl-Kacheln (Bootstrap-Methode)
for a in analysen:
    boot = a.ergebnisse["Bootstrap"]
    st.subheader(f"{a.daten.name} ({a.daten.ticker})")
    spalten = st.columns(5)
    spalten[0].metric("Median-Ergebnis", fmt.euro(boot.perzentile_euro[50], True))
    spalten[1].metric("5-%-Perzentil", fmt.euro(boot.perzentile_euro[5], True),
                      help="Untere Grenze der 90-%-Spanne: nur 5 von 100 Fällen waren schlechter.")
    spalten[2].metric("95-%-Perzentil", fmt.euro(boot.perzentile_euro[95], True),
                      help="Obere Grenze der 90-%-Spanne: nur 5 von 100 Fällen waren besser.")
    spalten[3].metric("Verlust-Wahrscheinlichkeit", fmt.prozent(boot.p_verlust))
    spalten[4].metric("Expected Shortfall 95 %", fmt.euro(boot.es95),
                      help="Durchschnittlicher Verlust in den schlechtesten 5 von 100 Fällen.")
    if a.kalibrierung:
        q = a.kalibrierung.quoten["Bootstrap"]
        st.caption(f"Modell-Überprüfung (Bootstrap): {fmt.prozent(q.quote)} Treffer in der 90-%-Spanne "
                   f"bei {q.n} Backtests – {q.urteil}")

# Der vollständige Bericht (identisch mit der Kommandozeilen-Version)
html_bericht = bericht_html(analysen)
st.download_button("Bericht als HTML herunterladen", html_bericht.encode("utf-8"),
                   file_name=f"bericht_{'_'.join(a.daten.ticker for a in analysen)}.html", mime="text/html")
components.html(html_bericht, height=2600 * len(analysen) + (700 if len(analysen) > 1 else 0), scrolling=True)
