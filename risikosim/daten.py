"""Datenmodul: Kursdaten laden, lokal cachen und in Euro umrechnen.

Woher kommen die Daten?
    Von der öffentlichen Chart-Schnittstelle von Yahoo Finance (dieselbe Quelle,
    die auch das Paket "yfinance" nutzt). Wir verwenden den *bereinigten*
    Schlusskurs ("adjclose"): Er ist um Aktiensplits und Dividenden korrigiert,
    sodass Kurssprünge durch einen Split nicht als Crash missverstanden werden.

Warum ein Cache?
    Damit nicht bei jedem Aufruf neu aus dem Internet geladen wird. Die Daten
    werden als CSV-Datei im Ordner "cache/" gespeichert und sind 12 Stunden gültig.
    Ohne Internet wird – mit Warnhinweis – auch ein älterer Cache verwendet.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import requests

YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
HEADERS = {"User-Agent": "Mozilla/5.0 (risikosim)"}  # Yahoo lehnt Anfragen ohne User-Agent ab
CACHE_ORDNER = Path(__file__).resolve().parent.parent / "cache"
CACHE_GUELTIG_STUNDEN = 12
MINDEST_DATENPUNKTE = 60  # darunter ist jede Statistik wertlos

# Handelstage pro Jahr: Börsen handeln ca. 252 Tage, Krypto rund um die Uhr (365).
HANDELSTAGE_BOERSE = 252
HANDELSTAGE_KRYPTO = 365


class DatenFehler(Exception):
    """Verständliche Fehlermeldung rund um das Laden von Kursdaten."""


class VerbindungsFehler(DatenFehler):
    """Yahoo Finance war nicht erreichbar (kein Internet, Zeitüberschreitung)."""


@dataclass
class Kursdaten:
    """Alle Informationen zu einem geladenen Wertpapier."""

    ticker: str
    name: str
    originalwaehrung: str          # z. B. "USD" bei AAPL
    art: str                       # EQUITY, ETF, CRYPTOCURRENCY, …
    kurse_eur: pd.Series           # bereinigte Schlusskurse in Euro, Index = Datum
    kurse_original: pd.Series      # dieselben Kurse in Originalwährung
    handelstage_pro_jahr: int
    hinweise: list[str] = field(default_factory=list)

    @property
    def ist_krypto(self) -> bool:
        return self.art == "CRYPTOCURRENCY"


# ---------------------------------------------------------------------------
# Rohdaten von Yahoo holen
# ---------------------------------------------------------------------------

def _yahoo_abfragen(ticker: str, jahre: int) -> tuple[pd.Series, dict]:
    """Lädt die Tageskurse eines Tickers. Gibt (Kursreihe, Metadaten) zurück."""
    ende = int(time.time())
    start = ende - int(jahre * 365.25 * 24 * 3600)
    params = {"period1": start, "period2": ende, "interval": "1d", "events": "div,splits"}
    try:
        antwort = requests.get(YAHOO_URL.format(ticker=ticker), params=params,
                               headers=HEADERS, timeout=20)
    except requests.exceptions.ConnectionError as e:
        raise VerbindungsFehler("Keine Internetverbindung (oder Yahoo Finance ist nicht erreichbar).") from e
    except requests.exceptions.Timeout as e:
        raise VerbindungsFehler("Yahoo Finance antwortet nicht (Zeitüberschreitung). Bitte später erneut versuchen.") from e

    if antwort.status_code == 404:
        raise DatenFehler(
            f"Ticker '{ticker}' wurde nicht gefunden. Prüfe die Schreibweise "
            "(Beispiele: SAP.DE für Xetra, AAPL für Apple, BTC-USD für Bitcoin)."
        )
    if antwort.status_code == 429:
        raise DatenFehler("Zu viele Anfragen an Yahoo Finance. Bitte ein paar Minuten warten.")
    if antwort.status_code != 200:
        raise DatenFehler(f"Yahoo Finance meldet einen Fehler (HTTP {antwort.status_code}).")

    try:
        ergebnis = antwort.json()["chart"]["result"][0]
        meta = ergebnis["meta"]
        zeitstempel = ergebnis["timestamp"]
        kurse = ergebnis["indicators"]["adjclose"][0]["adjclose"]
    except (KeyError, IndexError, TypeError, ValueError) as e:
        raise DatenFehler(f"Für '{ticker}' liefert Yahoo keine verwertbaren Kursdaten.") from e

    # Zeitstempel (Sekunden seit 1970) in Kalenderdaten umwandeln.
    # Wir nutzen das Datum in der Zeitzone der Börse, damit z. B. ein Xetra-Tag
    # nicht durch die Zeitumstellung auf den Vortag rutscht.
    zeitzone = meta.get("exchangeTimezoneName", "UTC")
    index = (pd.to_datetime(zeitstempel, unit="s", utc=True)
             .tz_convert(zeitzone).tz_localize(None).normalize())
    reihe = pd.Series(kurse, index=index, dtype="float64", name=ticker)
    reihe = reihe[~reihe.index.duplicated(keep="last")].dropna()
    reihe = reihe[reihe > 0]
    return reihe, meta


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

def _cache_pfad(ticker: str, jahre: int) -> Path:
    sicherer_name = "".join(z if z.isalnum() or z in "-_." else "_" for z in ticker)
    return CACHE_ORDNER / f"{sicherer_name}_{jahre}J.csv"


def _laden_mit_cache(ticker: str, jahre: int, hinweise: list[str]) -> tuple[pd.Series, dict]:
    """Holt Kurse aus dem Cache, falls frisch genug – sonst aus dem Internet."""
    pfad = _cache_pfad(ticker, jahre)
    meta_pfad = pfad.with_suffix(".meta.json")

    if pfad.exists() and meta_pfad.exists():
        alter_stunden = (time.time() - pfad.stat().st_mtime) / 3600
        if alter_stunden < CACHE_GUELTIG_STUNDEN:
            return _cache_lesen(pfad, meta_pfad)

    try:
        reihe, meta = _yahoo_abfragen(ticker, jahre)
    except VerbindungsFehler:
        # Ohne Internet lieber alte Daten nehmen als gar keine – aber ehrlich sagen.
        if pfad.exists() and meta_pfad.exists():
            hinweise.append(f"Offline: Verwende zwischengespeicherte Daten vom "
                            f"{time.strftime('%d.%m.%Y %H:%M', time.localtime(pfad.stat().st_mtime))}.")
            return _cache_lesen(pfad, meta_pfad)
        raise

    CACHE_ORDNER.mkdir(exist_ok=True)
    reihe.to_csv(pfad, header=True, index_label="Datum")
    pd.Series(meta, dtype="object").to_json(meta_pfad, force_ascii=False)
    return reihe, meta


def _cache_lesen(pfad: Path, meta_pfad: Path) -> tuple[pd.Series, dict]:
    tabelle = pd.read_csv(pfad, index_col="Datum", parse_dates=True)
    meta = pd.read_json(meta_pfad, typ="series").to_dict()
    return tabelle.iloc[:, 0].astype("float64"), meta


# ---------------------------------------------------------------------------
# Öffentliche Funktion
# ---------------------------------------------------------------------------

def kurse_laden(ticker: str, jahre: int = 5) -> Kursdaten:
    """Lädt die Kurshistorie eines Tickers und rechnet sie in Euro um.

    Beispiel:
        daten = kurse_laden("AAPL", jahre=5)
        daten.kurse_eur.tail()
    """
    ticker = ticker.strip().upper()
    if not ticker:
        raise DatenFehler("Bitte einen Ticker angeben, z. B. SAP.DE.")
    if jahre < 1:
        raise DatenFehler("Der Datenzeitraum muss mindestens 1 Jahr betragen.")

    hinweise: list[str] = []
    kurse, meta = _laden_mit_cache(ticker, jahre, hinweise)
    waehrung = str(meta.get("currency") or "EUR")

    # Britische Kurse werden oft in Pence (GBp) notiert: 1 GBP = 100 GBp.
    if waehrung in ("GBp", "GBX"):
        kurse = kurse / 100.0
        waehrung = "GBP"

    if waehrung == "EUR":
        kurse_eur = kurse.copy()
    else:
        # Yahoo-Ticker "EURUSD=X" = wie viele USD bekommt man für 1 EUR.
        # Kurs in EUR = Kurs in USD / (USD pro EUR).
        fx, _ = _laden_mit_cache(f"EUR{waehrung}=X", jahre, hinweise)
        # Devisen und Börsen haben nicht exakt dieselben Handelstage (Krypto
        # handelt sogar am Wochenende). Wir nehmen jeweils den letzten bekannten
        # Wechselkurs ("forward fill").
        fx = fx.reindex(fx.index.union(kurse.index)).sort_index().ffill().reindex(kurse.index)
        kurse_eur = (kurse / fx).dropna()
        hinweise.append(f"Kurse in {waehrung} wurden mit dem täglichen EUR/{waehrung}-Kurs in Euro umgerechnet "
                        "(Wechselkursschwankungen sind damit im Risiko enthalten).")

    if len(kurse_eur) < MINDEST_DATENPUNKTE:
        raise DatenFehler(
            f"Für '{ticker}' gibt es nur {len(kurse_eur)} Kurstage – zu wenig für eine "
            f"seriöse Statistik (mindestens {MINDEST_DATENPUNKTE})."
        )
    erwartet = jahre * 200
    if len(kurse_eur) < erwartet:
        hinweise.append(f"Nur {len(kurse_eur)} Kurstage verfügbar (weniger als {jahre} Jahre Historie). "
                        "Die Ergebnisse sind entsprechend unsicherer.")

    art = str(meta.get("instrumentType") or "UNBEKANNT")
    tage_pro_jahr = HANDELSTAGE_KRYPTO if art == "CRYPTOCURRENCY" else HANDELSTAGE_BOERSE

    return Kursdaten(
        ticker=ticker,
        name=str(meta.get("longName") or meta.get("shortName") or ticker),
        originalwaehrung=waehrung,
        art=art,
        kurse_eur=kurse_eur.rename(ticker),
        kurse_original=kurse.rename(ticker),
        handelstage_pro_jahr=tage_pro_jahr,
        hinweise=hinweise,
    )
