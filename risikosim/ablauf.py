"""Der komplette Analyse-Ablauf für einen Ticker – genutzt von Kommandozeile und Oberfläche."""

from __future__ import annotations

from dataclasses import dataclass, field

from .daten import DatenFehler, Kursdaten, kurse_laden
from .kalibrierung import Kalibrierung, kalibrieren
from .kennzahlen import Kennzahlen, berechne_kennzahlen, log_renditen
from .simulation import Auswertung, Einstellungen, simulieren

KALIBRIERUNG_JAHRE = 20      # für den Backtest möglichst lange Historie laden
KALIBRIERUNG_PFADE = 2000    # je Prognosetag (es werden nur das 5- und 95-%-Perzentil gebraucht)
MIN_TESTS = 5


@dataclass
class Analyse:
    daten: Kursdaten
    kennzahlen: Kennzahlen
    einstellungen: Einstellungen
    ergebnisse: dict[str, Auswertung]
    kalibrierung: Kalibrierung | None = None
    hinweise: list[str] = field(default_factory=list)


def analysieren(ticker: str, e: Einstellungen, jahre: int = 5, mit_kalibrierung: bool = True) -> Analyse:
    """Lädt Daten, berechnet Kennzahlen, simuliert und prüft optional die Kalibrierung.

    Wirft DatenFehler mit verständlicher Meldung, wenn der Ticker nicht geladen werden kann.
    """
    daten = kurse_laden(ticker, jahre=jahre)
    k = berechne_kennzahlen(daten.kurse_eur, daten.handelstage_pro_jahr)
    ergebnisse = simulieren(log_renditen(daten.kurse_eur).to_numpy(), e)
    analyse = Analyse(daten, k, e, ergebnisse, hinweise=list(daten.hinweise))

    if mit_kalibrierung:
        try:
            lang = kurse_laden(ticker, jahre=max(KALIBRIERUNG_JAHRE, jahre))
            fenster = jahre * daten.handelstage_pro_jahr  # dieselbe Historienlänge wie im echten Einsatz
            min_historie = min(fenster, 500)
            if len(lang.kurse_eur) - min_historie < MIN_TESTS * e.tage:
                analyse.hinweise.append(
                    f"Kalibrierungs-Test übersprungen: Die Historie ist zu kurz für mindestens "
                    f"{MIN_TESTS} unabhängige Tests mit {e.tage} Tagen Haltedauer.")
            else:
                analyse.kalibrierung = kalibrieren(
                    lang.kurse_eur, horizont=e.tage, fenster_tage=fenster, blocklaenge=e.blocklaenge,
                    ohne_drift=e.ohne_drift, pfade=KALIBRIERUNG_PFADE, min_historie=min_historie,
                    seed=None if e.seed is None else e.seed + 1)
        except DatenFehler as fehler:
            analyse.hinweise.append(f"Kalibrierungs-Test nicht möglich: {fehler}")
    return analyse
