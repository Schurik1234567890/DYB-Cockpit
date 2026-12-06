"""Kommandozeilen-Programm für die Gewinn/Verlust-Simulation.

Beispiel:
    python analyse.py --ticker SAP.DE --betrag 1000 --tage 20 --stop 8 --ziel 15

Hinweis: Statistische Simulation auf Basis vergangener Daten –
keine Kursvorhersage und keine Anlageberatung.
"""

from __future__ import annotations

import argparse
import sys

from risikosim import format as fmt
from risikosim.daten import DatenFehler, kurse_laden
from risikosim.kennzahlen import berechne_kennzahlen


def argumente_lesen(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Realistische Gewinn- und Verlust-Szenarien für Aktien, ETFs und Krypto.",
    )
    p.add_argument("--ticker", required=True, help="z. B. SAP.DE, AAPL, BTC-USD")
    p.add_argument("--betrag", type=float, default=1000.0, help="investierter Betrag in Euro (Standard: 1000)")
    p.add_argument("--tage", type=int, default=20, help="Haltedauer in Handelstagen (Standard: 20)")
    p.add_argument("--stop", type=float, default=None, help="Stop-Loss in Prozent, z. B. 8 für -8 %%")
    p.add_argument("--ziel", type=float, default=None, help="Take-Profit in Prozent, z. B. 15 für +15 %%")
    p.add_argument("--gebuehr", type=float, default=1.0, help="Ordergebühr pro Kauf/Verkauf in Euro (Standard: 1)")
    p.add_argument("--jahre", type=int, default=5, help="Datenzeitraum der Historie in Jahren (Standard: 5)")
    args = p.parse_args(argv)

    # Eingaben auf Plausibilität prüfen – lieber jetzt eine klare Meldung als später falsche Zahlen.
    if args.betrag <= 0:
        p.error("--betrag muss größer als 0 sein.")
    if args.tage < 1:
        p.error("--tage muss mindestens 1 sein.")
    if args.stop is not None and not 0 < args.stop < 100:
        p.error("--stop muss zwischen 0 und 100 liegen (z. B. 8).")
    if args.ziel is not None and args.ziel <= 0:
        p.error("--ziel muss größer als 0 sein (z. B. 15).")
    if args.gebuehr < 0:
        p.error("--gebuehr darf nicht negativ sein.")
    return args


def kennzahlen_ausgeben(daten, k) -> None:
    print(f"\n{daten.name} ({daten.ticker}) – Art: {daten.art}, Originalwährung: {daten.originalwaehrung}")
    print(f"Historie: {fmt.datum(k.start)} bis {fmt.datum(k.ende)} ({k.anzahl_tage} Kurstage)")
    for hinweis in daten.hinweise:
        print(f"  Hinweis: {hinweis}")
    print("\nKENNZAHLEN (alle Werte in Euro gerechnet)")
    zeilen = [
        ("Letzter Kurs", fmt.euro(k.letzter_kurs)),
        ("Volatilität (annualisiert)", fmt.prozent(k.vola_jahr)),
        ("Drift (Log, annualisiert)", fmt.prozent(k.drift_jahr, vorzeichen=True)),
        ("Ø Rendite pro Jahr (historisch)", fmt.prozent(k.rendite_jahr_historisch, vorzeichen=True)),
        ("Schiefe der Tagesrenditen", fmt.zahl(k.schiefe)),
        ("Überschuss-Kurtosis", fmt.zahl(k.kurtosis)),
        ("Max. Drawdown", f"{fmt.prozent(k.max_drawdown)} "
                          f"({fmt.datum(k.drawdown_hoch)} → {fmt.datum(k.drawdown_tief)})"),
        ("Schlechtester Tag", fmt.prozent(k.schlechtester_tag, vorzeichen=True)),
        ("Bester Tag", fmt.prozent(k.bester_tag, vorzeichen=True)),
    ]
    for name, wert in zeilen:
        print(f"  {name:<34}{wert}")


def main(argv: list[str] | None = None) -> int:
    args = argumente_lesen(argv)
    try:
        daten = kurse_laden(args.ticker, jahre=args.jahre)
    except DatenFehler as fehler:
        print(f"Fehler: {fehler}", file=sys.stderr)
        return 1

    k = berechne_kennzahlen(daten.kurse_eur, daten.handelstage_pro_jahr)
    kennzahlen_ausgeben(daten, k)
    print("\n(Die Monte-Carlo-Simulation folgt in Schritt 2.)")
    print("Statistische Auswertung vergangener Daten – keine Kursvorhersage, keine Anlageberatung.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
