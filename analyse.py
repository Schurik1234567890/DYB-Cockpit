"""Kommandozeilen-Programm für die Gewinn/Verlust-Simulation.

Beispiele:
    python analyse.py --ticker SAP.DE --betrag 1000 --tage 20 --stop 8 --ziel 15
    python analyse.py --ticker SAP.DE AAPL BTC-USD --tage 60     (Vergleichsmodus)

Hinweis: Statistische Simulation auf Basis vergangener Daten –
keine Kursvorhersage und keine Anlageberatung.
"""

from __future__ import annotations

import argparse
import sys

from risikosim import format as fmt
from risikosim.ablauf import analysieren
from risikosim.bericht import HINWEIS, bericht_html, bericht_speichern, im_browser_oeffnen
from risikosim.daten import DatenFehler
from risikosim.simulation import Einstellungen


def argumente_lesen(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Realistische Gewinn- und Verlust-Szenarien für Aktien, ETFs und Krypto.",
    )
    p.add_argument("--ticker", required=True, nargs="+",
                   help="ein oder mehrere Ticker, z. B. SAP.DE oder SAP.DE AAPL BTC-USD (Vergleich)")
    p.add_argument("--betrag", type=float, default=1000.0, help="investierter Betrag in Euro (Standard: 1000)")
    p.add_argument("--tage", type=int, default=20, help="Haltedauer in Handelstagen (Standard: 20)")
    p.add_argument("--stop", type=float, default=None, help="Stop-Loss in Prozent, z. B. 8 für -8 %%")
    p.add_argument("--ziel", type=float, default=None, help="Take-Profit in Prozent, z. B. 15 für +15 %%")
    p.add_argument("--gebuehr", type=float, default=1.0, help="Ordergebühr pro Kauf/Verkauf in Euro (Standard: 1)")
    p.add_argument("--jahre", type=int, default=5, help="Datenzeitraum der Historie in Jahren (Standard: 5)")
    p.add_argument("--pfade", type=int, default=10_000, help="Anzahl simulierter Pfade (Standard/Minimum: 10000)")
    p.add_argument("--block", type=int, default=10, help="Blocklänge für das Bootstrapping in Tagen (Standard: 10)")
    p.add_argument("--seed", type=int, default=None, help="fester Zufalls-Startwert für reproduzierbare Ergebnisse")
    p.add_argument("--ohne-drift", action="store_true",
                   help="erwartete Rendite auf 0 setzen (vorsichtig: vergangener Trend wird nicht fortgeschrieben)")
    p.add_argument("--ohne-kalibrierung", action="store_true", help="Kalibrierungs-Test überspringen (schneller)")
    p.add_argument("--kein-bericht", action="store_true", help="keinen HTML-Bericht erzeugen")
    p.add_argument("--kein-browser", action="store_true", help="Bericht erzeugen, aber nicht automatisch öffnen")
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
    if args.gebuehr * 2 >= args.betrag:
        p.error("Die Gebühren (Kauf + Verkauf) wären so hoch wie der Betrag selbst.")
    if args.pfade < 10_000:
        p.error("--pfade muss mindestens 10000 sein, sonst sind die Ränder der Verteilung zu ungenau.")
    if args.block < 1:
        p.error("--block muss mindestens 1 sein.")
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


def simulation_ausgeben(args, ergebnisse) -> None:
    gbm, boot = ergebnisse["GBM"], ergebnisse["Bootstrap"]
    grenzen = []
    if args.stop:
        grenzen.append(f"Stop-Loss -{fmt.zahl(args.stop, 1)} %")
    if args.ziel:
        grenzen.append(f"Take-Profit +{fmt.zahl(args.ziel, 1)} %")
    print(f"\nSIMULATION: {fmt.euro(args.betrag)} für {args.tage} Handelstage, "
          f"{fmt.zahl(args.pfade, 0)} Pfade")
    print(f"  Gebühr {fmt.euro(args.gebuehr)} je Kauf/Verkauf"
          + (f", {', '.join(grenzen)}" if grenzen else ", ohne Stop-Loss/Take-Profit")
          + (", OHNE Drift (Trend = 0)" if args.ohne_drift else ", Drift aus der Historie")
          + (f", Seed {args.seed}" if args.seed is not None else ""))

    breite = 26
    def zeile(name, a, b):
        print(f"  {name:<34}{a:>{breite}}{b:>{breite}}")

    print()
    zeile("", "GBM (Normalverteilung)", "Bootstrap (historisch)")
    zeile("", "-" * 22, "-" * 22)
    for p in (5, 25, 50, 75, 95):
        def wert(a):
            return f"{fmt.euro(a.perzentile_euro[p], True)} ({fmt.prozent(a.perzentile_prozent[p], vorzeichen=True)})"
        name = f"{p}-%-Perzentil" + (" (Median)" if p == 50 else "")
        zeile(name, wert(gbm), wert(boot))
    zeile("", "", "")
    zeile("Wahrscheinlichkeit Verlust", fmt.prozent(gbm.p_verlust), fmt.prozent(boot.p_verlust))
    zeile("  … mehr als 10 % Verlust", fmt.prozent(gbm.p_verlust_ueber_10), fmt.prozent(boot.p_verlust_ueber_10))
    zeile("  … mehr als 10 % Gewinn", fmt.prozent(gbm.p_gewinn_ueber_10), fmt.prozent(boot.p_gewinn_ueber_10))
    if args.stop:
        zeile("Stop-Loss zuerst erreicht", fmt.prozent(gbm.p_stop_zuerst), fmt.prozent(boot.p_stop_zuerst))
    if args.ziel:
        zeile("Take-Profit zuerst erreicht", fmt.prozent(gbm.p_ziel_zuerst), fmt.prozent(boot.p_ziel_zuerst))
    if args.stop or args.ziel:
        zeile("Ø Haltedauer (Tage)", fmt.zahl(gbm.mittlere_haltedauer, 1), fmt.zahl(boot.mittlere_haltedauer, 1))
    zeile("Value at Risk (95 %)", fmt.euro(gbm.var95), fmt.euro(boot.var95))
    zeile("Expected Shortfall (95 %)", fmt.euro(gbm.es95), fmt.euro(boot.es95))
    zeile("Mittelwert", fmt.euro(gbm.mittelwert, True), fmt.euro(boot.mittelwert, True))
    print("\n  VaR 95 %: In 95 von 100 Fällen ist der Verlust nicht größer als dieser Betrag.")
    print("  Expected Shortfall 95 %: durchschnittlicher Verlust in den schlechtesten 5 von 100 Fällen.")
    print()


def kalibrierung_ausgeben(analyse) -> None:
    kal = analyse.kalibrierung
    if kal is None:
        return
    t = kal.tabelle
    print(f"MODELL-ÜBERPRÜFUNG: {len(t)} Backtests {fmt.datum(t.index[0])} – {fmt.datum(t.index[-1])}, "
          f"Haltedauer {kal.horizont} Tage, nur mit damals bekannten Daten")
    for name, q in kal.quoten.items():
        print(f"  {name:<10} {fmt.prozent(q.quote):>7} in der 90-%-Spanne "
              f"(Unsicherheit {fmt.prozent(q.ki_unten, 0)}–{fmt.prozent(q.ki_oben, 0)}), "
              f"schlechter als 5-%-Perzentil: {fmt.prozent(q.darunter / q.n)} (Ziel 5 %)")
        print(f"             → {q.urteil}")
    print()


def vergleich_ausgeben(analysen) -> None:
    print("VERGLEICH (Bootstrap-Methode)")
    print(f"  {'':<26}" + "".join(f"{a.daten.ticker:>16}" for a in analysen))
    zeilen = [
        ("Volatilität p. a.", lambda a: fmt.prozent(a.kennzahlen.vola_jahr)),
        ("5-%-Perzentil", lambda a: fmt.euro(a.ergebnisse["Bootstrap"].perzentile_euro[5], True)),
        ("Median", lambda a: fmt.euro(a.ergebnisse["Bootstrap"].perzentile_euro[50], True)),
        ("95-%-Perzentil", lambda a: fmt.euro(a.ergebnisse["Bootstrap"].perzentile_euro[95], True)),
        ("Verlust-Wahrscheinlichkeit", lambda a: fmt.prozent(a.ergebnisse["Bootstrap"].p_verlust)),
        ("Expected Shortfall 95 %", lambda a: fmt.euro(a.ergebnisse["Bootstrap"].es95)),
        ("Kalibrierung", lambda a: fmt.prozent(a.kalibrierung.quoten["Bootstrap"].quote) if a.kalibrierung else "–"),
    ]
    for name, f in zeilen:
        print(f"  {name:<26}" + "".join(f"{f(a):>16}" for a in analysen))
    print()


def main(argv: list[str] | None = None) -> int:
    args = argumente_lesen(argv)
    e = Einstellungen(betrag=args.betrag, tage=args.tage, stop=args.stop, ziel=args.ziel,
                      gebuehr=args.gebuehr, pfade=args.pfade, blocklaenge=args.block,
                      seed=args.seed, ohne_drift=args.ohne_drift)
    analysen = []
    for ticker in args.ticker:
        try:
            a = analysieren(ticker, e, jahre=args.jahre, mit_kalibrierung=not args.ohne_kalibrierung)
        except DatenFehler as fehler:
            print(f"Fehler bei {ticker}: {fehler}", file=sys.stderr)
            continue
        analysen.append(a)
        kennzahlen_ausgeben(a.daten, a.kennzahlen)
        for hinweis in a.hinweise[len(a.daten.hinweise):]:
            print(f"  Hinweis: {hinweis}")
        simulation_ausgeben(args, a.ergebnisse)
        kalibrierung_ausgeben(a)

    if not analysen:
        return 1
    if len(analysen) > 1:
        vergleich_ausgeben(analysen)
    if not args.kein_bericht:
        pfad = bericht_speichern(bericht_html(analysen), analysen)
        print(f"Bericht gespeichert: {pfad}")
        if not args.kein_browser:
            im_browser_oeffnen(pfad)
    print(f"\n{HINWEIS}")
    return 0 if len(analysen) == len(args.ticker) else 1


if __name__ == "__main__":
    sys.exit(main())
