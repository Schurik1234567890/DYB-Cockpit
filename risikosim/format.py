"""Zahlen deutsch formatieren: 1.234,56 € und -12,3 %."""

from __future__ import annotations

import math


def _deutsch(text: str) -> str:
    # Python formatiert "1,234.56" – wir tauschen Komma und Punkt.
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def euro(wert: float, vorzeichen: bool = False) -> str:
    if wert is None or (isinstance(wert, float) and math.isnan(wert)):
        return "–"
    muster = "{:+,.2f}" if vorzeichen else "{:,.2f}"
    return _deutsch(muster.format(wert)) + " €"


def prozent(anteil: float, stellen: int = 1, vorzeichen: bool = False) -> str:
    """0.123 -> '12,3 %'"""
    if anteil is None or (isinstance(anteil, float) and math.isnan(anteil)):
        return "–"
    muster = "{:+,.%df}" % stellen if vorzeichen else "{:,.%df}" % stellen
    return _deutsch(muster.format(anteil * 100)) + " %"


def zahl(wert: float, stellen: int = 2) -> str:
    return _deutsch(("{:,.%df}" % stellen).format(wert))


def datum(ts) -> str:
    return ts.strftime("%d.%m.%Y")
