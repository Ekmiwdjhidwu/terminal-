"""Stooq: kostenlose Kurshistorie. Seit 2025 verlangt der CSV-Endpunkt eine JavaScript-Prüfung.
Diese wird NICHT umgangen; der Client erkennt die Sperre und meldet die Quelle ehrlich als nicht nutzbar."""
from __future__ import annotations

import io

import pandas as pd

from .. import http
from ..http import SourceError

SRC = "Stooq"
SUFFIX = {"": ".us", ".DE": ".de", ".L": ".uk", ".T": ".jp", ".HK": ".hk", ".WA": ".pl", ".SW": ".ch"}


def to_stooq(symbol: str) -> str:
    for suf, s in SUFFIX.items():
        if suf and symbol.upper().endswith(suf):
            return symbol[: -len(suf)].lower() + s
    return symbol.lower().replace("-", ".") + ".us"


def history(symbol: str) -> pd.DataFrame:
    txt = http.request(SRC, "https://stooq.com/q/d/l/", params={"s": to_stooq(symbol), "i": "d"}, parse="text", retries=0)
    if "JavaScript" in txt[:800] or "<html" in txt[:200].lower():
        raise SourceError("Stooq verlangt eine Browser-/JavaScript-Prüfung – automatisierter Abruf nicht möglich (keine Umgehung)")
    if "Date" not in txt[:50]:
        raise SourceError("Stooq: keine Daten (" + txt[:60].strip() + ")")
    df = pd.read_csv(io.StringIO(txt), parse_dates=["Date"]).set_index("Date")
    return df
