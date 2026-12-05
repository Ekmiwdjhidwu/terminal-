"""Optionale Anbieter mit persönlichem (kostenlosem) API-Schlüssel – dienen als zweite Quelle für Kurs-Abgleiche.
STATUS: Code vorhanden, aber ohne Schlüssel in dieser Umgebung NICHT live getestet. Fehlt ein Schlüssel, passiert nichts."""
from __future__ import annotations

import pandas as pd

from .. import config, http
from ..http import SourceError


def last_close_twelvedata(symbol: str) -> tuple[float, str]:
    key = config.get_key("twelvedata")
    if not key:
        raise SourceError("Kein Twelve-Data-Schlüssel hinterlegt")
    js = http.request("Twelve Data", "https://api.twelvedata.com/time_series",
                      params={"symbol": symbol, "interval": "1day", "outputsize": 5, "apikey": key})
    if js.get("status") == "error" or "values" not in js:
        raise SourceError(js.get("message", "Twelve Data: Fehler"))
    v = js["values"][0]
    return float(v["close"]), v["datetime"]


def last_close_tiingo(symbol: str) -> tuple[float, str]:
    key = config.get_key("tiingo")
    if not key:
        raise SourceError("Kein Tiingo-Schlüssel hinterlegt")
    js = http.request("Tiingo", f"https://api.tiingo.com/tiingo/daily/{symbol}/prices", params={"token": key})
    if not js:
        raise SourceError("Tiingo: keine Daten")
    return float(js[-1]["close"]), str(js[-1]["date"])[:10]


def last_close_alphavantage(symbol: str) -> tuple[float, str]:
    key = config.get_key("alphavantage")
    if not key:
        raise SourceError("Kein Alpha-Vantage-Schlüssel hinterlegt")
    js = http.request("Alpha Vantage", "https://www.alphavantage.co/query",
                      params={"function": "GLOBAL_QUOTE", "symbol": symbol, "apikey": key})
    q = js.get("Global Quote") or {}
    if not q.get("05. price"):
        raise SourceError(js.get("Note") or js.get("Information") or "Alpha Vantage: keine Daten")
    return float(q["05. price"]), q.get("07. latest trading day", "")


PROVIDERS = {"Twelve Data": ("twelvedata", last_close_twelvedata), "Tiingo": ("tiingo", last_close_tiingo),
             "Alpha Vantage": ("alphavantage", last_close_alphavantage)}


def cross_check(symbol_yahoo: str, yahoo_last: float, yahoo_date: str) -> list[dict]:
    """Vergleicht den letzten Yahoo-Schlusskurs mit allen konfigurierten Zweitquellen; dokumentiert Abweichungen."""
    out = []
    for name, (key, fn) in PROVIDERS.items():
        if not config.get_key(key):
            continue
        sym = symbol_yahoo.split(".")[0] if name != "Twelve Data" else symbol_yahoo
        try:
            px, d = fn(sym)
            out.append({"Quelle": name, "Symbol": sym, "Kurs": px, "Datum": d, "Yahoo": yahoo_last, "Yahoo-Datum": yahoo_date,
                        "Abweichung %": (px / yahoo_last - 1) * 100 if yahoo_last else None, "Status": "OK"})
        except Exception as e:
            out.append({"Quelle": name, "Symbol": sym, "Status": f"Fehler: {e}"})
    return out
