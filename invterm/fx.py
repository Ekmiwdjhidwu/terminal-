"""Wechselkurse: Yahoo (Hauptquelle, ab ca. 2003), Abgleich mit EZB/Frankfurter, explizite Dokumentation."""
from __future__ import annotations

import pandas as pd

from . import db
from .sources import macro, yahoo
from .http import SourceError


def _pair(base: str, quote: str) -> tuple[pd.Series, dict]:
    """Kurs 'quote pro 1 base' (z. B. USD->CHF = CHF je USD)."""
    sym = f"{base}{quote}=X"
    df, meta = yahoo.history(sym)
    s = df["Close"].dropna()
    s = s[s > 0]
    return s.rename(sym), meta


def fx_series(base: str, quote: str) -> tuple[pd.Series, dict]:
    """Tägliche Wechselkursreihe base->quote. Direktes Paar, sonst Kreuzkurs über USD. meta dokumentiert den Weg."""
    base, quote = base.upper(), quote.upper()
    if base == quote:
        raise ValueError("gleiche Währung")
    try:
        s, meta = _pair(base, quote)
        return s, {"source": "Yahoo Finance", "pair": f"{base}/{quote}", "route": "direkt", "stale": meta.get("stale"),
                   "fetched_at": meta.get("fetched_at"), "start": s.index[0], "end": s.index[-1]}
    except SourceError:
        pass
    try:  # Kreuzkurs über USD
        a, ma = _pair(base, "USD") if base != "USD" else (None, {})
        b, mb = _pair(quote, "USD") if quote != "USD" else (None, {})
        if a is None:
            s = 1 / b
        elif b is None:
            s = a
        else:
            al = pd.concat([a, b], axis=1).dropna()
            s = al.iloc[:, 0] / al.iloc[:, 1]
        return s.rename(f"{base}{quote}"), {"source": "Yahoo Finance", "pair": f"{base}/{quote}", "route": "Kreuzkurs über USD",
                                            "stale": False, "fetched_at": ma.get("fetched_at") or mb.get("fetched_at"),
                                            "start": s.index[0], "end": s.index[-1]}
    except Exception as e:
        raise SourceError(f"Kein Wechselkurs {base}/{quote} verfügbar: {e}")


def crosscheck(base: str, quote: str, series: pd.Series) -> dict:
    """Vergleicht den letzten Yahoo-Kurs mit dem EZB-Referenzkurs (Frankfurter) und dokumentiert die Abweichung."""
    try:
        ref, _ = macro.frankfurter_latest(base, quote)
        last = float(series.iloc[-1])
        dev = (last / ref["rate"] - 1) * 100
        return {"Referenz": "EZB (Frankfurter)", "Referenzdatum": ref["date"], "Referenzkurs": ref["rate"],
                "Yahoo-Kurs": last, "Yahoo-Datum": str(series.index[-1].date()), "Abweichung %": dev,
                "Bewertung": "ok" if abs(dev) < 1.0 else "Abweichung > 1 % – Quellen unterscheiden sich (Zeitpunkt/Fixing)"}
    except Exception as e:
        return {"Referenz": "EZB (Frankfurter)", "Fehler": str(e)}


def convert_series(prices: pd.Series, fx: pd.Series) -> pd.Series:
    """Rechnet Preise in Fremdwährung via Tagesreihe um (Vorwärtsauffüllung nur für Handelslücken, max. 7 Tage).
    Vor Beginn der FX-Reihe entstehen KEINE Werte (nicht erfunden)."""
    fx_al = fx.reindex(fx.index.union(prices.index)).ffill(limit=7).reindex(prices.index)
    out = (prices * fx_al).dropna()
    return out.rename(prices.name)
