"""Zentraler Daten-Service: Wertpapier laden, Währung normalisieren, in CHF umrechnen, Datenqualität bewerten."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config, db, fx
from .http import SourceError
from .models import Instrument, PriceData
from .sources import yahoo


def load_prices(symbol: str, force: bool = False) -> PriceData:
    df, meta = yahoo.history(symbol, force=force)
    cm = meta.get("chart_meta") or df.attrs.get("meta") or {}
    cur, div = yahoo.normalize_currency(cm.get("currency"))
    df = df.copy()
    if div != 1.0:
        for c in ["Open", "High", "Low", "Close", "AdjClose", "Dividends"]:
            df[c] = df[c] / div
    pd_ = PriceData(symbol=symbol, df=df, currency=cur, raw_currency=cm.get("currency") or "", divisor=div,
                    fetched_at=meta.get("fetched_at"), from_cache=meta.get("from_cache", False), stale=meta.get("stale", False),
                    error=meta.get("error"), meta=cm)
    pd_.quality = assess_quality(pd_)
    return pd_


def assess_quality(p: PriceData) -> dict:
    """Prüft Vollständigkeit/Plausibilität der Historie und gibt eine offene Bewertung zurück."""
    df = p.df
    issues: list[str] = []
    n = len(df)
    if n == 0:
        return {"status": "keine Daten", "issues": ["Keine Kursdaten"], "n": 0}
    first, last = df.index[0], df.index[-1]
    years = (last - first).days / 365.25
    exp_obs = int(years * 252)
    cover = n / max(exp_obs, 1)
    gaps = df.index.to_series().diff().dt.days.dropna()
    max_gap = int(gaps.max()) if len(gaps) else 0
    big_gaps = int((gaps > 10).sum())
    age_days = (pd.Timestamp.today().normalize() - last).days
    ret = df["AdjClose"].pct_change().dropna()
    outl = int((ret.abs() > 0.4).sum())
    split_days = df.index[df["Splits"] > 0]
    unexpl = [d for d in ret.index[ret.abs() > 0.4] if not any(abs((d - s).days) <= 3 for s in split_days)]
    ft = p.meta.get("firstTradeDate")
    inception = pd.to_datetime(ft, unit="s").normalize() if ft else None
    if inception is not None and (first - inception).days > 30:
        issues.append(f"Historie beginnt {(first - inception).days} Tage nach erstem Handelstag ({inception.date()}) – Anfang fehlt.")
    if cover < 0.9:
        issues.append(f"Nur {cover:.0%} der erwarteten Handelstage vorhanden (Lücken).")
    if big_gaps:
        issues.append(f"{big_gaps} Lücken > 10 Kalendertage (grösste: {max_gap} Tage).")
    if age_days > 7:
        issues.append(f"Letzter Kurs ist {age_days} Tage alt ({last.date()}) – evtl. delistet/ausgesetzt.")
    if unexpl:
        issues.append(f"{len(unexpl)} Tagesbewegungen > 40 % ohne erkennbaren Split – möglicher Datenfehler.")
    if (df["Close"] <= 0).any():
        issues.append("Nicht-positive Kurse vorhanden.")
    if p.stale:
        issues.append("Daten stammen aus veraltetem Cache (Live-Abruf fehlgeschlagen).")
    if years < 1:
        issues.append("Weniger als 1 Jahr Historie – Kennzahlen kaum belastbar.")
    status = "vollständig" if not issues else ("eingeschränkt" if len(issues) <= 2 else "lückenhaft")
    return {"status": status, "issues": issues, "n": n, "first": first, "last": last, "years": years, "coverage": cover,
            "max_gap_days": max_gap, "age_days": age_days, "n_dividends": int((df["Dividends"] > 0).sum()),
            "n_splits": int((df["Splits"] > 0).sum()), "inception": inception}


@dataclass
class Series:
    """Eine Kurs-/Renditereihe in einer definierten Währung mit Herkunftsangaben."""
    symbol: str
    currency: str                 # Währung der Werte
    total: pd.Series              # Gesamtrendite-Index (AdjClose)
    price: pd.Series              # Kursreihe (Close, nur split-bereinigt)
    local_currency: str
    fx_info: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    prices: PriceData | None = None


def get_series(symbol: str, to_ccy: str | None = None, force: bool = False) -> Series:
    """Liefert Reihe in Handelswährung (to_ccy=None) oder in Zielwährung (z. B. CHF). Umrechnung IMMER dokumentiert."""
    p = load_prices(symbol, force)
    local = p.currency
    tot, px = p.df["AdjClose"].dropna(), p.df["Close"].dropna()
    notes: list[str] = []
    if p.divisor != 1.0:
        notes.append(f"Notierung in Subeinheit ({p.raw_currency}) wurde durch {p.divisor:g} in {local} umgerechnet.")
    if not to_ccy or not local or to_ccy.upper() == local:
        return Series(symbol, local, tot, px, local, notes=notes, prices=p)
    s, fxm = fx.fx_series(local, to_ccy)
    tot_c, px_c = fx.convert_series(tot, s), fx.convert_series(px, s)
    fxm = dict(fxm)
    fxm["cross"] = fx.crosscheck(local, to_ccy, s)
    if len(tot_c) and tot_c.index[0] > tot.index[0] + pd.Timedelta(days=10):
        notes.append(f"Umrechnung {local}→{to_ccy}: Wechselkursdaten ab {s.index[0].date()}; frühere Kurse "
                     f"({tot.index[0].date()} bis {tot_c.index[0].date()}) sind in {to_ccy} nicht darstellbar.")
    notes.append(f"Umrechnung {local}→{to_ccy} täglich zum Wechselkurs von {fxm['source']} ({fxm['route']}).")
    return Series(symbol, to_ccy.upper(), tot_c, px_c, local, fxm, notes, p)


def fx_history(local: str, to_ccy: str) -> pd.Series | None:
    if not local or local == to_ccy:
        return None
    try:
        s, _ = fx.fx_series(local, to_ccy)
        return s
    except Exception:
        return None
