"""Yahoo Finance: Kurse (Chart-API direkt, Fallback yfinance), Metadaten, Fundamentaldaten, ETF-Daten, Suche."""
from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from .. import config, db, http
from ..http import SourceError

SRC = "Yahoo Finance"
CHART = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
SEARCH = "https://query2.finance.yahoo.com/v1/finance/search"
RECO = "https://query2.finance.yahoo.com/v6/finance/recommendationsbysymbol/{sym}"
SUBUNITS = {"GBp": ("GBP", 100.0), "GBX": ("GBP", 100.0), "ZAc": ("ZAR", 100.0), "ZAC": ("ZAR", 100.0),
            "ILA": ("ILS", 100.0), "KWF": ("KWD", 1000.0)}


def normalize_currency(cur: str | None) -> tuple[str, float]:
    if not cur:
        return "", 1.0
    if cur in SUBUNITS:
        return SUBUNITS[cur]
    return cur.upper(), 1.0


def quote_meta(symbol: str) -> dict:
    """Leichter Existenz-/Metadatencheck. Wirft SourceError bei unbekanntem Symbol."""
    js = http.request(SRC + " (Chart)", CHART.format(sym=symbol), params={"range": "5d", "interval": "1d"})
    res = (js.get("chart") or {}).get("result")
    if not res:
        err = (js.get("chart") or {}).get("error") or {}
        raise SourceError(f"{symbol}: {err.get('description', 'keine Daten')}")
    m = res[0]["meta"]
    return {k: m.get(k) for k in ["symbol", "currency", "exchangeName", "fullExchangeName", "instrumentType", "longName",
                                  "shortName", "firstTradeDate", "regularMarketPrice", "regularMarketTime",
                                  "exchangeTimezoneName", "gmtoffset", "priceHint"]}


def _chart_history(symbol: str, interval: str = "1d") -> pd.DataFrame:
    js = http.request(SRC + " (Chart)", CHART.format(sym=symbol),
                      params={"period1": -2208988800, "period2": int(time.time()) + 86400, "interval": interval,
                              "events": "div,splits", "includeAdjustedClose": "true"},
                      timeout=45)
    res = (js.get("chart") or {}).get("result")
    if not res:
        err = (js.get("chart") or {}).get("error") or {}
        raise SourceError(f"{symbol}: {err.get('description', 'keine Daten')}")
    r = res[0]
    ts = r.get("timestamp") or []
    if not ts:
        raise SourceError(f"{symbol}: keine Kurszeitpunkte")
    q = r["indicators"]["quote"][0]
    adj = (r["indicators"].get("adjclose") or [{}])[0].get("adjclose")
    off = int(r["meta"].get("gmtoffset") or 0)
    idx = pd.to_datetime(np.array(ts, dtype="int64") + off, unit="s").normalize()
    df = pd.DataFrame({"Open": q.get("open"), "High": q.get("high"), "Low": q.get("low"), "Close": q.get("close"),
                       "AdjClose": adj if adj is not None else q.get("close"), "Volume": q.get("volume")}, index=idx)
    ev = r.get("events") or {}
    df["Dividends"] = 0.0
    df["Splits"] = 0.0
    for d in (ev.get("dividends") or {}).values():
        dt = (pd.to_datetime(d["date"] + off, unit="s")).normalize()
        if dt in df.index:
            df.loc[dt, "Dividends"] += float(d["amount"])
    for sp in (ev.get("splits") or {}).values():
        dt = (pd.to_datetime(sp["date"] + off, unit="s")).normalize()
        if dt in df.index and sp.get("denominator"):
            df.loc[dt, "Splits"] = float(sp["numerator"]) / float(sp["denominator"])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Close"])
    meta = {k: r["meta"].get(k) for k in ["currency", "exchangeName", "fullExchangeName", "instrumentType", "longName",
                                          "shortName", "firstTradeDate", "regularMarketPrice", "symbol"]}
    df.attrs["meta"] = meta
    return df


def _yf_history(symbol: str) -> pd.DataFrame:
    import yfinance as yf
    t0 = time.time()
    try:
        t = yf.Ticker(symbol)
        h = t.history(period="max", interval="1d", auto_adjust=False, actions=True)
        if h is None or h.empty:
            raise SourceError(f"{symbol}: yfinance ohne Daten")
        h.index = pd.to_datetime(h.index).tz_localize(None).normalize()
        out = pd.DataFrame({"Open": h["Open"], "High": h["High"], "Low": h["Low"], "Close": h["Close"],
                            "AdjClose": h.get("Adj Close", h["Close"]), "Volume": h["Volume"],
                            "Dividends": h.get("Dividends", 0.0), "Splits": h.get("Stock Splits", 0.0)})
        cur = None
        try:
            cur = t.fast_info.get("currency")
        except Exception:
            pass
        out.attrs["meta"] = {"currency": cur}
        db.log_source("yfinance (Fallback)", f"history {symbol}", True, (time.time() - t0) * 1000, "OK")
        return out
    except Exception as e:
        db.log_source("yfinance (Fallback)", f"history {symbol}", False, (time.time() - t0) * 1000, str(e)[:200])
        raise SourceError(f"yfinance: {e}")


def history(symbol: str, force: bool = False):
    """Tägliche Historie (max). Rückgabe: (DataFrame mit attrs['meta'], cache-meta)."""
    def fetch():
        try:
            df = _chart_history(symbol)
        except SourceError:
            df = _yf_history(symbol)
        return df

    key = f"yahoo:hist:{symbol}"
    ttl = config.SETTINGS["ttl_hours"]["prices"]
    # Meta (Währung etc.) separat cachen, da DataFrame-attrs nicht serialisiert werden
    df, meta = db.cached_call(key, ttl, fetch, kind="df", source=SRC, force=force)
    m = db.cache_get(key + ":meta", None)
    if not meta["from_cache"]:
        db.cache_put(key + ":meta", df.attrs.get("meta", {}), "json", SRC)
        meta["chart_meta"] = df.attrs.get("meta", {})
    else:
        meta["chart_meta"] = m[0] if m else {}
    return df, meta


def info(symbol: str, force: bool = False):
    def fetch():
        import yfinance as yf
        t0 = time.time()
        try:
            d = yf.Ticker(symbol).info
            db.log_source(SRC + " (Info)", f"info {symbol}", bool(d), (time.time() - t0) * 1000, "OK" if d else "leer")
        except Exception as e:
            db.log_source(SRC + " (Info)", f"info {symbol}", False, (time.time() - t0) * 1000, str(e)[:200])
            raise
        if not d or len(d) < 5:
            raise SourceError(f"{symbol}: keine Info-Daten")
        return {k: (None if isinstance(v, float) and (np.isnan(v) or np.isinf(v)) else v) for k, v in d.items()}
    return db.cached_call(f"yahoo:info:{symbol}", config.SETTINGS["ttl_hours"]["info"], fetch, "json", SRC + " (Info)", force)


def statements(symbol: str, force: bool = False):
    """Jahres- und Quartalsabschlüsse. Index = Periodenende, Spalten = Posten."""
    def fetch():
        import yfinance as yf
        t0 = time.time()
        t = yf.Ticker(symbol)
        out: dict[str, pd.DataFrame] = {}
        for name, attr in [("income", "income_stmt"), ("balance", "balance_sheet"), ("cashflow", "cashflow"),
                           ("income_q", "quarterly_income_stmt"), ("balance_q", "quarterly_balance_sheet"),
                           ("cashflow_q", "quarterly_cashflow")]:
            try:
                d = getattr(t, attr)
                if d is not None and not d.empty:
                    d = d.T.copy()
                    d.index = pd.to_datetime(d.index)
                    out[name] = d.sort_index()
            except Exception:
                continue
        ok = "income" in out
        db.log_source(SRC + " (Abschlüsse)", f"statements {symbol}", ok, (time.time() - t0) * 1000, "OK" if ok else "leer")
        if not ok:
            raise SourceError(f"{symbol}: keine Abschlussdaten bei Yahoo")
        return out
    return db.cached_call(f"yahoo:stmt:{symbol}", config.SETTINGS["ttl_hours"]["fundamentals"], fetch, "dfdict",
                          SRC + " (Abschlüsse)", force)


def funds_data(symbol: str, force: bool = False):
    def fetch():
        import yfinance as yf
        t0 = time.time()
        fd = yf.Ticker(symbol).funds_data
        out: dict[str, Any] = {}
        try:
            th = fd.top_holdings
            if th is not None and not th.empty:
                out["top_holdings"] = [{"symbol": str(i), "name": r.get("Name"), "weight": float(r.get("Holding Percent"))}
                                       for i, r in th.iterrows() if pd.notna(r.get("Holding Percent"))]
        except Exception:
            pass
        for attr in ["sector_weightings", "asset_classes", "equity_holdings", "bond_holdings", "bond_ratings", "fund_overview"]:
            try:
                v = getattr(fd, attr)
                if v:
                    out[attr] = {k: (float(x) if isinstance(x, (int, float, np.floating)) and pd.notna(x) else x)
                                 for k, x in dict(v).items()}
            except Exception:
                continue
        try:
            fo = fd.fund_operations
            if fo is not None and not fo.empty:
                out["fund_operations"] = {str(i): {str(c): (None if pd.isna(v) else float(v)) for c, v in r.items()}
                                          for i, r in fo.iterrows()}
        except Exception:
            pass
        try:
            out["description"] = fd.description
        except Exception:
            pass
        ok = bool(out.get("top_holdings") or out.get("sector_weightings") or out.get("asset_classes"))
        db.log_source(SRC + " (Fonds)", f"funds_data {symbol}", ok, (time.time() - t0) * 1000, "OK" if ok else "leer")
        if not ok:
            raise SourceError(f"{symbol}: Yahoo liefert keine Fondsdaten")
        return out
    return db.cached_call(f"yahoo:funds:{symbol}", config.SETTINGS["ttl_hours"]["fundamentals"], fetch, "json",
                          SRC + " (Fonds)", force)


def analyst(symbol: str, force: bool = False):
    """Konsens-Schätzungen von Yahoo (Quelle ausgewiesen; keine eigenen Schätzungen)."""
    def fetch():
        import yfinance as yf
        t = yf.Ticker(symbol)
        out: dict[str, Any] = {}
        for name, attr in [("earnings_estimate", "earnings_estimate"), ("revenue_estimate", "revenue_estimate"),
                           ("growth_estimates", "growth_estimates")]:
            try:
                d = getattr(t, attr)
                if d is not None and not d.empty:
                    out[name] = json_safe_df(d)
            except Exception:
                continue
        try:
            pt = t.analyst_price_targets
            if pt:
                out["price_targets"] = {k: (None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v))
                                        for k, v in pt.items()}
        except Exception:
            pass
        if not out:
            raise SourceError("keine Analystendaten")
        return out
    return db.cached_call(f"yahoo:analyst:{symbol}", config.SETTINGS["ttl_hours"]["fundamentals"], fetch, "json",
                          SRC + " (Konsens)", force)


def json_safe_df(d: pd.DataFrame) -> dict:
    return {str(i): {str(c): (None if pd.isna(v) else (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else str(v)))
                     for c, v in r.items()} for i, r in d.iterrows()}


def news(symbol: str, force: bool = False):
    def fetch():
        import yfinance as yf
        items = yf.Ticker(symbol).news or []
        out = []
        for it in items:
            c = it.get("content") or it
            url = ((c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url")
                   or it.get("link") or "")
            out.append({"title": c.get("title") or it.get("title"), "publisher": (c.get("provider") or {}).get("displayName")
                        or it.get("publisher"), "date": c.get("pubDate") or it.get("providerPublishTime"), "url": url,
                        "summary": c.get("summary") or ""})
        if not out:
            raise SourceError("keine Nachrichten")
        return out
    return db.cached_call(f"yahoo:news:{symbol}", 2, fetch, "json", SRC + " (News)", force)


def search(query: str, n: int = 15):
    def fetch():
        js = http.request(SRC + " (Suche)", SEARCH, params={"q": query, "quotesCount": n, "newsCount": 0, "listsCount": 0,
                                                            "enableFuzzyQuery": "true"})
        q = js.get("quotes") or []
        if not q:
            raise SourceError("keine Treffer")
        return q
    return db.cached_call(f"yahoo:search:{query.lower()}", config.SETTINGS["ttl_hours"]["search"], fetch, "json",
                          SRC + " (Suche)")


def peers(symbol: str):
    def fetch():
        js = http.request(SRC + " (Peers)", RECO.format(sym=symbol))
        res = (js.get("finance") or {}).get("result") or []
        syms = [x["symbol"] for x in (res[0].get("recommendedSymbols") if res else []) or []]
        if not syms:
            raise SourceError("keine Vergleichswerte")
        return syms
    return db.cached_call(f"yahoo:peers:{symbol}", config.SETTINGS["ttl_hours"]["peers"], fetch, "json", SRC + " (Peers)")
