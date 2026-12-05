"""Service-Schicht: verbindet Datenquellen und Analytik; wird von UI und Reports gemeinsam genutzt."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config, data, db, fx, search
from .analytics import fundamentals as F
from .analytics import montecarlo as mc
from .analytics import returns as R
from .analytics import risk as RK
from .analytics import valuation as V
from .http import SourceError
from .models import Instrument
from .sources import keyed, macro, sec, yahoo

REPORT_CCY = lambda: config.SETTINGS["reporting_currency"]

BENCH_BY_COUNTRY = {"USA": ("^GSPC", "S&P 500 (Kursindex)"), "Schweiz": ("^SSMI", "SMI (Kursindex)"),
                    "Deutschland": ("^GDAXI", "DAX (Performance-Index)"), "Frankreich": ("^FCHI", "CAC 40"),
                    "Grossbritannien": ("^FTSE", "FTSE 100"), "Japan": ("^N225", "Nikkei 225"), "Hongkong": ("^HSI", "Hang Seng"),
                    "Südkorea": ("^KS11", "KOSPI"), "Niederlande": ("^AEX", "AEX"), "Dänemark": ("^OMXC25", "OMX Copenhagen 25")}
DEFAULT_BENCH = ("URTH", "iShares MSCI World ETF (Proxy für Weltmarkt)")


def bench_for(inst: Instrument) -> tuple[str, str]:
    return BENCH_BY_COUNTRY.get(inst.country, DEFAULT_BENCH)


def instrument_info(symbol: str) -> dict:
    try:
        d, meta = yahoo.info(symbol)
        d = dict(d)
        d["_meta"] = meta
        return d
    except Exception as e:
        return {"_error": str(e)}


def rf_rate(ccy: str) -> dict:
    v, src, d = macro.risk_free_rate(ccy)
    return {"rate": v, "source": src, "date": d, "ccy": ccy}


def long_rate(ccy: str) -> dict:
    v, src, d = macro.long_rate(ccy)
    return {"rate": v, "source": src, "date": d, "ccy": ccy}


def inflation_default(ccy: str) -> tuple[float, str]:
    try:
        rows, _ = macro.inflation_wb(ccy)
        last5 = [v for _, v in rows[-5:]]
        yr = rows[-1][0]
        return float(np.mean(last5)) / 100, f"Weltbank, Ø der letzten 5 Jahre bis {yr}"
    except Exception:
        return config.SETTINGS["inflation_default"], "Standardannahme (Weltbank nicht erreichbar)"


def asset_class_for_prior(inst: Instrument, info: dict) -> str:
    t = inst.type.upper()
    if t == "CRYPTOCURRENCY":
        return "CRYPTOCURRENCY"
    cat = (info.get("category") or "").lower()
    if t in ("ETF", "MUTUALFUND"):
        if any(k in cat for k in ("bond", "anleihe", "treasury", "fixed", "income")):
            return "BOND"
        if any(k in cat for k in ("commodit", "gold", "precious")):
            return "COMMODITY"
    if t == "FUTURE":
        return "COMMODITY"
    return t if t in config.SETTINGS["prior_return"] else "OTHER"


def prior_for(inst: Instrument, info: dict) -> float:
    return config.SETTINGS["prior_return"].get(asset_class_for_prior(inst, info), config.SETTINGS["prior_return"]["OTHER"])


# ----------------------------------------------------------------------------- Fundamentaldaten
@dataclass
class FundBundle:
    table: pd.DataFrame
    provenance: dict
    diffs: pd.DataFrame
    ratios: pd.DataFrame
    val_hist: pd.DataFrame
    ttm: pd.Series | None
    info: dict
    analyst: dict | None
    notes: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    financial_ccy: str = ""
    trading_ccy: str = ""


def fundamentals_bundle(symbol: str, trading_ccy: str, price_close: pd.Series | None = None) -> FundBundle:
    notes: list[str] = []
    sources: list[str] = []
    info = instrument_info(symbol)
    stm = None
    try:
        stm, m = yahoo.statements(symbol)
        sources.append(f"Yahoo Finance Jahresabschlüsse (Abruf {m['fetched_at']:%Y-%m-%d %H:%M} UTC{', Cache' if m['from_cache'] else ''}{', VERALTET' if m['stale'] else ''})")
    except Exception as e:
        notes.append(f"Yahoo-Abschlüsse nicht verfügbar: {e}")
    yf_df = F.from_yahoo(stm) if stm else None
    sec_df = None
    try:
        raw, m = sec.annual_fundamentals(symbol.split(".")[0] if symbol.count(".") else symbol)
        sec_df = F.from_sec(raw)
        sources.append(f"SEC EDGAR XBRL 10-K ({m['entity']}, CIK {m['cik']}; Abruf {m['fetched_at']:%Y-%m-%d} UTC)")
    except SourceError as e:
        if "Kontakt" in str(e) or "User-Agent" in str(e):
            notes.append("SEC EDGAR (10+ Jahre US-Historie) ist nicht aktiv: " + str(e))
        elif "nicht im SEC" not in str(e):
            notes.append(f"SEC EDGAR: {e}")
    except Exception as e:
        notes.append(f"SEC EDGAR: {e}")
    table, prov, diffs = F.merge_sources(sec_df, yf_df)
    if not diffs.empty:
        notes.append(f"{len(diffs)} Abweichungen > 2 % zwischen SEC und Yahoo dokumentiert (SEC hat Vorrang).")
    fin_ccy = info.get("financialCurrency") or trading_ccy
    ttm = None
    if stm and "income_q" in stm:
        try:
            q = F.from_yahoo(stm, quarterly=True).tail(4)
            if len(q) == 4:
                flows = [c for c in ["Umsatz", "Bruttogewinn", "EBIT", "EBITDA", "Nettogewinn", "EPS", "OCF", "Capex", "FCF",
                                     "Aktienrückkäufe", "Dividenden", "Zinsaufwand"] if c in q]
                ttm = q[flows].sum(min_count=4)
                ttm.name = f"TTM bis {q.index[-1].date()}"
        except Exception:
            ttm = None
    ratios = F.ratios(table) if not table.empty else pd.DataFrame()
    val_hist = pd.DataFrame()
    if price_close is not None and not table.empty and fin_ccy == trading_ccy:
        val_hist = F.valuation_history(table, price_close)
    elif fin_ccy != trading_ccy:
        notes.append(f"Berichtswährung ({fin_ccy}) ≠ Handelswährung ({trading_ccy}): Bewertungshistorie je Aktie ohne Umrechnung nicht berechnet.")
    analyst = None
    try:
        analyst, am = yahoo.analyst(symbol)
        sources.append(f"Yahoo Analystenkonsens (Abruf {am['fetched_at']:%Y-%m-%d} UTC) – Schätzungen Dritter, nicht eigene")
    except Exception:
        pass
    if table.empty:
        notes.append("Keine Abschlussdaten gefunden (z. B. ETF/Index/Krypto oder nicht abgedeckter Emittent).")
    elif len(table) < 5:
        notes.append(f"Nur {len(table)} Geschäftsjahre verfügbar (freie Quellen); gewünscht sind 5–10.")
    return FundBundle(table, prov, diffs, ratios, val_hist, ttm, info, analyst, notes, sources, fin_ccy, trading_ccy)


WACC_FLOOR = 0.06   # Mindest-WACC (Vorsichtsannahme; im UI änderbar)


def default_dcf(fb: FundBundle, price: float, rf: float, beta_override: float | None = None, erp: float = 0.05) -> tuple[V.DCFInputs, dict]:
    """Leitet DCF-Startannahmen aus den Daten ab und dokumentiert Herkunft je Annahme. Alles im UI änderbar."""
    t = fb.table
    info = fb.info
    src: dict[str, str] = {}
    if t.empty or "Umsatz" not in t or t["Umsatz"].dropna().empty:
        raise ValueError("Keine Umsatzdaten – DCF nicht möglich")
    rev = float(t["Umsatz"].dropna().iloc[-1])
    if fb.ttm is not None and "Umsatz" in fb.ttm and pd.notna(fb.ttm["Umsatz"]):
        rev = float(fb.ttm["Umsatz"])
        src["Umsatz"] = f"TTM (letzte 4 Quartale, Yahoo)"
    else:
        src["Umsatz"] = f"letztes Geschäftsjahr {t['Umsatz'].dropna().index[-1].date()}"
    fcf_series = t["FCF"].dropna() if "FCF" in t else pd.Series(dtype=float)
    if fb.ttm is not None and "FCF" in fb.ttm and pd.notna(fb.ttm["FCF"]):
        fcf = float(fb.ttm["FCF"])
        src["FCF-Marge"] = "TTM FCF / TTM Umsatz"
    elif len(fcf_series):
        fcf = float(fcf_series.iloc[-1]) * (rev / float(t["Umsatz"].dropna().iloc[-1]))
        src["FCF-Marge"] = "letztes Geschäftsjahr"
    else:
        fcf = 0.0
        src["FCF-Marge"] = "nicht verfügbar → 0"
    m0 = fcf / rev if rev else 0.0
    ebit_m = float((t["EBIT"] / t["Umsatz"]).dropna().tail(3).mean()) if "EBIT" in t else np.nan
    margins_hist = (t["FCF"] / t["Umsatz"]).dropna().tail(5) if "FCF" in t else pd.Series(dtype=float)
    target = float(np.clip(margins_hist.mean(), -0.05, 0.40)) if len(margins_hist) else max(m0, 0.0)
    src["Ziel-Marge"] = "Ø FCF-Marge der letzten ≤5 Geschäftsjahre (gekappt −5 %…40 %)" if len(margins_hist) else "aktuelle Marge"
    g_hist = F.cagr_of(t["Umsatz"].dropna().tail(6))
    g1 = g_hist
    src["Wachstum Start"] = f"Umsatz-CAGR der verfügbaren Jahre (≤5 J.) = {g_hist:.1%}" if np.isfinite(g_hist) else "Standard 5 %"
    if fb.analyst and "revenue_estimate" in fb.analyst:
        try:
            re_ = fb.analyst["revenue_estimate"]
            gr = re_.get("+1y", {}).get("growth")
            if gr is not None:
                g1 = float(gr)
                src["Wachstum Start"] = f"Analystenkonsens +1 J. (Yahoo) = {gr:.1%}"
        except Exception:
            pass
    if not np.isfinite(g1):
        g1 = 0.05
    g1 = float(np.clip(g1, -0.10, 0.25))
    tg = 0.02
    beta = beta_override if beta_override is not None else info.get("beta")
    src["Beta"] = "manuell" if beta_override is not None else ("Yahoo (5J monatlich)" if info.get("beta") else "nicht verfügbar → 1,0")
    beta_raw = float(beta) if beta else 1.0
    beta = 0.67 * beta_raw + 0.33   # Blume-Bereinigung (Annäherung an 1,0), dokumentiert
    src["Beta"] += f"; Blume-bereinigt: 0,67 × {beta_raw:.2f} + 0,33 = {beta:.2f}"
    debt = float(info.get("totalDebt") or (t["Schulden"].dropna().iloc[-1] if "Schulden" in t and t["Schulden"].notna().any() else 0.0))
    cash = float(info.get("totalCash") or (t["Kasse"].dropna().iloc[-1] if "Kasse" in t and t["Kasse"].notna().any() else 0.0))
    mcap = float(info.get("marketCap") or 0.0)
    intr = float(t["Zinsaufwand"].dropna().iloc[-1]) if "Zinsaufwand" in t and t["Zinsaufwand"].notna().any() else 0.0
    kd = float(np.clip(intr / debt, 0.01, 0.12)) if debt > 0 and intr > 0 else rf + 0.02
    src["Fremdkapitalkosten"] = "Zinsaufwand / Schulden (gekappt 1–12 %)" if debt > 0 and intr > 0 else "Risikofreier Zins + 2 PP (Annahme)"
    w = V.capm_wacc(rf, beta, erp, kd, 0.21, mcap if mcap else 1.0, debt)
    wacc = float(np.clip(max(w["wacc"], WACC_FLOOR), tg + 0.02, 0.20))
    shares = float(info.get("sharesOutstanding") or (t["Aktien"].dropna().iloc[-1] if "Aktien" in t and t["Aktien"].notna().any() else 0.0))
    if shares <= 0 and mcap and price:
        shares = mcap / price
        src["Aktien"] = "Marktkapitalisierung / Kurs"
    inp = V.DCFInputs(revenue0=rev, fcf_margin0=m0, target_margin=target, growth_start=g1, growth_end=tg + 0.01, years=10,
                      terminal_growth=tg, wacc=wacc, net_debt=debt - cash, shares=shares)
    meta = {"sources": src, "beta": beta, "beta_raw": beta_raw, "wacc_floor": WACC_FLOOR, "ke": w["ke"], "kd": kd, "we": w["we"], "wd": w["wd"], "rf": rf, "erp": erp,
            "wacc_raw": w["wacc"], "ebit_margin": ebit_m, "debt": debt, "cash": cash, "mcap": mcap}
    return inp, meta


# ----------------------------------------------------------------------------- Zweitquellen-Abgleich
def price_crosscheck(symbol: str, p) -> list[dict]:
    last = float(p.df["Close"].iloc[-1])
    return keyed.cross_check(symbol, last, str(p.df.index[-1].date()))
