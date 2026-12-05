"""Fundamentalanalyse: Standardisierung von Yahoo-/SEC-Abschlüssen, Kennzahlen, Bewertungshistorie, Peers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..sources import sec, yahoo

COLS = ["Umsatz", "Bruttogewinn", "EBIT", "EBITDA", "Nettogewinn", "EPS", "OCF", "Capex", "FCF", "Aktienrückkäufe",
        "Dividenden", "Schulden", "Kasse", "Eigenkapital", "Total Aktiven", "Aktien", "Zinsaufwand", "Steuerquote"]

YF_MAP = {
    "income": {"Umsatz": ["Total Revenue", "Operating Revenue"], "Bruttogewinn": ["Gross Profit"],
               "EBIT": ["EBIT", "Operating Income"], "EBITDA": ["EBITDA", "Normalized EBITDA"],
               "Nettogewinn": ["Net Income", "Net Income Common Stockholders"], "EPS": ["Diluted EPS", "Basic EPS"],
               "Aktien": ["Diluted Average Shares", "Basic Average Shares"], "Zinsaufwand": ["Interest Expense"],
               "Steuerquote": ["Tax Rate For Calcs"]},
    "cashflow": {"OCF": ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"],
                 "Capex": ["Capital Expenditure"], "FCF": ["Free Cash Flow"],
                 "Aktienrückkäufe": ["Repurchase Of Capital Stock"],
                 "Dividenden": ["Cash Dividends Paid", "Common Stock Dividend Paid"]},
    "balance": {"Schulden": ["Total Debt"], "Kasse": ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"],
                "Eigenkapital": ["Stockholders Equity", "Common Stock Equity"], "Total Aktiven": ["Total Assets"]},
}


def _pick(df: pd.DataFrame, names: list[str]) -> pd.Series | None:
    for n in names:
        if n in df.columns and df[n].notna().any():
            return df[n]
    return None


def from_yahoo(stm: dict[str, pd.DataFrame], quarterly: bool = False) -> pd.DataFrame:
    out = {}
    sfx = "_q" if quarterly else ""
    for part, mp in YF_MAP.items():
        df = stm.get(part + sfx)
        if df is None:
            continue
        for lab, names in mp.items():
            s = _pick(df, names)
            if s is not None:
                out[lab] = s
    d = pd.DataFrame(out).sort_index()
    if "Capex" in d:
        d["Capex"] = d["Capex"].abs()
    for c in ("Aktienrückkäufe", "Dividenden", "Zinsaufwand"):
        if c in d:
            d[c] = d[c].abs()
    if "FCF" not in d and {"OCF", "Capex"} <= set(d.columns):
        d["FCF"] = d["OCF"] - d["Capex"]
    return d.reindex(columns=[c for c in COLS if c in d.columns])


def from_sec(df: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame(index=df.index)
    d["Umsatz"] = df.get("Umsatz")
    d["Bruttogewinn"] = df.get("Bruttogewinn")
    d["EBIT"] = df.get("EBIT")
    if "Abschreibungen" in df and "EBIT" in df:
        d["EBITDA"] = df["EBIT"] + df["Abschreibungen"]
    d["Nettogewinn"] = df.get("Nettogewinn")
    d["EPS"] = df.get("EPS verwässert")
    d["OCF"] = df.get("Operativer Cashflow")
    d["Capex"] = df.get("Capex").abs() if "Capex" in df else None
    if "Operativer Cashflow" in df and "Capex" in df:
        d["FCF"] = df["Operativer Cashflow"] - df["Capex"].abs()
    d["Aktienrückkäufe"] = df.get("Aktienrückkäufe")
    d["Dividenden"] = df.get("Dividenden gezahlt")
    if "Langfristige Schulden" in df:
        d["Schulden"] = df["Langfristige Schulden"].fillna(0) + df.get("Kurzfristige Schulden", pd.Series(0, index=df.index)).fillna(0)
    d["Kasse"] = df.get("Kasse")
    d["Eigenkapital"] = df.get("Eigenkapital")
    d["Total Aktiven"] = df.get("Total Aktiven")
    d["Aktien"] = df.get("Aktien (verwässert)")
    d["Zinsaufwand"] = df.get("Zinsaufwand")
    if "Ertragsteuern" in df and "EBIT" in df:
        pass
    return d.dropna(axis=1, how="all")


def merge_sources(sec_df: pd.DataFrame | None, yf_df: pd.DataFrame | None) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Kombiniert SEC (lange Historie) und Yahoo. Bei Überlappung gilt SEC; Abweichungen > 2 % werden dokumentiert.
    Rückgabe: (Tabelle, Herkunft je Spalte, Abweichungsbericht)."""
    prov: dict[str, str] = {}
    diffs = []
    if sec_df is None or sec_df.empty:
        return (yf_df if yf_df is not None else pd.DataFrame()), {c: "Yahoo Finance" for c in (yf_df.columns if yf_df is not None else [])}, pd.DataFrame()
    if yf_df is None or yf_df.empty:
        return sec_df, {c: "SEC EDGAR (XBRL)" for c in sec_df.columns}, pd.DataFrame()
    # Jahre über Geschäftsjahresende abgleichen (±45 Tage)
    base = sec_df.copy()
    ymap = {}
    for yd in yf_df.index:
        j = base.index[np.abs((base.index - yd).days) <= 45]
        ymap[yd] = j[0] if len(j) else None
    for col in set(base.columns) | set(yf_df.columns):
        if col in base.columns:
            prov[col] = "SEC EDGAR (XBRL)"
        else:
            prov[col] = "Yahoo Finance"
    for yd, bd in ymap.items():
        if bd is None:
            base.loc[yd] = np.nan
            bd = yd
        for col in yf_df.columns:
            v = yf_df.at[yd, col]
            if pd.isna(v):
                continue
            if col in base.columns and pd.notna(base.at[bd, col]):
                s = base.at[bd, col]
                if s != 0 and abs(v / s - 1) > 0.02 and col not in ("Steuerquote",):
                    diffs.append({"Geschäftsjahr": bd.date(), "Kennzahl": col, "SEC": s, "Yahoo": v, "Abweichung %": (v / s - 1) * 100})
            else:
                if col not in base.columns:
                    base[col] = np.nan
                base.at[bd, col] = v
    base = base.sort_index()
    return base, prov, pd.DataFrame(diffs)


def ratios(f: pd.DataFrame, tax_rate: float = 0.21) -> pd.DataFrame:
    """Abgeleitete Kennzahlen je Geschäftsjahr. ROIC = NOPAT / (Eigenkapital + Schulden − Kasse), NOPAT = EBIT×(1−Steuer)."""
    r = pd.DataFrame(index=f.index)
    g = lambda c: f[c] if c in f else pd.Series(np.nan, index=f.index)
    r["Umsatzwachstum"] = g("Umsatz").pct_change(fill_method=None)
    r["Bruttomarge"] = g("Bruttogewinn") / g("Umsatz")
    r["EBIT-Marge"] = g("EBIT") / g("Umsatz")
    r["EBITDA-Marge"] = g("EBITDA") / g("Umsatz")
    r["Nettomarge"] = g("Nettogewinn") / g("Umsatz")
    r["FCF-Marge"] = g("FCF") / g("Umsatz")
    r["ROE"] = g("Nettogewinn") / g("Eigenkapital")
    r["ROA"] = g("Nettogewinn") / g("Total Aktiven")
    tr = g("Steuerquote").clip(0, 0.5).fillna(tax_rate)
    ic = g("Eigenkapital") + g("Schulden").fillna(0) - g("Kasse").fillna(0)
    r["ROIC"] = g("EBIT") * (1 - tr) / ic
    r["Nettoverschuldung"] = g("Schulden") - g("Kasse")
    r["Nettoschulden/EBITDA"] = r["Nettoverschuldung"] / g("EBITDA")
    r["Verschuldungsgrad (Schulden/EK)"] = g("Schulden") / g("Eigenkapital")
    r["EPS-Wachstum"] = g("EPS").pct_change(fill_method=None)
    r["Rückkäufe+Dividenden / FCF"] = (g("Aktienrückkäufe").fillna(0) + g("Dividenden").fillna(0)) / g("FCF")
    sh = g("Aktien")
    r["Aktienzahl-Veränderung"] = sh.pct_change(fill_method=None)
    return r


def cagr_of(s: pd.Series, years: int | None = None) -> float:
    s = s.dropna()
    s = s[s > 0]
    if len(s) < 2:
        return float("nan")
    n = (s.index[-1] - s.index[0]).days / 365.25
    return float((s.iloc[-1] / s.iloc[0]) ** (1 / n) - 1) if n > 0 else float("nan")


def valuation_history(f: pd.DataFrame, price: pd.Series) -> pd.DataFrame:
    """Historische KGV/KUV/FCF-Rendite zum Geschäftsjahresende (Kurs am/vor Stichtag ÷ Kennzahl je Aktie).
    Verwendet den (nicht dividenden-adjustierten) Schlusskurs; Währungen müssen übereinstimmen."""
    rows = []
    for d in f.index:
        px = price.loc[:d]
        if px.empty or (d - px.index[-1]).days > 10:
            continue
        p = float(px.iloc[-1])
        sh = f.at[d, "Aktien"] if "Aktien" in f else np.nan
        row = {"Stichtag": d, "Kurs": p}
        eps = f.at[d, "EPS"] if "EPS" in f else np.nan
        row["KGV"] = p / eps if pd.notna(eps) and eps > 0 else np.nan
        if pd.notna(sh) and sh > 0:
            if "Umsatz" in f and pd.notna(f.at[d, "Umsatz"]):
                row["KUV"] = p * sh / f.at[d, "Umsatz"]
            if "FCF" in f and pd.notna(f.at[d, "FCF"]):
                row["FCF-Rendite"] = f.at[d, "FCF"] / (p * sh)
            if "Eigenkapital" in f and pd.notna(f.at[d, "Eigenkapital"]) and f.at[d, "Eigenkapital"] > 0:
                row["KBV"] = p * sh / f.at[d, "Eigenkapital"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("Stichtag") if rows else pd.DataFrame()


KEY_INFO = {
    "marketCap": "Marktkapitalisierung", "trailingPE": "KGV (trailing)", "forwardPE": "KGV (forward)", "trailingPegRatio": "PEG",
    "priceToBook": "KBV", "enterpriseToEbitda": "EV/EBITDA", "enterpriseToRevenue": "EV/Umsatz", "priceToSalesTrailing12Months": "KUV",
    "dividendYield": "Dividendenrendite (Yahoo, %)", "payoutRatio": "Ausschüttungsquote", "beta": "Beta (Yahoo)",
    "returnOnEquity": "ROE (Yahoo)", "returnOnAssets": "ROA (Yahoo)", "profitMargins": "Nettomarge (Yahoo)",
    "operatingMargins": "Op. Marge (Yahoo)", "grossMargins": "Bruttomarge (Yahoo)", "revenueGrowth": "Umsatzwachstum (Yahoo, ttm)",
    "earningsGrowth": "Gewinnwachstum (Yahoo)", "debtToEquity": "Verschuldung/EK (Yahoo, %)", "freeCashflow": "Free Cashflow (ttm)",
    "totalDebt": "Schulden", "totalCash": "Kasse", "sharesOutstanding": "Aktien im Umlauf", "targetMeanPrice": "Kursziel Konsens (Mittel)",
    "numberOfAnalystOpinions": "Anzahl Analysten", "recommendationKey": "Konsens-Empfehlung", "sector": "Sektor", "industry": "Branche",
    "country": "Land", "financialCurrency": "Berichtswährung", "currency": "Handelswährung",
}


def peer_metrics(symbols: list[str]) -> pd.DataFrame:
    """Multiples der Vergleichswerte (Yahoo-Info, aktuell). Fehlende Werte bleiben NaN."""
    from concurrent.futures import ThreadPoolExecutor

    def one(sym):
        try:
            d, _ = yahoo.info(sym)
        except Exception:
            return {"Symbol": sym, "Name": "(nicht abrufbar)"}
        return {"Symbol": sym, "Name": d.get("shortName") or d.get("longName"), "mcap": d.get("marketCap"),
                "pe": d.get("trailingPE"), "fpe": d.get("forwardPE"), "ev_ebitda": d.get("enterpriseToEbitda"),
                "ps": d.get("priceToSalesTrailing12Months"), "pb": d.get("priceToBook"),
                "div_yield": d.get("dividendYield"), "margin": d.get("profitMargins"), "roe": d.get("returnOnEquity"),
                "growth": d.get("revenueGrowth"), "currency": d.get("currency")}
    with ThreadPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(one, symbols))
    return pd.DataFrame(rows)
