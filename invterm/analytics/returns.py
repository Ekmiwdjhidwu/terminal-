"""Historische Renditekennzahlen. Alle Funktionen arbeiten auf Preisreihen (pd.Series mit DatetimeIndex)."""
from __future__ import annotations

import numpy as np
import pandas as pd

TD = 252


def years_between(s: pd.Series) -> float:
    return (s.index[-1] - s.index[0]).days / 365.25


def total_return(prices: pd.Series) -> float:
    return float(prices.iloc[-1] / prices.iloc[0] - 1)


def cagr(prices: pd.Series) -> float:
    y = years_between(prices)
    if y <= 0 or prices.iloc[0] <= 0:
        return float("nan")
    return float((prices.iloc[-1] / prices.iloc[0]) ** (1 / y) - 1)


def daily_returns(prices: pd.Series) -> pd.Series:
    return prices.pct_change().dropna()


def log_returns(prices: pd.Series) -> pd.Series:
    return np.log(prices).diff().dropna()


def ann_vol(r: pd.Series, ppy: float = TD) -> float:
    return float(r.std(ddof=1) * np.sqrt(ppy))


def periods_per_year(idx: pd.DatetimeIndex) -> float:
    if len(idx) < 3:
        return TD
    d = np.median(np.diff(idx.values).astype("timedelta64[D]").astype(float))
    return 365.25 / d if d > 0 else TD


def drawdown_series(prices: pd.Series) -> pd.Series:
    return prices / prices.cummax() - 1


def max_drawdown(prices: pd.Series) -> dict:
    dd = drawdown_series(prices)
    trough = dd.idxmin()
    peak = prices.loc[:trough].idxmax()
    rec = prices.loc[trough:]
    rec = rec[rec >= prices.loc[peak]]
    return {"mdd": float(dd.min()), "peak": peak, "trough": trough, "recovery": rec.index[0] if len(rec) else None,
            "duration_days": (trough - peak).days}


def resample_prices(prices: pd.Series, freq: str) -> pd.Series:
    """freq: 'D' | 'W' | 'M' (Monatsende) | 'Y' – letzter verfügbarer Kurs der Periode."""
    if freq == "D":
        return prices
    rule = {"W": "W-FRI", "M": "ME", "Y": "YE"}[freq]
    return prices.resample(rule).last().dropna()


def monthly_returns(prices: pd.Series) -> pd.Series:
    """Monatsrenditen aus Monatsend-Kursen. Der erste (unvollständige) Monat entfällt, da Basis fehlt."""
    m = prices.resample("ME").last().dropna()
    return m.pct_change().dropna()


def calendar_year_returns(prices: pd.Series) -> pd.DataFrame:
    """Kalenderjahresrenditen (Jahresende zu Jahresende). Erstes Jahr: ab erstem Kurs (Teiljahr), laufendes Jahr: YTD."""
    y = prices.resample("YE").last().dropna()
    first = prices.iloc[0]
    rows = []
    prev = None
    for dt, v in y.items():
        base = prev if prev is not None else first
        complete = prev is not None and dt.year < prices.index[-1].year
        rows.append({"Jahr": dt.year, "Rendite": v / base - 1, "vollständig": bool(complete)})
        prev = v
    return pd.DataFrame(rows).set_index("Jahr")


def rolling_return(prices: pd.Series, years: float, annualize: bool = True) -> pd.Series:
    """Rollierende Rendite über 'years' Jahre (kalendarisch, auf den letzten verfügbaren Kurs davor ausgerichtet)."""
    idx = prices.index
    target = idx - pd.DateOffset(months=int(round(years * 12)))
    pos = idx.searchsorted(target, side="right") - 1
    valid = (pos >= 0) & (target >= idx[0])
    out = pd.Series(np.nan, index=idx)
    base = prices.values[np.clip(pos, 0, None)]
    r = prices.values / base - 1
    out[valid] = r[valid]
    if annualize and years > 1:
        out = (1 + out) ** (1 / years) - 1
    return out.dropna()


def rolling_vol(prices: pd.Series, window: int = 63) -> pd.Series:
    r = daily_returns(prices)
    return (r.rolling(window).std() * np.sqrt(TD)).dropna()


def summarize(total: pd.Series, price: pd.Series | None = None, rf: float = 0.0) -> dict:
    """Kennzahlen für eine Gesamtrenditeserie (und optional Kursserie)."""
    r = daily_returns(total)
    ppy = TD
    out: dict = {}
    out["start"], out["end"] = total.index[0], total.index[-1]
    out["jahre"] = years_between(total)
    out["gesamtrendite"] = total_return(total)
    out["cagr_gesamt"] = cagr(total)
    out["vol"] = ann_vol(r, ppy)
    mdd = max_drawdown(total)
    out["mdd"] = mdd
    out["sharpe"] = (out["cagr_gesamt"] - rf) / out["vol"] if out["vol"] > 0 else float("nan")
    if price is not None and len(price) > 1:
        out["kursrendite"] = total_return(price)
        out["cagr_kurs"] = cagr(price)
        out["dividenden_beitrag_cagr"] = out["cagr_gesamt"] - out["cagr_kurs"]
    yr = calendar_year_returns(total)
    full = yr[yr["vollständig"]]
    out["jahre_tab"] = yr
    if len(full):
        out["bestes_jahr"] = (int(full["Rendite"].idxmax()), float(full["Rendite"].max()))
        out["schlechtestes_jahr"] = (int(full["Rendite"].idxmin()), float(full["Rendite"].min()))
        out["jahre_positiv"] = int((full["Rendite"] > 0).sum())
        out["jahre_negativ"] = int((full["Rendite"] <= 0).sum())
    mr = monthly_returns(total)
    out["monate_positiv"] = int((mr > 0).sum())
    out["monate_negativ"] = int((mr <= 0).sum())
    out["bester_monat"] = (mr.idxmax(), float(mr.max())) if len(mr) else None
    out["schlechtester_monat"] = (mr.idxmin(), float(mr.min())) if len(mr) else None
    out["monatsrenditen"] = mr
    return out


def period_slice(s: pd.Series, years: float | None) -> pd.Series:
    """Letzte 'years' Jahre; None = gesamte Historie."""
    if years is None or years <= 0:
        return s
    start = s.index[-1] - pd.DateOffset(months=int(round(years * 12)))
    out = s[s.index >= start]
    return out


def completeness_for_period(s: pd.Series, years: float | None) -> tuple[bool, str]:
    """Ob die gewünschte Historienlänge vollständig verfügbar ist."""
    if years is None:
        return True, f"Gesamte verfügbare Historie ({years_between(s):.1f} Jahre)"
    avail = years_between(s)
    if avail + 0.05 >= years:
        return True, f"{years:g} Jahre vollständig verfügbar"
    return False, f"Nur {avail:.1f} von {years:g} Jahren verfügbar (Historie beginnt {s.index[0].date()})"


def period_table(prices: pd.Series) -> pd.DataFrame:
    """Rendite über Standardzeiträume (ab letztem Kurs zurück). Nicht verfügbare Zeiträume werden ausgewiesen, nicht geschätzt."""
    last = prices.index[-1]
    rows = []
    spec = [("1 Monat", pd.DateOffset(months=1), False), ("3 Monate", pd.DateOffset(months=3), False), ("6 Monate", pd.DateOffset(months=6), False),
            ("Laufendes Jahr (YTD)", None, False), ("1 Jahr", pd.DateOffset(years=1), False), ("3 Jahre", pd.DateOffset(years=3), True),
            ("5 Jahre", pd.DateOffset(years=5), True), ("10 Jahre", pd.DateOffset(years=10), True), ("15 Jahre", pd.DateOffset(years=15), True),
            ("20 Jahre", pd.DateOffset(years=20), True)]
    for name, off, ann in spec:
        if off is None:
            start_target = pd.Timestamp(year=last.year - 1, month=12, day=31)
        else:
            start_target = last - off
        if start_target < prices.index[0] - pd.Timedelta(days=5):
            rows.append({"Zeitraum": name, "Rendite": np.nan, "p.a.": np.nan, "Status": f"nicht verfügbar (Historie ab {prices.index[0].date()})"})
            continue
        base = prices.loc[:start_target]
        b = float(base.iloc[-1]) if len(base) else float(prices.iloc[0])
        r = float(prices.iloc[-1] / b - 1)
        yrs = (last - start_target).days / 365.25
        rows.append({"Zeitraum": name, "Rendite": r, "p.a.": (1 + r) ** (1 / yrs) - 1 if ann and yrs > 0 else np.nan, "Status": "ok"})
    yrs = years_between(prices)
    rows.append({"Zeitraum": f"Gesamte Historie ({yrs:.1f} J.)", "Rendite": total_return(prices), "p.a.": cagr(prices), "Status": "ok"})
    return pd.DataFrame(rows)
