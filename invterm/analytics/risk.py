"""Risikokennzahlen: VaR/CVaR (historisch, parametrisch, Cornish-Fisher), Ratios, Beta, Stresstests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import returns as R

CRISES = [  # (Name, Beginn, Ende) – Hoch/Tief des S&P 500 (öffentlich dokumentierte Marktereignisse)
    ("Crash 1987", "1987-08-25", "1987-12-04"),
    ("Dotcom-Blase", "2000-03-24", "2002-10-09"),
    ("Finanzkrise", "2007-10-09", "2009-03-09"),
    ("Euro-Schuldenkrise 2011", "2011-04-29", "2011-10-03"),
    ("Q4-Korrektur 2018", "2018-09-20", "2018-12-24"),
    ("Corona-Crash", "2020-02-19", "2020-03-23"),
    ("Zinsschock 2022", "2022-01-03", "2022-10-12"),
]
HYPOTHETICAL_MARKET = [-0.10, -0.20, -0.30, -0.40, -0.50]


def var_hist(r: pd.Series, alpha: float = 0.95) -> float:
    return float(-np.percentile(r, (1 - alpha) * 100))


def cvar_hist(r: pd.Series, alpha: float = 0.95) -> float:
    cut = np.percentile(r, (1 - alpha) * 100)
    tail = r[r <= cut]
    return float(-tail.mean()) if len(tail) else float("nan")


def var_normal(r: pd.Series, alpha: float = 0.95) -> float:
    return float(-(r.mean() + stats.norm.ppf(1 - alpha) * r.std(ddof=1)))


def var_cornish_fisher(r: pd.Series, alpha: float = 0.95) -> float:
    z = stats.norm.ppf(1 - alpha)
    s, k = stats.skew(r), stats.kurtosis(r)  # Excess-Kurtosis
    zcf = z + (z ** 2 - 1) * s / 6 + (z ** 3 - 3 * z) * k / 24 - (2 * z ** 3 - 5 * z) * s ** 2 / 36
    return float(-(r.mean() + zcf * r.std(ddof=1)))


def var_table(r_daily: pd.Series, horizons=(1, 5, 21, 63, 252), alphas=(0.95, 0.99)) -> pd.DataFrame:
    """VaR/CVaR in % des Anlagebetrags je Haltedauer. Historisch aus überlappenden Haltedauer-Renditen
    (wenn genügend Daten), parametrisch mit √h-Skalierung."""
    rows = []
    logr = np.log1p(r_daily)
    for h in horizons:
        rh = (np.exp(logr.rolling(h).sum().dropna()) - 1) if h > 1 else r_daily
        for a in alphas:
            ok = len(rh) >= 250 and len(rh) * (1 - a) >= 5
            rows.append({"Haltedauer (Handelstage)": h, "Konfidenz": a,
                         "VaR historisch": var_hist(rh, a) if ok else np.nan,
                         "CVaR historisch": cvar_hist(rh, a) if ok else np.nan,
                         "VaR Normal (√h)": var_normal_h(r_daily, a, h),
                         "VaR Cornish-Fisher (√h)": var_cf_h(r_daily, a, h),
                         "Beobachtungen": len(rh)})
    return pd.DataFrame(rows)


def var_normal_h(r: pd.Series, alpha: float, h: int) -> float:
    mu, sd = r.mean() * h, r.std(ddof=1) * np.sqrt(h)
    return float(-(mu + stats.norm.ppf(1 - alpha) * sd))


def var_cf_h(r: pd.Series, alpha: float, h: int) -> float:
    z = stats.norm.ppf(1 - alpha)
    s, k = stats.skew(r) / np.sqrt(h), stats.kurtosis(r) / h
    zcf = z + (z ** 2 - 1) * s / 6 + (z ** 3 - 3 * z) * k / 24 - (2 * z ** 3 - 5 * z) * s ** 2 / 36
    return float(-(r.mean() * h + zcf * r.std(ddof=1) * np.sqrt(h)))


def sortino(r: pd.Series, rf: float, ppy: float = R.TD) -> float:
    ex = r - rf / ppy
    dd = np.sqrt((np.minimum(ex, 0) ** 2).mean()) * np.sqrt(ppy)
    return float(ex.mean() * ppy / dd) if dd > 0 else float("nan")


def sharpe(r: pd.Series, rf: float, ppy: float = R.TD) -> float:
    ex = r - rf / ppy
    sd = ex.std(ddof=1) * np.sqrt(ppy)
    return float(ex.mean() * ppy / sd) if sd > 0 else float("nan")


def ratios(total: pd.Series, rf: float) -> dict:
    r = R.daily_returns(total)
    c = R.cagr(total)
    mdd = R.max_drawdown(total)["mdd"]
    return {"Sharpe (arithm. Überrendite)": sharpe(r, rf), "Sortino": sortino(r, rf),
            "Calmar (CAGR / |MDD|)": float(c / abs(mdd)) if mdd < 0 else float("nan"),
            "Volatilität p.a.": R.ann_vol(r), "CAGR": c, "Max. Drawdown": mdd,
            "Schiefe (täglich)": float(stats.skew(r)), "Überschüssige Kurtosis (täglich)": float(stats.kurtosis(r))}


def beta_stats(asset: pd.Series, bench: pd.Series, freq: str = "W") -> dict:
    """OLS-Regression der Überrenditen auf Benchmark (gleiche Währung!). freq: D | W | M."""
    a, b = R.resample_prices(asset, freq), R.resample_prices(bench, freq)
    df = pd.concat([a, b], axis=1, join="inner").dropna().pct_change().dropna()
    df.columns = ["a", "b"]
    n = len(df)
    if n < 30:
        return {"ok": False, "reason": f"Nur {n} gemeinsame Renditen – Beta nicht belastbar", "n": n}
    cov = np.cov(df.a, df.b, ddof=1)
    beta = cov[0, 1] / cov[1, 1]
    alpha = df.a.mean() - beta * df.b.mean()
    resid = df.a - (alpha + beta * df.b)
    ppy = {"D": 252, "W": 52, "M": 12}[freq]
    r2 = 1 - resid.var() / df.a.var()
    se = resid.std(ddof=2) / (df.b.std(ddof=1) * np.sqrt(n - 1))
    te = (df.a - df.b).std(ddof=1) * np.sqrt(ppy)
    return {"ok": True, "n": n, "beta": float(beta), "beta_se": float(se), "alpha_ann": float(alpha * ppy),
            "r2": float(r2), "corr": float(df.a.corr(df.b)), "tracking_error": float(te), "freq": freq,
            "start": df.index[0], "end": df.index[-1]}


def crisis_table(total: pd.Series, bench: pd.Series | None, beta: float | None) -> pd.DataFrame:
    """Historische Krisen: direkte Messung, wenn Kursdaten das Fenster abdecken; sonst Beta-Schätzung (klar markiert)."""
    rows = []
    for name, s, e in CRISES:
        s, e = pd.Timestamp(s), pd.Timestamp(e)
        direct = np.nan
        if total.index[0] <= s + pd.Timedelta(days=5):
            a = total.loc[:s].iloc[-1] if s >= total.index[0] else total.iloc[0]
            b = total.loc[:e].iloc[-1]
            window = total.loc[s:e]
            direct = float(b / a - 1)
            mdd_w = float((window / window.cummax() - 1).min()) if len(window) > 1 else np.nan
        else:
            mdd_w = np.nan
        bench_ret = np.nan
        if bench is not None and len(bench) and bench.index[0] <= s + pd.Timedelta(days=5):
            bench_ret = float(bench.loc[:e].iloc[-1] / bench.loc[:s].iloc[-1] - 1)
        est = bench_ret * beta if (np.isnan(direct) and beta is not None and not np.isnan(bench_ret)) else np.nan
        rows.append({"Krise": name, "Beginn": s.date(), "Ende": e.date(), "Wertpapier (gemessen)": direct,
                     "Max. Drawdown im Fenster": mdd_w, "Benchmark": bench_ret, "Beta-Schätzung": est,
                     "Quelle": "gemessen" if not np.isnan(direct) else ("geschätzt (Beta × Benchmark)" if not np.isnan(est) else "keine Daten")})
    return pd.DataFrame(rows)


def hypothetical_table(beta: float | None, amount: float, fx_exposure: float = 0.0) -> pd.DataFrame:
    """Hypothetische Marktschocks: Verlust ≈ Beta × Marktschock (+ optional CHF-Aufwertung gegen Fremdwährungsanteil)."""
    b = 1.0 if beta is None else beta
    rows = []
    for shock in HYPOTHETICAL_MARKET:
        loss = b * shock
        rows.append({"Szenario": f"Aktienmarkt {shock:.0%}", "Geschätzte Rendite": loss, "Betrag": amount * loss,
                     "Annahme": f"Beta {b:.2f} × Marktschock (lineare Näherung)"})
    for fxs in (0.05, 0.10, 0.20):
        eff = fx_exposure * (1 / (1 + fxs) - 1)
        rows.append({"Szenario": f"CHF +{fxs:.0%} gegen Handelswährung", "Geschätzte Rendite": eff, "Betrag": amount * eff,
                     "Annahme": f"Fremdwährungsanteil {fx_exposure:.0%} ungesichert"})
    rows.append({"Szenario": "Kombiniert: Markt −30 % & CHF +10 %", "Geschätzte Rendite": (1 + b * -0.30) * (1 + fx_exposure * (1 / 1.1 - 1)) - 1,
                 "Betrag": amount * ((1 + b * -0.30) * (1 + fx_exposure * (1 / 1.1 - 1)) - 1), "Annahme": "Multiplikative Verknüpfung"})
    return pd.DataFrame(rows)


def drawdown_episodes(total: pd.Series, top: int = 5) -> pd.DataFrame:
    dd = R.drawdown_series(total)
    eps = []
    in_dd = False
    for dt, v in dd.items():
        if v < 0 and not in_dd:
            start, in_dd, trough, tv = dt, True, dt, v
        elif v < 0 and in_dd:
            if v < tv:
                trough, tv = dt, v
        elif v == 0 and in_dd:
            eps.append({"Beginn": start, "Tiefpunkt": trough, "Erholt": dt, "Max. Verlust": tv, "Dauer (Tage)": (dt - start).days})
            in_dd = False
    if in_dd:
        eps.append({"Beginn": start, "Tiefpunkt": trough, "Erholt": pd.NaT, "Max. Verlust": tv, "Dauer (Tage)": (dd.index[-1] - start).days})
    df = pd.DataFrame(eps)
    return df.sort_values("Max. Verlust").head(top).reset_index(drop=True) if len(df) else df
