"""Portfolio-Engine: gewichtete Reihen mit Rebalancing, Kennzahlen, Risikobeiträge, Effizienzlinie, Exposure."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from . import returns as R


def align(series: dict[str, pd.Series], how: str = "common") -> pd.DataFrame:
    """Gemeinsamer Zeitraum (inner join auf Handelstage mit Vorwärtsauffüllung kleiner Lücken)."""
    df = pd.concat(series, axis=1)
    df = df.sort_index().ffill(limit=5)
    return df.dropna() if how == "common" else df


def portfolio_index(prices: pd.DataFrame, weights: dict[str, float], rebalance: str = "jährlich") -> pd.Series:
    """Wertentwicklung (Start=100). rebalance: täglich | monatlich | jährlich | nie (Buy&Hold)."""
    w = np.array([weights[c] for c in prices.columns], dtype=float)
    w = w / w.sum()
    rets = prices.pct_change().dropna().values
    idx = prices.index[1:]
    val = w.copy()
    out = np.empty(len(rets))
    key = {"monatlich": idx.to_period("M"), "jährlich": idx.to_period("Y"), "täglich": None, "nie": None}[rebalance]
    for i, r in enumerate(rets):
        val = val * (1 + r)
        out[i] = val.sum()
        reb = (rebalance == "täglich") or (key is not None and i + 1 < len(idx) and key[i + 1] != key[i])
        if reb:
            val = val.sum() * w
    s = pd.Series(100 * out, index=idx)
    return pd.concat([pd.Series([100.0], index=[prices.index[0]]), s])


def stats(prices: pd.DataFrame, weights: dict[str, float], rebalance: str, rf: float) -> dict:
    pi = portfolio_index(prices, weights, rebalance)
    r = prices.pct_change().dropna()
    cov = r.cov() * R.TD
    names = list(prices.columns)
    w = np.array([weights[c] for c in names]) / sum(weights.values())
    sig_p = float(np.sqrt(w @ cov.values @ w))
    vols = np.sqrt(np.diag(cov.values))
    div_ratio = float((w * vols).sum() / sig_p) if sig_p > 0 else np.nan
    mrc = cov.values @ w
    rc = w * mrc / (sig_p ** 2) if sig_p > 0 else np.zeros_like(w)
    c = R.cagr(pi)
    pr = R.daily_returns(pi)
    return {"index": pi, "cagr": c, "vol": R.ann_vol(pr), "sharpe": (c - rf) / R.ann_vol(pr) if R.ann_vol(pr) > 0 else np.nan,
            "mdd": R.max_drawdown(pi), "total_return": R.total_return(pi), "corr": r.corr(), "cov": cov,
            "div_ratio": div_ratio, "eff_n": float(1 / (w ** 2).sum()),
            "risk_contrib": pd.Series(rc, index=names), "wavg_vol": float((w * vols).sum()), "years": R.years_between(pi),
            "asset_cagr": pd.Series({c_: R.cagr(prices[c_]) for c_ in names}), "asset_vol": pd.Series(vols, index=names)}


def random_frontier(prices: pd.DataFrame, rf: float, n: int = 3000, seed: int = 1) -> pd.DataFrame:
    r = prices.pct_change().dropna()
    mu = ((1 + r).prod() ** (R.TD / len(r)) - 1).values
    cov = r.cov().values * R.TD
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.ones(prices.shape[1]), size=n)
    ret = W @ mu
    vol = np.sqrt(np.einsum("ij,jk,ik->i", W, cov, W))
    df = pd.DataFrame({"Rendite": ret, "Volatilität": vol, "Sharpe": (ret - rf) / vol})
    for i, c in enumerate(prices.columns):
        df[c] = W[:, i]
    return df


def optimize(prices: pd.DataFrame, rf: float, objective: str = "min_vol", max_w: float = 1.0) -> dict[str, float]:
    """Long-only-Optimierung auf historischen Schätzern (nur Illustration – historische Mittelwerte sind unsichere Schätzer)."""
    r = prices.pct_change().dropna()
    mu = ((1 + r).prod() ** (R.TD / len(r)) - 1).values
    cov = r.cov().values * R.TD
    n = len(mu)
    f = (lambda w: w @ cov @ w) if objective == "min_vol" else (lambda w: -(w @ mu - rf) / np.sqrt(w @ cov @ w))
    res = minimize(f, np.full(n, 1 / n), bounds=[(0, max_w)] * n, constraints={"type": "eq", "fun": lambda w: w.sum() - 1}, method="SLSQP")
    return dict(zip(prices.columns, res.x))


def weighted_exposure(parts: list[tuple[float, pd.Series]]) -> pd.Series:
    """parts: [(Portfolio-Gewicht, Exposure-Serie (Summe ≤ 1)) ...]. Nicht erfasste Anteile -> 'Unbekannt'."""
    tot = {}
    unknown = 0.0
    for w, s in parts:
        if s is None or s.empty:
            unknown += w
            continue
        covered = float(s.drop(labels=["Nicht erfasst"], errors="ignore").sum())
        for k, v in s.items():
            if k == "Nicht erfasst":
                continue
            tot[k] = tot.get(k, 0.0) + w * v
        unknown += w * max(0.0, 1 - covered)
    out = pd.Series(tot).sort_values(ascending=False)
    if unknown > 0.0005:
        out["Unbekannt (keine Daten)"] = unknown
    return out
