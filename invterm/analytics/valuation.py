"""Bewertungsmodelle: DCF, Reverse-DCF, DDM, relative Bewertung, Szenario-/Sensitivitätsanalyse, Tornado."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.optimize import brentq


@dataclass
class DCFInputs:
    revenue0: float
    fcf_margin0: float           # aktueller FCF / Umsatz
    target_margin: float         # FCF-Marge am Ende der expliziten Phase
    growth_start: float          # Umsatzwachstum Jahr 1
    growth_end: float            # Umsatzwachstum Jahr N (linearer Übergang)
    years: int = 10
    terminal_growth: float = 0.02
    wacc: float = 0.08
    net_debt: float = 0.0        # Schulden − liquide Mittel (negativ = Netto-Cash)
    shares: float = 1.0          # Anzahl Aktien (verwässert)
    minority: float = 0.0


def project(inp: DCFInputs) -> pd.DataFrame:
    N = inp.years
    t = np.arange(1, N + 1)
    g = inp.growth_start + (inp.growth_end - inp.growth_start) * (t - 1) / max(N - 1, 1)
    rev = inp.revenue0 * np.cumprod(1 + g)
    m = inp.fcf_margin0 + (inp.target_margin - inp.fcf_margin0) * t / N
    fcf = rev * m
    df = 1 / (1 + inp.wacc) ** t
    return pd.DataFrame({"Jahr": t, "Wachstum": g, "Umsatz": rev, "FCF-Marge": m, "FCF": fcf, "Diskontfaktor": df, "Barwert FCF": fcf * df})


def dcf(inp: DCFInputs) -> dict:
    if inp.wacc <= inp.terminal_growth:
        raise ValueError("WACC muss grösser als die ewige Wachstumsrate sein")
    tab = project(inp)
    tv = tab["FCF"].iloc[-1] * (1 + inp.terminal_growth) / (inp.wacc - inp.terminal_growth)
    pv_tv = tv / (1 + inp.wacc) ** inp.years
    pv_fcf = float(tab["Barwert FCF"].sum())
    ev = pv_fcf + pv_tv
    eq = ev - inp.net_debt - inp.minority
    return {"table": tab, "pv_fcf": pv_fcf, "tv": float(tv), "pv_tv": float(pv_tv), "ev": float(ev), "equity": float(eq),
            "per_share": float(eq / inp.shares) if inp.shares else np.nan, "tv_share": float(pv_tv / ev) if ev else np.nan}


def reverse_dcf(price: float, inp: DCFInputs) -> dict:
    """Welches Umsatzwachstum (Jahr 1, linearer Übergang auf Endwachstum = ewiges Wachstum) preist der Markt ein?"""
    def f(g1):
        i = replace(inp, growth_start=g1, growth_end=min(g1, inp.terminal_growth) if g1 > inp.terminal_growth else g1)
        return dcf(i)["per_share"] - price
    lo, hi = -0.30, 0.80
    try:
        flo, fhi = f(lo), f(hi)
        if flo * fhi > 0:
            return {"ok": False, "reason": "Kein Wachstum im Intervall −30 % … +80 % erklärt den Kurs (bei diesen Margen/WACC)",
                    "value_at_lo": flo + price, "value_at_hi": fhi + price}
        g = brentq(f, lo, hi, xtol=1e-7)
        return {"ok": True, "implied_growth": float(g), "check": float(f(g) + price)}
    except ValueError as e:
        return {"ok": False, "reason": str(e)}


def capm_wacc(rf: float, beta: float, erp: float, cost_debt_pre_tax: float, tax: float, mcap: float, debt: float) -> dict:
    ke = rf + beta * erp
    kd = cost_debt_pre_tax * (1 - tax)
    v = mcap + debt
    we, wd = (mcap / v, debt / v) if v > 0 else (1.0, 0.0)
    return {"ke": ke, "kd_after_tax": kd, "we": we, "wd": wd, "wacc": we * ke + wd * kd}


def ddm(dps0: float, ke: float, g1: float, years1: int, g_terminal: float) -> dict:
    """Zweistufiges Dividend Discount Model. Einstufig (Gordon), wenn years1 = 0."""
    if dps0 is None or dps0 <= 0:
        return {"ok": False, "reason": "Keine Dividende – DDM nicht anwendbar"}
    if ke <= g_terminal:
        return {"ok": False, "reason": "Eigenkapitalkosten müssen über der ewigen Wachstumsrate liegen"}
    d, pv = dps0, 0.0
    rows = []
    for t in range(1, years1 + 1):
        d *= 1 + g1
        pv += d / (1 + ke) ** t
        rows.append({"Jahr": t, "Dividende": d, "Barwert": d / (1 + ke) ** t})
    tv = d * (1 + g_terminal) / (ke - g_terminal)
    pv_tv = tv / (1 + ke) ** years1
    return {"ok": True, "value": float(pv + pv_tv), "pv_dividends": float(pv), "pv_tv": float(pv_tv), "table": pd.DataFrame(rows)}


def sensitivity_grid(inp: DCFInputs, waccs: np.ndarray, gs: np.ndarray) -> pd.DataFrame:
    out = pd.DataFrame(index=[f"{w:.1%}" for w in waccs], columns=[f"{g:.1%}" for g in gs], dtype=float)
    for w in waccs:
        for g in gs:
            try:
                out.loc[f"{w:.1%}", f"{g:.1%}"] = dcf(replace(inp, wacc=w, terminal_growth=g))["per_share"]
            except ValueError:
                out.loc[f"{w:.1%}", f"{g:.1%}"] = np.nan
    return out


def tornado(inp: DCFInputs) -> pd.DataFrame:
    """Einfluss einzelner Annahmen auf den Wert je Aktie bei Variation (je ±): zeigt, welche Annahme am stärksten wirkt."""
    base = dcf(inp)["per_share"]
    tests = [("WACC ±1 Prozentpunkt", "wacc", 0.01), ("Ewiges Wachstum ±0,5 PP", "terminal_growth", 0.005),
             ("Umsatzwachstum (Start) ±2 PP", "growth_start", 0.02), ("Umsatzwachstum (Ende) ±1 PP", "growth_end", 0.01),
             ("Ziel-FCF-Marge ±2 PP", "target_margin", 0.02)]
    rows = []
    for label, attr, d in tests:
        try:
            lo = dcf(replace(inp, **{attr: getattr(inp, attr) - d}))["per_share"]
            hi = dcf(replace(inp, **{attr: getattr(inp, attr) + d}))["per_share"]
        except ValueError:
            continue
        rows.append({"Annahme": label, "Wert bei Abzug": lo, "Wert bei Zuschlag": hi, "Basis": base,
                     "Spannweite": abs(hi - lo), "Spannweite %": abs(hi - lo) / abs(base) if base else np.nan})
    return pd.DataFrame(rows).sort_values("Spannweite", ascending=False).reset_index(drop=True)


def scenario_values(inp: DCFInputs, bear: dict, bull: dict, probs=(0.25, 0.5, 0.25)) -> pd.DataFrame:
    sets = {"Pessimistisch": replace(inp, **bear), "Basis": inp, "Optimistisch": replace(inp, **bull)}
    rows = []
    for (name, i), p in zip(sets.items(), probs):
        r = dcf(i)
        rows.append({"Szenario": name, "Wert je Aktie": r["per_share"], "EV": r["ev"], "Wachstum Start": i.growth_start,
                     "Ziel-Marge": i.target_margin, "WACC": i.wacc, "Ewiges Wachstum": i.terminal_growth, "Gewicht": p})
    df = pd.DataFrame(rows)
    return df


def relative_valuation(company: dict, peers: pd.DataFrame, price: float) -> pd.DataFrame:
    """Impliziter Kurs aus Peer-Median-Multiples. company: eps, ebitda_ps, sales_ps, book_ps, net_debt_ps. peers: Spalten pe, ev_ebitda, ps, pb."""
    rows = []
    def add(name, mult_col, metric, convert):
        s = peers[mult_col].replace([np.inf, -np.inf], np.nan).dropna() if mult_col in peers else pd.Series(dtype=float)
        s = s[s > 0]
        if len(s) < 2 or metric is None or not np.isfinite(metric) or metric <= 0:
            rows.append({"Multiple": name, "Peer-Median": np.nan, "Anzahl Peers": len(s), "Impliziter Kurs": np.nan, "vs. Kurs": np.nan,
                         "Hinweis": "zu wenig Peer-Daten oder Kennzahl nicht positiv"})
            return
        med = float(s.median())
        implied = convert(med * metric)
        rows.append({"Multiple": name, "Peer-Median": med, "Anzahl Peers": len(s), "Impliziter Kurs": implied,
                     "vs. Kurs": implied / price - 1, "Hinweis": ""})
    add("KGV (P/E)", "pe", company.get("eps"), lambda x: x)
    add("EV/EBITDA", "ev_ebitda", company.get("ebitda_ps"), lambda x: x - (company.get("net_debt_ps") or 0))
    add("KUV (P/S)", "ps", company.get("sales_ps"), lambda x: x)
    add("KBV (P/B)", "pb", company.get("book_ps"), lambda x: x)
    return pd.DataFrame(rows)
