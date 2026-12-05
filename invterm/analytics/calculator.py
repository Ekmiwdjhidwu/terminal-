"""Investitionsrechner (CHF) mit Einmal-/Sparplan, Gebühren, TER, Inflation, Dividenden, Steuern und Wechselkurs.
Deterministischer Pfad + stochastische Szenarien (GBM / Student-t). Alle Annahmen sind Eingaben und werden ausgewiesen."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SCEN = [("Extrem pessimistisch", 1), ("Pessimistisch", 10), ("Basis (Median)", 50), ("Optimistisch", 90), ("Extrem optimistisch", 99)]


@dataclass
class CalcInputs:
    initial: float = 10_000.0
    monthly: float = 850.0
    yearly: float = 0.0
    years: float = 20.0
    ret: float = 0.06               # p.a.
    ret_basis: str = "geometrisch"  # geometrisch (Median-/CAGR-Pfad) | arithmetisch (Erwartungswert)
    vol: float = 0.15
    ter: float = 0.002
    entry_fee: float = 0.0          # % auf jede Einzahlung
    inflation: float = 0.015
    contrib_indexed: bool = False   # Einzahlungen steigen jährlich mit der Inflation
    dividend_yield: float = 0.0     # Anteil an der Gesamtrendite p.a. (zur Steuer-/Ausschüttungslogik)
    reinvest: bool = True
    tax_div: float = 0.0
    tax_cg: float = 0.0
    fx_drift: float = 0.0           # erwartete jährliche Änderung CHF je Handelswährung (+ = Fremdwährung wertet auf)
    fx_vol: float = 0.0
    fx_corr: float = 0.0
    fx_start: float = 1.0           # CHF je 1 Einheit Handelswährung (heute)
    local_ccy: str = "CHF"
    n_sims: int = 10_000
    dist: str = "gbm"               # gbm | student_t
    t_df: float = 5.0
    seed: int | None = 7


@dataclass
class CalcResult:
    inp: CalcInputs
    months: int
    paths: np.ndarray               # (n, months+1) CHF-Vermögen nominal (nach TER, vor Steuer am Ende), float32
    det_path: np.ndarray            # deterministischer Pfad CHF
    invested: np.ndarray            # kumulierte Einzahlungen (brutto), (months+1,)
    cash_paths: np.ndarray | None   # ausgeschüttete Dividenden kumuliert (nicht reinvestiert), (n,) final
    fx_paths: np.ndarray | None     # (n, months+1) CHF je Handelswährung
    det_fx: np.ndarray
    notes: list[str] = field(default_factory=list)


def _deposits(ci: CalcInputs, months: int) -> np.ndarray:
    t = np.arange(months)
    infl = (1 + ci.inflation) ** (t // 12) if ci.contrib_indexed else np.ones(months)
    dep = ci.monthly * infl
    dep = dep + np.where((t % 12 == 0) & (t > 0), ci.yearly * infl, 0.0)
    if months > 0:
        dep[0] += 0.0
    return dep


def _geo_from_input(ci: CalcInputs) -> float:
    """Geometrische (Median-)Jahresrendite aus der Eingabe."""
    if ci.ret_basis == "geometrisch":
        return ci.ret
    return float(np.exp(np.log1p(ci.ret) - ci.vol ** 2 / 2) - 1)


def run(ci: CalcInputs) -> CalcResult:
    months = int(round(ci.years * 12))
    if months < 1:
        raise ValueError("Laufzeit muss mindestens 1 Monat betragen")
    dep = _deposits(ci, months)
    g_geo = _geo_from_input(ci)
    mu_log_m = np.log1p(g_geo) / 12
    sig_m = ci.vol / np.sqrt(12)
    ter_f = (1 - ci.ter) ** (1 / 12)
    dm = ci.dividend_yield / 12
    keep_fee = 1 - ci.entry_fee
    notes: list[str] = []
    invested = np.concatenate([[ci.initial], ci.initial + np.cumsum(dep)])

    # deterministisch (ohne Volatilität)
    fx_det = ci.fx_start * np.exp(np.log1p(ci.fx_drift) / 12 * np.arange(months + 1))
    W = ci.initial * keep_fee
    det = [W]
    cash = 0.0
    r_det = np.expm1(mu_log_m)
    for t in range(months):
        W += dep[t] * keep_fee
        gr = (1 + r_det) * ter_f - 1
        W, cash = _step(W, gr, dm, ci, cash)
        W *= fx_det[t + 1] / fx_det[t]
        det.append(W)
    det_path = np.array(det)

    rng = np.random.default_rng(ci.seed)
    n = ci.n_sims
    if ci.vol > 0 or ci.fx_vol > 0:
        z = rng.standard_normal((n, months))
        if ci.dist == "student_t":
            nu = ci.t_df
            z = rng.standard_t(nu, size=(n, months)) * np.sqrt((nu - 2) / nu)
        r_log = mu_log_m + sig_m * z
        r = np.expm1(r_log)
        fxp = None
        if ci.fx_vol > 0 or ci.fx_drift != 0:
            zf = ci.fx_corr * z + np.sqrt(max(1 - ci.fx_corr ** 2, 0)) * rng.standard_normal((n, months))
            f_log = np.log1p(ci.fx_drift) / 12 + ci.fx_vol / np.sqrt(12) * zf
            fxp = np.concatenate([np.full((n, 1), ci.fx_start), ci.fx_start * np.exp(np.cumsum(f_log, axis=1))], axis=1)
        W = np.full(n, ci.initial * keep_fee)
        cashv = np.zeros(n)
        paths = np.empty((n, months + 1), dtype=np.float32)
        paths[:, 0] = W
        for t in range(months):
            W = W + dep[t] * keep_fee
            gr = (1 + r[:, t]) * ter_f - 1
            W, cashv = _step(W, gr, dm, ci, cashv)
            if fxp is not None:
                W = W * fxp[:, t + 1] / fxp[:, t]
            paths[:, t + 1] = W
        cash_final = cashv
    else:
        paths = np.tile(det_path.astype(np.float32), (1, 1))
        cash_final = np.array([cash])
        fxp = None
        notes.append("Volatilität = 0: es existiert nur der deterministische Pfad.")
    return CalcResult(ci, months, paths, det_path, invested, cash_final, fxp, fx_det, notes)


def _step(W, gr, dm, ci: CalcInputs, cash):
    """Ein Monat: Wertentwicklung mit Dividendenbehandlung. gr = Gesamtrendite (nach TER)."""
    if dm > 0:
        if ci.reinvest:
            W = W * (1 + gr - dm * ci.tax_div)
        else:
            div = W * dm
            cash = cash + div * (1 - ci.tax_div)
            W = W * (1 + gr - dm)
    else:
        W = W * (1 + gr)
    return W, cash


def final_table(res: CalcResult) -> pd.DataFrame:
    """Szenariotabelle: Endvermögen nominal/real, Gewinn, Steuern, Währungssicht."""
    ci = res.inp
    months = res.months
    inv = float(res.invested[-1])
    infl_f = (1 + ci.inflation) ** (months / 12)
    fin = res.paths[:, -1].astype(float)
    rows = []
    det_final = float(res.det_path[-1])
    items = [("Deterministisch (Eingabe-Rendite)", det_final, float(res.cash_paths[0]) if len(res.cash_paths) == 1 else 0.0, None)]
    if res.paths.shape[0] > 1:
        for name, pc in SCEN:
            v = float(np.percentile(fin, pc))
            idx = int(np.abs(fin - v).argmin())
            items.append((name, v, float(res.cash_paths[idx]), idx))
    for name, v, cashv, idx in items:
        tax = ci.tax_cg * max(0.0, v - inv)
        net = v - tax + cashv
        fxT = (res.fx_paths[idx, -1] if (res.fx_paths is not None and idx is not None) else res.det_fx[-1])
        rows.append({"Szenario": name, "Eingezahlt": inv, "Endvermögen (vor Steuer)": v, "Ausgeschüttete Dividenden": cashv,
                     "Steuer auf Gewinn": tax, "Endvermögen (nach Steuer)": net, "Gewinn/Verlust": net - inv,
                     "Rendite auf Einzahlung": net / inv - 1 if inv else np.nan,
                     "Real (Kaufkraft heute)": net / infl_f, "Real Gewinn/Verlust": net / infl_f - inv,
                     f"Endvermögen in {ci.local_ccy}": net / fxT if fxT else np.nan, "Wechselkurs Ende (CHF je Einheit)": fxT})
    return pd.DataFrame(rows)


def bands(res: CalcResult, pcts=(5, 25, 50, 75, 95)) -> pd.DataFrame:
    q = np.percentile(res.paths.astype(float), pcts, axis=0)
    df = pd.DataFrame(q.T, columns=[f"P{p}" for p in pcts], index=np.arange(res.months + 1) / 12)
    df["Eingezahlt"] = res.invested
    df["Deterministisch"] = res.det_path
    return df


def probabilities(res: CalcResult) -> dict:
    fin = res.paths[:, -1].astype(float)
    inv = res.invested[-1]
    infl_f = (1 + res.inp.inflation) ** (res.months / 12)
    return {"Verlust (nominal, Endvermögen < Einzahlungen)": float((fin < inv).mean()),
            "Realer Verlust (Kaufkraft < Einzahlungen)": float((fin / infl_f < inv).mean()),
            "Verdoppelung der Einzahlungen": float((fin >= 2 * inv).mean())}


def fee_burden(ci: CalcInputs) -> dict:
    """Gebührenbelastung auf dem deterministischen Pfad: Endvermögen mit vs. ohne TER/Einstiegsgebühr."""
    base = run(CalcInputs(**{**ci.__dict__, "n_sims": 1, "vol": 0.0, "fx_vol": 0.0}))
    free = run(CalcInputs(**{**ci.__dict__, "n_sims": 1, "vol": 0.0, "fx_vol": 0.0, "ter": 0.0, "entry_fee": 0.0}))
    only_ter = run(CalcInputs(**{**ci.__dict__, "n_sims": 1, "vol": 0.0, "fx_vol": 0.0, "entry_fee": 0.0}))
    b, f, t = float(base.det_path[-1]), float(free.det_path[-1]), float(only_ter.det_path[-1])
    return {"ohne Gebühren": f, "mit Gebühren": b, "Gebührenbelastung total": f - b, "davon TER": f - t,
            "davon Einstiegsgebühren": t - b, "Anteil am gebührenfreien Endvermögen": (f - b) / f if f else np.nan}


def fv_closed_form(initial: float, monthly: float, annual_rate: float, years: float) -> float:
    """Referenzformel (Einzahlung am Monatsanfang, monatliche Verzinsung gem. (1+r)^(1/12)) für Tests."""
    i = (1 + annual_rate) ** (1 / 12) - 1
    n = int(round(years * 12))
    if i == 0:
        return initial + monthly * n
    return initial * (1 + i) ** n + monthly * ((1 + i) ** n - 1) / i * (1 + i)
