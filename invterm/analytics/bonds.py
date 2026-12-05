"""Anleihenanalyse: Preis, YTM, Duration, Convexity, Zinsszenarien, Kreditspread. QuantLib-Gegenprobe wenn installiert."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta
from scipy.optimize import brentq


@dataclass
class Bond:
    coupon: float            # Nominalzins p.a. (Dezimal), bezogen auf Nennwert
    maturity: date
    settlement: date
    freq: int = 2            # Zahlungen pro Jahr
    face: float = 100.0


def schedule(b: Bond) -> tuple[list[date], date, date]:
    """Kuponzahlungstage > Settlement (aufsteigend), vorheriger und nächster Kupon (Actual/Actual-ICMA-Konvention)."""
    step = 12 // b.freq
    dates = []
    d, k = b.maturity, 0
    while d > b.settlement:
        dates.append(d)
        k += 1
        d = b.maturity - relativedelta(months=step * k)
    prev = d
    dates.sort()
    return dates, prev, dates[0]


def cashflows(b: Bond) -> tuple[np.ndarray, np.ndarray, float]:
    """(Perioden bis Zahlung (inkl. Bruchteil), Zahlungen, aufgelaufener Zins in Währungseinheiten bei Face)."""
    dates, prev, nxt = schedule(b)
    frac_next = (nxt - b.settlement).days / max((nxt - prev).days, 1)   # Anteil der Periode bis zum nächsten Kupon
    periods = np.array([frac_next + i for i in range(len(dates))])
    cf = np.full(len(dates), b.face * b.coupon / b.freq)
    cf[-1] += b.face
    accrued = b.face * b.coupon / b.freq * (1 - frac_next)
    return periods, cf, accrued


def dirty_price(b: Bond, y: float) -> float:
    per, cf, _ = cashflows(b)
    return float((cf / (1 + y / b.freq) ** per).sum())


def clean_price(b: Bond, y: float) -> float:
    return dirty_price(b, y) - cashflows(b)[2]


def ytm_from_clean(b: Bond, clean: float) -> float:
    target = clean + cashflows(b)[2]
    f = lambda y: dirty_price(b, y) - target
    return float(brentq(f, -0.5, 5.0, xtol=1e-12))


def risk_measures(b: Bond, y: float) -> dict:
    per, cf, acc = cashflows(b)
    disc = (1 + y / b.freq) ** per
    pv = cf / disc
    P = pv.sum()
    t = per / b.freq
    mac = float((t * pv).sum() / P)
    mod = mac / (1 + y / b.freq)
    conv = float((t * (t + 1 / b.freq) * pv).sum() / (P * (1 + y / b.freq) ** 2))
    return {"dirty": float(P), "clean": float(P - acc), "accrued": float(acc), "macaulay": mac, "modified": float(mod),
            "convexity": conv, "dv01": float(mod * P / 10_000), "years_to_maturity": float((b.maturity - b.settlement).days / 365.25)}


def scenario_table(b: Bond, y: float, shifts_bp=(-200, -100, -50, 0, 50, 100, 200, 300)) -> pd.DataFrame:
    base = dirty_price(b, y)
    m = risk_measures(b, y)
    rows = []
    for s in shifts_bp:
        dy = s / 10_000
        full = dirty_price(b, y + dy)
        approx = base * (1 - m["modified"] * dy + 0.5 * m["convexity"] * dy ** 2)
        rows.append({"Zinsänderung (bp)": s, "Rendite": y + dy, "Preis (voll, dirty)": full, "Δ Preis %": full / base - 1,
                     "Näherung Dur+Conv %": approx / base - 1, "Näherungsfehler (PP)": (approx - full) / base})
    return pd.DataFrame(rows)


def credit_spread(ytm: float, curve: pd.DataFrame, years: float, recovery: float = 0.4) -> dict:
    """Spread zur risikolosen Kurve (lineare Interpolation) und marktimplizierte jährliche Ausfallwahrscheinlichkeit (Näherung λ ≈ s/(1−R))."""
    x, yv = curve["Laufzeit (J)"].values, curve["Rendite %"].values / 100
    rf = float(np.interp(years, x, yv))
    spread = ytm - rf
    return {"rf": rf, "spread": spread, "implied_pd": max(spread, 0) / (1 - recovery) if recovery < 1 else np.nan, "recovery": recovery}


def quantlib_check(b: Bond, clean: float) -> dict | None:
    """Gegenprobe mit QuantLib (Actual/Actual ICMA). Gibt None zurück, wenn QuantLib nicht installiert ist."""
    try:
        import QuantLib as ql
    except Exception:
        return None
    qd = lambda d: ql.Date(d.day, d.month, d.year)
    ql.Settings.instance().evaluationDate = qd(b.settlement)
    freq = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}[b.freq]
    issue = qd(b.maturity - relativedelta(years=30)) if (b.maturity - b.settlement).days < 365 * 30 else qd(b.settlement - relativedelta(years=1))
    sched = ql.MakeSchedule(issue, qd(b.maturity), ql.Period(freq), calendar=ql.NullCalendar(),
                            convention=ql.Unadjusted, terminalDateConvention=ql.Unadjusted, rule=ql.DateGeneration.Backward)
    dc = ql.ActualActual(ql.ActualActual.ISMA, sched)
    bond = ql.FixedRateBond(0, b.face, sched, [b.coupon], dc)
    y = ql.BondFunctions.bondYield(bond, ql.BondPrice(clean, ql.BondPrice.Clean), dc, ql.Compounded, freq)
    rate = ql.InterestRate(y, dc, ql.Compounded, freq)
    return {"ytm": float(y), "macaulay": ql.BondFunctions.duration(bond, rate, ql.Duration.Macaulay),
            "modified": ql.BondFunctions.duration(bond, rate, ql.Duration.Modified),
            "convexity": ql.BondFunctions.convexity(bond, rate), "accrued": ql.BondFunctions.accruedAmount(bond)}


def parse_date(x) -> date:
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    return pd.to_datetime(x).date()
