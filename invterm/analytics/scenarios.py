"""Mehrjährige Renditeanalyse: Einmalanlage × Zeithorizont × 5 Szenarien (aus Monte-Carlo-Perzentilen)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import montecarlo as mc

HORIZONS = [1, 3, 5, 10, 15, 20, 30]
AMOUNTS = [1_000, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000]


def lump_sum_matrix(res: mc.MCResult, amounts: list[float], horizons: list[float], inflation: float = 0.0,
                    cost_pa: float = 0.0) -> pd.DataFrame:
    """Lange Tabelle: Betrag, Horizont, Szenario, Perzentil, Endwert nominal/real, Gewinn, CAGR, Verlustwahrscheinlichkeit."""
    rows = []
    for h in horizons:
        m = int(round(h * 12))
        if m > res.months:
            continue
        col = mc._col(res, m)
        mm = int(res.record_months[col])
        w = res.wealth_rec[:, col].astype(float) * (1 - cost_pa) ** (mm / 12)
        p_loss = float((w < 1).mean())
        for name, pc in mc.SCENARIOS:
            mult = float(np.percentile(w, pc))
            for a in amounts:
                end = a * mult
                rows.append({"Betrag": a, "Horizont (J)": h, "Szenario": name, "Perzentil": pc, "Multiple": mult,
                             "Endwert": end, "Gewinn/Verlust": end - a, "Rendite gesamt": mult - 1,
                             "CAGR": mult ** (1 / h) - 1, "Endwert real": end / (1 + inflation) ** h,
                             "P(Verlust)": p_loss})
    return pd.DataFrame(rows)


def pivot_for_amount(df: pd.DataFrame, amount: float, value: str = "Endwert") -> pd.DataFrame:
    sub = df[df["Betrag"] == amount]
    order = [s for s, _ in mc.SCENARIOS]
    p = sub.pivot(index="Horizont (J)", columns="Szenario", values=value)
    return p[[c for c in order if c in p.columns]]
