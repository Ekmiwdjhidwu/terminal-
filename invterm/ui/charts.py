"""Plotly-Diagramme (alle interaktiv): Kurs, Vermögen, Monte-Carlo, Verteilungen, Drawdown, Volatilität, Gewichtungen,
Portfolio, Korrelationen, Bewertung, Sensitivität."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..analytics import montecarlo as mc
from ..analytics import returns as R
from . import theme as T


def _fig(title: str = "", height: int = 380, **kw) -> go.Figure:
    f = go.Figure()
    f.update_layout(title=title, height=height, **kw)
    return f


def price_chart(series: dict[str, pd.Series], title: str = "", log: bool = False, rebase: bool = True, height: int = 420,
                dividends: pd.Series | None = None, splits: pd.Series | None = None, yfmt: str = "") -> go.Figure:
    f = _fig(title, height)
    for i, (name, s) in enumerate(series.items()):
        y = s / s.iloc[0] * 100 if rebase else s
        f.add_trace(go.Scatter(x=s.index, y=y, name=name, mode="lines", line=dict(width=1.5, color=T.PALETTE[i % 10]),
                               hovertemplate="%{y:,.2f}"))
    if dividends is not None and len(dividends):
        ref = list(series.values())[0]
        d = dividends[dividends > 0]
        d = d[d.index.isin(ref.index)]
        base = ref.iloc[0] / 100 if rebase else 1
        f.add_trace(go.Scatter(x=d.index, y=ref.loc[d.index] / base, mode="markers", name="Dividende",
                               marker=dict(symbol="diamond", size=5, color=T.GOLD, opacity=.7),
                               text=[f"Dividende {v:.3f}" for v in d.values], hoverinfo="text+x"))
    if splits is not None and len(splits):
        ref = list(series.values())[0]
        sp = splits[splits > 0]
        sp = sp[sp.index.isin(ref.index)]
        base = ref.iloc[0] / 100 if rebase else 1
        f.add_trace(go.Scatter(x=sp.index, y=ref.loc[sp.index] / base, mode="markers", name="Split",
                               marker=dict(symbol="triangle-up", size=9, color=T.RED), text=[f"Split {v:g}:1" for v in sp.values],
                               hoverinfo="text+x"))
    f.update_yaxes(type="log" if log else "linear", title="Index (Start = 100)" if rebase else yfmt)
    f.update_xaxes(rangeslider=dict(visible=False))
    return f


def drawdown_chart(series: dict[str, pd.Series], title: str = "Drawdown", height: int = 280) -> go.Figure:
    f = _fig(title, height)
    for i, (n, s) in enumerate(series.items()):
        dd = R.drawdown_series(s)
        f.add_trace(go.Scatter(x=dd.index, y=dd * 100, name=n, fill="tozeroy" if len(series) == 1 else None, mode="lines",
                               line=dict(width=1, color=T.RED if len(series) == 1 else T.PALETTE[i % 10]),
                               fillcolor="rgba(240,97,109,0.25)", hovertemplate="%{y:.1f} %"))
    f.update_yaxes(title="%", ticksuffix=" %")
    return f


def vol_chart(series: dict[str, pd.Series], window: int = 63, height: int = 280) -> go.Figure:
    f = _fig(f"Rollierende Volatilität ({window} Handelstage, annualisiert)", height)
    for i, (n, s) in enumerate(series.items()):
        v = R.rolling_vol(s, window)
        f.add_trace(go.Scatter(x=v.index, y=v * 100, name=n, line=dict(width=1.2, color=T.PALETTE[i % 10]), hovertemplate="%{y:.1f} %"))
    f.update_yaxes(ticksuffix=" %")
    return f


def rolling_returns_chart(s: pd.Series, years=(1, 3, 5), height: int = 320) -> go.Figure:
    f = _fig("Rollierende Renditen (annualisiert)", height)
    for i, y in enumerate(years):
        r = R.rolling_return(s, y, annualize=True)
        if len(r):
            f.add_trace(go.Scatter(x=r.index, y=r * 100, name=f"{y} J.", line=dict(width=1.2, color=T.PALETTE[i]), hovertemplate="%{y:.1f} %"))
    f.add_hline(y=0, line=dict(color="#444", width=1))
    f.update_yaxes(ticksuffix=" %")
    return f


def return_hist(r: pd.Series, title: str, var95: float | None = None, cvar95: float | None = None, height: int = 300) -> go.Figure:
    f = _fig(title, height, hovermode="closest")
    f.add_trace(go.Histogram(x=r * 100, nbinsx=80, marker_color=T.GOLD, opacity=.8, name="Renditen"))
    if var95 is not None:
        f.add_vline(x=-var95 * 100, line=dict(color=T.RED, dash="dash"), annotation_text="VaR 95 %", annotation_font_color=T.RED)
    if cvar95 is not None:
        f.add_vline(x=-cvar95 * 100, line=dict(color=T.RED, dash="dot"), annotation_text="CVaR", annotation_position="bottom", annotation_font_color=T.RED)
    f.update_xaxes(ticksuffix=" %")
    return f


def year_bars(yr: pd.DataFrame, title: str = "Kalenderjahresrenditen", height: int = 300) -> go.Figure:
    f = _fig(title, height, hovermode="closest")
    v = yr["Rendite"] * 100
    f.add_trace(go.Bar(x=yr.index.astype(str) + np.where(yr["vollständig"], "", "*"), y=v, marker_color=[T.GREEN if x >= 0 else T.RED for x in v],
                       hovertemplate="%{y:.1f} %"))
    f.update_yaxes(ticksuffix=" %")
    return f


def monthly_heatmap(mr: pd.Series, height: int = 420) -> go.Figure:
    df = mr.to_frame("r")
    df["y"], df["m"] = df.index.year, df.index.month
    p = df.pivot(index="y", columns="m", values="r") * 100
    p.columns = ["Jan", "Feb", "Mär", "Apr", "Mai", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"][: len(p.columns)] if len(p.columns) == 12 else p.columns
    zmax = float(np.nanpercentile(np.abs(p.values), 95)) or 1
    f = _fig("Monatsrenditen (%)", height, hovermode="closest")
    f.add_trace(go.Heatmap(z=p.values, x=list(p.columns), y=p.index.astype(str), colorscale=[[0, T.RED], [0.5, T.SEC], [1, T.GREEN]],
                           zmin=-zmax, zmax=zmax, hovertemplate="%{y} %{x}: %{z:.1f} %<extra></extra>", colorbar=dict(ticksuffix=" %")))
    f.update_yaxes(autorange="reversed")
    return f


# ----------------------------------------------------------------------------------- Monte Carlo
def fan_chart(res: mc.MCResult, amount: float, ccy: str, title: str = "Vermögensentwicklung – Perzentilbänder", log: bool = False,
              show_paths: int = 25, height: int = 460, invested: np.ndarray | None = None) -> go.Figure:
    b = mc.band(res, (1, 5, 10, 25, 50, 75, 90, 95, 99)) * amount
    f = _fig(title, height)
    x = b.index
    for lo, hi, a in [("P1", "P99", .08), ("P5", "P95", .12), ("P10", "P90", .16), ("P25", "P75", .25)]:
        f.add_trace(go.Scatter(x=x, y=b[hi], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        f.add_trace(go.Scatter(x=x, y=b[lo], line=dict(width=0), fill="tonexty", fillcolor=f"rgba(242,177,52,{a})",
                               name=f"{lo[1:]}.–{hi[1:]}. Perzentil", hoverinfo="skip"))
    if show_paths:
        t = np.arange(res.months + 1) / 12
        for k in range(min(show_paths, res.sample_paths.shape[0])):
            f.add_trace(go.Scatter(x=t, y=res.sample_paths[k] * amount, mode="lines", line=dict(width=.5, color="rgba(228,236,250,0.18)"),
                                   showlegend=(k == 0), name="Einzelne Pfade", hoverinfo="skip"))
    f.add_trace(go.Scatter(x=x, y=b["P50"], name="Median", line=dict(width=2.2, color=T.GOLD), hovertemplate="%{y:,.0f}"))
    f.add_hline(y=amount, line=dict(color="#666", dash="dash", width=1), annotation_text="Einsatz", annotation_font_color=T.GREY)
    f.update_yaxes(type="log" if log else "linear", title=ccy, tickformat=",")
    f.update_xaxes(title="Jahre")
    return f


def final_hist(res: mc.MCResult, amount: float, ccy: str, height: int = 340) -> go.Figure:
    w = res.final * amount
    lo, hi = np.percentile(w, [0.5, 99.5])
    f = _fig("Wahrscheinlichkeitsverteilung des Endvermögens", height, hovermode="closest")
    f.add_trace(go.Histogram(x=np.clip(w, lo, hi), nbinsx=100, marker_color=T.GOLD, opacity=.8, histnorm="probability",
                             hovertemplate="%{x:,.0f}: %{y:.2%}<extra></extra>"))
    f.add_vline(x=amount, line=dict(color=T.RED, dash="dash"), annotation_text="Einsatz", annotation_font_color=T.RED)
    f.add_vline(x=float(np.median(w)), line=dict(color=T.TEXT, dash="dot"), annotation_text="Median", annotation_position="top")
    f.update_xaxes(title=ccy + " (0,5.–99,5. Pz. dargestellt)", tickformat=",")
    f.update_yaxes(tickformat=".1%", title="Wahrscheinlichkeit je Klasse")
    return f


def mdd_hist(res: mc.MCResult, height: int = 300) -> go.Figure:
    f = _fig("Verteilung des maximalen Drawdowns je Pfad", height, hovermode="closest")
    f.add_trace(go.Histogram(x=res.mdd * 100, nbinsx=60, marker_color=T.RED, opacity=.75, histnorm="probability"))
    f.update_xaxes(ticksuffix=" %")
    f.update_yaxes(tickformat=".0%")
    return f


def scenario_lines(res: mc.MCResult, amount: float, ccy: str, real_infl: float = 0.0, height: int = 420) -> go.Figure:
    b = mc.band(res, [p for _, p in mc.SCENARIOS]) * amount
    f = _fig("Mögliche Vermögensentwicklung – fünf Szenarien", height)
    cols = [T.RED, "#C48A6A", T.GOLD, "#8FB08A", T.GREEN]
    for (name, p), c in zip(mc.SCENARIOS, cols):
        y = b[f"P{p}"]
        if real_infl:
            y = y / (1 + real_infl) ** b.index
        f.add_trace(go.Scatter(x=b.index, y=y, name=f"{name} ({p}. Pz.)", line=dict(width=2 if name == "Basis" else 1.4, color=c), hovertemplate="%{y:,.0f}"))
    f.add_hline(y=amount, line=dict(color="#666", dash="dash"))
    f.update_yaxes(title=ccy + (" (real)" if real_infl else ""), tickformat=",")
    f.update_xaxes(title="Jahre")
    return f


def heat_table(piv: pd.DataFrame, title: str, fmt: str = ",.0f", height: int = 340) -> go.Figure:
    f = _fig(title, height, hovermode="closest")
    z = piv.values
    f.add_trace(go.Heatmap(z=np.log(np.clip(z, 1e-9, None)), x=list(piv.columns), y=[f"{i} J." for i in piv.index], text=z, texttemplate="%{text:" + fmt + "}",
                           colorscale=[[0, "#3a2321"], [0.5, T.SEC], [1, "#27382b"]], showscale=False,
                           hovertemplate="%{y} / %{x}: %{text:" + fmt + "}<extra></extra>"))
    f.update_yaxes(autorange="reversed")
    return f


# ------------------------------------------------------------------------------------ Struktur
def pie(s: pd.Series, title: str, height: int = 340, top: int = 12) -> go.Figure:
    s = s[s > 0].sort_values(ascending=False)
    if len(s) > top:
        s = pd.concat([s.iloc[:top], pd.Series({"Übrige": s.iloc[top:].sum()})])
    f = _fig(title, height, hovermode="closest")
    f.add_trace(go.Pie(labels=list(s.index), values=list(s.values * 100), hole=.55, sort=False, textinfo="label+percent",
                       marker=dict(colors=T.PALETTE * 3, line=dict(color=T.CARD, width=2)), textfont=dict(size=10), hovertemplate="%{label}: %{value:.1f} %<extra></extra>"))
    f.update_layout(showlegend=False)
    return f


def bar_h(s: pd.Series, title: str, height: int = 340, suffix: str = " %", scale: float = 100) -> go.Figure:
    s = s.sort_values()
    f = _fig(title, height, hovermode="closest")
    f.add_trace(go.Bar(x=s.values * scale, y=list(s.index), orientation="h", marker_color=T.GOLD, hovertemplate="%{x:.2f}" + suffix + "<extra></extra>"))
    f.update_xaxes(ticksuffix=suffix)
    return f


def corr_heat(c: pd.DataFrame, height: int = 420) -> go.Figure:
    f = _fig("Korrelationsmatrix (Tagesrenditen)", height, hovermode="closest")
    f.add_trace(go.Heatmap(z=c.values, x=list(c.columns), y=list(c.index), zmin=-1, zmax=1, text=np.round(c.values, 2), texttemplate="%{text}",
                           colorscale=[[0, T.RED], [0.5, T.SEC], [1, T.GOLD]], hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>"))
    f.update_yaxes(autorange="reversed")
    return f


def frontier(df: pd.DataFrame, marks: dict[str, tuple[float, float]], height: int = 440) -> go.Figure:
    f = _fig("Risiko/Rendite zufälliger Gewichtungen vs. Ihre Portfolios (historische Schätzer)", height, hovermode="closest")
    f.add_trace(go.Scattergl(x=df["Volatilität"] * 100, y=df["Rendite"] * 100, mode="markers", marker=dict(size=4, color=df["Sharpe"], colorscale=[[0, T.LINE], [1, T.GOLD]],
                             showscale=True, colorbar=dict(title="Sharpe")), name="Zufällige Portfolios", hoverinfo="skip"))
    for i, (n, (v, r)) in enumerate(marks.items()):
        f.add_trace(go.Scatter(x=[v * 100], y=[r * 100], mode="markers+text", text=[n], textposition="top center", name=n,
                               marker=dict(size=13, symbol="diamond", color=T.PALETTE[(i + 1) % 10], line=dict(color="white", width=1))))
    f.update_xaxes(title="Volatilität p.a.", ticksuffix=" %")
    f.update_yaxes(title="CAGR (hist.)", ticksuffix=" %")
    return f


# ---------------------------------------------------------------------------------- Bewertung
def football_field(rows: list[tuple[str, float, float, float]], price: float, ccy: str, height: int = 340) -> go.Figure:
    """rows: (Methode, Low, Mid, High)"""
    f = _fig("Bewertungsspannen je Methode vs. aktueller Kurs", height, hovermode="closest")
    for i, (n, lo, mid, hi) in enumerate(rows):
        f.add_trace(go.Bar(y=[n], x=[hi - lo], base=[lo], orientation="h", marker_color="rgba(242,177,52,0.45)", showlegend=False,
                           hovertemplate=f"{n}: {lo:,.2f} – {hi:,.2f}<extra></extra>"))
        f.add_trace(go.Scatter(y=[n], x=[mid], mode="markers", marker=dict(color=T.GOLD, size=10, symbol="diamond"), showlegend=False,
                               hovertemplate=f"Mitte: {mid:,.2f}<extra></extra>"))
    f.add_vline(x=price, line=dict(color=T.TEXT, dash="dash"), annotation_text=f"Kurs {price:,.2f}")
    f.update_xaxes(title=ccy)
    f.update_layout(barmode="overlay")
    return f


def sensitivity_heat(grid: pd.DataFrame, price: float, height: int = 360) -> go.Figure:
    f = _fig("Sensitivität: Wert je Aktie (WACC × ewiges Wachstum)", height, hovermode="closest")
    z = grid.values.astype(float)
    f.add_trace(go.Heatmap(z=(z / price - 1) * 100, x=list(grid.columns), y=list(grid.index), text=z, texttemplate="%{text:.1f}",
                           colorscale=[[0, T.RED], [0.5, T.SEC], [1, T.GREEN]], zmid=0, colorbar=dict(title="vs. Kurs %", ticksuffix=" %"),
                           hovertemplate="WACC %{y}, g %{x}: %{text:.2f}<extra></extra>"))
    f.update_xaxes(title="Ewiges Wachstum")
    f.update_yaxes(title="WACC", autorange="reversed")
    return f


def tornado_chart(t: pd.DataFrame, height: int = 320) -> go.Figure:
    f = _fig("Tornado: Einfluss der Annahmen auf den Wert je Aktie", height, hovermode="closest")
    base = t["Basis"].iloc[0]
    tt = t.iloc[::-1]
    for col, c in (("Wert bei Abzug", T.PALETTE[1]), ("Wert bei Zuschlag", T.GOLD)):
        f.add_trace(go.Bar(y=tt["Annahme"], x=tt[col] - base, base=base, orientation="h", name=col, marker_color=c, opacity=.85,
                           hovertemplate="%{customdata:.2f}<extra></extra>", customdata=tt[col]))
    f.update_layout(barmode="overlay")
    f.add_vline(x=base, line=dict(color=T.TEXT, width=1))
    return f


def bars_multi(df: pd.DataFrame, title: str, height: int = 320, yfmt: str = "", pct_scale: bool = False) -> go.Figure:
    f = _fig(title, height, hovermode="x unified")
    for i, c in enumerate(df.columns):
        y = df[c] * 100 if pct_scale else df[c]
        f.add_trace(go.Bar(x=df.index.year if hasattr(df.index, "year") else df.index, y=y, name=c, marker_color=T.PALETTE[i % 10]))
    f.update_layout(barmode="group")
    if pct_scale:
        f.update_yaxes(ticksuffix=" %")
    return f


def lines_multi(df: pd.DataFrame, title: str, height: int = 320, pct_scale: bool = True) -> go.Figure:
    f = _fig(title, height)
    for i, c in enumerate(df.columns):
        y = df[c] * 100 if pct_scale else df[c]
        f.add_trace(go.Scatter(x=df.index, y=y, name=c, mode="lines+markers", line=dict(width=1.6, color=T.PALETTE[i % 10])))
    if pct_scale:
        f.update_yaxes(ticksuffix=" %")
    return f


def wealth_calc(bands: pd.DataFrame, ccy: str, log: bool = False, height: int = 460) -> go.Figure:
    f = _fig("Vermögensentwicklung mit Einzahlungen", height)
    x = bands.index
    for lo, hi, a in [("P5", "P95", .13), ("P25", "P75", .26)]:
        f.add_trace(go.Scatter(x=x, y=bands[hi], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        f.add_trace(go.Scatter(x=x, y=bands[lo], line=dict(width=0), fill="tonexty", fillcolor=f"rgba(242,177,52,{a})", name=f"{lo[1:]}.–{hi[1:]}. Pz.", hoverinfo="skip"))
    f.add_trace(go.Scatter(x=x, y=bands["P50"], name="Median", line=dict(color=T.GOLD, width=2.2), hovertemplate="%{y:,.0f}"))
    f.add_trace(go.Scatter(x=x, y=bands["Deterministisch"], name="Deterministisch", line=dict(color=T.PALETTE[1], width=1.4, dash="dot"), hovertemplate="%{y:,.0f}"))
    f.add_trace(go.Scatter(x=x, y=bands["Eingezahlt"], name="Eingezahltes Kapital", line=dict(color=T.GREY, width=1.4, dash="dash"), hovertemplate="%{y:,.0f}"))
    f.update_yaxes(type="log" if log else "linear", title=ccy, tickformat=",")
    f.update_xaxes(title="Jahre")
    return f


def period_bars(tab: pd.DataFrame, height: int = 260) -> go.Figure:
    """Balken der Rendite p.a. je Zeitraum (Zeiträume ab 1 Jahr; kürzere sind nicht annualisierbar/vergleichbar)."""
    t = tab.dropna(subset=["p.a."])
    f = _fig("", height, hovermode="closest", margin=dict(l=40, r=10, t=10, b=60))
    f.add_trace(go.Bar(x=[z.split(" (")[0].replace("Gesamte Historie", "Gesamt") for z in t["Zeitraum"]], y=t["p.a."] * 100,
                       marker_color=[T.GOLD if v >= 0 else T.RED for v in t["p.a."]], hovertemplate="%{x}: %{y:.1f} % p.a.<extra></extra>"))
    f.update_yaxes(ticksuffix=" %")
    return f


def donut(value: float, label: str, height: int = 260, color: str = None) -> go.Figure:
    """Ringanzeige für einen Anteil 0..1 (z. B. Anteil positiver Monate)."""
    v = float(np.clip(value, 0, 1)) * 100
    f = _fig("", height, hovermode="closest", margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
    f.add_trace(go.Pie(values=[v, 100 - v], hole=.72, sort=False, direction="clockwise", textinfo="none", hoverinfo="skip",
                       marker=dict(colors=[color or T.CYAN, T.SEC], line=dict(color=T.CARD, width=2))))
    f.add_annotation(text=f"<b>{v:.0f} %</b><br><span style='font-size:11px;color:{T.GREY}'>{label}</span>", showarrow=False, font=dict(size=24, color=T.TEXT))
    return f
