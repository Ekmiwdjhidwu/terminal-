"""Vergleich von bis zu 10 Wertpapieren: gleiche Berichtswährung, gleicher Zeitraum; Rendite in Original- und Berichtswährung."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import services as S
from ..analytics import montecarlo as mc, returns as R, risk as K
from . import charts, components as C, state, theme as T

PERIODS = {"1 Jahr": 1, "3 Jahre": 3, "5 Jahre": 5, "10 Jahre": 10, "15 Jahre": 15, "20 Jahre": 20, "Gemeinsame Historie (maximal)": None}


def _stats(total: pd.Series, rf: float) -> dict:
    r = R.daily_returns(total)
    c = R.cagr(total)
    vol = R.ann_vol(r)
    mdd = R.max_drawdown(total)["mdd"]
    return {"Gesamtrendite": float(total.iloc[-1] / total.iloc[0] - 1), "CAGR": c, "Volatilität": vol, "Max. Drawdown": mdd,
            "Sharpe": (c - rf) / vol if vol > 0 else np.nan, "Sortino": K.sortino(r, rf), "VaR 95 % (1 Tag)": K.var_hist(r, .95),
            "Bester Tag": float(r.max()), "Schlechtester Tag": float(r.min())}


def render() -> None:
    st.markdown("# Wertpapiervergleich")
    ccy = state.report_ccy()
    st.caption(f"Bis zu 10 Wertpapiere im **gleichen Zeitraum** und in **gleicher Berichtswährung ({ccy})**. Renditen werden zusätzlich in der Originalwährung ausgewiesen. "
               "Wechselkurse: Yahoo-Tageskurse, Umrechnung wird je Wertpapier dokumentiert.")
    insts = C.multi_picker("cmp", 10)
    if len(insts) < 2:
        st.info("Bitte mindestens zwei Wertpapiere erfassen.")
        return
    c1, c2, c3 = st.columns([2, 2, 3])
    per = c1.selectbox("Zeitraum", list(PERIODS), index=len(PERIODS) - 1)
    rets = c2.radio("Rendite", ["Gesamtrendite (inkl. Dividenden)", "Kursrendite"], horizontal=False)
    go_ = c3.button("Vergleich berechnen", type="primary")
    key = f"cmp|{','.join(i.symbol for i in insts)}|{per}|{ccy}|{rets}"
    if not go_ and st.session_state.get("cmp_key") != key:
        if "cmp_key" not in st.session_state:
            go_ = True
        else:
            st.info("Auswahl geändert – «Vergleich berechnen» drücken.")
            return
    st.session_state["cmp_key"] = key
    use_total = rets.startswith("Gesamt")
    loc, rep, fails = {}, {}, []
    with st.spinner("Lade Kursdaten …"):
        for i in insts:
            try:
                s_loc = state.cached_series(i.symbol, None, st.session_state.get("nonce", 0))
                s_rep = state.cached_series(i.symbol, ccy, st.session_state.get("nonce", 0)) if i.currency != ccy else s_loc
                loc[i.symbol], rep[i.symbol] = s_loc, s_rep
            except Exception as e:
                fails.append((i.symbol, str(e)))
    for sym, e in fails:
        st.error(f"{sym}: Daten nicht verfügbar – {e}")
    insts = [i for i in insts if i.symbol in rep]
    if len(insts) < 2:
        return
    pick = (lambda s: s.total) if use_total else (lambda s: s.price)
    starts = {i.symbol: pick(rep[i.symbol]).index[0] for i in insts}
    ends = {i.symbol: pick(rep[i.symbol]).index[-1] for i in insts}
    start, end = max(starts.values()), min(ends.values())
    yrs = PERIODS[per]
    if yrs:
        start = max(start, end - pd.DateOffset(years=yrs))
        limiting = [s for s in starts if starts[s] > end - pd.DateOffset(years=yrs)]
        if limiting:
            st.warning(f"Gewünschter Zeitraum ({per}) ist nicht für alle verfügbar – gekürzt auf {start:%d.%m.%Y}–{end:%d.%m.%Y}. Begrenzend: {', '.join(limiting)}.")
    else:
        lim = max(starts, key=starts.get)
        st.caption(f"Gemeinsame Historie {start:%d.%m.%Y}–{end:%d.%m.%Y} ({R.years_between(pick(rep[lim]).loc[start:end]):.1f} Jahre), begrenzt durch {lim} (Start {starts[lim]:%d.%m.%Y}).")
    if (end - start).days < 200:
        st.error("Gemeinsamer Zeitraum < 200 Tage – Vergleich nicht aussagekräftig.")
        return
    cut = lambda s: s.loc[start:end]
    rfr = {i.symbol: state.cached_rf(rep[i.symbol].currency)["rate"] for i in insts}
    rows_rep, rows_loc = [], []
    for i in insts:
        a = _stats(cut(pick(rep[i.symbol])), rfr[i.symbol])
        rows_rep.append({"Symbol": i.symbol, **a})
        b = _stats(cut(pick(loc[i.symbol])), state.cached_rf(i.currency)["rate"])
        rows_loc.append({"Symbol": i.symbol, "Währung": i.currency, **{k: b[k] for k in ("Gesamtrendite", "CAGR", "Volatilität", "Max. Drawdown")}})
    dfr, dfl = pd.DataFrame(rows_rep).set_index("Symbol"), pd.DataFrame(rows_loc).set_index("Symbol")
    t1, t2, t3, t4, t5, t6 = st.tabs(["Kennzahlen", "Verlauf", "Korrelation", "Jahresrenditen", "Monte-Carlo-Vergleich", "Kosten, Dividenden, Währung"])
    with t1:
        st.markdown(f"#### In Berichtswährung {ccy} (inkl. Wechselkurseffekt)")
        show = dfr.copy()
        for c in show.columns:
            show[c] = show[c].map(lambda v, c=c: T.fmt_num(v, 2) if c in ("Sharpe", "Sortino") else T.fmt_pct(v, 1 if "VaR" not in c and "Tag" not in c else 2))
        st.dataframe(show)
        st.markdown("#### In Originalwährung (ohne Wechselkurseffekt)")
        show2 = dfl.copy()
        for c in ("Gesamtrendite", "CAGR", "Volatilität", "Max. Drawdown"):
            show2[c] = show2[c].map(lambda v: T.fmt_pct(v, 1))
        st.dataframe(show2)
        diff = (dfr["CAGR"] - dfl["CAGR"]).rename("Wechselkurseffekt (CAGR, PP)")
        st.dataframe(diff.to_frame().assign(**{"Wechselkurseffekt (CAGR, PP)": diff.map(lambda v: T.fmt_pct(v, 2, sign=True))}))
        st.caption(f"Zeitraum {start:%d.%m.%Y}–{end:%d.%m.%Y}, {'Gesamtrendite' if use_total else 'Kursrendite'}. Sharpe/Sortino mit risikolosem Zins der jeweiligen Währung "
                   f"({', '.join(f'{rep[i.symbol].currency} {rfr[i.symbol]:.2%}' for i in insts[:1])} …). CAGR/Volatilität über den gemeinsamen Zeitraum.")
        best = dfr["Sharpe"].idxmax() if dfr["Sharpe"].notna().any() else None
        if best:
            st.caption(f"Höchste Sharpe Ratio im Zeitraum: {best} ({dfr.loc[best, 'Sharpe']:.2f}) – vergangene Kennzahlen sind keine Prognose.")
    with t2:
        series = {i.symbol: cut(pick(rep[i.symbol])) for i in insts}
        log = st.checkbox("Log-Skala", False, key="cmp_log")
        C.plot(charts.price_chart(series, f"Wertentwicklung in {ccy} (Start = 100)", log=log), "cmp_perf")
        C.plot(charts.drawdown_chart(series), "cmp_dd")
        C.plot(charts.vol_chart(series), "cmp_vol")
        sc = go.Figure()
        for k, i in enumerate(insts):
            sc.add_trace(go.Scatter(x=[dfr.loc[i.symbol, "Volatilität"] * 100], y=[dfr.loc[i.symbol, "CAGR"] * 100], mode="markers+text", text=[i.symbol], textposition="top center",
                                    marker=dict(size=13, color=T.PALETTE[k % 10]), showlegend=False))
        sc.update_layout(title=f"Rendite vs. Risiko ({ccy})", height=360, xaxis_title="Volatilität p.a. (%)", yaxis_title="CAGR (%)", hovermode="closest")
        st.plotly_chart(sc, key="cmp_sc")
    with t3:
        frame = pd.concat({s: v for s, v in series.items()}, axis=1, join="inner").dropna()
        m = R.resample_prices
        mp = pd.concat({s: m(frame[s], "M") for s in frame}, axis=1).dropna().pct_change().dropna()
        if len(mp) >= 12:
            C.plot(charts.corr_heat(mp.corr()), "cmp_corr")
            st.caption(f"Korrelation der Monatsrenditen in {ccy}, {len(mp)} Monate. Hohe Korrelation = geringe Diversifikation.")
        else:
            st.warning("Zu wenige gemeinsame Monate für eine Korrelationsmatrix.")
    with t4:
        yr = pd.concat({i.symbol: R.calendar_year_returns(series[i.symbol])["Rendite"] for i in insts}, axis=1)
        C.plot(charts.bars_multi(yr, f"Kalenderjahresrenditen in {ccy}", pct_scale=True, height=380), "cmp_yr")
        sh = yr.copy()
        sh.index = [f"{y}" for y in sh.index]
        st.dataframe(sh.apply(lambda c: c.map(lambda v: "—" if pd.isna(v) else T.fmt_pct(v, 1))))
        st.caption("Erstes und laufendes Jahr sind Teiljahre.")
    with t5:
        c1, c2, c3 = st.columns(3)
        mdl = c1.selectbox("Modell", ["bootstrap", "gbm", "block", "student_t"], format_func=lambda k: mc.MODELS[k], key="cmp_mdl")
        yrs_m = c2.selectbox("Horizont", [3, 5, 10, 15, 20, 30], index=2, key="cmp_h")
        amt = c3.number_input(f"Betrag ({ccy})", 100.0, 1e12, 10_000.0, 1000.0, key="cmp_amt", format="%.0f")
        rows, boxes = [], {}
        for i in insts:
            tot = rep[i.symbol].total
            info = state.cached_info(i.symbol)
            sd = dict(model=mdl, n_sims=10_000, years=float(yrs_m), seed=42, return_mode="shrink", prior_mean=S.prior_for(i, info), prior_sd=0.03, rf=rfr[i.symbol])
            res, fit = state.cached_mc(f"cmp|{i.symbol}|{ccy}|{tot.index[-1]}|{len(tot)}|{mdl}|{yrs_m}", tot, sd)
            if res is None:
                rows.append({"Symbol": i.symbol, "Hinweis": fit.reason})
                continue
            sc_ = mc.scenario_table(res, amt)
            pr_ = mc.probabilities(res)
            rows.append({"Symbol": i.symbol, **{r["Szenario"]: T.fmt_money(r["Endwert"], ccy) for _, r in sc_.iterrows()}, "P(Verlust)": T.fmt_pct(pr_["Verlust"], 1),
                         "P(Verdoppelung)": T.fmt_pct(pr_["Verdoppelung"], 1), "Hinweis": "; ".join(fit.warnings)})
            boxes[i.symbol] = res.final * amt
        st.dataframe(pd.DataFrame(rows).fillna(""), hide_index=True)
        if boxes:
            f = go.Figure()
            for k, (s, w) in enumerate(boxes.items()):
                f.add_trace(go.Box(y=w, name=s, boxpoints=False, marker_color=T.PALETTE[k % 10]))
            f.update_layout(title=f"Endvermögen nach {yrs_m} Jahren ({ccy}), konservative Renditeannahme", height=380, yaxis_type="log", showlegend=False)
            st.plotly_chart(f, key="cmp_mcbox")
        st.caption("Alle mit derselben Methodik (Bayes-Shrinkage zur Prior-Rendite der Anlageklasse, 10'000 Pfade, Seed 42). Simulation – keine Prognose.")
    with t6:
        rows = []
        for i in insts:
            info = state.cached_info(i.symbol)
            d = loc[i.symbol].prices.df
            dv = d.loc[d["Dividends"] > 0, "Dividends"]
            ttm = float(dv.loc[d.index[-1] - pd.DateOffset(years=1):].sum()) if len(dv) else 0.0
            dy = ttm / float(d["Close"].iloc[-1])
            fxv = np.nan
            if i.currency != ccy:
                a, b = R.daily_returns(cut(loc[i.symbol].total)), R.daily_returns(cut(rep[i.symbol].total))
                fxv = float((np.log1p(b) - np.log1p(a.reindex(b.index))).dropna().std() * np.sqrt(252))
            ter = info.get("netExpenseRatio") if "_error" not in info else None
            rows.append({"Symbol": i.symbol, "Handelswährung": i.currency, "Dividendenrendite (12 M)": T.fmt_pct(dy, 2) if len(dv) else "keine Ausschüttung",
                         "TER (Yahoo, %)": f"{ter:.2f}" if isinstance(ter, (int, float)) else "n/v",
                         "Wechselkurs-Volatilität": T.fmt_pct(fxv, 1) if not np.isnan(fxv) else "— (gleiche Währung)",
                         "Kursdaten ab": f"{loc[i.symbol].total.index[0]:%d.%m.%Y}", "Quelle": loc[i.symbol].prices.source})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("TER-Angaben stammen von Yahoo und können fehlen/veraltet sein (nicht scrapen von Fondsanbietern). Wechselkurs-Volatilität = Streuung der Differenz zwischen Berichts- und Originalwährungs-Rendite. "
                   "Die Fondsrendite in Originalwährung enthält die TER bereits.")
        with st.expander("Datenherkunft und Umrechnung je Wertpapier"):
            for i in insts:
                s_ = rep[i.symbol]
                st.markdown(f"**{i.symbol}** – {i.name}: {s_.prices.source}, Stand {s_.prices.fetched_at:%d.%m.%Y %H:%M} UTC. " + " ".join(s_.notes) + (f" Wechselkurs: {s_.fx_info.get('source', '')}" if s_.fx_info else ""))
    C.disclaimer()
