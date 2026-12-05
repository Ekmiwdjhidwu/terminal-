"""Risikoanalyse: VaR/CVaR, Kennzahlen, Beta/Korrelation, Drawdown-Episoden, Stresstests (historisch & hypothetisch)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import services as S
from ..analytics import returns as R, risk as K
from . import charts, components as C, state, theme as T

BENCHES = {"S&P 500 (^GSPC)": "^GSPC", "SMI (^SSMI)": "^SSMI", "Euro Stoxx 50 (^STOXX50E)": "^STOXX50E", "DAX (^GDAXI)": "^GDAXI", "FTSE 100 (^FTSE)": "^FTSE",
           "Nikkei 225 (^N225)": "^N225", "MSCI World Proxy (URTH)": "URTH", "Nasdaq 100 (^NDX)": "^NDX"}
CORR_SET = {"S&P 500": "^GSPC", "SMI": "^SSMI", "Euro Stoxx 50": "^STOXX50E", "Nikkei 225": "^N225", "Gold (GLD)": "GLD", "US-Staatsanleihen 7-10J (IEF)": "IEF", "Rohöl-ETF (USO)": "USO"}


def render() -> None:
    st.markdown("# Risikoanalyse")
    inst = C.require_instrument()
    if inst is None:
        return
    ccy = state.report_ccy()
    local = C.get_series(inst, None)
    if local is None:
        return
    C.header(inst, local)
    views = {inst.currency: local}
    if inst.currency != ccy:
        rep = C.get_series(inst, ccy)
        if rep is not None:
            views[ccy] = rep
    basis = st.radio("Währungsbasis der Risikokennzahlen", list(views), horizontal=True,
                     format_func=lambda c: f"{c} ({'Originalwährung' if c == inst.currency else 'Berichtswährung, inkl. Wechselkursrisiko'})")
    ser = views[basis]
    total = ser.total
    rf = state.cached_rf(ser.currency)
    r = R.daily_returns(total)
    if len(r) < 60:
        st.error("Zu wenig Kursdaten (< 60 Handelstage) für eine Risikoanalyse.")
        return
    if len(r) < 500:
        st.warning(f"Kurze Historie ({len(r)} Handelstage): historische VaR-Werte sind nur eingeschränkt belastbar.")
    st.caption(f"Datenbasis: {total.index[0]:%d.%m.%Y}–{total.index[-1]:%d.%m.%Y}, {len(r)} Tagesrenditen in {ser.currency}, Gesamtrendite. Risikoloser Zins {T.fmt_pct(rf['rate'])} ({rf['source']}).")
    rt = K.ratios(total, rf["rate"])
    cols = st.columns(6)
    cols[0].metric("Volatilität p.a.", T.fmt_pct(rt["Volatilität p.a."]))
    cols[1].metric("Max. Drawdown", T.fmt_pct(rt["Max. Drawdown"]))
    cols[2].metric("Sharpe", T.fmt_num(rt["Sharpe (arithm. Überrendite)"], 2))
    cols[3].metric("Sortino", T.fmt_num(rt["Sortino"], 2))
    cols[4].metric("Calmar", T.fmt_num(rt["Calmar (CAGR / |MDD|)"], 2))
    cols[5].metric("CAGR", T.fmt_pct(rt["CAGR"]))
    t1, t2, t3, t4, t5 = st.tabs(["Value at Risk", "Beta & Korrelation", "Drawdowns", "Stresstests", "Verteilung"])
    with t1:
        amount = st.number_input(f"Positionsgrösse ({ser.currency})", 100.0, 1e12, 100_000.0, 10_000.0, format="%.0f", key="risk_amt")
        vt = K.var_table(r)
        show = vt.copy()
        show["Haltedauer"] = show["Haltedauer (Handelstage)"].map({1: "1 Tag", 5: "1 Woche", 21: "1 Monat", 63: "3 Monate", 252: "1 Jahr"})
        show["Konfidenz"] = show["Konfidenz"].map(lambda a: f"{a:.0%}")
        out = show[["Haltedauer", "Konfidenz"]].copy()
        for c in ["VaR historisch", "CVaR historisch", "VaR Normal (√h)", "VaR Cornish-Fisher (√h)"]:
            out[c] = [("n/v" if pd.isna(v) else f"{T.fmt_pct(v, 2)} ({T.fmt_money(v * amount, ser.currency)})") for v in vt[c]]
        out["Beobachtungen"] = vt["Beobachtungen"]
        st.dataframe(out, hide_index=True)
        st.caption("VaR = Verlust, der mit der Konfidenz nicht überschritten wird; CVaR = durchschnittlicher Verlust jenseits des VaR. Historisch: überlappende Haltedauer-Renditen "
                   "(n/v bei zu wenig Daten für die Konfidenz); parametrisch: Normalverteilung bzw. Cornish-Fisher (Schiefe/Kurtosis) mit √h-Skalierung. VaR sagt nichts über den schlimmsten Fall.")
        fig = charts.return_hist(r, "Tagesrenditen mit VaR/CVaR (95 %)", K.var_hist(r, .95), K.cvar_hist(r, .95))
        C.plot(fig, "risk_hist")
    with t2:
        c1, c2, c3 = st.columns([3, 2, 2])
        dflt = S.bench_for(inst)
        names = list(BENCHES)
        idx = next((i for i, n in enumerate(names) if BENCHES[n] == dflt[0]), names.index("MSCI World Proxy (URTH)"))
        bn = c1.selectbox("Benchmark", names, index=idx, key="risk_bench")
        custom = c1.text_input("… oder eigenes Benchmark-Symbol", key="risk_bench_c")
        bsym = custom.strip() or BENCHES[bn]
        freq = c2.selectbox("Rendite-Intervall", ["W", "D", "M"], format_func={"D": "Täglich", "W": "Wöchentlich", "M": "Monatlich"}.get, key="risk_freq")
        bcur = c3.radio("Benchmark in", ["Währung des Wertpapiers"], key="risk_bcur")
        beta = None
        try:
            b = state.cached_series(bsym, ser.currency, st.session_state.get("nonce", 0))
            bs = K.beta_stats(total, b.total, freq)
            if not bs["ok"]:
                st.warning(bs["reason"])
            else:
                beta = bs["beta"]
                cols = st.columns(5)
                cols[0].metric("Beta", f"{bs['beta']:.2f}", help=f"Standardfehler {bs['beta_se']:.2f}; n = {bs['n']}")
                cols[1].metric("Korrelation", f"{bs['corr']:.2f}")
                cols[2].metric("R²", f"{bs['r2']:.2f}")
                cols[3].metric("Alpha p.a. (roh)", T.fmt_pct(bs["alpha_ann"], 2, sign=True))
                cols[4].metric("Tracking Error p.a.", T.fmt_pct(bs["tracking_error"]))
                st.caption(f"Regression der Wertpapierrenditen auf «{bsym}» (umgerechnet in {ser.currency}), {bs['n']} {'Wochen' if freq == 'W' else 'Tage' if freq == 'D' else 'Monate'}, "
                           f"{bs['start']:%m/%Y}–{bs['end']:%m/%Y}. Alpha ist unbereinigt und statistisch kaum belastbar. Beta ± {bs['beta_se']:.2f} (1 Standardfehler).")
        except Exception as e:
            st.error(f"Benchmark «{bsym}» nicht verfügbar: {e}")
        st.session_state["risk_beta"] = beta
        st.markdown("#### Korrelationen mit Referenzanlagen")
        series = {inst.symbol: total}
        fails = []
        for n, s in CORR_SET.items():
            try:
                series[n] = state.cached_series(s, ser.currency, st.session_state.get("nonce", 0)).total
            except Exception as e:
                fails.append(n)
        mp = pd.concat([R.resample_prices(v, "M") for v in series.values()], axis=1, join="inner").dropna().pct_change().dropna()
        mp.columns = list(series)
        if len(mp) >= 24:
            C.plot(charts.corr_heat(mp.corr()), "risk_corr")
            st.caption(f"Monatsrenditen in {ser.currency}, {len(mp)} gemeinsame Monate ({mp.index[0]:%m/%Y}–{mp.index[-1]:%m/%Y})."
                       + (f" Nicht verfügbar: {', '.join(fails)}." if fails else ""))
        else:
            st.warning("Zu wenige gemeinsame Monate für eine Korrelationsmatrix.")
        roll = pd.concat([R.resample_prices(total, "W"), R.resample_prices(b.total, "W")], axis=1, join="inner").dropna().pct_change().dropna() if beta is not None else None
        if roll is not None and len(roll) > 80:
            roll.columns = ["a", "b"]
            rb = roll.a.rolling(52).cov(roll.b) / roll.b.rolling(52).var()
            f = go.Figure(go.Scatter(x=rb.index, y=rb, line=dict(color=T.GOLD)))
            f.add_hline(y=1, line=dict(color="#666", dash="dash"))
            f.update_layout(title="Rollierendes Beta (52 Wochen)", height=280)
            st.plotly_chart(f, key="risk_rollbeta")
    with t3:
        C.plot(charts.drawdown_chart({inst.symbol: total}), "risk_dd")
        ep = K.drawdown_episodes(total, 8)
        if len(ep):
            e = ep.copy()
            e["Max. Verlust"] = e["Max. Verlust"].map(lambda v: T.fmt_pct(v, 1))
            for c in ("Beginn", "Tiefpunkt", "Erholt"):
                e[c] = e[c].map(lambda d: "nicht erholt" if pd.isna(d) else f"{d:%d.%m.%Y}")
            st.dataframe(e, hide_index=True)
        C.plot(charts.vol_chart({inst.symbol: total}), "risk_vol")
    with t4:
        st.markdown("#### Historische Krisen")
        locb = local.total
        try:
            bench = state.cached_series("^GSPC", None, st.session_state.get("nonce", 0)).total
        except Exception:
            bench = None
        ct = K.crisis_table(locb, bench, st.session_state.get("risk_beta"))
        e = ct.copy()
        for c in ("Wertpapier (gemessen)", "Max. Drawdown im Fenster", "Benchmark", "Beta-Schätzung"):
            e[c] = e[c].map(lambda v: "—" if pd.isna(v) else T.fmt_pct(v, 1))
        st.dataframe(e, hide_index=True)
        st.caption(f"Gemessen in Handelswährung ({inst.currency}), nur wenn die Kursdaten das Fenster abdecken. Sonst wird – klar als «geschätzt» markiert – Beta × S&P-500-Rendite verwendet "
                   "(grobe Näherung; Benchmark in USD, Wechselkurseffekte nicht enthalten). Wechselkurs-Historie liegt nur ab ca. 2003 vor.")
        st.markdown("#### Hypothetische Szenarien")
        amt = st.number_input(f"Positionsgrösse ({ser.currency})", 100.0, 1e12, 100_000.0, 10_000.0, format="%.0f", key="risk_amt2")
        fxe = 0.0
        if inst.currency != "CHF" and ccy == "CHF":
            fxe = st.slider("Ungesicherter Fremdwährungsanteil (%)", 0, 100, 100, 5) / 100
        elif inst.currency != ccy:
            fxe = st.slider(f"Ungesicherter Anteil in {inst.currency} (%)", 0, 100, 100, 5) / 100
        ht = K.hypothetical_table(st.session_state.get("risk_beta"), amt, fxe)
        e = ht.copy()
        e["Geschätzte Rendite"] = e["Geschätzte Rendite"].map(lambda v: T.fmt_pct(v, 1))
        e["Betrag"] = e["Betrag"].map(lambda v: T.fmt_money(v, ser.currency))
        st.dataframe(e, hide_index=True)
        C.tip("Hypothetische Szenarien sind lineare Näherungen mit dem oben geschätzten Beta (1,0 falls nicht verfügbar) und keine Prognosen. In echten Krisen steigen Korrelationen, "
              "reale Verluste können deutlich grösser sein. Die Währungszeilen gelten nur, wenn Anlagewährung und Berichtswährung verschieden sind.")
    with t5:
        c1, c2 = st.columns(2)
        c1.plotly_chart(charts.return_hist(r, "Tagesrenditen", None, None), key="risk_h2")
        from scipy import stats
        qq = stats.probplot((r - r.mean()) / r.std(), dist="norm")
        f = go.Figure(go.Scatter(x=qq[0][0], y=qq[0][1], mode="markers", marker=dict(size=3, color=T.GOLD), name="Daten"))
        f.add_trace(go.Scatter(x=[-4, 4], y=[-4, 4], mode="lines", line=dict(color=T.GREY, dash="dash"), name="Normalverteilung"))
        f.update_layout(title="Q-Q-Plot gegen Normalverteilung (Fat Tails sichtbar)", height=300, xaxis_title="Theoretische Quantile", yaxis_title="Beobachtete Quantile")
        c2.plotly_chart(f, key="risk_qq")
        C.kv({"Schiefe (täglich)": T.fmt_num(rt["Schiefe (täglich)"], 2), "Überschüssige Kurtosis (täglich)": T.fmt_num(rt["Überschüssige Kurtosis (täglich)"], 1),
              "Bester Tag": T.fmt_pct(float(r.max()), 2), "Schlechtester Tag": T.fmt_pct(float(r.min()), 2),
              "Anteil negativer Tage": T.fmt_pct(float((r < 0).mean()), 1)})
    C.disclaimer()
