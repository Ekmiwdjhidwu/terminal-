"""Startseite: zentrale Suche + automatische Übersichtsanalyse."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from .. import db, services as S
from ..analytics import montecarlo as mc
from ..analytics import returns as R
from . import charts, components as C, state, theme as T


def _quick_load(q: str) -> None:
    res = state.cached_resolve(q)
    st.session_state["last_resolve"], st.session_state["resolve_for"] = res, "main"
    pick = res.unique or res.best_guess
    if pick:
        state.set_instrument(pick.inst, [c.inst for c in res.candidates if c.inst.symbol != pick.inst.symbol])
        st.session_state["pick_note"] = ""


def render() -> None:
    st.markdown('<div class="hero"><h1>Global Investment Analytics Terminal</h1>'
                '<div class="sub">Aktien, ETFs, Fonds, Anleihen, Indizes und Krypto weltweit · Ticker, ISIN, WKN, CUSIP, FIGI oder Name eingeben – '
                'die Analyse startet automatisch.</div></div>', unsafe_allow_html=True)
    C.search_box("main", big=True)
    inst = state.current()
    rec = db.recent_instruments(8)
    if inst is None:
        st.markdown("**Beispiele**")
        ex = ["NESN.SW", "AAPL", "VWCE.DE", "NOVN.SW", "SPY", "7203.T", "0700.HK", "005930.KS", "ASML.AS", "IWDA.AS"]
        cols = st.columns(len(ex))
        for c, e in zip(cols, ex):
            if c.button(e, key=f"ex_{e}", width="stretch"):
                _quick_load(e)
                st.rerun()
        if rec:
            st.markdown("**Zuletzt verwendet**")
            cols = st.columns(min(len(rec), 8))
            for c, r in zip(cols, rec):
                if c.button(r["symbol"], key=f"rec_{r['symbol']}", help=r.get("name"), width="stretch"):
                    state.set_instrument(__import__("invterm.models", fromlist=["Instrument"]).Instrument.from_dict(r))
                    st.rerun()
        C.disclaimer()
        return
    ser = C.get_series(inst, None)
    if ser is None:
        return
    C.header(inst, ser)
    C.quality_badges(ser.prices.quality)
    C.provenance(ser)
    ccy = state.report_ccy()
    # ------------------------------------------------------------------ Kennzahlen
    tab = R.period_table(ser.total)
    pt = tab.set_index("Zeitraum")
    def g(k, col="Rendite"):
        return pt.loc[k, col] if k in pt.index else np.nan
    h = R.summarize(ser.total, ser.price)
    cols = st.columns(6)
    cols[0].metric("1 Jahr", T.fmt_pct(g("1 Jahr")), help="Gesamtrendite inkl. Dividenden, Originalwährung")
    cols[1].metric("5 Jahre p.a.", T.fmt_pct(g("5 Jahre", "p.a.")))
    cols[2].metric("10 Jahre p.a.", T.fmt_pct(g("10 Jahre", "p.a.")))
    cols[3].metric("CAGR gesamt", T.fmt_pct(h["cagr_gesamt"]), help=f"über {h['jahre']:.1f} Jahre")
    cols[4].metric("Volatilität p.a.", T.fmt_pct(h["vol"]))
    cols[5].metric("Max. Drawdown", T.fmt_pct(h["mdd"]["mdd"]))
    # ------------------------------------------------------------------ Dashboard-Kacheln
    info = state.cached_info(inst.symbol)
    left, right = st.columns([5, 2])
    with left, st.container(border=True):
        st.markdown("## Wertentwicklung")
        per = st.pills("Zeitraum", ["1 J.", "3 J.", "5 J.", "10 J.", "15 J.", "20 J.", "Max"], default="10 J.", key="start_per", label_visibility="collapsed")
        yrs = {"1 J.": 1, "3 J.": 3, "5 J.": 5, "10 J.": 10, "15 J.": 15, "20 J.": 20}.get(per)
        ok, msg = R.completeness_for_period(ser.total, yrs)
        t = R.period_slice(ser.total, yrs)
        p_ = R.period_slice(ser.price, yrs)
        fig = charts.price_chart({f"Gesamtrendite ({ser.currency})": t, "Kurs ohne Dividenden": p_}, "", log=False, height=380,
                                 dividends=ser.prices.df["Dividends"].loc[t.index[0]:], splits=ser.prices.df["Splits"].loc[t.index[0]:])
        C.plot(fig, "start_price")
        (st.caption if ok else st.warning)(("✓ " if ok else "⚠ ") + msg)
    with right, st.container(border=True):
        st.markdown("## Profil")
        if "_error" in info:
            st.caption("Yahoo-Profil nicht verfügbar: " + info["_error"][:120])
        elif inst.type == "EQUITY":
            C.kv({"Sektor": info.get("sector") or "n/v", "Branche": info.get("industry") or "n/v", "Land": info.get("country") or "n/v",
                  "Marktkapitalisierung": T.fmt_big(info.get("marketCap"), inst.currency), "KGV (trailing)": T.fmt_num(info.get("trailingPE"), 1),
                  "KGV (forward)": T.fmt_num(info.get("forwardPE"), 1), "KBV": T.fmt_num(info.get("priceToBook"), 2),
                  "Dividendenrendite": (T.fmt_num(info.get("dividendYield"), 2) + " %") if info.get("dividendYield") is not None else "n/v",
                  "Beta (Yahoo)": T.fmt_num(info.get("beta"), 2)})
            st.caption("Quelle: Yahoo Finance (Info), Stand des Abrufs. Details unter «Fundamentalanalyse».")
        elif inst.is_fund:
            C.kv({"Kategorie": info.get("category") or "n/v", "Anbieter": info.get("fundFamily") or "n/v",
                  "Fondsvolumen": T.fmt_big(info.get("totalAssets")), "TER (Yahoo, %)": T.fmt_num(info.get("netExpenseRatio"), 4) if info.get("netExpenseRatio") is not None else "n/v",
                  "Rechtsform": info.get("legalType") or "n/v"})
            st.caption("Details unter «ETF-Analyse».")
        else:
            C.kv({"Typ": inst.type_de, "Börse": inst.exchange, "Erster Handelstag": inst.first_trade or "n/v"})
    c1, c2, c3 = st.columns([3, 3, 2])
    with c1, st.container(border=True):
        st.markdown("## Rendite p.a. nach Zeitraum")
        C.plot(charts.period_bars(tab), "start_pbars")
        disp = tab.copy()
        disp["Rendite"] = disp["Rendite"].map(lambda v: T.fmt_pct(v))
        disp["p.a."] = disp["p.a."].map(lambda v: T.fmt_pct(v))
        with st.expander("Tabelle"):
            st.dataframe(disp, hide_index=True)
    with c2, st.container(border=True):
        st.markdown("## Kalenderjahre")
        try:
            yr = R.calendar_year_returns(ser.total)
            C.plot(charts.year_bars(yr, "", 300), "start_ybars")
        except Exception as e:  # zu kurze Historie
            st.caption(f"Nicht verfügbar: {e}")
    with c3, st.container(border=True):
        st.markdown("## Positive Monate")
        try:
            mr = R.monthly_returns(ser.total).dropna()
            C.plot(charts.donut(float((mr > 0).mean()), f"von {len(mr)} Monaten"), "start_donut")
        except Exception as e:
            st.caption(f"Nicht verfügbar: {e}")
    # ------------------------------------------------------------------ Schnell-Simulation
    sim = st.container(border=True)
    sim.markdown("## Schnellsimulation (10'000, Historical Bootstrap, 10 Jahre)")
    with sim:
        base = C.get_series(inst, ccy) if inst.currency != ccy else ser
        if base is not None:
            rf = state.cached_rf(base.currency)["rate"]
            info = state.cached_info(inst.symbol)
            prior = S.prior_for(inst, info)
            sd = {"model": "bootstrap", "n_sims": 10_000, "years": 10, "seed": 42, "return_mode": "shrink", "prior_mean": prior, "prior_sd": 0.03, "rf": rf}
            key = f"{inst.symbol}|{base.currency}|{base.total.index[-1]}|{len(base.total)}"
            res, fit = state.cached_mc(key, base.total, sd)
            if res is None:
                sd["model"] = "gbm"
                res, fit = state.cached_mc(key + "g", base.total, sd)
            if res is None:
                st.warning(fit.reason)
            else:
                sc = mc.scenario_table(res, 10_000)
                pr = mc.probabilities(res)
                cols = st.columns(6)
                for c, (_, r) in zip(cols[:5], sc.iterrows()):
                    c.metric(r["Szenario"], T.fmt_money(r["Endwert"], base.currency), help=f"{r['Perzentil']} Perzentil, CAGR {T.fmt_pct(r['CAGR'])}")
                cols[5].metric("P(Verlust)", T.fmt_pct(pr["Verlust"]))
                C.plot(charts.fan_chart(res, 10_000, base.currency, "", height=340), "start_fan")
                st.caption(f"{mc.MODELS[res.settings.model]} · {res.assumptions['Rendite-Modus']} · Erwartete Rendite {T.fmt_pct(res.assumptions['Erwartete Rendite p.a. (arithmetisch)'])} p.a. · "
                           f"Simulation, keine Prognose. Weitere Modelle/Horizonte unter «Monte-Carlo».")
    C.disclaimer()
