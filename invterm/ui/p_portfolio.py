"""Portfolio-Builder: Gewichte, Rebalancing, Kennzahlen, Exposures, Monte Carlo, Effizienzgrenze, gespeicherte Portfolios."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import db, services as S
from ..analytics import montecarlo as mc, portfolio as P, returns as R
from ..models import Instrument
from . import charts, components as C, state, theme as T
from .p_etf import SECTOR_DE

REBAL = ["jährlich", "monatlich", "täglich", "nie"]
REBAL_DE = {"jährlich": "Jährlich", "monatlich": "Monatlich", "täglich": "Täglich", "nie": "Nie (Buy & Hold)"}


def _exposures(inst: Instrument) -> dict[str, pd.Series | None]:
    """Land/Branche/Währung/Anlageklasse je Position – nur aus tatsächlich vorhandenen Daten, sonst None (-> 'Unbekannt')."""
    out: dict[str, pd.Series | None] = {"Währung": pd.Series({inst.currency: 1.0}), "Anlageklasse": pd.Series({inst.type_de: 1.0}), "Land": None, "Branche": None}
    info = state.cached_info(inst.symbol)
    if inst.is_fund:
        imp = db.load_user_meta(inst.symbol, "holdings")
        if imp and imp.get("rows"):
            from ..analytics import etf as E
            df = pd.DataFrame(imp["rows"])
            for lbl, key in (("Land", "Land"), ("Branche", "Branche"), ("Währung", "Währung")):
                s = E.exposure_from_holdings(df, key)
                if len(s):
                    out[lbl] = s
        try:
            from .p_etf import _funds
            funds, _, _ = _funds(inst.symbol)
            if funds and funds.get("sector_weightings") and out["Branche"] is None:
                sw = pd.Series({SECTOR_DE.get(k, k): v for k, v in funds["sector_weightings"].items() if isinstance(v, (int, float))})
                if sw.sum() > 0:
                    out["Branche"] = sw / sw.sum() * min(sw.sum(), 1.0)
        except Exception:
            pass
    else:
        if inst.country:
            out["Land"] = pd.Series({inst.country: 1.0})
        if "_error" not in info and info.get("sector"):
            out["Branche"] = pd.Series({info["sector"]: 1.0})
    return out


def _load_prices(insts: list[Instrument], ccy: str):
    ser, fails = {}, []
    for i in insts:
        try:
            ser[i.symbol] = state.cached_series(i.symbol, ccy if i.currency != ccy else None, st.session_state.get("nonce", 0))
        except Exception as e:
            fails.append((i.symbol, str(e)))
    return ser, fails


def render() -> None:
    st.markdown("# Portfolio-Builder")
    ccy = state.report_ccy()
    st.caption(f"Portfolio in Berichtswährung **{ccy}** (Gesamtrendite inkl. Dividenden, Wechselkurseffekte enthalten). Historische Rückrechnung mit festen Zielgewichten und gewähltem Rebalancing – "
               "ohne Transaktionskosten und Steuern.")
    saved = db.load_portfolios()
    with st.expander("Gespeicherte Portfolios", expanded=bool(saved)):
        if saved:
            c1, c2, c3 = st.columns([4, 1, 1])
            nm = c1.selectbox("Portfolio", list(saved), key="pf_load")
            if c2.button("Laden", width="stretch"):
                pf = saved[nm]
                st.session_state["mp_txt_pf"] = "\n".join(p["symbol"] for p in pf["positions"])
                st.session_state["pf_weights"] = {p["symbol"]: p["weight"] for p in pf["positions"]}
                st.session_state["pf_rebal"] = pf.get("rebalance", "jährlich")
                st.rerun()
            if c3.button("Löschen", width="stretch"):
                db.delete_portfolio(nm)
                st.rerun()
        else:
            st.caption("Noch keine Portfolios gespeichert.")
    insts = C.multi_picker("pf", 12, label="Positionen (ein Eintrag pro Zeile: Ticker, ISIN, WKN, CUSIP oder Name)")
    if len(insts) < 1:
        st.info("Bitte mindestens ein Wertpapier erfassen.")
        return
    wsave = st.session_state.get("pf_weights", {})
    sig = hashlib.md5(",".join(i.symbol for i in insts).encode()).hexdigest()[:8]
    base_w = pd.DataFrame({"Symbol": [i.symbol for i in insts], "Name": [i.name for i in insts], "Währung": [i.currency for i in insts],
                           "Gewicht (%)": [float(wsave.get(i.symbol, round(100 / len(insts), 2))) for i in insts]})
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Gewichte** (editierbar, Summe soll 100 % sein)")
        ed = st.data_editor(base_w, hide_index=True, disabled=["Symbol", "Name", "Währung"], key=f"pf_ed_{sig}",
                            column_config={"Gewicht (%)": st.column_config.NumberColumn(min_value=0.0, max_value=100.0, step=1.0, format="%.2f")})
    tot = float(ed["Gewicht (%)"].sum())
    with c2:
        reb = st.selectbox("Rebalancing", REBAL, index=REBAL.index(st.session_state.get("pf_rebal", "jährlich")), format_func=REBAL_DE.get, key="pf_rebal_sel")
        amount = st.number_input(f"Anlagebetrag ({ccy})", 100.0, 1e12, 100_000.0, 10_000.0, format="%.0f", key="pf_amt")
        if abs(tot - 100) > 0.01:
            st.warning(f"Summe der Gewichte = {tot:.2f} % – wird für die Rechnung auf 100 % normiert.")
        if tot <= 0:
            st.error("Mindestens ein Gewicht > 0 nötig.")
            return
        c_a, c_b = st.columns([3, 1])
        pname = c_a.text_input("Name zum Speichern", key="pf_name", label_visibility="collapsed", placeholder="Name zum Speichern")
        if c_b.button("Speichern", width="stretch") and pname.strip():
            db.save_portfolio(pname.strip(), {"positions": [{"symbol": r.Symbol, "weight": float(r._4)} for r in ed.itertuples()], "rebalance": reb, "ccy": ccy})
            st.success("Gespeichert.")
    w = {r.Symbol: float(r._4) / tot for r in ed.itertuples() if r._4 > 0}
    insts = [i for i in insts if i.symbol in w]
    ser, fails = _load_prices(insts, ccy)
    for s, e in fails:
        st.error(f"{s}: Daten nicht verfügbar – {e}")
        w.pop(s, None)
    insts = [i for i in insts if i.symbol in ser]
    if not insts:
        return
    w = {k: v / sum(w.values()) for k, v in w.items()}
    prices = P.align({i.symbol: ser[i.symbol].total for i in insts})
    if len(prices) < 120:
        st.error("Gemeinsamer Zeitraum < 120 Handelstage – Portfolioanalyse nicht möglich.")
        return
    lim = max(insts, key=lambda i: ser[i.symbol].total.index[0])
    st.caption(f"Gemeinsamer Zeitraum {prices.index[0]:%d.%m.%Y}–{prices.index[-1]:%d.%m.%Y} ({R.years_between(prices.iloc[:, 0]):.1f} J.), begrenzt durch {lim.symbol} (Start {ser[lim.symbol].total.index[0]:%d.%m.%Y}).")
    rf = state.cached_rf(ccy)["rate"]
    stt = P.stats(prices, w, reb, rf)
    pi = stt["index"]
    cols = st.columns(6)
    cols[0].metric("CAGR", T.fmt_pct(stt["cagr"]))
    cols[1].metric("Volatilität", T.fmt_pct(stt["vol"]))
    cols[2].metric("Sharpe", T.fmt_num(stt["sharpe"], 2))
    cols[3].metric("Max. Drawdown", T.fmt_pct(stt["mdd"]["mdd"]))
    cols[4].metric("Diversifikationsfaktor", T.fmt_num(stt["div_ratio"], 2), help="Gewichtete Einzelvolatilitäten ÷ Portfoliovolatilität (1 = keine Diversifikation).")
    cols[5].metric("Effektive Anzahl Positionen", T.fmt_num(stt["eff_n"], 1), help="1 / Σ w² – Mass für Konzentration.")
    tabs = st.tabs(["Verlauf & Kennzahlen", "Exposure", "Risikobeitrag & Korrelation", "Monte Carlo", "Optimierung", "Varianten vergleichen"])
    with tabs[0]:
        ser_plot = {"Portfolio": pi, **{i.symbol: prices[i.symbol] for i in insts}}
        C.plot(charts.price_chart(ser_plot, f"Portfolio vs. Einzelpositionen in {ccy} (Start = 100)"), "pf_perf")
        C.plot(charts.drawdown_chart({"Portfolio": pi}), "pf_dd")
        tab = pd.DataFrame({"Gewicht": pd.Series(w), "CAGR": stt["asset_cagr"], "Volatilität": stt["asset_vol"]})
        tab.loc["Portfolio"] = [1.0, stt["cagr"], stt["vol"]]
        st.dataframe(tab.apply(lambda c: c.map(lambda v: T.fmt_pct(v, 1))))
        yr = R.calendar_year_returns(pi)
        C.plot(charts.year_bars(yr, "Portfolio – Kalenderjahresrenditen"), "pf_yr")
        st.caption(f"Rebalancing «{REBAL_DE[reb]}» auf Zielgewichte; Ausgangswert {T.fmt_money(amount, ccy)} entspräche heute {T.fmt_money(amount * pi.iloc[-1] / 100, ccy)} (Rückrechnung, keine Prognose).")
    with tabs[1]:
        kinds = ["Land", "Branche", "Währung", "Anlageklasse"]
        ex = {i.symbol: _exposures(i) for i in insts}
        cols = st.columns(2)
        for n, k in enumerate(kinds):
            s = P.weighted_exposure([(w[i.symbol], ex[i.symbol][k]) for i in insts])
            with cols[n % 2]:
                if len(s):
                    C.plot(charts.pie(s, f"{k}-Verteilung"), f"pf_ex_{k}")
                    unk = float(s.get("Unbekannt (keine Daten)", 0))
                    if unk > 0:
                        st.caption(f"⚠ {unk:.0%} des Portfolios ohne {k}-Daten (nicht geschätzt).")
        st.caption("Aktien: Land = Sitzland (Yahoo), Branche = Yahoo-Sektor. ETFs: Branchen von Yahoo (Fonds-Daten), Länder/Währungen nur nach CSV-Import der Holdings (Bereich ETF-Analyse). "
                   "«Währung» = Handelswährung der Position; die Währung der zugrunde liegenden Anlagen (z. B. bei einem in CHF gehandelten Welt-ETF) wird nicht angenommen.")
    with tabs[2]:
        c1, c2 = st.columns(2)
        with c1:
            C.plot(charts.bar_h(stt["risk_contrib"], "Beitrag zum Portfoliorisiko (Varianzanteil)"), "pf_rc")
        with c2:
            C.plot(charts.corr_heat(stt["corr"]), "pf_corr")
        st.caption("Risikobeitrag = w_i·(Σw)_i / σ². Ein Anteil weit über dem Gewicht zeigt Risikokonzentration.")
    with tabs[3]:
        c1, c2, c3, c4 = st.columns(4)
        model = c1.selectbox("Modell", ["bootstrap", "gbm", "block", "student_t", "regime", "garch"], format_func=lambda k: mc.MODELS[k], key="pf_mcm")
        yrs = c2.selectbox("Horizont", [1, 3, 5, 10, 15, 20, 30], index=3, key="pf_mch")
        nsim = c3.selectbox("Simulationen", [10_000, 25_000, 50_000], index=0, key="pf_mcn", format_func=lambda n: f"{n:,}".replace(",", "'"))
        mode = c4.selectbox("Rendite", ["shrink", "hist"], format_func={"shrink": "Konservativ", "hist": "Historisch"}.get, key="pf_mcr")
        prior = float(sum(w[i.symbol] * S.prior_for(i, state.cached_info(i.symbol)) for i in insts))
        sd = dict(model=model, n_sims=int(nsim), years=float(yrs), seed=42, return_mode=mode, prior_mean=prior, prior_sd=0.03, rf=rf)
        key = f"pf|{sorted(w.items())}|{reb}|{ccy}|{prices.index[-1]}|{sorted(sd.items())}"
        res, fit = state.cached_mc(key, pi, sd)
        if res is None:
            st.error(f"Modell nicht anwendbar: {fit.reason}")
        else:
            for x in fit.warnings:
                st.warning(x)
            sc = mc.scenario_table(res, amount)
            pr = mc.probabilities(res)
            cs = st.columns(6)
            for c, (_, r_) in zip(cs[:5], sc.iterrows()):
                c.metric(r_["Szenario"], T.fmt_money(r_["Endwert"], ccy), help=f"CAGR {T.fmt_pct(r_['CAGR'])}")
            cs[5].metric("P(Verlust)", T.fmt_pct(pr["Verlust"], 1))
            C.plot(charts.fan_chart(res, amount, ccy, show_paths=10), "pf_fan")
            st.caption(f"{mc.MODELS[model]}; Prior-Rendite {prior:.1%} (gewichteter Mittelwert der Anlageklassen-Priors); Simulation auf der Portfolio-Historie ({len(mc.to_monthly_log(pi))} Monate) mit "
                       f"{REBAL_DE[reb].lower()}em Rebalancing – Annahme: Gewichte bleiben stabil. Keine Prognose.")
    with tabs[4]:
        if len(insts) < 2:
            st.info("Mindestens zwei Positionen für die Optimierung nötig.")
        else:
            st.caption("Illustration auf historischen Schätzern (Mittelwerte sind unsichere Schätzer – Ergebnisse überanpassen leicht). Nur Long-Positionen.")
            c1, c2 = st.columns(2)
            obj = c1.selectbox("Ziel", ["min_vol", "sharpe"], format_func={"min_vol": "Minimale Volatilität", "sharpe": "Maximale Sharpe Ratio"}.get)
            mx = c2.slider("Maximales Einzelgewicht (%)", int(np.ceil(100 / len(insts))), 100, 100, 5) / 100
            fr = P.random_frontier(prices, rf)
            opt = P.optimize(prices, rf, obj, mx)
            sopt = P.stats(prices, opt, reb, rf)
            marks = {"Aktuell": (stt["vol"], stt["cagr"]), "Optimiert": (sopt["vol"], sopt["cagr"])}
            C.plot(charts.frontier(fr, marks), "pf_front")
            cmp = pd.DataFrame({"Aktuell": pd.Series(w), "Optimiert": pd.Series(opt)})
            cmp.loc["CAGR"] = [stt["cagr"], sopt["cagr"]]
            cmp.loc["Volatilität"] = [stt["vol"], sopt["vol"]]
            cmp.loc["Sharpe"] = [stt["sharpe"], sopt["sharpe"]]
            show = cmp.copy()
            for c in show.columns:
                show[c] = [T.fmt_num(v, 2) if idx == "Sharpe" else T.fmt_pct(v, 1) for idx, v in cmp[c].items()]
            st.dataframe(show)
            if st.button("Optimierte Gewichte übernehmen"):
                st.session_state["pf_weights"] = {k: round(v * 100, 2) for k, v in opt.items()}
                st.rerun()
    with tabs[5]:
        others = [n for n, pf in saved.items() if n != st.session_state.get("pf_name")]
        sel = st.multiselect("Gespeicherte Portfolios zum Vergleich", others)
        series = {"Aktuell": pi}
        for n in sel:
            pos = saved[n]["positions"]
            sy = [p["symbol"] for p in pos if p["weight"] > 0]
            try:
                s2 = {s: state.cached_series(s, ccy, st.session_state.get("nonce", 0)) for s in sy}
                pr2 = P.align({s: v.total for s, v in s2.items()})
                ww = {p["symbol"]: p["weight"] for p in pos if p["weight"] > 0}
                series[n] = P.portfolio_index(pr2, ww, saved[n].get("rebalance", "jährlich"))
            except Exception as e:
                st.error(f"{n}: nicht berechenbar – {e}")
        if len(series) > 1:
            start = max(s.index[0] for s in series.values())
            series = {k: v.loc[start:] for k, v in series.items()}
            C.plot(charts.price_chart(series, f"Portfolio-Varianten in {ccy} (Start = 100, gemeinsamer Start {start:%d.%m.%Y})"), "pf_var")
            rows = [{"Portfolio": k, "CAGR": T.fmt_pct(R.cagr(v)), "Volatilität": T.fmt_pct(R.ann_vol(R.daily_returns(v))), "Max. Drawdown": T.fmt_pct(R.max_drawdown(v)["mdd"])} for k, v in series.items()]
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.caption("Gespeicherte Portfolios werden in der aktuellen Berichtswährung neu gerechnet.")
        else:
            st.caption("Speichern Sie mehrere Portfolios (Reiter oben), um verschiedene Zusammensetzungen zu vergleichen.")
    C.disclaimer()
