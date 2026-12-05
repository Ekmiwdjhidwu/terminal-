"""Mehrjahres-Renditetabelle: Anlagebetrag × Zeithorizont × 5 Szenarien (aus Monte-Carlo-Perzentilen)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from .. import services as S
from ..analytics import montecarlo as mc, scenarios as SC
from . import charts, components as C, state, theme as T


def render() -> None:
    st.markdown("# Mehrjahres-Renditetabelle")
    st.caption("Einmalanlage × Anlagehorizont × fünf Szenarien. Szenarien = Perzentile (1./10./50./90./99.) einer Monte-Carlo-Simulation – keine Prognosen.")
    inst = C.require_instrument()
    if inst is None:
        return
    ccy = state.report_ccy()
    local = C.get_series(inst, None)
    if local is None:
        return
    base = C.get_series(inst, ccy) if inst.currency != ccy else local
    if base is None:
        return
    C.header(inst, local)
    info = state.cached_info(inst.symbol)
    rf = state.cached_rf(base.currency)
    prior = S.prior_for(inst, info)

    with st.form("sc_form"):
        c1, c2, c3 = st.columns([3, 3, 2])
        amounts_txt = c1.text_area("Anlagebeträge (frei editierbar, ein Betrag pro Zeile oder mit Komma getrennt)", "1000\n5000\n10000\n25000\n50000\n100000", height=140)
        hz = c2.multiselect("Anlagehorizonte (Jahre)", [1, 2, 3, 5, 7, 10, 15, 20, 25, 30], default=[1, 3, 5, 10, 15, 20, 30])
        custom_h = c2.text_input("Weitere Horizonte (Jahre, kommagetrennt)", "")
        model = c3.selectbox("Modell", list(mc.MODELS), format_func=lambda k: mc.MODELS[k], index=1)
        nsim = c3.selectbox("Simulationen", [10_000, 25_000, 50_000, 100_000], index=1, format_func=lambda n: f"{n:,}".replace(",", "'"))
        c1, c2, c3, c4 = st.columns(4)
        mode = c1.selectbox("Renditeannahme", ["shrink", "hist", "manual"], format_func={"shrink": "Konservativ (Historie + Prior)", "hist": "Rein historisch", "manual": "Manuell"}.get)
        manual = c2.number_input("Manuell: Rendite p.a. (%, arithm.)", -20.0, 50.0, 6.0, 0.5)
        i_rate, i_src = state.cached_inflation(ccy)
        infl = c3.number_input("Inflation p.a. (%) für reale Werte", -2.0, 20.0, float(round(i_rate * 100, 1)), 0.1, help=f"Vorgabe: {i_src}")
        extra = c4.number_input("Zusatzkosten p.a. (%)", 0.0, 5.0, 0.0, 0.05, help="Z. B. Depotgebühren. Die TER ist in der Kursentwicklung eines Fonds bereits enthalten.")
        go = st.form_submit_button("Tabelle berechnen", type="primary")
    try:
        amounts = sorted({float(x) for x in amounts_txt.replace(";", ",").replace("'", "").replace("\n", ",").split(",") if x.strip()})
        if not amounts or min(amounts) <= 0:
            raise ValueError
    except ValueError:
        st.error("Bitte gültige, positive Beträge eingeben.")
        return
    horizons = set(hz)
    try:
        horizons |= {float(x) for x in custom_h.replace(";", ",").split(",") if x.strip()}
    except ValueError:
        st.error("Weitere Horizonte: bitte Zahlen eingeben.")
        return
    horizons = sorted(h for h in horizons if 0.25 <= h <= 50)
    if not horizons:
        st.error("Mindestens einen Horizont wählen.")
        return
    sd = dict(model=model, n_sims=int(nsim), years=float(max(horizons)), seed=42, return_mode=mode, manual_return=manual / 100, prior_mean=prior, prior_sd=0.03, rf=rf["rate"])
    key = f"sc|{inst.symbol}|{base.currency}|{base.total.index[-1]}|{sorted(sd.items())}"
    with st.spinner("Simuliere …"):
        res, fit = state.cached_mc(key, base.total, sd)
    if res is None:
        st.error(f"Modell nicht anwendbar: {fit.reason}")
        return
    for w in fit.warnings:
        st.warning(w)
    cur = base.currency
    df = SC.lump_sum_matrix(res, amounts, horizons, inflation=infl / 100, cost_pa=extra / 100)
    st.caption(f"{mc.MODELS[model]} · {res.assumptions['Rendite-Modus']} · erwartete Rendite {T.fmt_pct(res.assumptions['Erwartete Rendite p.a. (arithmetisch)'])} p.a. (arithm.) · "
               f"historische Daten {base.total.index[0]:%m/%Y}–{base.total.index[-1]:%m/%Y} in {cur} · {res.n_sims:,} Pfade".replace(",", "'"))
    view = st.radio("Anzeige", ["Endwert nominal", "Endwert real (Kaufkraft heute)", "Gewinn/Verlust", "CAGR p.a.", "Rendite gesamt"], horizontal=True)
    col, fmt = {"Endwert nominal": ("Endwert", ",.0f"), "Endwert real (Kaufkraft heute)": ("Endwert real", ",.0f"), "Gewinn/Verlust": ("Gewinn/Verlust", ",.0f"),
                "CAGR p.a.": ("CAGR", ".1%"), "Rendite gesamt": ("Rendite gesamt", ".0%")}[view]
    pick = st.selectbox("Betrag für Detailtabelle und Grafiken", amounts, index=min(2, len(amounts) - 1), format_func=lambda a: T.fmt_money(a, cur))
    piv = SC.pivot_for_amount(df, pick, col)
    C.plot(charts.heat_table(piv, f"{view} – Einsatz {T.fmt_money(pick, cur)} in {cur}", fmt), "sc_heat")
    t = piv.copy()
    t.index = [f"{i:g} Jahre" for i in t.index]
    pl = df[df["Betrag"] == pick].drop_duplicates("Horizont (J)").set_index("Horizont (J)")["P(Verlust)"]
    t["P(Verlust)"] = [T.fmt_pct(pl[h], 1) for h in piv.index]
    money_view = col in ("Endwert", "Endwert real", "Gewinn/Verlust")
    for c in piv.columns:
        t[c] = piv[c].map((lambda v: T.fmt_money(v, cur)) if money_view else (lambda v: T.fmt_pct(v, 1)))
    st.dataframe(t)
    st.markdown("### Alle Beträge im Überblick")
    st.caption("Endwert je Betrag im gewählten Szenario – Beträge sind frei wählbar (oben).")
    scen = st.selectbox("Szenario", [s for s, _ in mc.SCENARIOS], index=2, key="sc_pick")
    sub = df[df["Szenario"] == scen].pivot(index="Betrag", columns="Horizont (J)", values=col)
    sub.columns = [f"{c:g} J." for c in sub.columns]
    sub.index = [T.fmt_money(i, cur) for i in sub.index]
    st.dataframe(sub.apply(lambda s: s.map((lambda v: T.fmt_money(v, cur)) if money_view else (lambda v: T.fmt_pct(v, 1)))))
    c1, c2 = st.columns(2)
    with c1:
        C.plot(charts.scenario_lines(res, pick, cur), "sc_lines")
    with c2:
        C.plot(charts.scenario_lines(res, pick, cur, real_infl=infl / 100), "sc_lines_real")
    st.caption(f"Rechts real (inflationsbereinigt mit {infl:.1f} % p.a.). Horizonte jenseits der Datengrundlage sind Extrapolation: "
               f"die Historie umfasst nur {len(base.total) / 252:.1f} Jahre." if len(base.total) / 252 < max(horizons) else "")
    if len(base.total) / 252 < 5:
        st.warning("Kurze Historie (< 5 Jahre): Ergebnisse stark modellabhängig.")
    with st.expander("Detaildaten (alle Zeilen) / Download"):
        st.dataframe(df, hide_index=True)
        st.download_button("Als CSV herunterladen", df.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"), "mehrjahres_renditetabelle.csv", "text/csv")
    C.disclaimer()
