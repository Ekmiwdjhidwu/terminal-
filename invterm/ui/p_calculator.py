"""Investitionsrechner: Einmalanlage + Sparplan mit Rendite, Volatilität, Kosten, Steuern, Inflation, Währung."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from .. import data, services as S
from ..analytics import calculator as K, montecarlo as mc
from . import charts, components as C, state, theme as T


def _hist_params(inst, local):
    """Aus der Handelswährungs-Reihe: arithm. Jahresrendite (Shrinkage), Vol, Dividendenrendite; FX-Vol/Korrelation zu CHF."""
    mlog = mc.to_monthly_log(local.total)
    hist_vol = float(mlog.std(ddof=1) * np.sqrt(12))
    return mlog, hist_vol


def render() -> None:
    st.markdown("# Investitionsrechner")
    st.caption("Einmalanlage und regelmässige Einzahlungen in CHF, mit Rendite, Volatilität, Kosten, Steuern, Inflation und Währungseffekt. "
               "Die Werte sind Annahmen/Simulation, keine Prognose; Steuern sind stark von Ihrer Situation abhängig und standardmässig 0.")
    inst = C.require_instrument()
    if inst is None:
        return
    local = C.get_series(inst, None)
    if local is None:
        return
    C.header(inst, local)
    info = state.cached_info(inst.symbol)
    mlog, hist_vol = _hist_params(inst, local)
    hist_arith = float(np.exp(mlog.mean() * 12 + mlog.var(ddof=1) * 6) - 1)
    prior = S.prior_for(inst, info)
    sh = mc.shrunk_expected_return(hist_arith, hist_vol, len(mlog) / 12, prior, 0.03)
    d = local.prices.df
    divs = d.loc[d["Dividends"] > 0, "Dividends"]
    ttm = float(divs.loc[d.index[-1] - pd.DateOffset(years=1):].sum()) if len(divs) else 0.0
    dy_hist = ttm / float(d["Close"].iloc[-1]) if len(d) else 0.0
    fxs = data.fx_history(inst.currency, "CHF")
    fx_now = float(fxs.iloc[-1]) if fxs is not None else 1.0
    fx_vol_h = fx_corr_h = 0.0
    if fxs is not None and inst.currency != "CHF":
        fm = np.log(fxs.resample("ME").last()).diff().dropna()
        j = pd.concat([fm, mlog], axis=1, join="inner").dropna()
        if len(j) > 24:
            fx_vol_h = float(fm.std() * np.sqrt(12))
            fx_corr_h = float(j.corr().iloc[0, 1])
    ter_y = info.get("netExpenseRatio")
    ter_default = 0.0
    with st.form("calc_form"):
        st.markdown("**Einzahlungen**")
        c1, c2, c3, c4 = st.columns(4)
        initial = c1.number_input("Einmalanlage (CHF)", 0.0, 1e12, 10_000.0, 1000.0, format="%.0f")
        monthly = c2.number_input("Monatlicher Sparbetrag (CHF)", 0.0, 1e9, 850.0, 50.0, format="%.0f")
        yearly = c3.number_input("Jährliche Einzahlung (CHF)", 0.0, 1e12, 0.0, 500.0, format="%.0f", help="Zusätzlich, jeweils zu Beginn eines Jahres ab Jahr 2.")
        years = c4.number_input("Anlagedauer (Jahre)", 0.5, 60.0, 20.0, 0.5)
        indexed = st.checkbox("Einzahlungen jährlich mit der Inflation erhöhen", False)
        st.markdown("**Rendite und Risiko**")
        c1, c2, c3 = st.columns(3)
        src = c1.selectbox("Renditequelle", ["Konservativ aus Historie (Bayes-Shrinkage)", "Rein historisch", "Manuell"],
                           help="Historische Renditen eines Fonds sind bereits nach TER; dann TER unten auf 0 belassen.")
        man = c2.number_input("Manuell: Rendite p.a. (%)", -20.0, 50.0, 6.0, 0.5)
        basis = c3.selectbox("Manuell/Historie bedeutet", ["arithmetisch", "geometrisch"], index=0, help="Arithmetisch = Erwartungswert; geometrisch = mediane Wachstumsrate.")
        c1, c2, c3 = st.columns(3)
        vol_in = c1.number_input("Volatilität p.a. (%)", 0.0, 150.0, float(round(hist_vol * 100, 1)), 0.5, help=f"Vorgabe: historische Volatilität {hist_vol:.1%} ({inst.currency}).")
        dist = c2.selectbox("Verteilung", ["gbm", "student_t"], format_func={"gbm": "Normalverteilung (GBM)", "student_t": "Student-t (Fat Tails)"}.get)
        nsim = c3.selectbox("Simulationen", [5_000, 10_000, 25_000, 50_000], index=1, format_func=lambda n: f"{n:,}".replace(",", "'"))
        st.markdown("**Kosten, Dividenden, Steuern, Inflation**")
        c1, c2, c3, c4 = st.columns(4)
        ter = c1.number_input("Laufende Kosten / TER p.a. (%)", 0.0, 5.0, ter_default, 0.01, help=("Yahoo meldet TER " + (f"{ter_y}" if ter_y is not None else "n/v") + " %; wird nicht automatisch angerechnet, "
                                                                                                    "weil die Kursentwicklung eines Fonds die TER bereits enthält. Bei manueller Bruttorendite hier eintragen."))
        entry = c2.number_input("Einstiegsgebühr (% je Einzahlung)", 0.0, 10.0, 0.0, 0.05)
        infl_def, infl_src = state.cached_inflation("CHF")
        infl = c3.number_input("Inflation p.a. (%)", -2.0, 20.0, float(round(infl_def * 100, 1)), 0.1, help=f"Vorgabe: {infl_src}")
        dy = c4.number_input("Dividendenrendite p.a. (%)", 0.0, 20.0, float(round(dy_hist * 100, 2)), 0.1, help=f"Vorgabe: letzte 12 Monate {dy_hist:.2%} aus den Kursdaten. Teil der Gesamtrendite.")
        c1, c2, c3 = st.columns(3)
        reinv = c1.checkbox("Dividenden reinvestieren", True)
        tdiv = c2.number_input("Steuer auf Dividenden (%)", 0.0, 60.0, 0.0, 1.0, help="Persönlicher Satz – keine Vorgabe, da situationsabhängig.")
        tcg = c3.number_input("Steuer auf Kursgewinn am Ende (%)", 0.0, 60.0, 0.0, 1.0, help="In der Schweiz für Privatanleger i. d. R. steuerfrei; im Ausland andere Regeln.")
        st.markdown("**Währung**")
        if inst.currency != "CHF" and fxs is not None:
            c1, c2, c3, c4 = st.columns(4)
            fxd = c1.number_input(f"Erwartete Änderung CHF je {inst.currency} p.a. (%)", -10.0, 10.0, 0.0, 0.25, help="0 = keine Drift; Wechselkurse sind kaum prognostizierbar.")
            fxv = c2.number_input("Wechselkurs-Volatilität p.a. (%)", 0.0, 50.0, float(round(fx_vol_h * 100, 1)), 0.5, help=f"Vorgabe historisch {fx_vol_h:.1%}.")
            fxc = c3.number_input("Korrelation Kurs/Wechselkurs", -0.95, 0.95, float(round(fx_corr_h, 2)), 0.05, help=f"Vorgabe historisch {fx_corr_h:.2f}.")
            c4.metric(f"Kurs heute: CHF je {inst.currency}", f"{fx_now:.4f}")
        else:
            fxd = fxv = fxc = 0.0
            st.caption("Handelswährung = CHF: kein Wechselkursrisiko." if inst.currency == "CHF" else f"Keine Wechselkursdaten {inst.currency}/CHF verfügbar – Rechnung ohne Wechselkurseffekt (siehe Hinweis).")
        go = st.form_submit_button("Berechnen", type="primary")
    if inst.currency != "CHF" and fxs is None:
        st.warning(f"Wechselkurs {inst.currency}→CHF nicht verfügbar: die Rechnung behandelt {inst.currency}-Beträge wie CHF. Ergebnisse in Fremdwährung sind daher nur indikativ.")

    if src.startswith("Konservativ"):
        ret, rb = sh["mean"], "arithmetisch"
        rnote = f"Shrinkage: {sh['w_data']:.0%} Historie ({hist_arith:.1%}) / {1 - sh['w_data']:.0%} Prior ({prior:.1%})"
    elif src.startswith("Rein"):
        ret, rb, rnote = hist_arith, "arithmetisch", f"historische arithmetische Rendite {inst.currency} ({len(mlog)} Monate)"
    else:
        ret, rb, rnote = man / 100, basis, f"manuell ({basis})"
    ci = K.CalcInputs(initial=initial, monthly=monthly, yearly=yearly, years=years, ret=ret, ret_basis=rb, vol=vol_in / 100, ter=ter / 100, entry_fee=entry / 100,
                      inflation=infl / 100, contrib_indexed=indexed, dividend_yield=dy / 100, reinvest=reinv, tax_div=tdiv / 100, tax_cg=tcg / 100,
                      fx_drift=fxd / 100, fx_vol=fxv / 100, fx_corr=fxc, fx_start=fx_now if inst.currency != "CHF" and fxs is not None else 1.0,
                      local_ccy=inst.currency if (inst.currency != "CHF" and fxs is not None) else "CHF", n_sims=int(nsim), dist=dist)
    if initial + monthly + yearly <= 0:
        st.error("Bitte mindestens einen Einzahlungsbetrag > 0 eingeben.")
        return
    res = K.run(ci)
    tab = K.final_table(res)
    probs = K.probabilities(res)
    inv = float(res.invested[-1])
    st.markdown(f"## Ergebnis nach {years:g} Jahren")
    st.caption(f"Annahmen: Rendite {T.fmt_pct(ret)} p.a. ({rnote}), Volatilität {vol_in:.1f} %, TER {ter:.2f} %, Inflation {infl:.1f} %. Gesamte Einzahlungen {T.fmt_money(inv, 'CHF')}.")
    cols = st.columns(5)
    for c, nm in zip(cols, [n for n, _ in K.SCEN]):
        r = tab[tab["Szenario"] == nm].iloc[0]
        c.metric(nm, T.fmt_money(r["Endvermögen (nach Steuer)"], "CHF"), f"{r['Rendite auf Einzahlung']:+.0%} auf Einzahlung")
    C.plot(charts.wealth_calc(K.bands(res), "CHF", log=st.checkbox("Log-Skala", False, key="calc_log")), "calc_w")
    t1, t2, t3, t4 = st.tabs(["Szenarien-Tabelle", "Wahrscheinlichkeiten", "Kosten", "Verteilung"])
    with t1:
        show = tab.copy()
        for c in show.columns:
            if c == "Szenario":
                continue
            if c.startswith("Rendite"):
                show[c] = show[c].map(lambda v: T.fmt_pct(v, 1))
            elif c.startswith("Wechselkurs"):
                show[c] = show[c].map(lambda v: f"{v:.4f}")
            elif c.startswith("Endvermögen in "):
                show[c] = show[c].map(lambda v: T.fmt_money(v, ci.local_ccy))
            else:
                show[c] = show[c].map(lambda v: T.fmt_money(v, "CHF"))
        st.dataframe(show, hide_index=True)
        st.caption(f"«Real» = Kaufkraft von heute (Division durch {(1 + infl / 100) ** years:.3f}). «Endvermögen in {ci.local_ccy}» = Endvermögen nach Steuer ÷ Wechselkurs am Ende (CHF je Einheit); "
                   "Einzahlungen erfolgen in CHF. Steuer = Satz × (Endvermögen − Einzahlungen), nur bei Gewinn.")
        for n in res.notes:
            st.caption("ℹ " + n)
    with t2:
        st.dataframe(pd.DataFrame({"Ereignis": list(probs), "Wahrscheinlichkeit": [T.fmt_pct(v, 1) for v in probs.values()]}), hide_index=True)
        fin = res.paths[:, -1].astype(float)
        mult = st.number_input("Wahrscheinlichkeit, dass Endvermögen ≥ X × Einzahlungen", 0.1, 50.0, 1.5, 0.1)
        st.write(f"P = **{T.fmt_pct(float((fin >= mult * inv).mean()), 1)}**")
    with t3:
        fb = K.fee_burden(ci)
        C.kv({"Endvermögen ohne Gebühren (det.)": T.fmt_money(fb["ohne Gebühren"], "CHF"), "Endvermögen mit Gebühren (det.)": T.fmt_money(fb["mit Gebühren"], "CHF"),
              "Gebührenbelastung total": T.fmt_money(fb["Gebührenbelastung total"], "CHF"), "… davon TER": T.fmt_money(fb["davon TER"], "CHF"),
              "… davon Einstiegsgebühren": T.fmt_money(fb["davon Einstiegsgebühren"], "CHF"), "Anteil am gebührenfreien Endvermögen": T.fmt_pct(fb["Anteil am gebührenfreien Endvermögen"], 1)})
        st.caption("Deterministischer Vergleich auf dem Rendite-Pfad ohne Volatilität.")
    with t4:
        import plotly.graph_objects as go
        fin = res.paths[:, -1].astype(float)
        f = go.Figure(go.Histogram(x=np.clip(fin, 0, np.percentile(fin, 99.5)), nbinsx=80, marker_color=T.GOLD, opacity=.85))
        f.add_vline(x=inv, line=dict(color=T.RED, dash="dash"), annotation_text="Einzahlungen")
        f.add_vline(x=float(np.median(fin)), line=dict(color=T.TEXT, dash="dot"), annotation_text="Median")
        f.update_layout(title="Verteilung des Endvermögens (CHF, vor Steuern, bis 99,5. Pz.)", height=340, showlegend=False)
        st.plotly_chart(f, key="calc_h")
    C.disclaimer()
