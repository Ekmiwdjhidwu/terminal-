"""Monte-Carlo-Simulation: alle Modelle, Szenarien, Perzentile, Wahrscheinlichkeiten, Annahmen, Modellvergleich."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from .. import services as S
from ..analytics import montecarlo as mc
from . import charts, components as C, state, theme as T

HORIZONS = [1, 3, 5, 10, 15, 20, 30]
SIMS = [10_000, 25_000, 50_000, 100_000]
MODEL_HELP = {
    "gbm": "Normalverteilte Log-Renditen mit historischer Volatilität. Einfach, unterschätzt aber Extremereignisse.",
    "bootstrap": "Zieht historische Monatsrenditen mit Zurücklegen. Übernimmt echte Verteilung (Schiefe, Fat Tails), aber keine Zeitabhängigkeit.",
    "block": "Zieht Blöcke aufeinanderfolgender Monate. Bewahrt Volatilitäts-Cluster und Autokorrelation.",
    "student_t": "t-verteilte Renditen mit geschätzten Freiheitsgraden: dickere Ränder als die Normalverteilung.",
    "regime": "Zwei Zustände (ruhig/turbulent) mit Markov-Übergängen, geschätzt aus der Historie.",
    "garch": "Zeitvariable Volatilität (GARCH(1,1), t-Innovationen), auf Tagesdaten geschätzt. Braucht ≥ ~4 Jahre Daten.",
}


def render() -> None:
    st.markdown("# Monte-Carlo-Simulation")
    inst = C.require_instrument()
    if inst is None:
        return
    ccy = state.report_ccy()  # Berichtswährung wird in der Seitenleiste gewählt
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

    st.markdown(f"<div class='tip'><b>Drei Ebenen – bitte nicht vermischen:</b> "
                f"① <b>Historische Daten</b>: {base.total.index[0]:%d.%m.%Y}–{base.total.index[-1]:%d.%m.%Y} in {base.currency} (Gesamtrendite inkl. Dividenden). "
                f"② <b>Annahmen</b>: erwartete Rendite, Volatilität, Zinssatz – unten einstellbar und dokumentiert. "
                f"③ <b>Simulation</b>: zufällige Pfade aus ①+②. Sie ist <b>keine Prognose</b>.</div>", unsafe_allow_html=True)

    with st.form("mc_form"):
        c1, c2, c3, c4 = st.columns(4)
        model = c1.selectbox("Modell", list(mc.MODELS), format_func=lambda k: mc.MODELS[k], index=1)
        nsim = c2.selectbox("Anzahl Simulationen", SIMS, index=1, format_func=lambda n: f"{n:,}".replace(",", "'"))
        hz = c3.selectbox("Anlagehorizont", HORIZONS + ["Eigener"], index=3, format_func=lambda h: f"{h} Jahre" if h != "Eigener" else "Eigener Wert")
        custom = c4.number_input("Eigener Horizont (Jahre)", 0.5, 50.0, 12.0, 0.5, disabled=False)
        c1, c2, c3, c4 = st.columns(4)
        amount = c1.number_input(f"Anlagebetrag ({base.currency})", 1.0, 1e12, 10_000.0, 1000.0, format="%.0f")
        mode = c2.selectbox("Renditeannahme", ["shrink", "hist", "manual"],
                            format_func={"shrink": "Konservativ (Historie + Prior)", "hist": "Rein historisch", "manual": "Manuell"}.get)
        manual = c3.number_input("Manuell: Rendite p.a. (%)", -20.0, 50.0, 6.0, 0.5)
        basis = c4.selectbox("Manuell bedeutet", ["arithmetisch", "geometrisch"], help="Arithmetisch = Erwartungswert der Jahresrendite; geometrisch = mediane Wachstumsrate (CAGR).")
        c1, c2, c3, c4 = st.columns(4)
        prior_in = c1.number_input("Prior-Rendite p.a. (%)", -5.0, 20.0, float(round(prior * 100, 1)), 0.5, help="Langfristige Erwartung der Anlageklasse; Standard aus config/settings.json.")
        prior_sd = c2.number_input("Unsicherheit Prior (σ, %)", 0.5, 10.0, 3.0, 0.5)
        vol_ov = c3.number_input("Volatilität überschreiben (% p.a., 0 = historisch)", 0.0, 200.0, 0.0, 1.0)
        block = c4.number_input("Blocklänge (Monate)", 2, 24, 6, disabled=False)
        c1, c2, c3 = st.columns(3)
        unc = c1.checkbox("Parameterunsicherheit berücksichtigen", True, help="Die Rendite ist selbst unsicher; sonst werden Bänder zu eng.")
        seed = c2.number_input("Zufallsstartwert (Reproduzierbarkeit)", 0, 2**31 - 1, 42)
        rf_in = c3.number_input(f"Risikoloser Zins p.a. (%) – {rf['source']}", -2.0, 15.0, float(round(rf["rate"] * 100, 2)), 0.1)
        go = st.form_submit_button("Simulation starten", type="primary")
    st.caption(f"Modellbeschreibung: {MODEL_HELP[model]}")
    years = float(custom) if hz == "Eigener" else float(hz)

    sd = dict(model=model, n_sims=int(nsim), years=years, seed=int(seed), return_mode=mode, manual_return=manual / 100, basis=basis,
              prior_mean=prior_in / 100, prior_sd=prior_sd / 100, vol_override=(vol_ov / 100 if vol_ov > 0 else None), param_uncertainty=unc,
              block_len=int(block), rf=rf_in / 100)
    key = f"{inst.symbol}|{base.currency}|{base.total.index[-1]}|{len(base.total)}|{sorted(sd.items())}"
    sig = st.session_state.get("mc_sig")
    if go or sig == key or "mc_first" not in st.session_state:
        st.session_state["mc_first"] = True
        st.session_state["mc_sig"] = key
        with st.spinner(f"Simuliere {nsim:,} Pfade …".replace(",", "'")):
            res, fit = state.cached_mc(key, base.total, sd)
    else:
        st.info("Einstellungen geändert – «Simulation starten» drücken.")
        res, fit = state.cached_mc(st.session_state["mc_sig"], base.total, sd) if sig else (None, None)
        if res is None:
            return
    if res is None:
        st.error(f"Modell «{mc.MODELS[model]}» nicht anwendbar: {fit.reason}")
        st.caption("Wählen Sie ein anderes Modell, z. B. GBM oder Historical Bootstrap (brauchen weniger Historie).")
        return
    for w in fit.warnings:
        st.warning(w)
    if base.total.index[0] > pd.Timestamp.today() - pd.DateOffset(years=5):
        st.warning(f"Nur {len(res.assumptions) and res.assumptions['Historische Beobachtungen (Monate)']} Monate Historie: Parameter sind sehr unsicher.")
    stt = res.settings
    cur = base.currency
    A = res.assumptions
    summ = mc.summary(res)
    pr = mc.probabilities(res)

    st.markdown(f"## Ergebnisse nach {res.years:g} Jahren – Einsatz {T.fmt_money(amount, cur)}")
    cols = st.columns(6)
    cols[0].metric("Erwarteter Endwert", T.fmt_money(summ["Erwarteter Endwert (Mittel)"] * amount, cur))
    cols[1].metric("Median Endwert", T.fmt_money(summ["Median Endwert"] * amount, cur))
    cols[2].metric("CAGR (Median)", T.fmt_pct(summ["CAGR (Median)"]))
    cols[3].metric("Max. Drawdown (Median)", T.fmt_pct(summ["Max. Drawdown (Median)"]))
    cols[4].metric("Sharpe / Sortino", f"{summ['Sharpe Ratio']:.2f} / {summ['Sortino Ratio']:.2f}")
    cols[5].metric("P(Verlust)", T.fmt_pct(pr["Verlust"]))

    t_fan, t_sc, t_prob, t_hz, t_dist, t_ass, t_cmp = st.tabs(["Fächer", "5 Szenarien", "Wahrscheinlichkeiten", "Perzentile je Horizont", "Verteilungen", "Annahmen & Modell", "Modellvergleich"])
    with t_fan:
        log = st.checkbox("Log-Skala", False, key="mc_log")
        npaths = st.slider("Einzelne Pfade anzeigen", 0, 100, 20, key="mc_paths")
        C.plot(charts.fan_chart(res, amount, cur, log=log, show_paths=npaths), "mc_fan")
        st.caption("Bänder: 1.–99., 5.–95., 10.–90., 25.–75. Perzentil der simulierten Vermögen; Linie = Median. Nominale Werte in " + cur + ", vor Steuern/Gebühren.")
    with t_sc:
        sc = mc.scenario_table(res, amount)
        show = sc.copy()
        show["Endwert"] = show["Endwert"].map(lambda v: T.fmt_money(v, cur))
        show["Gewinn/Verlust"] = show["Gewinn/Verlust"].map(lambda v: T.fmt_money(v, cur))
        for c in ("Rendite gesamt", "CAGR"):
            show[c] = show[c].map(lambda v: T.fmt_pct(v))
        st.dataframe(show, hide_index=True)
        C.plot(charts.scenario_lines(res, amount, cur), "mc_scl")
        st.caption("Szenarien = Perzentile der Simulation (1./10./50./90./99.), keine Prognosen; «Extrem» ist ein seltenes, aber mögliches Ergebnis.")
    with t_prob:
        c1, c2 = st.columns([2, 3])
        with c1:
            st.dataframe(pd.DataFrame({"Ereignis": list(pr), "Wahrscheinlichkeit": [T.fmt_pct(v, 1) for v in pr.values()]}), hide_index=True)
            st.markdown("**Weitere Kennzahlen**")
            C.kv({"CAGR (Mittel)": T.fmt_pct(summ["CAGR (Mittel)"]), "Erwartete Rendite p.a. (Erwartungswert)": T.fmt_pct(summ["Erwartete Rendite p.a. (aus Erwartungswert)"]),
                  "Volatilität p.a. (Ø Pfade)": T.fmt_pct(summ["Volatilität p.a. (Ø Pfade)"]), "Max. DD (schlimmste 5 %)": T.fmt_pct(summ["Max. Drawdown (95. Pz., schlimmer)"])})
        with c2:
            C.plot(charts.final_hist(res, amount, cur), "mc_fh")
        C.plot(charts.mdd_hist(res), "mc_mdd")
        thr = st.number_input("Wahrscheinlichkeit für beliebiges Vielfaches (z. B. 1.5 = +50 %)", 0.01, 100.0, 1.5, 0.1, key="mc_thr")
        w = res.wealth_rec[:, -1]
        st.write(f"P(Endwert ≥ {thr:g}× Einsatz) = **{T.fmt_pct(float((w >= thr).mean()), 1)}**; P(Endwert < {thr:g}×) = {T.fmt_pct(float((w < thr).mean()), 1)}.")
    with t_hz:
        rows = []
        for h in [h for h in HORIZONS if h <= res.years + 1e-9] + ([res.years] if res.years not in HORIZONS else []):
            m = int(round(h * 12))
            w = res.wealth_rec[:, mc._col(res, m)].astype(float)
            q = np.percentile(w, mc.PCTS) * amount
            rows.append([f"{h:g} J."] + list(q))
        tab = pd.DataFrame(rows, columns=["Horizont"] + [f"{p}. Pz." for p in mc.PCTS])
        st.dataframe(tab.assign(**{c: tab[c].map(lambda v: T.fmt_money(v, cur)) for c in tab.columns[1:]}), hide_index=True)
        C.plot(charts.heat_table(tab.set_index("Horizont"), f"Endwert in {cur} nach Perzentil und Horizont", ",.0f"), "mc_hzheat")
        st.caption("Horizonte über dem gewählten Anlagehorizont werden nicht simuliert – Horizont oben erhöhen.")
        probs = pd.DataFrame({f"{h:g} J.": mc.probabilities(res, int(round(h * 12))) for h in [h for h in HORIZONS if h <= res.years]}).T
        st.dataframe(probs.apply(lambda c: c.map(lambda v: T.fmt_pct(v, 1))), )
    with t_dist:
        c1, c2 = st.columns(2)
        cagr = (res.final ** (1 / res.years) - 1) if res.years > 0 else res.final * 0
        import plotly.graph_objects as go
        f = go.Figure(go.Histogram(x=cagr * 100, nbinsx=80, marker_color=T.GOLD, opacity=.85))
        f.add_vline(x=float(np.median(cagr)) * 100, line=dict(color=T.TEXT, dash="dash"))
        f.update_layout(title="Verteilung der Jahresrendite (CAGR) je Pfad", height=320, xaxis_title="% p.a.", showlegend=False)
        c1.plotly_chart(f, key="mc_cagr")
        f = go.Figure(go.Histogram(x=res.vol_ann * 100, nbinsx=60, marker_color=T.PALETTE[1], opacity=.85))
        f.update_layout(title="Verteilung der realisierten Volatilität je Pfad", height=320, xaxis_title="% p.a.", showlegend=False)
        c2.plotly_chart(f, key="mc_volh")
        hist_m = np.expm1(mc.to_monthly_log(base.total))
        f = go.Figure(go.Histogram(x=hist_m * 100, nbinsx=50, marker_color=T.GREY, name="historisch"))
        f.update_layout(title="Zum Vergleich: historische Monatsrenditen (Eingabedaten)", height=280, xaxis_title="% pro Monat", showlegend=False)
        st.plotly_chart(f, key="mc_histm")
    with t_ass:
        st.markdown("### ① Historische Daten (Eingabe)")
        C.kv({"Quelle/Qualität": f"{local.prices.source} · Stand {local.prices.fetched_at:%d.%m.%Y %H:%M} UTC",
              "Zeitraum": f"{base.total.index[0]:%d.%m.%Y} – {base.total.index[-1]:%d.%m.%Y}", "Währung": cur + (" (umgerechnet, Wechselkurseffekt enthalten)" if cur != inst.currency else ""),
              "Beobachtungen (Monate)": str(A["Historische Beobachtungen (Monate)"]), "Historische Rendite p.a. (arithm.)": T.fmt_pct(A["Historische Rendite p.a. (arithm., Stichprobe)"]),
              "Historische Volatilität p.a.": T.fmt_pct(A["Volatilität p.a. (historisch)"])})
        st.markdown("### ② Annahmen (einstellbar)")
        C.kv({"Modell": A["Modell"], "Rendite-Modus": A["Rendite-Modus"], "Erwartete Rendite p.a. (arithm.)": T.fmt_pct(A["Erwartete Rendite p.a. (arithmetisch)"]) if not pd.isna(A["Erwartete Rendite p.a. (arithmetisch)"]) else "mediane Wachstumsrate fest vorgegeben",
              "Volatilität p.a. (Annahme)": T.fmt_pct(A["Volatilität p.a. (Annahme)"]), "Parameterunsicherheit σ(Rendite)": T.fmt_pct(A["Parameterunsicherheit Rendite (σ p.a.)"]),
              "Prior-Rendite": T.fmt_pct(A["Prior-Rendite"]) if A["Prior-Rendite"] is not None else "—", "Risikoloser Zins": f"{T.fmt_pct(A['Risikoloser Zins p.a.'])} ({rf['source']})", "Hinweis": A["Drift-Hinweis"]})
        st.markdown("### ③ Simulation")
        C.kv({"Pfade": f"{A['Simulationen']:,}".replace(",", "'"), "Horizont": f"{A['Horizont (Jahre)']:g} Jahre", "Schritt": A["Schritt"], "Zufallsstartwert": str(A["Zufallsstartwert"])})
        if fit.params:
            with st.expander("Geschätzte Modellparameter"):
                st.json({k: (float(v) if isinstance(v, (int, float, np.floating)) else (v.tolist() if hasattr(v, "tolist") else str(v))) for k, v in fit.params.items() if not isinstance(v, (pd.Series, pd.DataFrame))})
        C.tip("Die konservative Renditeannahme mischt die (oft zu optimistische) historische Rendite mit einer langfristigen Prior-Annahme, gewichtet nach Datenlänge und Volatilität. "
              "«Rein historisch» übernimmt die Vergangenheit unverändert und überschätzt bei kurzen Historien typischerweise. Keine Annahme ist versteckt: alle Werte stehen oben.")
    with t_cmp:
        st.caption("Alle Modelle mit denselben Annahmen (Rendite-Modus/Prior/Horizont wie oben), 10'000 Pfade.")
        if st.button("Alle Modelle vergleichen", key="mc_cmp"):
            rows, paths = [], {}
            prog = st.progress(0.0)
            for i, m in enumerate(mc.MODELS):
                d = dict(sd, model=m, n_sims=10_000)
                r, f_ = state.cached_mc(f"{key}|cmp|{m}", base.total, d)
                if r is None:
                    rows.append({"Modell": mc.MODELS[m], "Median": "n/a", "5. Pz.": "n/a", "95. Pz.": "n/a", "P(Verlust)": "n/a", "Max-DD (Median)": "n/a", "Hinweis": f_.reason})
                else:
                    w = r.final
                    rows.append({"Modell": mc.MODELS[m], "Median": T.fmt_money(np.median(w) * amount, cur), "5. Pz.": T.fmt_money(np.percentile(w, 5) * amount, cur),
                                 "95. Pz.": T.fmt_money(np.percentile(w, 95) * amount, cur), "P(Verlust)": T.fmt_pct(float((w < 1).mean()), 1),
                                 "Max-DD (Median)": T.fmt_pct(float(np.median(r.mdd))), "Hinweis": "; ".join(f_.warnings)})
                    paths[mc.MODELS[m]] = w
                prog.progress((i + 1) / len(mc.MODELS))
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            import plotly.graph_objects as go
            f = go.Figure()
            for i, (n, w) in enumerate(paths.items()):
                f.add_trace(go.Box(y=w * amount, name=n.split(" ")[0], boxpoints=False, marker_color=T.PALETTE[i % len(T.PALETTE)]))
            f.update_layout(title=f"Endvermögen nach Modell ({cur})", height=380, yaxis_type="log", showlegend=False)
            st.plotly_chart(f, key="mc_cmpbox")
            C.tip("Unterschiede zwischen Modellen zeigen die Modellunsicherheit. Grosse Abweichungen sind ein Warnsignal, dass das Ergebnis stark von Annahmen abhängt.")
    C.disclaimer()
