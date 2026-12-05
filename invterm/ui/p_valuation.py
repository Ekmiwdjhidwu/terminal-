"""Bewertungsmodelle: DCF, Reverse-DCF, DDM, relative Bewertung, Szenarien, Sensitivität/Tornado – alle Annahmen editierbar."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import streamlit as st

from .. import fx, services as S
from ..analytics import valuation as V
from . import charts, components as C, state, theme as T


def _pct_in(label, val, key, lo=-30.0, hi=60.0, step=0.5, help=None):
    return st.number_input(label, min_value=float(lo), max_value=float(hi), value=float(min(max(round(val * 100, 2), lo), hi)), step=float(step), key=key, help=help) / 100


def render() -> None:
    st.markdown("# Bewertungsmodelle")
    inst = C.require_instrument()
    if inst is None:
        return
    ser = C.get_series(inst, None)
    if ser is None:
        return
    C.header(inst, ser)
    if inst.type != "EQUITY":
        st.info("Unternehmensbewertung (DCF/DDM/relativ) gilt für Einzelaktien. Für ETFs/Fonds/Indizes siehe Monte-Carlo, Risiko und ETF-Analyse.")
        return
    fb = state.cached_fund(inst.symbol, inst.currency)
    if fb.table.empty or "Umsatz" not in fb.table:
        st.warning("Keine Abschlussdaten – Bewertungsmodelle nicht berechenbar. " + " ".join(fb.notes))
        return
    price = float(ser.prices.df["Close"].iloc[-1])
    fin_ccy = fb.financial_ccy or inst.currency
    lr = state.cached_long_rate(fin_ccy)
    try:
        inp0, meta = S.default_dcf(fb, price, lr["rate"])
    except Exception as e:
        st.error(f"Startannahmen nicht ableitbar: {e}")
        return
    conv = 1.0
    if fin_ccy != inst.currency:
        try:
            s_, _ = fx.fx_series(fin_ccy, inst.currency)
            conv = float(s_.iloc[-1])
            st.warning(f"Abschlüsse in {fin_ccy}, Kurs in {inst.currency}: Wert je Aktie wird mit dem aktuellen Wechselkurs {conv:.4f} umgerechnet.")
        except Exception as e:
            st.error(f"Wechselkurs {fin_ccy}/{inst.currency} nicht verfügbar – Vergleich mit dem Kurs nicht möglich: {e}")
            return
    k = inst.symbol
    st.caption(f"Kurs {T.fmt_money(price, inst.currency, 2)} ({ser.price.index[-1]:%d.%m.%Y}) · Abschlüsse in {fin_ccy} · Risikoloser Zins (10J): {T.fmt_pct(lr['rate'], 2)} – {lr['source']} {lr['date']}")
    if inp0.fcf_margin0 < 0:
        st.warning("Die aktuelle FCF-Marge ist negativ – ein DCF auf Basis von Free Cashflow ist hier nur eingeschränkt aussagekräftig (z. B. Finanzierungsgeschäft, Investitionszyklus).")
    if abs(meta["wacc_raw"] - inp0.wacc) > 1e-9:
        st.warning(f"Rechnerischer WACC {T.fmt_pct(meta['wacc_raw'])} → verwendet {T.fmt_pct(inp0.wacc)} (Mindest-WACC {T.fmt_pct(meta['wacc_floor'], 1)} als Vorsichtsannahme; "
                   "bei sehr niedrigen Zinsen/Betas wären die Kapitalkosten sonst unrealistisch tief). Unten änderbar.")

    with st.expander("Annahmen (alle änderbar) – Herkunft der Startwerte", expanded=True):
        a1, a2, a3 = st.columns(3)
        with a1:
            st.markdown("**Geschäft**")
            rev = st.number_input(f"Umsatz Basis (Mio {fin_ccy})", value=float(inp0.revenue0 / 1e6), step=100.0, key=f"v_rev_{k}", help=meta["sources"].get("Umsatz")) * 1e6
            m0 = _pct_in("FCF-Marge heute (%)", inp0.fcf_margin0, f"v_m0_{k}", -50, 80, 0.5, meta["sources"].get("FCF-Marge"))
            mt = _pct_in("Ziel-FCF-Marge nach N Jahren (%)", inp0.target_margin, f"v_mt_{k}", -50, 80, 0.5, meta["sources"].get("Ziel-Marge"))
            yrs = st.slider("Explizite Prognosejahre", 3, 20, 10, key=f"v_yrs_{k}")
        with a2:
            st.markdown("**Wachstum**")
            g1 = _pct_in("Umsatzwachstum Jahr 1 (%)", inp0.growth_start, f"v_g1_{k}", -30, 60, 0.5, meta["sources"].get("Wachstum Start"))
            gN = _pct_in("Umsatzwachstum Jahr N (%)", inp0.growth_end, f"v_gN_{k}", -10, 30, 0.5, "Lineare Überleitung von Jahr 1 zu Jahr N")
            tg = _pct_in("Ewiges Wachstum (%)", inp0.terminal_growth, f"v_tg_{k}", -2, 6, 0.1, "Sollte langfristig ≤ nominales BIP-Wachstum liegen")
        with a3:
            st.markdown("**Kapitalkosten (CAPM/WACC)**")
            rf = _pct_in("Risikoloser Zins (%)", meta["rf"], f"v_rf_{k}", -1, 15, 0.1, lr["source"])
            beta = st.number_input("Beta (Blume-bereinigt)", value=float(round(meta["beta"], 2)), step=0.05, key=f"v_beta_{k}", help=meta["sources"].get("Beta"))
            erp = _pct_in("Aktienrisikoprämie (%)", meta["erp"], f"v_erp_{k}", 1, 12, 0.25, "Annahme (nicht aus Daten ableitbar); historisch meist 4–6 %")
            kd = _pct_in("Fremdkapitalzins vor Steuern (%)", meta["kd"], f"v_kd_{k}", 0, 20, 0.25, meta["sources"].get("Fremdkapitalkosten"))
            tax = _pct_in("Steuersatz (%)", 0.21, f"v_tax_{k}", 0, 45, 1.0)
            floor = _pct_in("Mindest-WACC (%)", meta["wacc_floor"], f"v_floor_{k}", 0, 15, 0.25, "Vorsichtsannahme gegen unrealistisch niedrige Kapitalkosten")
            w = V.capm_wacc(rf, beta, erp, kd, tax, meta["mcap"] or 1.0, meta["debt"])
            wacc_manual = st.checkbox("WACC manuell festlegen", key=f"v_wm_{k}")
            wacc = _pct_in("WACC (%)", max(w["wacc"], floor), f"v_wacc_{k}", 1, 25, 0.1) if wacc_manual else max(w["wacc"], floor)
            st.caption(f"Eigenkapitalkosten {T.fmt_pct(w['ke'])} · Fremdkapital nach Steuern {T.fmt_pct(w['kd_after_tax'])} · Gewichte EK {T.fmt_pct(w['we'], 0)} / FK {T.fmt_pct(w['wd'], 0)} "
                       f"→ rechnerisch {T.fmt_pct(w['wacc'], 2)} → **verwendet {T.fmt_pct(wacc, 2)}**")
        b1, b2 = st.columns(2)
        nd = b1.number_input(f"Nettoschulden (Mio {fin_ccy}; negativ = Netto-Cash)", value=float(inp0.net_debt / 1e6), step=100.0, key=f"v_nd_{k}") * 1e6
        sh = b2.number_input("Aktien (Mio)", value=float(inp0.shares / 1e6), step=10.0, key=f"v_sh_{k}", help=meta["sources"].get("Aktien", "Yahoo sharesOutstanding")) * 1e6
    if sh <= 0:
        st.error("Aktienanzahl fehlt – bitte eingeben.")
        return
    if wacc <= tg:
        st.error("WACC muss grösser als das ewige Wachstum sein.")
        return
    inp = V.DCFInputs(rev, m0, mt, g1, gN, yrs, tg, wacc, nd, sh)
    res = V.dcf(inp)
    ps = res["per_share"] * conv
    ud = ps / price - 1

    tabs = st.tabs(["DCF", "Reverse-DCF", "Dividend Discount", "Relative Bewertung", "Szenarien", "Sensitivität & Einfluss", "Zusammenfassung"])
    with tabs[0]:
        cols = st.columns(5)
        cols[0].metric(f"Wert je Aktie ({inst.currency})", T.fmt_num(ps, 2), T.fmt_pct(ud, 1, sign=True) + " vs. Kurs")
        cols[1].metric("Unternehmenswert (EV)", T.fmt_big(res["ev"], fin_ccy))
        cols[2].metric("Eigenkapitalwert", T.fmt_big(res["equity"], fin_ccy))
        cols[3].metric("Terminal-Value-Anteil", T.fmt_pct(res["tv_share"], 0))
        cols[4].metric("Impliziter Exit-Multiple (TV/FCF)", T.fmt_num(res["tv"] / res["table"]["FCF"].iloc[-1], 1))
        tab = res["table"]
        c1, c2 = st.columns(2)
        import plotly.graph_objects as go
        f = go.Figure()
        f.add_trace(go.Bar(x=tab["Jahr"], y=tab["FCF"] / 1e9, name="FCF (Mrd)", marker_color=T.GOLD))
        f.add_trace(go.Bar(x=tab["Jahr"], y=tab["Barwert FCF"] / 1e9, name="Barwert FCF (Mrd)", marker_color=T.PALETTE[1]))
        f.update_layout(title=f"Free Cashflow und Barwert (Mrd {fin_ccy})", barmode="group", height=320, hovermode="x unified")
        c1.plotly_chart(f, key="dcf_fcf")
        f2 = go.Figure()
        f2.add_trace(go.Scatter(x=tab["Jahr"], y=tab["Wachstum"] * 100, name="Umsatzwachstum", line=dict(color=T.GOLD)))
        f2.add_trace(go.Scatter(x=tab["Jahr"], y=tab["FCF-Marge"] * 100, name="FCF-Marge", line=dict(color=T.PALETTE[1])))
        f2.update_layout(title="Annahmepfade (%)", height=320, hovermode="x unified")
        c2.plotly_chart(f2, key="dcf_paths")
        show = tab.copy()
        show["Umsatz"] = show["Umsatz"].map(T.fmt_big)
        show["FCF"] = show["FCF"].map(T.fmt_big)
        show["Barwert FCF"] = show["Barwert FCF"].map(T.fmt_big)
        show["Wachstum"] = show["Wachstum"].map(T.fmt_pct)
        show["FCF-Marge"] = show["FCF-Marge"].map(T.fmt_pct)
        show["Diskontfaktor"] = show["Diskontfaktor"].map(lambda v: f"{v:.3f}")
        st.dataframe(show, hide_index=True)
        C.tip(f"Methode: FCF_t = Umsatz_t × FCF-Marge_t; Barwert mit WACC; Terminal Value (Gordon) = FCF_N×(1+g)/(WACC−g), diskontiert über {yrs} Jahre; "
              f"EV − Nettoschulden = Eigenkapitalwert; ÷ Aktien. Ein Terminal-Value-Anteil über ~75 % bedeutet: der Wert hängt fast ganz an Annahmen jenseits der Prognose.")
    with tabs[1]:
        rv = V.reverse_dcf(price / conv, inp)
        if rv.get("ok"):
            st.metric("Vom Markt eingepreistes Umsatzwachstum (Jahr 1, linear auf ewiges Wachstum abnehmend)", T.fmt_pct(rv["implied_growth"]),
                      help="Bei sonst unveränderten Annahmen")
            st.markdown(f"Verglichen mit Ihrer Annahme von **{T.fmt_pct(g1)}** (Jahr 1) und historischem Umsatz-CAGR von **{T.fmt_pct(meta.get('ebit_margin') and __import__('invterm.analytics.fundamentals', fromlist=['x']).cagr_of(fb.table['Umsatz']))}**.")
            gs = np.linspace(-0.05, 0.30, 36)
            vals = [V.dcf(replace(inp, growth_start=g, growth_end=min(g, tg) if g > tg else g))["per_share"] * conv for g in gs]
            import plotly.graph_objects as go
            f = go.Figure(go.Scatter(x=gs * 100, y=vals, line=dict(color=T.GOLD)))
            f.add_hline(y=price, line=dict(color=T.TEXT, dash="dash"), annotation_text="aktueller Kurs")
            f.add_vline(x=rv["implied_growth"] * 100, line=dict(color=T.RED, dash="dot"))
            f.update_layout(title="Wert je Aktie in Abhängigkeit vom Startwachstum", height=340, xaxis_title="Umsatzwachstum Jahr 1 (%)", hovermode="x unified")
            st.plotly_chart(f, key="rdcf")
        else:
            st.warning(rv.get("reason"))
    with tabs[2]:
        dps = info_dps(state.cached_info(inst.symbol), ser)
        if dps is None or dps <= 0:
            st.info("Keine Dividende gefunden – Dividend Discount Model nicht anwendbar.")
        else:
            c1, c2, c3 = st.columns(3)
            ke = w["ke"]
            ke_in = _pct_in("Eigenkapitalkosten (%)", ke, f"d_ke_{k}", 1, 25, 0.1)
            gd1 = _pct_in("Dividendenwachstum Phase 1 (%)", float(np.clip(inp.growth_start, 0, 0.10)), f"d_g1_{k}", -10, 30, 0.5)
            ny = c3.slider("Jahre Phase 1", 0, 15, 5, key=f"d_ny_{k}")
            gdt = _pct_in("Ewiges Dividendenwachstum (%)", tg, f"d_gt_{k}", -2, 6, 0.1)
            dd = V.ddm(dps, ke_in, gd1, ny, gdt)
            if dd["ok"]:
                st.metric(f"DDM-Wert je Aktie ({inst.currency})", T.fmt_num(dd["value"], 2), T.fmt_pct(dd["value"] / price - 1, 1, sign=True) + " vs. Kurs")
                st.caption(f"Letzte 12 Monate Dividende je Aktie: {dps:.3f} {inst.currency}. Barwert Phase 1: {dd['pv_dividends']:.2f}, Terminal: {dd['pv_tv']:.2f}.")
            else:
                st.warning(dd["reason"])
    with tabs[3]:
        info = state.cached_info(inst.symbol)
        extra = st.text_input("Vergleichswerte ergänzen (Ticker, kommagetrennt)", key=f"r_extra_{k}")
        ex = tuple(x.strip().upper() for x in extra.split(",") if x.strip())
        pm = state.cached_peers(inst.symbol, ex)
        if pm is None or pm.empty:
            st.info("Keine Vergleichswerte verfügbar – eigene Ticker oben eintragen.")
        else:
            shares = info.get("sharesOutstanding") or sh
            comp = {"eps": info.get("trailingEps"), "ebitda_ps": (info.get("ebitda") or 0) / shares if shares else None,
                    "sales_ps": (info.get("totalRevenue") or 0) / shares if shares else None, "book_ps": info.get("bookValue"),
                    "net_debt_ps": ((info.get("totalDebt") or 0) - (info.get("totalCash") or 0)) / shares if shares else 0}
            rel = V.relative_valuation(comp, pm, price)
            show = rel.copy()
            show["Impliziter Kurs"] = show["Impliziter Kurs"].map(lambda v: T.fmt_num(v, 2) if pd.notna(v) else "n/v")
            show["vs. Kurs"] = show["vs. Kurs"].map(lambda v: T.fmt_pct(v, 1, sign=True) if pd.notna(v) else "n/v")
            show["Peer-Median"] = show["Peer-Median"].map(lambda v: T.fmt_num(v, 2) if pd.notna(v) else "n/v")
            st.dataframe(show, hide_index=True)
            st.dataframe(pm.rename(columns={"pe": "KGV", "ev_ebitda": "EV/EBITDA", "ps": "KUV", "pb": "KBV", "mcap": "Marktkap."}).drop(columns=["fpe", "margin", "roe", "growth"], errors="ignore"), hide_index=True)
            C.tip("Impliziter Kurs = Peer-Median-Multiple × Kennzahl des Titels (Yahoo-Info, trailing). Vergleichbarkeit begrenzt: unterschiedliche Branchen, Länder, Bilanzierung und Währungen. "
                  "Die Peers sind von Yahoo vorgeschlagen und können unpassend sein – bitte prüfen und ggf. ergänzen.")
    with tabs[4]:
        st.markdown("Pessimistische und optimistische Annahmen relativ zum Basisfall (frei einstellbar):")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Pessimistisch**")
            bg = st.number_input("Wachstum Jahr 1 (PP)", value=-3.0, step=0.5, key=f"sb_g_{k}") / 100
            bm = st.number_input("Ziel-Marge (PP)", value=-3.0, step=0.5, key=f"sb_m_{k}") / 100
            bw = st.number_input("WACC (PP)", value=1.0, step=0.25, key=f"sb_w_{k}") / 100
        with c2:
            st.markdown("**Optimistisch**")
            ug = st.number_input("Wachstum Jahr 1 (PP) ", value=3.0, step=0.5, key=f"su_g_{k}") / 100
            um = st.number_input("Ziel-Marge (PP) ", value=3.0, step=0.5, key=f"su_m_{k}") / 100
            uw = st.number_input("WACC (PP) ", value=-1.0, step=0.25, key=f"su_w_{k}") / 100
        pw = st.slider("Gewichtung pessimistisch / Basis / optimistisch (%)", 0, 100, (25, 75), key=f"sb_p_{k}")
        probs = (pw[0] / 100, (pw[1] - pw[0]) / 100, (100 - pw[1]) / 100)
        sc = V.scenario_values(inp, {"growth_start": g1 + bg, "target_margin": mt + bm, "wacc": max(wacc + bw, tg + 0.005)},
                               {"growth_start": g1 + ug, "target_margin": mt + um, "wacc": max(wacc + uw, tg + 0.005)}, probs)
        sc["Wert je Aktie"] = sc["Wert je Aktie"] * conv
        wavg = float((sc["Wert je Aktie"] * sc["Gewicht"]).sum())
        show = sc.copy()
        for c in ["Wachstum Start", "Ziel-Marge", "WACC", "Ewiges Wachstum", "Gewicht"]:
            show[c] = show[c].map(T.fmt_pct)
        show["Wert je Aktie"] = show["Wert je Aktie"].map(lambda v: T.fmt_num(v, 2))
        show["EV"] = show["EV"].map(T.fmt_big)
        st.dataframe(show, hide_index=True)
        st.metric("Wahrscheinlichkeitsgewichteter Wert je Aktie", T.fmt_num(wavg, 2), T.fmt_pct(wavg / price - 1, 1, sign=True) + " vs. Kurs")
    with tabs[5]:
        c1, c2 = st.columns(2)
        waccs = np.round(np.arange(wacc - 0.02, wacc + 0.0201, 0.01), 4)
        gs = np.round(np.arange(max(tg - 0.01, -0.01), tg + 0.0101, 0.005), 4)
        grid = V.sensitivity_grid(inp, waccs, gs) * conv
        c1.plotly_chart(charts.sensitivity_heat(grid, price), key="sens")
        tn = V.tornado(inp)
        tn[["Wert bei Abzug", "Wert bei Zuschlag", "Basis"]] *= conv
        c2.plotly_chart(charts.tornado_chart(tn), key="tornado")
        top = tn.iloc[0]
        st.markdown(f"**Grösster Einfluss:** {top['Annahme']} (Spanne {T.fmt_pct(top['Spannweite %'], 0)} des Basiswerts). "
                    "Die Variation je Annahme ist eine feste, hier ausgewiesene Schrittweite – Rangfolge ändert sich mit der Wahl der Schritte.")
    with tabs[6]:
        rows = [("DCF Pessimistisch–Optimistisch", float(sc["Wert je Aktie"].min()), ps, float(sc["Wert je Aktie"].max()))]
        an = (fb.analyst or {}).get("price_targets") or {}
        if an.get("low") and an.get("high"):
            rows.append(("Analysten-Kursziele (Konsens, Yahoo)", an["low"], an.get("mean") or an.get("current"), an["high"]))
        rel_vals = rel["Impliziter Kurs"].dropna() if "rel" in dir() and rel is not None else pd.Series(dtype=float)
        if len(rel_vals) >= 1:
            rows.append(("Relative Bewertung (Peer-Multiples)", float(rel_vals.min()), float(rel_vals.median()), float(rel_vals.max())))
        d = ser.prices.df["Close"].loc[ser.price.index[-1] - pd.DateOffset(years=1):]
        rows.append(("52-Wochen-Spanne (Kurs)", float(d.min()), float(d.median()), float(d.max())))
        C.plot(charts.football_field(rows, price, inst.currency), "football")
        C.tip("Spannen sind modell- und annahmeabhängig und kein Kursziel dieses Terminals. Quellen: eigene DCF-Annahmen (oben), Yahoo-Analystenkonsens, Yahoo-Peers, Kursdaten.")
    C.disclaimer()


def info_dps(info: dict, ser) -> float | None:
    d = ser.prices.df["Dividends"]
    last12 = d.loc[d.index[-1] - pd.DateOffset(years=1):].sum()
    if last12 > 0:
        return float(last12)
    v = info.get("dividendRate")
    return float(v) if v else None
