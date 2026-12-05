"""Anleihenanalyse: Rendite bis Fälligkeit, Duration, Convexity, Zinsszenarien, Kreditspread. Eingaben manuell (kein freier Anleihenkurs-Feed)."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..analytics import bonds as B
from ..sources import macro
from . import components as C, state, theme as T

RATINGS = ["nicht angegeben", "AAA", "AA", "A", "BBB", "BB", "B", "CCC oder tiefer", "Staatsanleihe (ohne Rating-Angabe)"]


@st.cache_data(ttl=3600, show_spinner=False)
def _curves():
    out = {}
    try:
        js, _ = macro.treasury_curve()
        out["US Treasury"] = (pd.DataFrame(js["curve"]), js["date"])
    except Exception as e:
        out["US Treasury"] = (None, str(e))
    try:
        p, _ = macro.snb_confed_yields()
        last = p.dropna(how="all").iloc[-1]
        out["Eidgenossen (SNB)"] = (pd.DataFrame({"Laufzeit (J)": [float(c[:-1]) for c in last.index], "Rendite %": last.values}).dropna(), str(p.dropna(how="all").index[-1].date()))
    except Exception as e:
        out["Eidgenossen (SNB)"] = (None, str(e))
    return out


def render() -> None:
    st.markdown("# Anleihenanalyse")
    st.caption("Für Anleihen existiert kein freier, zuverlässiger Kurs-Feed. Kennung (ISIN) kann über die Suche identifiziert werden (OpenFIGI); Kurs/Rendite werden hier eingegeben. "
               "Zinskurven stammen von US Treasury und SNB.")
    inst = state.current()
    pre = st.session_state.get("bond_prefill") or {}
    if pre:
        st.info(f"Vorbelegt aus Suche: {pre.get('name')} – {pre.get('description')} ({pre.get('isin')}). Werte aus der Beschreibung geparst – bitte mit dem Prospekt abgleichen.")
    with st.expander("Anleihe suchen / identifizieren (ISIN, CUSIP, FIGI)"):
        C.search_box("bond", autoload=False)
        pre = st.session_state.get("bond_prefill") or pre
    c1, c2, c3, c4 = st.columns(4)
    ccy = c1.selectbox("Währung", ["USD", "CHF", "EUR", "GBP", "JPY"], index=0 if not pre else 0, key="b_ccy")
    cpn = c2.number_input("Nominalzins (%)", 0.0, 30.0, float(pre.get("coupon_pct", 4.5)), 0.125, key=f"b_cpn_{pre.get('isin', '')}") / 100
    default_mat = date.fromisoformat(pre["maturity"]) if pre.get("maturity") else date.today() + timedelta(days=365 * 8)
    mat = c3.date_input("Fälligkeit", default_mat, min_value=date.today() + timedelta(days=2), max_value=date(2100, 1, 1), key=f"b_mat_{pre.get('isin', '')}")
    freq = c4.selectbox("Zahlungen pro Jahr", [1, 2, 4, 12], index=1, key="b_freq")
    c1, c2, c3, c4 = st.columns(4)
    settle = c1.date_input("Valuta (Settlement)", date.today(), key="b_settle")
    face = c2.number_input("Nennwert", 1.0, 1e9, 100.0, 100.0, key="b_face")
    mode = c3.radio("Eingabe", ["Kurs (clean, % vom Nennwert)", "Rendite (YTM, %)"], key="b_mode", horizontal=False)
    if mode.startswith("Kurs"):
        px = c4.number_input("Kurs (clean, %)", 1.0, 300.0, 98.5, 0.05, key="b_px")
    else:
        yin = c4.number_input("Rendite (%)", -2.0, 40.0, 4.7, 0.05, key="b_y") / 100
    if mat <= settle:
        st.error("Fälligkeit muss nach der Valuta liegen.")
        return
    bond = B.Bond(cpn, mat, settle, freq, 100.0)
    try:
        y = B.ytm_from_clean(bond, px) if mode.startswith("Kurs") else yin
        px_clean = px if mode.startswith("Kurs") else B.clean_price(bond, y)
        m = B.risk_measures(bond, y)
    except Exception as e:
        st.error(f"Berechnung nicht möglich: {e}")
        return
    cols = st.columns(6)
    cols[0].metric("Rendite bis Fälligkeit (YTM)", T.fmt_pct(y, 3))
    cols[1].metric("Clean / Dirty Preis", f"{px_clean:.3f} / {m['dirty']:.3f}")
    cols[2].metric("Macaulay-Duration", f"{m['macaulay']:.3f} J.")
    cols[3].metric("Modified Duration", f"{m['modified']:.3f}")
    cols[4].metric("Convexity", f"{m['convexity']:.2f}")
    cols[5].metric("DV01 (je 100 Nennwert)", f"{m['dv01']:.4f}")
    C.kv({"Restlaufzeit": f"{m['years_to_maturity']:.2f} Jahre", "Aufgelaufener Zins": f"{m['accrued']:.4f} je 100", "Laufende Verzinsung (Kupon/Kurs)": T.fmt_pct(cpn * 100 / px_clean if px_clean else np.nan, 2),
          "Konvention": "Actual/Actual (Periodenbruchteil), Rendite mit Zahlungsfrequenz aufgezinst, Valuta = Settlement"})
    ql = B.quantlib_check(bond, px_clean)
    if ql:
        dmax = max(abs(ql["ytm"] - y), abs(ql["modified"] - m["modified"]), abs(ql["convexity"] - m["convexity"]) / 100)
        st.caption(f"✓ Gegenprobe mit QuantLib: YTM {ql['ytm']:.5%}, Modified Duration {ql['modified']:.4f}, Convexity {ql['convexity']:.3f} – maximale Abweichung {dmax:.2e}.")
    else:
        st.caption("QuantLib nicht installiert – Gegenprobe übersprungen (Berechnung erfolgt analytisch).")

    tabs = st.tabs(["Zinsszenarien", "Kreditrisiko", "Zinskurven", "Preis-Rendite-Kurve"])
    with tabs[0]:
        shifts = st.multiselect("Parallelverschiebung (Basispunkte)", [-300, -200, -100, -50, -25, 25, 50, 100, 200, 300, 400], default=[-200, -100, -50, 50, 100, 200, 300], key="b_shifts")
        tab = B.scenario_table(bond, y, tuple(sorted(set(shifts + [0]))))
        f = go.Figure()
        f.add_trace(go.Bar(x=tab["Zinsänderung (bp)"], y=tab["Δ Preis %"] * 100, marker_color=[T.GREEN if v >= 0 else T.RED for v in tab["Δ Preis %"]], name="Vollbewertung"))
        f.add_trace(go.Scatter(x=tab["Zinsänderung (bp)"], y=tab["Näherung Dur+Conv %"] * 100, mode="lines+markers", name="Näherung (Duration+Convexity)", line=dict(color=T.GOLD)))
        f.update_layout(title="Kursveränderung bei Zinsänderung (%)", height=340, xaxis_title="Zinsänderung (Basispunkte)", yaxis_ticksuffix=" %")
        st.plotly_chart(f, key="b_shift")
        show = tab.copy()
        for c in ["Rendite", "Δ Preis %", "Näherung Dur+Conv %", "Näherungsfehler (PP)"]:
            show[c] = show[c].map(lambda v: T.fmt_pct(v, 3))
        show["Preis (voll, dirty)"] = show["Preis (voll, dirty)"].map(lambda v: f"{v:.3f}")
        st.dataframe(show, hide_index=True)
        C.tip("Zinsänderungsrisiko: Kursänderung ≈ −Modified Duration × Δy + ½ × Convexity × Δy². Die Tabelle zeigt zusätzlich die exakte Neubewertung; "
              "die Näherung weicht bei grossen Zinsschritten ab. Annahme: parallele Verschiebung der Renditekurve, keine Änderung des Kreditspreads.")
    with tabs[1]:
        rating = st.selectbox("Kreditrating (Angabe des Nutzers – freie Quellen liefern keine Ratings)", RATINGS, key="b_rating")
        rec = st.slider("Annahme Recovery Rate (%)", 0, 90, 40, key="b_rec") / 100
        curves = _curves()
        cname = "US Treasury" if ccy == "USD" else ("Eidgenossen (SNB)" if ccy == "CHF" else None)
        if cname and curves.get(cname) and curves[cname][0] is not None:
            cdf, cdate = curves[cname]
            cs = B.credit_spread(y, cdf, m["years_to_maturity"], rec)
            c1, c2, c3 = st.columns(3)
            c1.metric(f"Risikolose Rendite ({cname}, {cdate}) bei {m['years_to_maturity']:.1f} J.", T.fmt_pct(cs["rf"], 3))
            c2.metric("Kreditspread", f"{cs['spread'] * 1e4:.0f} bp")
            c3.metric("Implizite Ausfallrate p.a. (Näherung)", T.fmt_pct(cs["implied_pd"], 2), help="λ ≈ Spread / (1 − Recovery)")
            if cs["spread"] < 0:
                st.caption("Negativer Spread: Anleihe rentiert unter der Staatskurve (z. B. bessere Bonität/Steuer/Liquiditätseffekte oder Dateninkonsistenz).")
        else:
            rf = st.number_input("Risikolose Rendite für diese Laufzeit (%)", -2.0, 20.0, 3.0, 0.1, key="b_rf") / 100
            spread = y - rf
            st.metric("Kreditspread", f"{spread * 1e4:.0f} bp")
            st.caption(f"Für {ccy} ist keine freie Staatskurve eingebunden – bitte risikolose Rendite manuell angeben.")
        st.caption(f"Rating-Angabe: {rating} (nicht verifiziert). Marktimplizierte Ausfallrate ist eine grobe Näherung: Spread enthält auch Liquiditäts- und Risikoprämien.")
    with tabs[2]:
        curves = _curves()
        f = go.Figure()
        for i, (n, (df, d)) in enumerate(curves.items()):
            if df is not None:
                f.add_trace(go.Scatter(x=df["Laufzeit (J)"], y=df["Rendite %"], mode="lines+markers", name=f"{n} ({d})", line=dict(color=T.PALETTE[i])))
            else:
                st.caption(f"{n}: nicht verfügbar ({d})")
        f.add_trace(go.Scatter(x=[m["years_to_maturity"]], y=[y * 100], mode="markers", name="Ihre Anleihe", marker=dict(size=12, symbol="diamond", color=T.TEXT)))
        f.update_layout(title="Staatliche Zinskurven (Par Yields) und Ihre Anleihe", height=380, xaxis_title="Laufzeit (Jahre)", yaxis_title="Rendite %", hovermode="closest")
        st.plotly_chart(f, key="b_curve")
        st.caption("Quellen: US Treasury Daily Par Yield Curve; Schweizerische Nationalbank (Rendite eidg. Anleihen). Nur genannte Währungsräume sind frei eingebunden.")
    with tabs[3]:
        ys = np.linspace(max(y - 0.04, -0.01), y + 0.06, 60)
        pr = [B.clean_price(bond, v) for v in ys]
        f = go.Figure(go.Scatter(x=ys * 100, y=pr, line=dict(color=T.GOLD)))
        f.add_trace(go.Scatter(x=[y * 100], y=[px_clean], mode="markers", marker=dict(size=11, color=T.TEXT), name="aktuell"))
        f.update_layout(title="Preis-Rendite-Kurve (Convexity sichtbar)", height=340, xaxis_title="Rendite %", yaxis_title="Clean Preis", hovermode="closest")
        st.plotly_chart(f, key="b_pyc")
    C.disclaimer()
