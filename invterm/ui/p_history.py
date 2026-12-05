"""Historische Kursentwicklung inkl. Dividenden/Splits, Renditeverteilung, Drawdowns, Volatilität."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ..analytics import returns as R
from . import charts, components as C, state, theme as T


def render() -> None:
    st.markdown("# Historische Kursentwicklung")
    inst = C.require_instrument()
    if inst is None:
        return
    ser = C.get_series(inst, None)
    if ser is None:
        return
    C.header(inst, ser)
    ccy = state.report_ccy()
    c1, c2, c3, c4, c5 = st.columns([2, 2, 2, 2, 1])
    per = c1.selectbox("Zeitraum", ["1 Jahr", "3 Jahre", "5 Jahre", "10 Jahre", "15 Jahre", "20 Jahre", "Gesamte Historie"], index=3)
    freq = c2.selectbox("Frequenz", ["Täglich", "Wöchentlich", "Monatlich"], index=0)
    basis = c3.selectbox("Währung", [f"Originalwährung ({inst.currency})", f"Berichtswährung ({ccy})", "Beide"], index=2 if inst.currency != ccy else 0)
    rend = c4.selectbox("Rendite", ["Gesamtrendite (inkl. Dividenden)", "Kursrendite (ohne Dividenden)", "Beide"], index=0)
    log = c5.checkbox("Log-Skala", value=False)
    yrs = {"1 Jahr": 1, "3 Jahre": 3, "5 Jahre": 5, "10 Jahre": 10, "15 Jahre": 15, "20 Jahre": 20}.get(per)
    f = {"Täglich": "D", "Wöchentlich": "W", "Monatlich": "M"}[freq]

    views: dict[str, object] = {}
    if basis.startswith("Original") or basis == "Beide" or inst.currency == ccy:
        views[inst.currency] = ser
    if inst.currency != ccy and (basis.startswith("Berichts") or basis == "Beide"):
        rep = C.get_series(inst, ccy)
        if rep is not None:
            views[ccy] = rep
    if not views:
        return
    first = list(views.values())[0]
    C.quality_badges(ser.prices.quality)
    ok, msg = R.completeness_for_period(first.total, yrs)
    (st.caption if ok else st.warning)(("✓ " if ok else "⚠ ") + msg)

    lines = {}
    for name, v in views.items():
        if rend.startswith("Gesamt") or rend == "Beide":
            lines[f"Gesamtrendite {name}"] = R.resample_prices(R.period_slice(v.total, yrs), f)
        if rend.startswith("Kurs") or rend == "Beide":
            lines[f"Kurs {name}"] = R.resample_prices(R.period_slice(v.price, yrs), f)
    start = min(s.index[0] for s in lines.values())
    divs = ser.prices.df["Dividends"].loc[start:] if len(views) == 1 and inst.currency in views else None
    spl = ser.prices.df["Splits"].loc[start:] if divs is not None else None
    C.plot(charts.price_chart(lines, f"{inst.symbol} – Wertentwicklung (Start = 100)", log=log, dividends=divs, splits=spl), "hist_price")
    for name, v in views.items():
        C.provenance(v)

    # ------------------------------------------------------------------ Kennzahlen (beide Währungen)
    st.markdown("## Kennzahlen")
    rf = state.cached_rf(first.currency)["rate"]
    cols = st.columns(len(views))
    summ = {}
    for col, (name, v) in zip(cols, views.items()):
        t, p = R.period_slice(v.total, yrs), R.period_slice(v.price, yrs)
        h = R.summarize(t, p, rf)
        summ[name] = h
        with col:
            st.markdown(f"**{name}** · {h['start']:%d.%m.%Y}–{h['end']:%d.%m.%Y}")
            rows = {"Gesamtrendite": T.fmt_pct(h["gesamtrendite"]), "CAGR (Gesamtrendite)": T.fmt_pct(h["cagr_gesamt"]),
                    "Kursrendite": T.fmt_pct(h.get("kursrendite")), "CAGR (Kurs)": T.fmt_pct(h.get("cagr_kurs")),
                    "Beitrag Dividenden p.a.": T.fmt_pct(h.get("dividenden_beitrag_cagr")), "Annualisierte Volatilität": T.fmt_pct(h["vol"]),
                    "Max. Drawdown": f"{T.fmt_pct(h['mdd']['mdd'])} ({h['mdd']['peak']:%m/%Y} → {h['mdd']['trough']:%m/%Y})",
                    "Erholung": f"{h['mdd']['recovery']:%d.%m.%Y}" if h["mdd"]["recovery"] is not None else "noch nicht erholt",
                    "Bestes Jahr": f"{h['bestes_jahr'][0]}: {T.fmt_pct(h['bestes_jahr'][1])}" if h.get("bestes_jahr") else "n/v",
                    "Schlechtestes Jahr": f"{h['schlechtestes_jahr'][0]}: {T.fmt_pct(h['schlechtestes_jahr'][1])}" if h.get("schlechtestes_jahr") else "n/v",
                    "Positive / negative Jahre": f"{h.get('jahre_positiv', 'n/v')} / {h.get('jahre_negativ', 'n/v')}",
                    "Positive / negative Monate": f"{h['monate_positiv']} / {h['monate_negativ']}",
                    "Bester / schlechtester Monat": f"{T.fmt_pct(h['bester_monat'][1])} / {T.fmt_pct(h['schlechtester_monat'][1])}" if h["bester_monat"] else "n/v"}
            C.kv(rows)
    C.tip("Gesamtrendite = Adjusted Close (Dividenden reinvestiert, split-bereinigt); Kursrendite = nur Kursänderung (split-bereinigt). "
          "CAGR = (Endwert/Startwert)^(1/Jahre) − 1 mit Jahren = Kalendertage/365,25. Volatilität = Std. der Tagesrenditen × √252. "
          "Unvollständige Kalenderjahre (erstes/laufendes) fliessen nicht in «bestes/schlechtestes Jahr» ein.")

    # ------------------------------------------------------------------ Diagramme
    h0 = list(summ.values())[0]
    t0 = {n: R.period_slice(v.total, yrs) for n, v in views.items()}
    c1, c2 = st.columns(2)
    with c1:
        C.plot(charts.drawdown_chart(t0, f"Drawdown"), "hist_dd")
    with c2:
        C.plot(charts.vol_chart(t0, 63), "hist_vol")
    c1, c2 = st.columns(2)
    with c1:
        C.plot(charts.year_bars(h0["jahre_tab"], f"Kalenderjahresrenditen ({list(views)[0]}; * = Teiljahr)"), "hist_years")
    with c2:
        r = R.daily_returns(list(t0.values())[0])
        C.plot(charts.return_hist(r if f == "D" else R.monthly_returns(list(t0.values())[0]), "Renditeverteilung (täglich)" if f == "D" else "Renditeverteilung (monatlich)"), "hist_dist")
    C.plot(charts.rolling_returns_chart(list(t0.values())[0]), "hist_roll")
    C.plot(charts.monthly_heatmap(h0["monatsrenditen"]), "hist_heat")

    # ------------------------------------------------------------------ Dividenden/Splits/Rohdaten
    st.markdown("## Dividenden, Splits und Kapitalmassnahmen")
    d = ser.prices.df
    dv = d.loc[d["Dividends"] > 0, ["Dividends"]].rename(columns={"Dividends": f"Dividende je Aktie ({inst.currency})"})
    sp = d.loc[d["Splits"] > 0, ["Splits"]].rename(columns={"Splits": "Split-Verhältnis (neu:alt)"})
    c1, c2 = st.columns(2)
    with c1:
        if len(dv):
            y = dv.groupby(dv.index.year).sum()
            st.dataframe(y.rename_axis("Jahr").iloc[::-1].map(lambda v: f"{v:.4f}"), height=260)
            st.caption(f"{len(dv)} Dividendenzahlungen; Jahressummen. Letzte: {dv.index[-1]:%d.%m.%Y}.")
        else:
            st.caption("Keine Dividenden in den Daten (thesaurierend, keine Ausschüttung oder von der Quelle nicht geliefert).")
    with c2:
        if len(sp):
            st.dataframe(sp.map(lambda v: f"{v:g}"), height=200)
        else:
            st.caption("Keine Aktiensplits in den Daten.")
        st.caption("Weitere Kapitalmassnahmen (Spin-offs, Bezugsrechte) liefern freie Quellen nicht vollständig; sie sind in Adjusted Close nur teilweise berücksichtigt.")
    with st.expander("Rohdaten (OHLC, Adjusted Close, Volumen)"):
        raw = d.loc[R.period_slice(d["Close"], yrs).index]
        st.dataframe(raw.iloc[::-1].head(500))
        st.download_button("CSV herunterladen", raw.to_csv(sep=";", decimal=",").encode("utf-8-sig"), f"{inst.symbol}_kurse.csv", "text/csv")
    C.disclaimer()
