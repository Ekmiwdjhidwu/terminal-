"""Fundamentalanalyse von Aktien: Abschlüsse (5–10 J.), Wachstum, Margen, Rentabilität, Bilanz, Bewertung vs. Historie/Peers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from ..analytics import fundamentals as F
from . import charts, components as C, state, theme as T

MONEY_ROWS = ["Umsatz", "Bruttogewinn", "EBIT", "EBITDA", "Nettogewinn", "OCF", "Capex", "FCF", "Aktienrückkäufe", "Dividenden", "Schulden", "Kasse",
              "Eigenkapital", "Total Aktiven", "Zinsaufwand"]


def _fmt_table(t: pd.DataFrame, ccy: str) -> pd.DataFrame:
    out = t.copy()
    out.index = [d.strftime("%Y-%m") for d in out.index]
    res = {}
    for c in out.columns:
        if c in MONEY_ROWS:
            res[c] = out[c].map(lambda v: T.fmt_big(v) if pd.notna(v) else "n/v")
        elif c == "Aktien":
            res[c] = out[c].map(lambda v: T.fmt_big(v) if pd.notna(v) else "n/v")
        elif c == "Steuerquote":
            res[c] = out[c].map(lambda v: T.fmt_pct(v) if pd.notna(v) else "n/v")
        else:
            res[c] = out[c].map(lambda v: T.fmt_num(v, 2) if pd.notna(v) else "n/v")
    return pd.DataFrame(res).T.iloc[:, ::-1]


def render() -> None:
    st.markdown("# Fundamentalanalyse")
    inst = C.require_instrument()
    if inst is None:
        return
    ser = C.get_series(inst, None)
    if ser is None:
        return
    C.header(inst, ser)
    if inst.type != "EQUITY":
        st.info(f"Die Fundamentalanalyse gilt für Einzelaktien. «{inst.name}» ist ein {inst.type_de} – siehe «ETF-Analyse» bzw. «Anleihen»; "
                "Kurs-, Risiko- und Simulationsanalysen stehen für alle Wertpapiere zur Verfügung.")
        return
    with st.spinner("Abschlüsse laden …"):
        fb = state.cached_fund(inst.symbol, inst.currency)
    for n in fb.notes:
        st.caption("⚠ " + n)
    if fb.table.empty:
        st.warning("Für dieses Wertpapier liegen keine Abschlussdaten vor. Kennzahlen aus der Yahoo-Info werden – falls vorhanden – unten gezeigt.")
    info = fb.info
    if "_error" in info:
        st.error("Yahoo-Kennzahlen nicht verfügbar: " + info["_error"])
    else:
        st.markdown("## Bewertung & Kennzahlen (aktuell)")
        cur = inst.currency
        yd = info.get("dividendYield")
        tiles = [("Marktkapitalisierung", T.fmt_big(info.get("marketCap"), cur)), ("KGV (trailing)", T.fmt_num(info.get("trailingPE"), 1)),
                 ("Forward-KGV", T.fmt_num(info.get("forwardPE"), 1)), ("PEG", T.fmt_num(info.get("trailingPegRatio"), 2)),
                 ("KBV", T.fmt_num(info.get("priceToBook"), 2)), ("EV/EBITDA", T.fmt_num(info.get("enterpriseToEbitda"), 1)),
                 ("Dividendenrendite", (T.fmt_num(yd, 2) + " %") if yd is not None else "n/v"), ("Beta (Yahoo)", T.fmt_num(info.get("beta"), 2))]
        for row in (tiles[:4], tiles[4:]):
            cols = st.columns(4)
            for c, (a, b) in zip(cols, row):
                c.metric(a, b)
        m = info.get("_meta", {})
        st.caption(f"Quelle: Yahoo Finance (Info) · Abruf {m.get('fetched_at', ''):%d.%m.%Y %H:%M} UTC · Berichtswährung {fb.financial_ccy} · Handelswährung {fb.trading_ccy}."
                   if m.get("fetched_at") else "Quelle: Yahoo Finance (Info).")
    if fb.table.empty:
        return
    t, r = fb.table, fb.ratios
    st.caption(f"{len(t)} Geschäftsjahre ({t.index[0]:%Y}–{t.index[-1]:%Y}) · Quellen: " + " | ".join(fb.sources[:3]))
    tabs = st.tabs(["Abschlüsse", "Wachstum & Margen", "Rentabilität & Bilanz", "Kapitalrückführung", "Bewertung vs. Historie", "Peers", "Analystenschätzungen", "Quellen & Abweichungen"])
    with tabs[0]:
        st.markdown(f"### Jahresabschlüsse ({fb.financial_ccy})")
        st.dataframe(_fmt_table(t, fb.financial_ccy))
        if fb.ttm is not None:
            st.markdown("**Trailing Twelve Months (letzte 4 Quartale, Yahoo):**")
            st.dataframe(pd.DataFrame({c: [T.fmt_big(v) if c != "EPS" else T.fmt_num(v, 2)] for c, v in fb.ttm.items()}, index=[fb.ttm.name]).T)
        st.markdown("### Abgeleitete Kennzahlen")
        rr = r.copy()
        rr.index = [d.strftime("%Y-%m") for d in rr.index]
        fm = {}
        for c in rr.columns:
            if c in ("Nettoschulden/EBITDA", "Verschuldungsgrad (Schulden/EK)"):
                fm[c] = rr[c].map(lambda v: T.fmt_num(v, 2) if pd.notna(v) else "n/v")
            elif c == "Nettoverschuldung":
                fm[c] = rr[c].map(lambda v: T.fmt_big(v) if pd.notna(v) else "n/v")
            else:
                fm[c] = rr[c].map(lambda v: T.fmt_pct(v) if pd.notna(v) else "n/v")
        st.dataframe(pd.DataFrame(fm).T.iloc[:, ::-1])
        C.tip("ROE = Nettogewinn/Eigenkapital (Jahresende); ROA = Nettogewinn/Bilanzsumme; ROIC = EBIT×(1−Steuersatz)/(Eigenkapital+Schulden−Kasse), Steuersatz aus Daten (0–50 %), sonst 21 %. "
              "Nettoschulden = Schulden − Kasse. Alle Quoten werden aus den oben gezeigten Rohdaten berechnet.")
    with tabs[1]:
        c1, c2 = st.columns(2)
        base = t[[c for c in ["Umsatz", "EBIT", "Nettogewinn", "FCF"] if c in t]] / 1e9
        c1.plotly_chart(charts.bars_multi(base, f"Umsatz, EBIT, Nettogewinn, FCF (Mrd {fb.financial_ccy})"), key="f_b1")
        c2.plotly_chart(charts.lines_multi(r[[c for c in ["Bruttomarge", "EBIT-Marge", "Nettomarge", "FCF-Marge"] if c in r]], "Margen"), key="f_b2")
        c1, c2 = st.columns(2)
        c1.plotly_chart(charts.lines_multi(r[[c for c in ["Umsatzwachstum", "EPS-Wachstum"] if c in r]].dropna(how="all"), "Wachstum (Vorjahresvergleich)"), key="f_b3")
        cg = {"Umsatz-CAGR": F.cagr_of(t["Umsatz"]) if "Umsatz" in t else np.nan, "Nettogewinn-CAGR": F.cagr_of(t["Nettogewinn"]) if "Nettogewinn" in t else np.nan,
              "FCF-CAGR": F.cagr_of(t["FCF"]) if "FCF" in t else np.nan, "EPS-CAGR": F.cagr_of(t["EPS"]) if "EPS" in t else np.nan}
        with c2:
            st.markdown("### Wachstumsraten über den ganzen Zeitraum")
            C.kv({k: T.fmt_pct(v) for k, v in cg.items()})
            st.caption("CAGR nur bei durchgehend positiven Werten berechenbar; sonst n/v.")
    with tabs[2]:
        c1, c2 = st.columns(2)
        c1.plotly_chart(charts.lines_multi(r[[c for c in ["ROE", "ROIC", "ROA"] if c in r]], "Kapitalrenditen"), key="f_r1")
        lev = r[[c for c in ["Nettoschulden/EBITDA", "Verschuldungsgrad (Schulden/EK)"] if c in r]]
        c2.plotly_chart(charts.lines_multi(lev, "Verschuldung (Faktor)", pct_scale=False), key="f_r2")
    with tabs[3]:
        cols = [c for c in ["Aktienrückkäufe", "Dividenden", "FCF"] if c in t]
        if cols:
            st.plotly_chart(charts.bars_multi(t[cols] / 1e9, f"Aktienrückkäufe, Dividenden, FCF (Mrd {fb.financial_ccy})"), key="f_k1")
        if "Aktien" in t:
            sh = t["Aktien"].dropna()
            if len(sh) > 1:
                st.plotly_chart(charts.lines_multi(pd.DataFrame({"Aktienanzahl verwässert (Mio)": sh / 1e6}), "Aktienanzahl", pct_scale=False), key="f_k2")
                st.caption(f"Veränderung der Aktienanzahl über {len(sh)} Jahre: {T.fmt_pct(sh.iloc[-1] / sh.iloc[0] - 1)} (negativ = netto Rückkäufe).")
        if "Rückkäufe+Dividenden / FCF" in r:
            st.caption("Ausschüttungsquote (Rückkäufe + Dividenden) / FCF: " + ", ".join(f"{d:%Y}: {T.fmt_pct(v, 0)}" for d, v in r["Rückkäufe+Dividenden / FCF"].dropna().tail(5).items()))
    with tabs[4]:
        vh = fb.val_hist
        if vh is None or vh.empty:
            st.info("Bewertungshistorie nicht berechenbar (Währung der Abschlüsse ≠ Handelswährung oder Daten fehlen).")
        else:
            c1, c2 = st.columns(2)
            cur_pe = info.get("trailingPE")
            f1 = charts.lines_multi(vh[[c for c in ["KGV"] if c in vh]], "KGV zum Geschäftsjahresende (Kurs ÷ verwässertes EPS)", pct_scale=False)
            if cur_pe:
                f1.add_hline(y=cur_pe, line=dict(color=T.GOLD, dash="dash"), annotation_text=f"aktuell {cur_pe:.1f}")
            c1.plotly_chart(f1, key="f_v1")
            c2.plotly_chart(charts.lines_multi(vh[[c for c in ["KUV", "KBV"] if c in vh]], "KUV und KBV zum Geschäftsjahresende", pct_scale=False), key="f_v2")
            if "FCF-Rendite" in vh:
                st.plotly_chart(charts.lines_multi(vh[["FCF-Rendite"]], "FCF-Rendite (FCF ÷ Marktkapitalisierung)"), key="f_v3")
            kg = vh["KGV"].dropna() if "KGV" in vh else pd.Series(dtype=float)
            if len(kg) >= 3 and cur_pe:
                pr = (kg < cur_pe).mean()
                st.markdown(f"Das aktuelle KGV von **{cur_pe:.1f}** liegt über {T.fmt_pct(pr, 0)} der {len(kg)} Geschäftsjahres-KGVs (Min {kg.min():.1f}, Median {kg.median():.1f}, Max {kg.max():.1f}).")
            st.caption("Historische Multiples = Schlusskurs am/vor Geschäftsjahresende ÷ Kennzahl je Aktie bzw. Marktkapitalisierung (Kurs × verwässerte Aktien). Näherung; Stichtage der Berichtslegung weichen ab.")
    with tabs[5]:
        st.markdown("### Vergleich mit Konkurrenten (Yahoo-Empfehlungen + eigene)")
        extra = st.text_input("Weitere Vergleichswerte (Ticker, kommagetrennt)", key=f"peers_extra_{inst.symbol}", placeholder="z. B. NOVN.SW, ROG.SW")
        ex = tuple(x.strip().upper() for x in extra.split(",") if x.strip())
        if st.button("Peers laden", key=f"peers_btn_{inst.symbol}") or st.session_state.get(f"peers_{inst.symbol}"):
            st.session_state[f"peers_{inst.symbol}"] = True
            with st.spinner("Vergleichswerte laden …"):
                pm = state.cached_peers(inst.symbol, ex)
            if pm is None or pm.empty:
                st.warning("Keine Vergleichswerte gefunden. Eigene Ticker oben eintragen.")
            else:
                me = {"Symbol": inst.symbol + " (Titel)", "Name": inst.name, "mcap": info.get("marketCap"), "pe": info.get("trailingPE"), "fpe": info.get("forwardPE"),
                      "ev_ebitda": info.get("enterpriseToEbitda"), "ps": info.get("priceToSalesTrailing12Months"), "pb": info.get("priceToBook"),
                      "div_yield": info.get("dividendYield"), "margin": info.get("profitMargins"), "roe": info.get("returnOnEquity"), "growth": info.get("revenueGrowth"),
                      "currency": inst.currency}
                allp = pd.concat([pd.DataFrame([me]), pm], ignore_index=True)
                med = allp.iloc[1:][["pe", "fpe", "ev_ebitda", "ps", "pb", "div_yield", "margin", "roe", "growth"]].apply(pd.to_numeric, errors="coerce").median()
                med["Symbol"], med["Name"] = "Peer-Median", ""
                allp = pd.concat([allp, pd.DataFrame([med])], ignore_index=True)
                d = allp.rename(columns={"mcap": "Marktkap.", "pe": "KGV", "fpe": "Fwd-KGV", "ev_ebitda": "EV/EBITDA", "ps": "KUV", "pb": "KBV", "div_yield": "Div.-Rendite %",
                                         "margin": "Nettomarge", "roe": "ROE", "growth": "Umsatzwachstum", "currency": "Währung"})
                d["Marktkap."] = d["Marktkap."].map(lambda v: T.fmt_big(v) if pd.notna(v) else "n/v")
                for c in ["KGV", "Fwd-KGV", "EV/EBITDA", "KUV", "KBV", "Div.-Rendite %"]:
                    d[c] = pd.to_numeric(d[c], errors="coerce").map(lambda v: T.fmt_num(v, 2) if pd.notna(v) else "n/v")
                for c in ["Nettomarge", "ROE", "Umsatzwachstum"]:
                    d[c] = pd.to_numeric(d[c], errors="coerce").map(lambda v: T.fmt_pct(v) if pd.notna(v) else "n/v")
                st.dataframe(d, hide_index=True)
                st.caption("Quelle: Yahoo Finance (Info) je Vergleichswert. Vergleichswerte vorgeschlagen von Yahoo («ähnliche Titel») – Auswahl und Vergleichbarkeit (Branche, Währung, Rechnungslegung) bitte prüfen.")
    with tabs[6]:
        an = fb.analyst
        if not an:
            st.info("Keine Analystenschätzungen verfügbar.")
        else:
            st.caption("Konsens-Schätzungen Dritter, geliefert von Yahoo Finance – keine eigenen Schätzungen dieses Terminals.")
            for k, lbl in [("earnings_estimate", "Gewinn je Aktie"), ("revenue_estimate", "Umsatz"), ("growth_estimates", "Wachstumsschätzungen")]:
                if k in an:
                    st.markdown(f"**{lbl}**")
                    st.dataframe(pd.DataFrame(an[k]).T)
            if "price_targets" in an:
                st.markdown("**Kursziele**")
                C.kv({k: T.fmt_num(v, 2) for k, v in an["price_targets"].items()})
    with tabs[7]:
        st.markdown("### Herkunft je Kennzahl")
        st.dataframe(pd.DataFrame({"Kennzahl": list(fb.provenance), "Quelle": list(fb.provenance.values())}), hide_index=True)
        if not fb.diffs.empty:
            st.markdown("### Abweichungen zwischen Quellen (> 2 %)")
            st.dataframe(fb.diffs, hide_index=True)
        for s in fb.sources:
            st.caption("• " + s)
    C.disclaimer()
