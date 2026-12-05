"""ETF-/Fondsanalyse: Merkmale mit Herkunftsstatus, Holdings, Gewichtungen, Konzentration, Tracking, Währungsebenen, CSV-/Factsheet-Import."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

from .. import data, db
from ..analytics import etf as E
from ..analytics import returns as R
from ..sources import yahoo
from . import charts, components as C, state, theme as T

SECTOR_DE = {"realestate": "Immobilien", "consumer_cyclical": "Zyklischer Konsum", "basic_materials": "Grundstoffe", "consumer_defensive": "Basiskonsum",
             "technology": "Technologie", "communication_services": "Kommunikation", "financial_services": "Finanzen", "utilities": "Versorger",
             "industrials": "Industrie", "energy": "Energie", "healthcare": "Gesundheit"}
ASSET_DE = {"cashPosition": "Liquidität", "stockPosition": "Aktien", "bondPosition": "Anleihen", "preferredPosition": "Vorzugsaktien",
            "convertiblePosition": "Wandelanleihen", "otherPosition": "Andere"}
MANUAL_FIELDS = ["Fondswährung", "Basiswährung (Index)", "Währung der Anlagen", "Währungsabsicherung", "Benchmark/Index", "Replikation",
                 "Ertragsverwendung", "Fondsdomizil", "TER (laufende Kosten)", "Auflagedatum"]


@st.cache_data(ttl=3600, show_spinner=False)
def _funds(symbol: str):
    try:
        d, m = yahoo.funds_data(symbol)
        return d, m, None
    except Exception as e:
        return None, None, str(e)


def render() -> None:
    st.markdown("# ETF- und Fondsanalyse")
    inst = C.require_instrument()
    if inst is None:
        return
    ser = C.get_series(inst, None)
    if ser is None:
        return
    C.header(inst, ser)
    if not inst.is_fund:
        st.info(f"«{inst.name}» ist vom Typ «{inst.type_de}». Die ETF-Analyse ist für ETFs und Fonds gedacht – Kennzahlen unten sind ggf. unvollständig.")
    info = state.cached_info(inst.symbol)
    funds, fm, ferr = _funds(inst.symbol)
    user = db.load_user_meta(inst.symbol, "etf_meta") or {}
    meta = E.build_metadata(info if "_error" not in info else {}, funds, inst, user)

    tabs = st.tabs(["Merkmale & Währungen", "Holdings & Gewichtungen", "Performance & Risiko", "Tracking Difference", "Import (CSV/Factsheet)"])
    # ------------------------------------------------------------------------------- Merkmale
    with tabs[0]:
        st.markdown("## Fondsmerkmale und Herkunft")
        st.dataframe(meta.astype(str), hide_index=True)
        st.caption("Status «automatisch» = von Yahoo geliefert; «abgeleitet» = aus Name/ISIN geschlossen (Heuristik, bitte prüfen); «nicht verfügbar» = keine freie Quelle – "
                   "bitte Factsheet-Import oder manuelle Eingabe. JustETF/SIX werden nicht gescraped (Nutzungsbedingungen).")
        st.markdown("## Währungsebenen")
        def val(field):
            r = meta[meta["Merkmal"] == field]
            return (r["Wert"].iloc[0], r["Herkunft"].iloc[0]) if len(r) else ("—", "nicht verfügbar")
        cur_rows = [("Handelswährung (Notierung an der Börse)", inst.currency, "automatisch (Quelle)"),
                    ("Fondswährung (Währung der Anteilsklasse/NAV)", *val("Fondswährung")),
                    ("Basiswährung (Währung des Index)", *val("Basiswährung (Index)")),
                    ("Währung der zugrunde liegenden Anlagen", *val("Währung der Anlagen")),
                    ("Währungsabsicherung", *val("Währungsabsicherung"))]
        st.dataframe(pd.DataFrame(cur_rows, columns=["Ebene", "Wert", "Herkunft"]), hide_index=True)
        ccy = state.report_ccy()
        fxs = data.fx_history(inst.currency, ccy)
        if fxs is not None:
            fr = fxs.pct_change().dropna()
            st.markdown(f"**Wechselkursrisiko Handelswährung {inst.currency} → {ccy}:** Volatilität des Wechselkurses {T.fmt_pct(R.ann_vol(fr))} p.a. "
                        f"(Daten seit {fxs.index[0]:%d.%m.%Y}). Zusätzlich besteht – je nach Fonds – Währungsrisiko der Anlagen selbst, das Yahoo nicht liefert (siehe Länder-/Währungsgewichte im Import).")
        else:
            st.caption(f"Handelswährung = Berichtswährung ({ccy}); Währungsrisiko der zugrunde liegenden Anlagen bleibt zu prüfen.")
        with st.expander("Merkmale manuell ergänzen/korrigieren (wird lokal gespeichert)"):
            with st.form("etf_manual"):
                vals = {}
                cols = st.columns(2)
                for i, f in enumerate(MANUAL_FIELDS):
                    vals[f] = cols[i % 2].text_input(f, value=str(user.get(f, "")), key=f"etfm_{inst.symbol}_{f}")
                if st.form_submit_button("Speichern", type="primary"):
                    db.save_user_meta(inst.symbol, "etf_meta", {k: v for k, v in vals.items() if v.strip()})
                    st.success("Gespeichert.")
                    st.rerun()
    # ------------------------------------------------------------------------------- Holdings
    imp = db.load_user_meta(inst.symbol, "holdings")
    imp_df = pd.DataFrame(imp["rows"]) if imp else None
    with tabs[1]:
        top = pd.DataFrame(funds["top_holdings"]) if funds and funds.get("top_holdings") else None
        if top is not None:
            st.markdown("## Grösste Positionen (Yahoo Finance)")
            st.caption(f"Abruf {fm['fetched_at']:%d.%m.%Y %H:%M} UTC; Yahoo liefert nur die Top-Positionen (typisch 10).")
            c1, c2 = st.columns([3, 2])
            tt = top.rename(columns={"symbol": "Symbol", "name": "Name", "weight": "Gewicht"})
            c1.dataframe(tt.assign(Gewicht=tt["Gewicht"].map(lambda v: T.fmt_pct(v, 2))), hide_index=True)
            c2.plotly_chart(charts.bar_h(pd.Series(tt["Gewicht"].values, index=tt["Name"].fillna(tt["Symbol"])), "Top-Positionen (% des Fonds)"), key="etf_top")
            conc = E.concentration(tt.set_index("Symbol")["Gewicht"])
            st.markdown("**Konzentration** (nur erfasste Positionen)")
            C.kv({"Top-1": T.fmt_pct(conc["Top-1"], 2), "Top-5": T.fmt_pct(conc["Top-5"], 2), f"Top-{conc['Anzahl erfasst']} (erfasst)": T.fmt_pct(conc["Summe erfasster Positionen"], 2),
                  "Effektive Anzahl (1/HHI, erfasst)": T.fmt_num(conc["Effektive Anzahl (1/HHI, erfasst Pos.)".replace("erfasst Pos.", "erfasste Pos.")], 1)})
        else:
            st.warning(f"Keine Holdings-Daten von Yahoo{(': ' + ferr) if ferr else ''}. Bitte Holdings per CSV/Factsheet importieren (Reiter «Import»).")
        c1, c2 = st.columns(2)
        if funds and funds.get("sector_weightings"):
            sw = pd.Series({SECTOR_DE.get(k, k): v for k, v in funds["sector_weightings"].items() if isinstance(v, (int, float))})
            c1.plotly_chart(charts.pie(sw, "Branchengewichtung (Yahoo)"), key="etf_sec")
            st.caption("Branchen nach Yahoo-Klassifikation (11 Sektoren). Stand des Abrufs.")
        if funds and funds.get("asset_classes"):
            ac = pd.Series({ASSET_DE.get(k, k): v for k, v in funds["asset_classes"].items() if isinstance(v, (int, float)) and v})
            if len(ac):
                c2.plotly_chart(charts.pie(ac, "Vermögensaufteilung (Yahoo)"), key="etf_ac")
        if imp_df is not None:
            st.markdown("## Importierte Holdings/Gewichtungen")
            st.caption(f"Importiert {imp['when']} aus «{imp['file']}». " + " ".join(imp.get("notes", [])))
            st.dataframe(imp_df.head(300), hide_index=True)
            c1, c2, c3 = st.columns(3)
            for col, lbl in zip((c1, c2, c3), ("Land", "Branche", "Währung")):
                s = E.exposure_from_holdings(imp_df, lbl)
                if len(s):
                    col.plotly_chart(charts.pie(s, f"{lbl}-Gewichtung (Import)"), key=f"etf_imp_{lbl}")
            conc = E.concentration(imp_df["Gewicht"])
            if conc:
                st.markdown("**Konzentration (importierte Positionen):** Top-10 " + T.fmt_pct(conc["Top-10"], 1) + f", effektive Anzahl {conc['Effektive Anzahl (1/HHI, erfasste Pos.)']:.0f}")
            if st.button("Importierte Holdings löschen", key="del_imp"):
                db.save_user_meta(inst.symbol, "holdings", {"rows": [], "when": "", "file": "", "notes": []})
                st.rerun()
        if not (top is not None or imp_df is not None):
            pass
        st.caption("Länder- und Währungsgewichtung liefert Yahoo für ETFs nicht – nur über CSV-/Factsheet-Import. Kein Wert wird geschätzt.")
    # ------------------------------------------------------------------------------- Performance
    with tabs[2]:
        ccy = state.report_ccy()
        views = {inst.currency: ser}
        if inst.currency != ccy:
            rep = C.get_series(inst, ccy)
            if rep is not None:
                views[ccy] = rep
        rf = state.cached_rf(ser.currency)["rate"]
        cols = st.columns(len(views))
        for col, (n, v) in zip(cols, views.items()):
            h = R.summarize(v.total, v.price, rf)
            with col:
                st.markdown(f"**{n}**")
                C.kv({"Zeitraum": f"{h['start']:%d.%m.%Y}–{h['end']:%d.%m.%Y} ({h['jahre']:.1f} J.)", "Gesamtrendite": T.fmt_pct(h["gesamtrendite"]), "CAGR": T.fmt_pct(h["cagr_gesamt"]),
                      "Volatilität": T.fmt_pct(h["vol"]), "Max. Drawdown": T.fmt_pct(h["mdd"]["mdd"]), "Sharpe": T.fmt_num(h["sharpe"], 2)})
        C.plot(charts.price_chart({f"Gesamtrendite {n}": v.total for n, v in views.items()}, "Wertentwicklung (Start = 100)", log=False), "etf_perf")
        C.plot(charts.drawdown_chart({n: v.total for n, v in views.items()}), "etf_dd")
        d = ser.prices.df
        div = d.loc[d["Dividends"] > 0, "Dividends"]
        if len(div):
            ttm = div.loc[d.index[-1] - pd.DateOffset(years=1):].sum()
            st.markdown(f"**Ausschüttungen:** letzte 12 Monate {ttm:.4f} {inst.currency} = Rendite {T.fmt_pct(ttm / float(d['Close'].iloc[-1]), 2)}; {len(div)} Zahlungen seit {div.index[0]:%d.%m.%Y}.")
        else:
            st.caption("Keine Ausschüttungen in den Kursdaten (thesaurierender Fonds oder Quelle liefert keine Ausschüttungen).")
    # ------------------------------------------------------------------------------- Tracking
    with tabs[3]:
        st.markdown("## Tracking Difference vs. Referenzindex")
        ref_name = st.selectbox("Referenz (frei verfügbare Näherung)", list(E.REF_INDICES), index=0, key="etf_ref")
        manual = st.text_input("… oder eigenes Referenz-Symbol (Yahoo-Ticker eines Index/ETF)", key="etf_ref_manual")
        ref_sym = manual.strip() or E.REF_INDICES[ref_name]
        ccy = state.report_ccy()
        basis = st.radio("Vergleichswährung", ["Gemeinsame Berichtswährung " + ccy, "Handelswährung des ETF"], horizontal=True, key="etf_td_ccy")
        tgt = ccy if basis.startswith("Gemeinsame") else inst.currency
        try:
            a = C.get_series(inst, tgt if tgt != inst.currency else None)
            b = state.cached_series(ref_sym, tgt, 0)
            if a is not None:
                tr = E.tracking(a.total, b.total)
                if not tr["ok"]:
                    st.warning(tr["reason"])
                else:
                    st.caption(f"Vergleichszeitraum {tr['start']:%d.%m.%Y}–{tr['end']:%d.%m.%Y} ({tr['years']:.1f} J.) in {tgt}. Referenz «{ref_sym}» in {b.local_currency}"
                               + ("" if ref_sym != "^GSPC" else " – Kursindex ohne Dividenden (verzerrt: bitte ^SP500TR für Total Return verwenden)") + ".")
                    cols = st.columns(4)
                    cols[0].metric("CAGR ETF", T.fmt_pct(tr["cagr_etf"]))
                    cols[1].metric("CAGR Referenz", T.fmt_pct(tr["cagr_ref"]))
                    cols[2].metric("Tracking Difference p.a.", T.fmt_pct(tr["tracking_difference"], 2, sign=True))
                    cols[3].metric("Tracking Error p.a.", T.fmt_pct(tr["tracking_error"], 2))
                    both = pd.concat([a.total, b.total], axis=1, join="inner").dropna()
                    both.columns = [inst.symbol, ref_sym]
                    C.plot(charts.price_chart({c: both[c] for c in both}, "ETF vs. Referenz (Start = 100)"), "etf_td")
                    if len(tr["yearly_td"]):
                        import plotly.graph_objects as go
                        f = go.Figure(go.Bar(x=tr["yearly_td"].index.year, y=tr["yearly_td"] * 100, marker_color=[T.GREEN if v >= 0 else T.RED for v in tr["yearly_td"]]))
                        f.update_layout(title="Jährliche Differenz ETF − Referenz (PP)", height=280)
                        st.plotly_chart(f, key="etf_td_y")
                    C.tip("Tracking Difference = CAGR(ETF) − CAGR(Referenz) in gleicher Währung. Sie enthält TER, Replikationskosten, Quellensteuer-Effekte und Abweichungen zwischen Referenz-Proxy und echtem Index "
                          "(z. B. MSCI-Indizes sind nicht frei verfügbar, daher nur Proxys). Ergebnis ist daher eine Näherung.")
        except Exception as e:
            st.error(f"Referenz «{ref_sym}» nicht verfügbar: {e}")
    # ------------------------------------------------------------------------------- Import
    with tabs[4]:
        st.markdown("## Holdings-CSV importieren")
        st.caption("Spalten werden automatisch erkannt (Name, Ticker, Gewicht/Weight/%, Land/Country, Branche/Sector, Währung/Currency). Vorspann in Factsheet-CSVs wird übersprungen.")
        up = st.file_uploader("CSV-Datei (z. B. Holdings-Export des Anbieters)", type=["csv", "txt", "tsv"], key=f"up_csv_{inst.symbol}")
        if up is not None:
            try:
                df, notes = E.parse_holdings_csv(up.getvalue())
                st.dataframe(df.head(50), hide_index=True)
                for n in notes:
                    st.caption("ℹ " + n)
                if st.button("Als Holdings für dieses Wertpapier speichern", type="primary"):
                    from datetime import datetime
                    db.save_user_meta(inst.symbol, "holdings", {"rows": json.loads(df.to_json(orient="records")), "when": f"{datetime.now():%d.%m.%Y %H:%M}", "file": up.name, "notes": notes})
                    st.success("Gespeichert – siehe Reiter «Holdings & Gewichtungen».")
                    st.rerun()
            except Exception as e:
                st.error(f"CSV nicht lesbar: {e}")
        st.markdown("## Factsheet (PDF/Text) auswerten")
        up2 = st.file_uploader("Factsheet als PDF oder Textdatei", type=["pdf", "txt"], key=f"up_fs_{inst.symbol}")
        if up2 is not None:
            try:
                if up2.name.lower().endswith(".pdf"):
                    from .. import ai
                    txt = ai.pdf_text(up2.getvalue(), 60_000)
                else:
                    txt = up2.getvalue().decode("utf-8", errors="ignore")
                found = E.parse_factsheet_text(txt)
                if not found:
                    st.warning("Keine Merkmale erkannt (evtl. Bild-PDF ohne Textebene). Bitte manuell erfassen.")
                else:
                    st.markdown("**Heuristisch erkannte Angaben – bitte gegen das Dokument prüfen:**")
                    st.dataframe(pd.DataFrame([{"Merkmal": k, "Erkannter Wert": v[0], "Fundstelle": v[1]} for k, v in found.items()]), hide_index=True)
                    if st.button("Erkannte Angaben als manuelle Merkmale übernehmen"):
                        cur = db.load_user_meta(inst.symbol, "etf_meta") or {}
                        cur.update({k: v[0] for k, v in found.items() if k in MANUAL_FIELDS})
                        db.save_user_meta(inst.symbol, "etf_meta", cur)
                        st.success("Übernommen (Herkunft: manuell/Import).")
                        st.rerun()
            except Exception as e:
                st.error(f"Factsheet nicht lesbar: {e}")
    C.disclaimer()
