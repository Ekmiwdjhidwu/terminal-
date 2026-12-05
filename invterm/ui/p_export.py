"""Export: PDF-Bericht, Excel-Arbeitsmappe, CSV-Paket – jeweils mit Annahmen, Quellen und Hinweisen."""
from __future__ import annotations

import streamlit as st

from .. import analysis, reports, services as S
from ..analytics import montecarlo as mc, scenarios as SC
from . import components as C, state, theme as T


@st.cache_resource(show_spinner=False, max_entries=3)
def _collect(symbol: str, kw_key: str, kw: dict):
    return analysis.collect(symbol, **kw)


def render() -> None:
    st.markdown("# Export")
    st.caption("Vollständiger Bericht zum gewählten Wertpapier: Kennzahlen, Bewertung, Monte Carlo, Risiko, Annahmen, Datenquellen mit Zeitstempel und Warnungen.")
    inst = C.require_instrument()
    if inst is None:
        return
    ccy = state.report_ccy()
    with st.form("exp_form"):
        c1, c2, c3, c4 = st.columns(4)
        years = c1.selectbox("Horizont (Jahre)", [1, 3, 5, 10, 15, 20, 30], index=3)
        amount = c2.number_input(f"Anlagebetrag ({ccy})", 100.0, 1e12, 10_000.0, 1000.0, format="%.0f")
        model = c3.selectbox("Modell", list(mc.MODELS), index=1, format_func=lambda k: mc.MODELS[k])
        nsim = c4.selectbox("Simulationen", [10_000, 25_000, 50_000, 100_000], index=0, format_func=lambda n: f"{n:,}".replace(",", "'"))
        c1, c2 = st.columns(2)
        mode = c1.selectbox("Renditeannahme", ["shrink", "hist", "manual"], format_func={"shrink": "Konservativ", "hist": "Rein historisch", "manual": "Manuell"}.get)
        manual = c2.number_input("Manuell: Rendite p.a. (%)", -20.0, 50.0, 6.0, 0.5)
        go = st.form_submit_button("Bericht erstellen", type="primary")
    if go:
        st.session_state["exp_req"] = dict(report_ccy=ccy, years=float(years), n_sims=int(nsim), model=model, amount=float(amount), return_mode=mode, manual_return=manual / 100)
        st.session_state["exp_sym"] = inst.symbol
    req = st.session_state.get("exp_req")
    if not req or st.session_state.get("exp_sym") != inst.symbol:
        st.info("Einstellungen wählen und «Bericht erstellen» drücken.")
        return
    with st.spinner("Analysiere und erstelle Dokumente (Daten, Bewertung, Simulation) …"):
        try:
            d = _collect(inst.symbol, str(sorted(req.items())) + str(st.session_state.get("nonce", 0)), req)
        except Exception as e:
            st.error(f"Analyse für {inst.symbol} fehlgeschlagen: {e}")
            return
        try:
            pdf, xls, csv = reports.build_pdf(d), reports.build_excel(d), reports.build_csv_zip(d)
        except Exception as e:
            st.error(f"Dokumenterstellung fehlgeschlagen: {e}")
            return
    st.success(f"Bericht für {inst.name} ({inst.symbol}) erstellt – Stand {d['created']:%d.%m.%Y %H:%M} UTC.")
    base = f"{inst.symbol.replace('.', '_').replace('^', '')}_{d['created']:%Y%m%d}"
    c1, c2, c3 = st.columns(3)
    c1.download_button("PDF-Bericht", pdf, f"{base}.pdf", "application/pdf", width="stretch")
    c2.download_button("Excel-Arbeitsmappe", xls, f"{base}.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
    c3.download_button("CSV-Paket (ZIP)", csv, f"{base}_csv.zip", "application/zip", width="stretch")
    st.caption(f"Grössen: PDF {len(pdf) / 1024:.0f} KB, Excel {len(xls) / 1024:.0f} KB, CSV {len(csv) / 1024:.0f} KB. CSV mit Semikolon und Dezimalkomma (Excel-DE/CH).")
    st.markdown("### Zusammenfassung (faktenbasiert)")
    for line in d["conclusion"]:
        st.markdown("- " + line)
    if d["warnings"]:
        with st.expander(f"Warnungen und Datenhinweise ({len(d['warnings'])})", expanded=True):
            for w in dict.fromkeys(d["warnings"]):
                st.markdown("- " + w)
    with st.expander("Verwendete Datenquellen"):
        import pandas as pd
        st.dataframe(pd.DataFrame(d["sources"]), hide_index=True)
    C.disclaimer()
