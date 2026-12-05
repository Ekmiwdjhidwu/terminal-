"""Einstiegspunkt: Global Investment Analytics Terminal (Streamlit). Start: START.bat oder `streamlit run app.py`."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

st.set_page_config(page_title="Investment Analytics Terminal", page_icon="◆", layout="wide", initial_sidebar_state="collapsed")

from invterm import config  # noqa: E402
from invterm.ui import auth, components as C, state, theme  # noqa: E402

theme.inject()
auth.require_login()
state.init()


def _page(mod: str):
    def run():
        m = importlib.import_module(f"invterm.ui.{mod}")
        m.render()
    run.__name__ = mod
    return run


PAGES = {
    "Terminal": [
        st.Page(_page("p_start"), title="Start & Suche", url_path="start", default=True),
        st.Page(_page("p_history"), title="Kurs & Historie", url_path="historie"),
        st.Page(_page("p_fundamental"), title="Fundamentalanalyse", url_path="fundamental"),
        st.Page(_page("p_valuation"), title="Bewertung", url_path="bewertung"),
        st.Page(_page("p_etf"), title="ETF-Analyse", url_path="etf"),
        st.Page(_page("p_bond"), title="Anleihen", url_path="anleihen"),
    ],
    "Szenarien": [
        st.Page(_page("p_mc"), title="Monte-Carlo", url_path="montecarlo"),
        st.Page(_page("p_scenarios"), title="Renditeszenarien", url_path="renditeszenarien"),
        st.Page(_page("p_calculator"), title="Investitionsrechner", url_path="rechner"),
        st.Page(_page("p_risk"), title="Risikoanalyse", url_path="risiko"),
    ],
    "Mehrere Werte": [
        st.Page(_page("p_compare"), title="Vergleich", url_path="vergleich"),
        st.Page(_page("p_portfolio"), title="Portfolio", url_path="portfolio"),
    ],
    "Werkzeuge": [
        st.Page(_page("p_ai"), title="KI-Research", url_path="ki"),
        st.Page(_page("p_export"), title="Export & Reports", url_path="export"),
        st.Page(_page("p_sources"), title="Datenquellen", url_path="quellen"),
    ],
}

with st.sidebar:
    st.markdown("### Einstellungen")
    st.session_state["report_ccy"] = st.selectbox("Berichtswährung", C.available_reporting(),
                                                   index=C.available_reporting().index(state.report_ccy()) if state.report_ccy() in C.available_reporting() else 0,
                                                   help="Alle Umrechnungen erfolgen täglich zum Wechselkurs und werden ausgewiesen.")
    if st.button("Daten neu laden", help="Streamlit-Cache leeren; SQLite-Cache bleibt bis zum Ablauf der Gültigkeit bestehen."):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.session_state["nonce"] += 1
        st.rerun()
    st.caption("Version 1.0 · Daten: Yahoo Finance u. a. – Herkunft je Abschnitt ausgewiesen.")

nav = st.navigation(PAGES, position="top")
nav.run()
