"""KI-Research-Assistent: nur mit eigenem, autorisiertem API-Schlüssel; strikt datenbasiert (Fakten/Interpretation/Annahmen getrennt)."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from .. import ai, config
from ..analytics import returns as R
from ..sources import yahoo
from . import components as C, state, theme as T


def _facts(inst, ser, info) -> dict:
    h = R.summarize(ser.total, ser.price, state.cached_rf(ser.currency)["rate"])
    keys = ["longName", "sector", "industry", "country", "marketCap", "trailingPE", "forwardPE", "priceToBook", "dividendYield", "beta", "profitMargins", "operatingMargins",
            "returnOnEquity", "revenueGrowth", "earningsGrowth", "debtToEquity", "currentRatio", "totalRevenue", "category", "fundFamily", "totalAssets", "netExpenseRatio", "longBusinessSummary"]
    facts = {"Wertpapier": {"Symbol": inst.symbol, "Name": inst.name, "Börse": inst.exchange, "Land": inst.country, "Währung": inst.currency, "ISIN": inst.isin, "Typ": inst.type_de},
             "Historie (Gesamtrendite)": {"Währung": ser.currency, "von": str(h["start"].date()), "bis": str(h["end"].date()), "Jahre": round(h["jahre"], 2), "CAGR": h["cagr_gesamt"],
                                          "Volatilität": h["vol"], "Max. Drawdown": h["mdd"]["mdd"], "Sharpe": h["sharpe"]},
             "Yahoo-Kennzahlen (Stand Abruf, unverifiziert)": {k: info.get(k) for k in keys if info.get(k) is not None}}
    if facts["Yahoo-Kennzahlen (Stand Abruf, unverifiziert)"].get("longBusinessSummary"):
        facts["Yahoo-Kennzahlen (Stand Abruf, unverifiziert)"]["longBusinessSummary"] = facts["Yahoo-Kennzahlen (Stand Abruf, unverifiziert)"]["longBusinessSummary"][:1500]
    return facts


def render() -> None:
    st.markdown("# KI-Research-Assistent")
    st.caption("Der Assistent arbeitet **nur** mit den hier gelieferten Daten, Nachrichtentiteln und Dokumenten und trennt Fakten, Interpretation und Annahmen. "
               "Er erfindet keine Nachrichten, Kurse oder Analystenschätzungen und gibt keine Kauf-/Verkaufsempfehlung.")
    inst = C.require_instrument()
    if inst is None:
        return
    ser = C.get_series(inst, None)
    if ser is None:
        return
    C.header(inst, ser)
    info = state.cached_info(inst.symbol)
    info = info if "_error" not in info else {}
    facts = _facts(inst, ser, info)
    avail = ai.available()
    if avail:
        st.success(f"API-Schlüssel hinterlegt – Modell «{config.SETTINGS['ai']['model']}» (Anthropic Messages API). Inhalte werden zur Beantwortung an die API gesendet.")
    else:
        st.warning("**Kein Anthropic-API-Schlüssel hinterlegt – KI-Funktionen sind deaktiviert.** Es werden keine KI-Antworten simuliert. "
                   f"Schlüssel erstellen: {config.registration_link('anthropic')} · eintragen unter «Datenquellen» oder als Umgebungsvariable `ANTHROPIC_API_KEY`. API-Nutzung ist kostenpflichtig.")
    c1, c2 = st.columns([2, 3])
    task = c1.selectbox("Aufgabe", list(ai.TASKS))
    q = c2.text_input("Zusätzliche Frage (optional)")
    c1, c2 = st.columns(2)
    use_news = c1.checkbox("Nachrichten einbeziehen (Yahoo Finance: Titel/Link)", True)
    up = c2.file_uploader("Dokument (PDF/Text), z. B. Geschäftsbericht", type=["pdf", "txt", "md"])
    news = None
    if use_news:
        try:
            news, nm = yahoo.news(inst.symbol)
            with st.expander(f"Nachrichten ({len(news)}, Abruf {nm['fetched_at']:%d.%m.%Y %H:%M} UTC)"):
                for n in news[:15]:
                    st.markdown(f"- [{n['title']}]({n['url']}) – {n.get('publisher') or ''} {n.get('date') or ''}")
        except Exception as e:
            st.caption(f"Keine Nachrichten verfügbar: {e}")
    doc = None
    if up is not None:
        try:
            doc = ai.pdf_text(up.getvalue()) if up.name.lower().endswith(".pdf") else up.getvalue().decode("utf-8", errors="ignore")[:80_000]
            st.caption(f"Dokument gelesen: {len(doc):,} Zeichen (Auszug).".replace(",", "'"))
            if not doc.strip():
                st.warning("Das PDF enthält keinen extrahierbaren Text (evtl. Scan).")
                doc = None
        except Exception as e:
            st.error(f"Dokument nicht lesbar: {e}")
    ctx = ai.build_context(facts, news, doc)
    with st.expander("Kontext, der an die API gesendet würde (Transparenz)"):
        st.code(ctx[:6000] + ("\n… (gekürzt)" if len(ctx) > 6000 else ""), language="markdown")
    if st.button("Analyse starten", type="primary", disabled=not avail):
        with st.spinner("Anfrage an die API …"):
            try:
                r = ai.ask(task, q, ctx)
                st.session_state["ai_answer"] = (inst.symbol, task, r)
            except Exception as e:
                st.error(f"API-Anfrage fehlgeschlagen: {e}")
    a = st.session_state.get("ai_answer")
    if a and a[0] == inst.symbol:
        st.markdown(f"### Antwort – {a[1]}")
        st.markdown(a[2]["text"])
        st.caption(f"Modell {a[2].get('model')} · Verbrauch {a[2].get('usage')}. KI-Ausgabe kann Fehler enthalten – bitte gegen Primärquellen prüfen. Keine Anlageberatung.")
    if not avail:
        st.markdown("### Datenzusammenfassung ohne KI")
        st.json(json.loads(json.dumps(facts, default=str)))
    C.disclaimer()
