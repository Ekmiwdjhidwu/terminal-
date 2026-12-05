"""Datenquellen: Status, Tests, API-Schlüssel, SEC-Kontakt, Cache, Protokoll."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .. import config, db
from ..sources import registry as REG
from . import components as C, state


def render() -> None:
    st.markdown("# Datenquellen und Einstellungen")
    st.caption("Jede Quelle wird beim Test real angesprochen – «OK» bedeutet: Abruf hat soeben funktioniert. Nicht integrierte Quellen sind ausdrücklich so gekennzeichnet.")
    t1, t2, t3, t4, t5 = st.tabs(["Quellen & Tests", "API-Schlüssel", "SEC EDGAR", "Cache & Protokoll", "Einstellungen"])
    with t1:
        rows = [{"Quelle": s.name, "Kategorie": s.category, "Verwendung": s.used_for, "Limit": s.limits, "Schlüssel": REG.key_status(s), "Hinweis": s.note, "Link": s.link} for s in REG.SOURCES]
        st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={"Link": st.column_config.LinkColumn("Link")})
        if st.button("Alle testbaren Quellen jetzt testen", type="primary"):
            res = []
            prog = st.progress(0.0)
            testable = [s for s in REG.SOURCES if s.test]
            for i, s in enumerate(testable):
                res.append(REG.run_test(s))
                prog.progress((i + 1) / len(testable))
            st.session_state["src_test"] = res
        if st.session_state.get("src_test"):
            df = pd.DataFrame(st.session_state["src_test"])
            st.dataframe(df, hide_index=True)
            ok = int((df["Status"] == "OK").sum())
            st.caption(f"{ok} von {len(df)} Quellen erreichbar. Fehler werden nicht verborgen; abhängige Funktionen weichen auf Alternativen aus oder zeigen «nicht verfügbar».")
        st.markdown("#### Laufender Status (aus Protokoll)")
        stt = db.source_status()
        if len(stt):
            st.dataframe(stt, hide_index=True)
        else:
            st.caption("Noch keine Abrufe protokolliert.")
    with t2:
        st.markdown("Schlüssel werden **lokal** in `config/api_keys.json` gespeichert (oder per Umgebungsvariable gesetzt) und nie angezeigt oder weitergegeben. "
                    "Alle Schlüssel sind optional – ohne sie läuft das Terminal mit den freien Quellen.")
        for name, (env, link) in config.KEY_REGISTRY.items():
            has = bool(config.get_key(name))
            c1, c2, c3 = st.columns([2, 4, 1])
            c1.markdown(f"**{name}**  \n{'✓ hinterlegt' if has else '— fehlt'}  \n[Registrierung]({link})")
            val = c2.text_input(f"{name} Schlüssel", type="password", key=f"key_{name}", label_visibility="collapsed", placeholder=f"{env} (leer lassen = unverändert)")
            if c3.button("Speichern", key=f"ksave_{name}") and val.strip():
                config.set_key(name, val)
                st.success(f"{name} gespeichert.")
                st.rerun()
            if has and c3.button("Löschen", key=f"kdel_{name}"):
                config.set_key(name, "")
                st.rerun()
        st.caption("Hinweis: Nur Twelve Data, Tiingo und Alpha Vantage (Kursabgleich), Anthropic (KI) und OpenFIGI (höheres Limit) sind im Code verwendet; für andere Anbieter ist nur der Registrierungslink hinterlegt.")
    with t3:
        ua = config.SETTINGS["sec_user_agent"]
        active = "@" in ua and "BITTE" not in ua
        st.markdown("Die SEC verlangt für den automatischen Abruf (EDGAR-API) einen **identifizierenden User-Agent mit echter Kontakt-E-Mail** (Fair-Access-Regeln). "
                    "Ohne Kontakt bleibt die Quelle deaktiviert; Fundamentaldaten kommen dann von Yahoo (ca. 4–5 Jahre). Mit Kontakt sind US-Jahreskennzahlen über 10 Jahre möglich.")
        st.success("SEC EDGAR aktiv.") if active else st.warning("SEC EDGAR deaktiviert – kein Kontakt eingetragen.")
        mail = st.text_input("Ihre Kontakt-E-Mail für den User-Agent", placeholder="name@example.com")
        if st.button("SEC-Kontakt speichern") and "@" in mail and "." in mail:
            config.save_settings({"sec_user_agent": f"InvestmentTerminal/1.0 (lokale Recherche; Kontakt: {mail.strip()})"})
            config.SETTINGS.update(config.load_settings())
            st.success("Gespeichert (lokal in config/settings.json). Die Adresse wird nur an die SEC gesendet.")
        elif mail and "@" not in mail:
            st.error("Bitte gültige E-Mail eingeben.")
    with t4:
        c1, c2 = st.columns(2)
        if c1.button("Gesamten Cache leeren"):
            n = db.cache_clear()
            state.cached_series.clear(); state.cached_info.clear(); state.cached_resolve.clear()
            st.success(f"{n} Cache-Einträge gelöscht.")
        c2.caption(f"Datenbank: {config.DATA_DIR}")
        st.markdown("#### Letzte Abrufe")
        lg = db.recent_log(200)
        if len(lg):
            st.dataframe(lg, hide_index=True)
        else:
            st.caption("Noch keine Einträge.")
    with t5:
        st.markdown("Aktuelle Einstellungen (config/settings.json überschreibt Standardwerte):")
        st.json({k: v for k, v in config.SETTINGS.items() if k != "sec_user_agent"})
        pr = st.data_editor(pd.DataFrame({"Anlageklasse": list(config.SETTINGS["prior_return"]), "Prior-Rendite p.a.": list(config.SETTINGS["prior_return"].values())}), hide_index=True, disabled=["Anlageklasse"])
        if st.button("Prior-Renditen speichern"):
            config.save_settings({"prior_return": dict(zip(pr["Anlageklasse"], map(float, pr["Prior-Rendite p.a."])))})
            config.SETTINGS.update(config.load_settings())
            st.success("Gespeichert – wirkt bei der nächsten Simulation.")
    C.disclaimer()
