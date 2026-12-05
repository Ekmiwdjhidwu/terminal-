"""Zugangsschutz für den Online-Betrieb (Einzelnutzer, Passwort). Lokal ohne Passwort bleibt die App offen,
sobald INVTERM_REQUIRE_AUTH=1 gesetzt ist (Docker/Hosting), startet sie OHNE Passwort nicht (fail closed)."""
from __future__ import annotations

import hashlib
import hmac
import os
import threading
import time

import streamlit as st

_lock = threading.Lock()
_fails: list[float] = []          # Zeitpunkte fehlgeschlagener Versuche (prozessweit, alle Sitzungen)
WINDOW_S, MAX_FAILS = 600, 8


def _secret() -> str | None:
    v = os.environ.get("APP_PASSWORD")
    if not v:
        try:
            v = st.secrets.get("APP_PASSWORD")     # Streamlit Community Cloud
        except Exception:
            v = None
    return (v or "").strip() or None


def _locked_out() -> int:
    now = time.time()
    with _lock:
        _fails[:] = [t for t in _fails if now - t < WINDOW_S]
        return int(WINDOW_S - (now - _fails[0])) if len(_fails) >= MAX_FAILS else 0


def _ok(given: str, secret: str) -> bool:
    a = hashlib.sha256(given.encode()).digest()
    b = hashlib.sha256(secret.encode()).digest()
    return hmac.compare_digest(a, b)


def require_login() -> None:
    """Blockiert die App (st.stop), bis das Passwort stimmt. Ohne konfiguriertes Passwort: offen (lokal) bzw. gesperrt (Hosting)."""
    secret = _secret()
    must = os.environ.get("INVTERM_REQUIRE_AUTH") == "1"
    if secret is None:
        if must:
            st.error("Zugangsschutz ist erforderlich, aber kein Passwort konfiguriert. Bitte die Umgebungsvariable APP_PASSWORD setzen.")
            st.stop()
        return
    if st.session_state.get("_auth_ok"):
        return
    st.markdown("## Anmeldung")
    st.caption("Privater Zugang – bitte Passwort eingeben.")
    wait = _locked_out()
    if wait:
        st.error(f"Zu viele Fehlversuche. Bitte in {wait // 60 + 1} Minuten erneut versuchen.")
        st.stop()
    with st.form("login", border=False):
        pw = st.text_input("Passwort", type="password", label_visibility="collapsed", placeholder="Passwort")
        go = st.form_submit_button("Anmelden", type="primary")
    if go:
        if _ok(pw, secret):
            st.session_state["_auth_ok"] = True
            st.rerun()
        with _lock:
            _fails.append(time.time())
        time.sleep(1.0)
        st.error("Passwort falsch.")
    st.stop()
