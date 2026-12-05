"""Wiederverwendbare UI-Bausteine: Suche, Instrument-Kopf, Datenqualität, Tabellen, Hinweise."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from .. import data, db
from ..models import Instrument
from . import state, theme as T

DISCLAIMER = ("Datenbasierte Analyse und mathematische Simulation – keine Anlageberatung und keine Prognose. Historische Renditen sind kein Indikator für "
              "künftige Ergebnisse. Alle Modellannahmen werden transparent ausgewiesen; fehlende Daten werden als «n/v» markiert.")


def disclaimer() -> None:
    st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)


def cand_label(c) -> str:
    i = c.inst
    isin = f" · {i.isin}" if i.isin else ""
    return f"{i.symbol} — {i.name[:42]} · {i.exchange[:28]} · {i.country} · {i.currency} · {i.type_de}{isin}"


def candidates_df(res) -> pd.DataFrame:
    rows = []
    for c in res.candidates:
        i = c.inst
        rows.append({"Symbol": i.symbol, "Name": i.name, "Börse": i.exchange, "Land": i.country, "Währung": i.currency, "Typ": i.type_de,
                     "ISIN": i.isin or "—", "Treffer": c.reason, "Hinweis": "; ".join(c.warnings)})
    return pd.DataFrame(rows)


def search_box(key: str, big: bool = False, autoload: bool = True) -> None:
    """Zentrale Suche. Eindeutiger/bester Treffer wird automatisch geladen; Mehrdeutigkeiten werden offen angezeigt."""
    with st.form(f"search_{key}", clear_on_submit=False, border=False):
        c1, c2 = st.columns([6, 1])
        q = c1.text_input("Wertpapier suchen", placeholder="Ticker, ISIN, WKN, CUSIP, FIGI oder Name – z. B. NESN, AAPL, VWCE, CH0038863350, iShares MSCI World",
                          label_visibility="collapsed" if big else "visible", key=f"q_{key}")
        go = c2.form_submit_button("Analysieren", type="primary", width="stretch")
    if go and q.strip():
        with st.spinner("Suche über Börsen weltweit …"):
            res = state.cached_resolve(q.strip())
        st.session_state["last_resolve"] = res
        st.session_state["resolve_for"] = key
        if res.bond:
            st.session_state["bond_prefill"] = res.bond
        pick = res.unique or (res.best_guess if autoload else None)
        if pick is not None:
            alts = [c.inst for c in res.candidates if c.inst.symbol != pick.inst.symbol]
            inst = pick.inst
            if not inst.isin:
                inst = _with_isin(inst)
            state.set_instrument(inst, alts)
            st.session_state["pick_note"] = (f"Mehrdeutige Eingabe «{q}»: gewählt {inst.symbol} ({inst.exchange}, {inst.currency}). Alternativen unten." if not res.unique and len(res.candidates) > 1 else "")
    res = st.session_state.get("last_resolve")
    if res is not None and st.session_state.get("resolve_for") == key:
        for n in res.notes:
            st.caption("ℹ " + n)
        if st.session_state.get("pick_note"):
            st.warning(st.session_state["pick_note"])
        if res.bond:
            b = res.bond
            st.info(f"**Anleihe erkannt (OpenFIGI):** {b.get('name')} – {b.get('description')}. "
                    f"{'Kupon ' + str(b.get('coupon_pct')) + ' %, Fälligkeit ' + str(b.get('maturity')) + ' (aus Beschreibung geparst, bitte prüfen). ' if b.get('coupon_pct') is not None else ''}"
                    "Weiter im Bereich **Anleihen**.")
        if len(res.candidates) > 1 or (res.candidates and res.unique is None):
            st.markdown("**Treffer – bitte Börse/Währung prüfen:**")
            st.dataframe(candidates_df(res), hide_index=True)
            labels = {cand_label(c): c for c in res.candidates}
            cur = st.session_state.get("inst")
            idx = 0
            if cur:
                for n, (lbl, c) in enumerate(labels.items()):
                    if c.inst.symbol == cur["symbol"]:
                        idx = n
            c1, c2 = st.columns([6, 1])
            choice = c1.selectbox("Wertpapier wählen", list(labels), index=idx, key=f"sel_{key}", label_visibility="collapsed")
            if c2.button("Übernehmen", key=f"take_{key}", width="stretch"):
                c = labels[choice]
                inst = c.inst if c.inst.isin else _with_isin(c.inst)
                state.set_instrument(inst, [x.inst for x in res.candidates if x.inst.symbol != inst.symbol])
                st.session_state["pick_note"] = ""
                st.rerun()


def _with_isin(inst: Instrument) -> Instrument:
    try:
        from .. import search
        isin = search.lookup_isin(inst.symbol)
        if isin:
            inst.isin = isin
    except Exception:
        pass
    return inst


def require_instrument(show_search: bool = True) -> Instrument | None:
    inst = state.current()
    if inst is None:
        st.markdown("## Kein Wertpapier gewählt")
        st.caption("Bitte Ticker, ISIN oder Namen eingeben – die Analyse startet automatisch.")
        if show_search:
            search_box("inline", big=True)
            inst = state.current()
        if inst is None:
            return None
    return inst


def header(inst: Instrument, series_local=None) -> None:
    px = ""
    if series_local is not None:
        s = series_local.price
        last, prev = float(s.iloc[-1]), float(s.iloc[-2]) if len(s) > 1 else float(s.iloc[-1])
        chg = last / prev - 1
        px = (f'<span class="nm">{T.fmt_money(last, inst.currency, 2)}</span> '
              f'<span class="{T.color_class(chg)}">{T.fmt_pct(chg, 2, sign=True)}</span> '
              f'<span class="mt">Schlusskurs {s.index[-1]:%d.%m.%Y}</span>')
    isin = inst.isin or "ISIN: n/v"
    st.markdown(
        f'<div class="instr"><span class="tk">{inst.symbol}</span><span class="nm">{inst.name}</span>{px}'
        f'<span class="mt">{inst.exchange} · {inst.country or "—"} · Handelswährung {inst.currency} · {inst.type_de} · {isin}</span></div>',
        unsafe_allow_html=True)
    with st.expander("Wertpapier wechseln"):
        search_box("hdr")
    if st.session_state.get("alts") and len(st.session_state["alts"]) > 0 and st.session_state.get("pick_note"):
        st.warning(st.session_state["pick_note"])


def quality_badges(q: dict) -> None:
    cls = {"vollständig": "ok", "eingeschränkt": "warn", "lückenhaft": "bad", "keine Daten": "bad"}.get(q["status"], "warn")
    st.markdown(f'<span class="badge {cls}">Datenqualität: {q["status"]}</span>'
                f'<span class="badge">{q["n"]:,} Handelstage</span><span class="badge">{q["first"]:%d.%m.%Y} – {q["last"]:%d.%m.%Y}</span>'
                f'<span class="badge">{q["years"]:.1f} Jahre</span><span class="badge">{q["n_dividends"]} Dividenden</span>'
                f'<span class="badge">{q["n_splits"]} Splits</span>', unsafe_allow_html=True)
    for i in q["issues"]:
        st.caption("⚠ " + i)


def provenance(series, extra: str = "") -> None:
    p = series.prices
    bits = [f"Quelle: {p.source}", f"Abruf: {p.fetched_at:%d.%m.%Y %H:%M} UTC" if p.fetched_at else "", "aus Cache" if p.from_cache else "live",
            "⚠ VERALTETER CACHE (Live-Abruf fehlgeschlagen)" if p.stale else "", f"Währung: {series.currency}", extra]
    st.caption(" · ".join(b for b in bits if b))
    for n in series.notes:
        st.caption("ℹ " + n)


def get_series(inst: Instrument, ccy: str | None):
    """Reihe laden; Fehler werden verständlich angezeigt (kein stilles Fallback)."""
    try:
        return state.cached_series(inst.symbol, ccy, st.session_state.get("nonce", 0))
    except Exception as e:
        st.error(f"Kursdaten für {inst.symbol}" + (f" in {ccy}" if ccy else "") + f" nicht verfügbar: {e}")
        return None


def metric_row(items: list[tuple[str, str, str | None]]) -> None:
    cols = st.columns(len(items))
    for c, (lbl, val, hlp) in zip(cols, items):
        c.metric(lbl, val, help=hlp)


def kv(d: dict) -> None:
    html = "".join(f"<span>{k}</span><span>{v}</span>" for k, v in d.items())
    st.markdown(f'<div class="kv">{html}</div>', unsafe_allow_html=True)


def fmt_df(df: pd.DataFrame, pct_cols=(), money_cols=(), num_cols=(), int_cols=(), d: int = 2) -> pd.DataFrame:
    out = df.copy()
    for c in pct_cols:
        if c in out:
            out[c] = out[c].map(lambda v: T.fmt_pct(v, d) if pd.notna(v) else "n/v")
    for c in money_cols:
        if c in out:
            out[c] = out[c].map(lambda v: T.fmt_num(v, 0) if pd.notna(v) else "n/v")
    for c in num_cols:
        if c in out:
            out[c] = out[c].map(lambda v: T.fmt_num(v, d) if pd.notna(v) else "n/v")
    for c in int_cols:
        if c in out:
            out[c] = out[c].map(lambda v: f"{int(v):,}".replace(",", "'") if pd.notna(v) else "n/v")
    return out


def tip(text: str) -> None:
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def explain(title: str, text: str) -> None:
    with st.expander(title):
        st.markdown(text)


def plot(fig, key: str | None = None) -> None:
    st.plotly_chart(fig, key=key, config={"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}})


def available_reporting() -> list[str]:
    return ["CHF", "EUR", "USD", "GBP", "JPY"]


def multi_picker(key: str, max_n: int = 10, default: str = "", label: str = "Wertpapiere (ein Eintrag pro Zeile: Ticker, ISIN, WKN, CUSIP oder Name)") -> list[Instrument]:
    """Mehrere Wertpapiere erfassen. Mehrdeutige Eingaben werden offen zur Auswahl gestellt, nichts wird stillschweigend zugeordnet."""
    cur = state.current()
    if f"mp_txt_{key}" not in st.session_state:
        st.session_state[f"mp_txt_{key}"] = default or (cur.symbol if cur else "")
    c1, c2 = st.columns([8, 2])
    txt = c1.text_area(label, key=f"mp_txt_{key}", height=140, help=f"Maximal {max_n} Wertpapiere.")
    if cur and c2.button("Aktuelles hinzufügen", key=f"mp_add_{key}", width="stretch") and cur.symbol not in txt.split():
        st.session_state[f"mp_txt_{key}"] = (txt.rstrip() + "\n" + cur.symbol).strip()
        st.rerun()
    queries = [q.strip() for q in txt.replace(";", "\n").splitlines() if q.strip()]
    if len(queries) > max_n:
        st.warning(f"Maximal {max_n} Wertpapiere – die ersten {max_n} werden verwendet.")
        queries = queries[:max_n]
    out: list[Instrument] = []
    seen: dict[str, str] = {}
    rows = []
    for q in queries:
        try:
            res = state.cached_resolve(q)
        except Exception as e:
            st.error(f"«{q}»: Suche fehlgeschlagen ({e})")
            continue
        if not res.candidates:
            st.error(f"«{q}»: kein Wertpapier gefunden – es wird nichts zugeordnet oder erfunden.")
            continue
        chosen = res.unique or res.best_guess
        cands = res.candidates
        if len(cands) > 1 and res.unique is None:
            labels = {cand_label(c): c for c in cands}
            names = list(labels)
            dflt = next((i for i, (l, c) in enumerate(labels.items()) if chosen is not None and c.inst.symbol == chosen.inst.symbol), 0)
            pick = st.selectbox(f"«{q}» ist mehrdeutig – bitte wählen", names, index=dflt, key=f"mp_sel_{key}_{q}")
            chosen = labels[pick]
        inst = chosen.inst
        if inst.symbol in seen:
            st.warning(f"«{q}» entspricht {inst.symbol} und wurde bereits über «{seen[inst.symbol]}» erfasst – Duplikat ignoriert.")
            continue
        seen[inst.symbol] = q
        out.append(inst)
        rows.append({"Eingabe": q, "Symbol": inst.symbol, "Name": inst.name, "Börse": inst.exchange, "Land": inst.country or "—", "Währung": inst.currency, "ISIN": inst.isin or "n/v", "Typ": inst.type_de})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    return out
