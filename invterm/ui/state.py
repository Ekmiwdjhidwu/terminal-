"""Streamlit-Zustand und gecachte Lader (Streamlit-Cache über der SQLite-Persistenz)."""
from __future__ import annotations

import streamlit as st

from .. import config, data, db, search, services as S
from ..analytics import montecarlo as mc
from ..models import Instrument


@st.cache_data(ttl=1800, show_spinner=False)
def cached_series(symbol: str, ccy: str | None, _nonce: int = 0):
    return data.get_series(symbol, ccy)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_resolve(q: str):
    return search.resolve(q)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_describe(symbol: str):
    return search.describe(symbol)


@st.cache_data(ttl=1800, show_spinner=False)
def cached_info(symbol: str) -> dict:
    return S.instrument_info(symbol)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_fund(symbol: str, trading_ccy: str):
    p = data.load_prices(symbol)
    return S.fundamentals_bundle(symbol, trading_ccy, p.df["Close"])


@st.cache_data(ttl=3600, show_spinner=False)
def cached_rf(ccy: str) -> dict:
    return S.rf_rate(ccy)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_long_rate(ccy: str) -> dict:
    return S.long_rate(ccy)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_peers(symbol: str, extra: tuple = ()):
    from ..sources import yahoo
    from ..analytics import fundamentals as F
    try:
        syms, _ = yahoo.peers(symbol)
    except Exception:
        syms = []
    allp = list(dict.fromkeys(list(syms) + list(extra)))
    return F.peer_metrics(allp) if allp else None


@st.cache_data(ttl=86400, show_spinner=False)
def cached_inflation(ccy: str):
    return S.inflation_default(ccy)


@st.cache_resource(show_spinner=False, max_entries=8)
def cached_mc(key: str, _total, settings_dict: dict):
    st_ = mc.MCSettings(**settings_dict)
    fit = mc.fit_model(st_.model, _total, st_.block_len)
    if not fit.ok:
        return None, fit
    return mc.simulate(_total, st_, fit), fit


# ------------------------------------------------------------------------ Session
def init() -> None:
    ss = st.session_state
    ss.setdefault("inst", None)
    ss.setdefault("alts", [])
    ss.setdefault("report_ccy", config.SETTINGS["reporting_currency"])
    ss.setdefault("nonce", 0)
    ss.setdefault("compare_list", [])
    ss.setdefault("bond_prefill", None)


def current() -> Instrument | None:
    d = st.session_state.get("inst")
    return Instrument.from_dict(d) if d else None


def set_instrument(inst: Instrument, alts: list[Instrument] | None = None) -> None:
    st.session_state["inst"] = inst.to_dict()
    st.session_state["alts"] = [a.to_dict() for a in (alts or [])]
    db.remember_instrument(inst.symbol, inst.name, inst.to_dict())


def report_ccy() -> str:
    return st.session_state.get("report_ccy", config.SETTINGS["reporting_currency"])
