"""Visuelles Design: institutionelles Dark-Terminal (#050505 / #111111 / #181818, Gold #C9A96E)."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

BG, CARD, SEC = "#050505", "#111111", "#181818"
TEXT, GREY, DIM = "#E6E3DC", "#8A8A8A", "#5E5E5E"
GOLD, GREEN, RED = "#C9A96E", "#6FA37B", "#B5655F"
PALETTE = [GOLD, "#7C8DA6", "#9AA88C", "#B58F7A", "#8C7BA6", "#6B9C9A", "#C4B58A", "#A0A0A0", "#B07C8F", "#7FA0C0"]
FONT = "Inter, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"

CSS = f"""
<style>
:root {{ --gold:{GOLD}; --card:{CARD}; --sec:{SEC}; --grey:{GREY}; }}
html, body, [class*="css"], .stApp {{ font-family:{FONT}; }}
.stApp {{ background:{BG}; }}
header[data-testid="stHeader"] {{ background:{BG}; border-bottom:1px solid #1d1d1d; }}
[data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"], [data-testid="stDeployButton"], footer, #MainMenu {{ display:none !important; }}
.block-container {{ padding-top:1.2rem; padding-bottom:3rem; max-width:1500px; }}
h1,h2,h3,h4 {{ font-weight:500; letter-spacing:.01em; color:{TEXT}; }}
h1 {{ font-size:1.55rem; margin-bottom:.2rem; }}
h2 {{ font-size:1.15rem; color:{GOLD}; border-bottom:1px solid #222; padding-bottom:.3rem; margin-top:1.4rem; }}
h3 {{ font-size:1.0rem; color:{TEXT}; }}
[data-testid="stMetric"] {{ background:{CARD}; border:1px solid #1f1f1f; border-radius:3px; padding:.7rem .9rem; }}
[data-testid="stMetricLabel"] p {{ color:{GREY}; font-size:.72rem; text-transform:uppercase; letter-spacing:.06em; }}
[data-testid="stMetricValue"] {{ font-size:1.25rem; font-variant-numeric:tabular-nums; }}
.stTabs [data-baseweb="tab-list"] {{ gap:.2rem; border-bottom:1px solid #222; }}
.stTabs [data-baseweb="tab"] {{ background:transparent; color:{GREY}; padding:.4rem .9rem; }}
.stTabs [aria-selected="true"] {{ color:{GOLD}; }}
[data-testid="stDataFrame"] {{ border:1px solid #1f1f1f; }}
.stButton>button, .stDownloadButton>button, [data-testid="stFormSubmitButton"]>button {{
  background:{SEC}; color:{TEXT}; border:1px solid #2a2a2a; border-radius:2px; }}
.stButton>button:hover, .stDownloadButton>button:hover {{ border-color:{GOLD}; color:{GOLD}; }}
.stButton>button[kind="primary"], [data-testid="stFormSubmitButton"]>button[kind="primaryFormSubmit"] {{
  background:{GOLD}; color:#0a0a0a; border-color:{GOLD}; font-weight:600; }}
input, textarea, [data-baseweb="select"]>div {{ background:{SEC} !important; border-color:#2a2a2a !important; }}
.card {{ background:{CARD}; border:1px solid #1f1f1f; border-radius:3px; padding:1rem 1.2rem; margin-bottom:.8rem; }}
.hero {{ padding:2.2rem 0 1rem 0; }}
.hero h1 {{ font-size:2.1rem; font-weight:300; letter-spacing:.02em; }}
.hero .sub {{ color:{GREY}; font-size:.95rem; margin-bottom:1.2rem; }}
.instr {{ display:flex; gap:1.6rem; flex-wrap:wrap; align-items:baseline; background:{CARD}; border:1px solid #1f1f1f;
  border-left:3px solid {GOLD}; padding:.7rem 1.1rem; margin-bottom:1rem; }}
.instr .nm {{ font-size:1.1rem; color:{TEXT}; }}
.instr .tk {{ color:{GOLD}; font-weight:600; letter-spacing:.04em; }}
.instr .mt {{ color:{GREY}; font-size:.8rem; }}
.pos {{ color:{GREEN}; }} .neg {{ color:{RED}; }}
.badge {{ display:inline-block; padding:.05rem .5rem; border:1px solid #333; border-radius:2px; font-size:.72rem; color:{GREY}; margin-right:.3rem; }}
.badge.ok {{ border-color:{GREEN}; color:{GREEN}; }} .badge.warn {{ border-color:{GOLD}; color:{GOLD}; }} .badge.bad {{ border-color:{RED}; color:{RED}; }}
.note {{ color:{GREY}; font-size:.78rem; line-height:1.35; }}
.disclaimer {{ color:{DIM}; font-size:.72rem; border-top:1px solid #1a1a1a; margin-top:2rem; padding-top:.6rem; }}
.kv {{ display:grid; grid-template-columns:max-content 1fr; gap:.15rem 1.2rem; font-size:.85rem; }}
.kv span:nth-child(odd) {{ color:{GREY}; }}
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def _template() -> go.layout.Template:
    t = go.layout.Template()
    t.layout = go.Layout(
        paper_bgcolor=CARD, plot_bgcolor=CARD, font=dict(family=FONT, color=TEXT, size=12),
        colorway=PALETTE, margin=dict(l=55, r=20, t=45, b=40),
        xaxis=dict(gridcolor="#1e1e1e", zerolinecolor="#2a2a2a", linecolor="#2a2a2a", tickfont=dict(color=GREY)),
        yaxis=dict(gridcolor="#1e1e1e", zerolinecolor="#2a2a2a", linecolor="#2a2a2a", tickfont=dict(color=GREY)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=GREY, size=11), orientation="h", y=-0.15),
        title=dict(font=dict(size=13, color=TEXT), x=0.01), hoverlabel=dict(bgcolor=SEC, font_color=TEXT, bordercolor="#333"),
        hovermode="x unified", modebar=dict(bgcolor="rgba(0,0,0,0)", color=GREY, activecolor=GOLD),
    )
    return t


pio.templates["terminal"] = _template()
pio.templates.default = "terminal"


# ---------------------------------------------------------------------------------- Formate
def fmt_money(x, ccy: str = "CHF", d: int = 0) -> str:
    if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
        return "n/v"
    return f"{ccy} {x:,.{d}f}".replace(",", "'")


def fmt_num(x, d: int = 2) -> str:
    if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
        return "n/v"
    return f"{x:,.{d}f}".replace(",", "'")


def fmt_pct(x, d: int = 1, sign: bool = False) -> str:
    if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
        return "n/v"
    return f"{x * 100:+.{d}f} %" if sign else f"{x * 100:.{d}f} %"


def fmt_big(x, ccy: str = "") -> str:
    if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
        return "n/v"
    a = abs(x)
    for lim, suf in ((1e12, " Bio"), (1e9, " Mrd"), (1e6, " Mio")):
        if a >= lim:
            return f"{x / lim:,.2f}{suf} {ccy}".replace(",", "'").strip()
    return f"{x:,.0f} {ccy}".replace(",", "'").strip()


def color_class(x) -> str:
    return "pos" if x is not None and x > 0 else ("neg" if x is not None and x < 0 else "")
