"""Visuelles Design: institutionelles Dark-Terminal (#050505 / #111111 / #181818, Gold #C9A96E)."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

BG, CARD, SEC, LINE = "#050B18", "#0B1630", "#101E3D", "#1B2E57"
TEXT, GREY, DIM = "#E4ECFA", "#8CA0C4", "#5A6E94"
GOLD, GREEN, RED, CYAN = "#F2B134", "#34D399", "#F0616D", "#38BDF8"   # GOLD = Bernstein-Akzent (Balken, Hauptlinie)
GRID = "#14244A"
PALETTE = [GOLD, CYAN, "#3B82F6", "#2DD4BF", "#A78BFA", "#F472B6", "#FB923C", "#94A3B8", "#84CC16", "#60A5FA"]
FONT = "Inter, 'Segoe UI', 'Helvetica Neue', Arial, sans-serif"

CSS = f"""
<style>
:root {{ --gold:{GOLD}; --card:{CARD}; --sec:{SEC}; --grey:{GREY}; --line:{LINE}; }}
html, body, [class*="css"], .stApp {{ font-family:{FONT}; }}
.stApp {{ background:radial-gradient(1200px 600px at 85% -10%, #0F2552 0%, rgba(15,37,82,0) 60%), radial-gradient(900px 500px at -10% 110%, #0A2440 0%, rgba(10,36,64,0) 60%), {BG}; }}
header[data-testid="stHeader"] {{ background:rgba(5,11,24,.85); backdrop-filter:blur(6px); border-bottom:1px solid {LINE}; }}
[data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"], [data-testid="stDeployButton"], footer, #MainMenu {{ display:none !important; }}
.block-container {{ padding-top:1.2rem; padding-bottom:3rem; max-width:1500px; }}
h1,h2,h3,h4 {{ font-weight:500; letter-spacing:.01em; color:{TEXT}; }}
h1 {{ font-size:1.55rem; margin-bottom:.2rem; }}
h2 {{ font-size:.95rem; color:{CYAN}; text-transform:uppercase; letter-spacing:.09em; font-weight:600; border:0; margin:.2rem 0 .6rem 0; padding:0; }}
h3 {{ font-size:1.0rem; color:{TEXT}; }}
[data-testid="stMarkdownContainer"] h2 {{ font-size:.85rem !important; color:{CYAN}; text-transform:uppercase; letter-spacing:.09em; font-weight:600; padding:0 !important; margin:.1rem 0 .5rem 0 !important; }}
/* Kacheln (Dashboard-Stil) */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {{ }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ background:linear-gradient(160deg, {CARD} 0%, #0A1428 100%); border:1px solid {LINE} !important; border-radius:12px;
  box-shadow:0 4px 24px rgba(0,0,0,.35), inset 0 1px 0 rgba(120,170,255,.06); }}
[data-testid="stMetric"] {{ background:linear-gradient(160deg, {SEC} 0%, {CARD} 100%); border:1px solid {LINE}; border-top:2px solid {GOLD}; border-radius:10px; padding:.7rem .9rem;
  box-shadow:0 2px 14px rgba(0,0,0,.3); }}
[data-testid="stMetricLabel"] p {{ color:{GREY}; font-size:.7rem; text-transform:uppercase; letter-spacing:.07em; }}
[data-testid="stMetricValue"] {{ font-size:1.3rem; font-weight:600; font-variant-numeric:tabular-nums; }}
.stTabs [data-baseweb="tab-list"] {{ gap:.2rem; border-bottom:1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ background:transparent; color:{GREY}; padding:.4rem .9rem; }}
.stTabs [aria-selected="true"] {{ color:{GOLD}; }}
[data-testid="stDataFrame"] {{ border:1px solid {LINE}; border-radius:8px; overflow:hidden; }}
.stButton>button, .stDownloadButton>button, [data-testid="stFormSubmitButton"]>button {{
  background:{SEC}; color:{TEXT}; border:1px solid {LINE}; border-radius:8px; }}
.stButton>button:hover, .stDownloadButton>button:hover {{ border-color:{CYAN}; color:{CYAN}; }}
.stButton>button[kind="primary"], [data-testid="stFormSubmitButton"]>button[kind="primaryFormSubmit"] {{
  background:{GOLD}; color:#0a1020; border-color:{GOLD}; font-weight:600; }}
input, textarea, [data-baseweb="select"]>div {{ background:{SEC} !important; border-color:{LINE} !important; border-radius:8px !important; }}
.card {{ background:linear-gradient(160deg, {CARD} 0%, #0A1428 100%); border:1px solid {LINE}; border-radius:12px; padding:1rem 1.2rem; margin-bottom:.8rem; }}
.hero {{ padding:1.6rem 0 .8rem 0; }}
.hero h1 {{ font-size:2.0rem; font-weight:300; letter-spacing:.02em; }}
.hero .sub {{ color:{GREY}; font-size:.95rem; margin-bottom:1.2rem; }}
.instr {{ display:flex; gap:1.6rem; flex-wrap:wrap; align-items:baseline; background:linear-gradient(160deg, {CARD} 0%, #0A1428 100%); border:1px solid {LINE};
  border-left:4px solid {GOLD}; border-radius:12px; padding:.8rem 1.2rem; margin-bottom:1rem; box-shadow:0 4px 24px rgba(0,0,0,.35); }}
.instr .nm {{ font-size:1.15rem; color:{TEXT}; }}
.instr .tk {{ color:{GOLD}; font-weight:700; letter-spacing:.04em; }}
.instr .mt {{ color:{GREY}; font-size:.8rem; }}
.pos {{ color:{GREEN}; }} .neg {{ color:{RED}; }}
.badge {{ display:inline-block; padding:.05rem .55rem; border:1px solid {LINE}; border-radius:999px; font-size:.72rem; color:{GREY}; margin-right:.3rem; }}
.badge.ok {{ border-color:{GREEN}; color:{GREEN}; }} .badge.warn {{ border-color:{GOLD}; color:{GOLD}; }} .badge.bad {{ border-color:{RED}; color:{RED}; }}
.note {{ color:{GREY}; font-size:.78rem; line-height:1.35; }}
.disclaimer {{ color:{DIM}; font-size:.72rem; border-top:1px solid {LINE}; margin-top:2rem; padding-top:.6rem; }}
.kv {{ display:grid; grid-template-columns:max-content 1fr; gap:.25rem 1.2rem; font-size:.85rem; }}
.kv span:nth-child(odd) {{ color:{GREY}; }}
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def _template() -> go.layout.Template:
    t = go.layout.Template()
    t.layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT, color=TEXT, size=12),
        colorway=PALETTE, margin=dict(l=55, r=20, t=45, b=40),
        xaxis=dict(gridcolor=GRID, zerolinecolor=LINE, linecolor=LINE, tickfont=dict(color=GREY)),
        yaxis=dict(gridcolor=GRID, zerolinecolor=LINE, linecolor=LINE, tickfont=dict(color=GREY)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=GREY, size=11), orientation="h", y=-0.15),
        title=dict(font=dict(size=13, color=TEXT), x=0.01), hoverlabel=dict(bgcolor=SEC, font_color=TEXT, bordercolor=LINE),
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
