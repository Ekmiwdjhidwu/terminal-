"""Export: PDF (reportlab + matplotlib), Excel (xlsxwriter), CSV-ZIP. Alle Abschnitte weisen Quellen und Lücken offen aus."""
from __future__ import annotations

import io
import zipfile
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .analysis import chf, pct
from .analytics import montecarlo as mc
from .analytics import returns as R

GOLD, BG, CARD, GREY = "#F2B134", "#050B18", "#0B1630", "#8A8A8A"
DISCLAIMER = ("Dieser Bericht ist eine datenbasierte Analyse und enthält mathematische Simulationen. Er ist keine Anlageberatung, "
              "keine Prognose und keine Aufforderung zum Kauf oder Verkauf. Historische Daten sind kein verlässlicher Indikator für künftige "
              "Entwicklungen. Simulationen beruhen auf Modellannahmen und können reale Marktereignisse unterschätzen.")


# ----------------------------------------------------------------------------- Charts (matplotlib)
def _style(ax):
    ax.set_facecolor("#0B1630")
    ax.figure.set_facecolor("#0B1630")
    for sp in ax.spines.values():
        sp.set_color("#333333")
    ax.tick_params(colors="#BBBBBB", labelsize=7)
    ax.grid(color="#262626", lw=0.5)
    ax.xaxis.label.set_color("#BBBBBB")
    ax.yaxis.label.set_color("#BBBBBB")
    ax.title.set_color("#E6E3DC")


def _png(fig) -> io.BytesIO:
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=170, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    b.seek(0)
    return b


def chart_price(d: dict) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(7, 2.6))
    tot = d["ser_local"].total
    ax.plot(tot.index, tot / tot.iloc[0] * 100, color=GOLD, lw=1.0, label=f"Gesamtrendite ({d['ser_local'].currency})")
    px = d["ser_local"].price
    ax.plot(px.index, px / px.iloc[0] * 100, color="#7C8DA6", lw=0.8, label="Kurs ohne Dividenden")
    ax.set_yscale("log")
    ax.set_title("Wertentwicklung (Start = 100, log)", fontsize=9)
    ax.legend(fontsize=7, facecolor="#101E3D", edgecolor="#333333", labelcolor="#CCCCCC")
    _style(ax)
    return _png(fig)


def chart_drawdown(d: dict) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(7, 2.0))
    dd = R.drawdown_series(d["base"].total)
    ax.fill_between(dd.index, dd * 100, 0, color="#B5655F", alpha=0.6, lw=0)
    ax.set_title(f"Drawdown ({d['base'].currency})", fontsize=9)
    ax.set_ylabel("%", fontsize=7)
    _style(ax)
    return _png(fig)


def chart_fan(d: dict) -> io.BytesIO | None:
    res = d.get("mc")
    if res is None:
        return None
    b = mc.band(res) * d["amount"]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.fill_between(b.index, b["P5"], b["P95"], color=GOLD, alpha=0.15, lw=0, label="5.–95. Pz.")
    ax.fill_between(b.index, b["P25"], b["P75"], color=GOLD, alpha=0.30, lw=0, label="25.–75. Pz.")
    ax.plot(b.index, b["P50"], color=GOLD, lw=1.4, label="Median")
    ax.axhline(d["amount"], color="#888888", lw=0.6, ls="--")
    ax.set_yscale("log")
    ax.set_title(f"Monte-Carlo ({mc.MODELS[d['mc_settings'].model]}, {res.n_sims:,} Läufe)", fontsize=9)
    ax.set_xlabel("Jahre", fontsize=7)
    ax.legend(fontsize=7, facecolor="#101E3D", edgecolor="#333333", labelcolor="#CCCCCC", loc="upper left")
    _style(ax)
    return _png(fig)


def chart_hist(d: dict) -> io.BytesIO | None:
    res = d.get("mc")
    if res is None:
        return None
    fig, ax = plt.subplots(figsize=(7, 2.2))
    w = res.final * d["amount"]
    lo, hi = np.percentile(w, [0.5, 99.5])
    ax.hist(np.clip(w, lo, hi), bins=80, color=GOLD, alpha=0.8)
    ax.axvline(d["amount"], color="#B5655F", lw=1, label="Einsatz")
    ax.axvline(np.median(w), color="#E6E3DC", lw=1, ls="--", label="Median")
    ax.set_title("Verteilung des Endvermögens", fontsize=9)
    ax.legend(fontsize=7, facecolor="#101E3D", edgecolor="#333333", labelcolor="#CCCCCC")
    _style(ax)
    return _png(fig)


# ----------------------------------------------------------------------------- PDF
def _styles():
    ss = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=20, textColor=colors.HexColor(GOLD), alignment=TA_LEFT),
        "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=13, textColor=colors.HexColor(GOLD), spaceBefore=10, spaceAfter=4),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=10, textColor=colors.HexColor("#333333"), spaceBefore=6, spaceAfter=2),
        "p": ParagraphStyle("p", parent=ss["BodyText"], fontName="Helvetica", fontSize=8.5, leading=11.5),
        "small": ParagraphStyle("s", parent=ss["BodyText"], fontName="Helvetica", fontSize=7, leading=9, textColor=colors.HexColor("#555555")),
        "warn": ParagraphStyle("w", parent=ss["BodyText"], fontName="Helvetica", fontSize=8, leading=10.5, textColor=colors.HexColor("#8C3B35")),
    }


def _tbl(rows: list[list], col_widths=None, header=True, font=7.5) -> Table:
    t = Table(rows, colWidths=col_widths, repeatRows=1 if header else 0)
    st = [("FONTNAME", (0, 0), (-1, -1), "Helvetica"), ("FONTSIZE", (0, 0), (-1, -1), font),
          ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CCCCCC")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#222222")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor(GOLD)),
               ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(st))
    return t


def _df_rows(df: pd.DataFrame, fmt: dict | None = None, index=True, maxrows=40) -> list[list]:
    fmt = fmt or {}
    cols = ([df.index.name or ""] if index else []) + [str(c) for c in df.columns]
    rows = [cols]
    for i, r in df.head(maxrows).iterrows():
        row = [str(i)] if index else []
        for c in df.columns:
            v = r[c]
            f = fmt.get(c)
            if isinstance(v, (float, np.floating)) and not np.isfinite(v):
                row.append("n/v")
            elif f and isinstance(v, (int, float, np.floating, np.integer)):
                row.append(f(v))
            elif isinstance(v, (pd.Timestamp,)):
                row.append(f"{v:%d.%m.%Y}")
            elif isinstance(v, (float, np.floating)):
                row.append(f"{v:,.2f}".replace(",", "'"))
            else:
                row.append(str(v)[:60])
        rows.append(row)
    return rows


def build_pdf(d: dict) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm, bottomMargin=14 * mm,
                            title=f"Analyse {d['inst'].symbol}", author="Investment Analytics Terminal")
    S = _styles()
    inst = d["inst"]
    e: list = []
    e.append(Paragraph("Investment Analytics Terminal – Research-Report", S["small"]))
    e.append(Paragraph(f"{inst.name}", S["title"]))
    meta = [["Symbol", inst.symbol, "ISIN", inst.isin or "nicht verfügbar (keine freie Quelle)"],
            ["Börse", inst.exchange, "Land (Börse)", inst.country or "n/v"],
            ["Handelswährung", inst.currency, "Berichtswährung", d["report_ccy"]],
            ["Typ", inst.type_de, "Erstellt", f"{d['created']:%d.%m.%Y %H:%M} UTC"]]
    e.append(_tbl(meta, [32 * mm, 52 * mm, 32 * mm, 52 * mm], header=False, font=8))
    e.append(Spacer(1, 4))
    q = d["quality"]
    e.append(Paragraph(f"<b>Datenstatus Kurse:</b> {q['status']} – {q['n']:,} Handelstage, {q['first']:%d.%m.%Y} bis {q['last']:%d.%m.%Y} "
                       f"({q['years']:.1f} Jahre), {q['n_dividends']} Dividenden, {q['n_splits']} Splits.", S["p"]))
    for w in d["warnings"][:12]:
        e.append(Paragraph("⚠ " + w.replace("&", "&amp;").replace("<", "&lt;"), S["warn"]))
    # --- Schlussfolgerung zuerst (Kurzfassung)
    e.append(Paragraph("Zusammenfassung / Schlussfolgerung", S["h1"]))
    for line in d["conclusion"]:
        e.append(Paragraph("• " + line.replace("&", "&amp;"), S["p"]))
    # --- Datenquellen
    e.append(Paragraph("1. Datenquellen und Herkunft", S["h1"]))
    srcs = pd.DataFrame(d["sources"])
    if not srcs.empty:
        srcs = srcs.copy()
        srcs["Abruf (UTC)"] = srcs["Abruf (UTC)"].apply(lambda x: f"{x:%d.%m.%Y %H:%M}" if pd.notna(x) and x is not None else "")
        e.append(_tbl(_df_rows(srcs[["Quelle", "Inhalt", "Abruf (UTC)"]], index=False), [38 * mm, 100 * mm, 30 * mm]))
    # --- Historie
    e.append(Paragraph("2. Historische Analyse", S["h1"]))
    e.append(Image(chart_price(d), width=172 * mm, height=64 * mm))
    h_l, h_r = d["hist_local"], d["hist_rep"]
    def hrow(lbl, f):
        return [lbl, f(h_l), f(h_r)]
    rows = [["Kennzahl", f"Originalwährung ({d['ser_local'].currency})", f"{d['base'].currency}"],
            hrow("Zeitraum", lambda h: f"{h['start']:%d.%m.%Y}–{h['end']:%d.%m.%Y}"),
            hrow("Gesamtrendite (inkl. Dividenden)", lambda h: pct(h["gesamtrendite"])),
            hrow("CAGR (Gesamtrendite)", lambda h: pct(h["cagr_gesamt"])),
            hrow("Kursrendite (ohne Dividenden)", lambda h: pct(h.get("kursrendite"))),
            hrow("CAGR Kurs", lambda h: pct(h.get("cagr_kurs"))),
            hrow("Volatilität p.a.", lambda h: pct(h["vol"])),
            hrow("Max. Drawdown", lambda h: pct(h["mdd"]["mdd"])),
            hrow("Bestes Jahr", lambda h: f"{h['bestes_jahr'][0]}: {pct(h['bestes_jahr'][1])}" if h.get("bestes_jahr") else "n/v"),
            hrow("Schlechtestes Jahr", lambda h: f"{h['schlechtestes_jahr'][0]}: {pct(h['schlechtestes_jahr'][1])}" if h.get("schlechtestes_jahr") else "n/v"),
            hrow("Positive / negative Jahre", lambda h: f"{h.get('jahre_positiv', 'n/v')} / {h.get('jahre_negativ', 'n/v')}"),
            hrow("Positive / negative Monate", lambda h: f"{h['monate_positiv']} / {h['monate_negativ']}")]
    e.append(_tbl(rows, [62 * mm, 55 * mm, 55 * mm]))
    e.append(Image(chart_drawdown(d), width=172 * mm, height=50 * mm))
    # --- Fundamentaldaten
    e.append(Paragraph("3. Fundamentalanalyse", S["h1"]))
    fb = d.get("fund")
    if fb is not None and not fb.table.empty:
        t = fb.table.copy().tail(8)
        t.index = [x.strftime("%Y") for x in t.index]
        cols = [c for c in ["Umsatz", "EBIT", "EBITDA", "Nettogewinn", "EPS", "FCF", "Schulden", "Eigenkapital"] if c in t]
        big = lambda v: f"{v/1e9:,.2f} Mrd".replace(",", "'") if abs(v) >= 1e8 else f"{v:,.2f}".replace(",", "'")
        e.append(_tbl(_df_rows(t[cols].T.rename_axis("Kennzahl ("+(fb.financial_ccy or "")+")"), {c: big for c in t.index}), None))
        rt = fb.ratios.tail(8).copy()
        rt.index = [x.strftime("%Y") for x in rt.index]
        pc = lambda v: f"{v*100:.1f} %"
        rcols = [c for c in ["Umsatzwachstum", "Bruttomarge", "EBIT-Marge", "Nettomarge", "FCF-Marge", "ROE", "ROA", "ROIC", "Nettoschulden/EBITDA"] if c in rt]
        e.append(Spacer(1, 4))
        e.append(_tbl(_df_rows(rt[rcols].T.rename_axis("Quote"), {c: pc for c in rt.index}), None))
        info = fb.info
        mult = [["KGV", info.get("trailingPE")], ["Forward-KGV", info.get("forwardPE")], ["PEG", info.get("trailingPegRatio")],
                ["KBV", info.get("priceToBook")], ["EV/EBITDA", info.get("enterpriseToEbitda")],
                ["Dividendenrendite (%)", info.get("dividendYield")]]
        e.append(Paragraph("Aktuelle Bewertungskennzahlen (Quelle: Yahoo Finance, Stand Abruf): " + ", ".join(
            f"{k}: {v:.2f}" if isinstance(v, (int, float)) else f"{k}: n/v" for k, v in mult), S["p"]))
        for n in fb.notes:
            e.append(Paragraph("⚠ " + n.replace("&", "&amp;"), S["warn"]))
    elif d["inst"].is_fund:
        e.append(Paragraph("Fonds/ETF: keine Unternehmenskennzahlen. Siehe ETF-Abschnitt.", S["p"]))
        mt = d.get("etf_meta")
        if mt is not None:
            e.append(_tbl(_df_rows(mt[["Merkmal", "Wert", "Herkunft"]], index=False), [50 * mm, 60 * mm, 60 * mm]))
        fd = d.get("funds")
        if fd and fd.get("top_holdings"):
            th = pd.DataFrame(fd["top_holdings"])
            th["weight"] = th["weight"].apply(lambda v: f"{v*100:.2f} %")
            e.append(Spacer(1, 3))
            e.append(_tbl(_df_rows(th.rename(columns={"symbol": "Symbol", "name": "Name", "weight": "Gewicht"}), index=False), [30 * mm, 100 * mm, 30 * mm]))
    else:
        e.append(Paragraph("Für diese Anlageklasse stehen keine Unternehmenskennzahlen zur Verfügung.", S["p"]))
    # --- Bewertung
    e.append(Paragraph("4. Bewertungsmodelle", S["h1"]))
    x = d.get("dcf")
    if x:
        i, m, r = x["inputs"], x["meta"], x["result"]
        nf = lambda v: f"{v:,.0f}".replace(",", "'")
        e.append(Paragraph(f"<b>DCF (Standardannahmen aus Daten – im Terminal frei änderbar):</b> Umsatz Basis {nf(i.revenue0)}, Wachstum Jahr 1 {pct(i.growth_start)}, "
                           f"Ende {pct(i.growth_end)}, FCF-Marge {pct(i.fcf_margin0)} → {pct(i.target_margin)}, WACC {pct(i.wacc)} "
                           f"(Beta {m['beta']:.2f}, Rf {pct(m['rf'])}, ERP {pct(m['erp'])}), ewiges Wachstum {pct(i.terminal_growth)}, Nettoschulden {nf(i.net_debt)}.", S["p"]))
        e.append(Paragraph(f"<b>Ergebnis:</b> Unternehmenswert {nf(r['ev'])}; Wert je Aktie {x['per_share_trading']:.2f} {d['inst'].currency} vs. Kurs {x['price']:.2f}; "
                           f"Terminal-Value-Anteil {pct(r['tv_share'], 0)}.", S["p"]))
        rv = x["reverse"]
        if rv.get("ok"):
            e.append(Paragraph(f"<b>Reverse DCF:</b> der Kurs impliziert ein Umsatzwachstum von {pct(rv['implied_growth'])} p.a. (Jahr 1, linear abnehmend).", S["p"]))
        else:
            e.append(Paragraph(f"Reverse DCF: {rv.get('reason')}", S["p"]))
        tn = x["tornado"].copy()
        e.append(_tbl(_df_rows(tn[["Annahme", "Wert bei Abzug", "Wert bei Zuschlag", "Spannweite %"]], {"Spannweite %": lambda v: f"{v*100:.0f} %"}, index=False), [70 * mm, 35 * mm, 35 * mm, 30 * mm]))
    else:
        e.append(Paragraph("DCF nicht berechnet (kein Unternehmenswert-Modell für diese Anlageklasse oder Daten fehlen).", S["p"]))
    # --- Monte Carlo
    e.append(Paragraph("5. Monte-Carlo-Simulation", S["h1"]))
    if d.get("mc") is not None:
        res = d["mc"]
        a = res.assumptions
        e.append(Paragraph("<b>Modellannahmen (Simulation, keine Prognose):</b> " + "; ".join(
            f"{k}: {(f'{v:.2%}' if isinstance(v, float) and abs(v) < 5 else v)}" for k, v in a.items() if v not in (None, "")), S["small"]))
        f = chart_fan(d)
        e.append(Image(f, width=172 * mm, height=68 * mm))
        e.append(Image(chart_hist(d), width=172 * mm, height=53 * mm))
        pt = d["mc_pct"].reset_index()
        pt["Wert"] = pt["Wert"].apply(lambda v: chf(v, 0, d["base"].currency))
        pr = d["mc_prob"]
        sm = d["mc_summary"]
        e.append(_tbl(_df_rows(pt, index=False), [40 * mm, 50 * mm]))
        e.append(Spacer(1, 3))
        rows = [["Kennzahl", "Wert"], ["Wahrscheinlichkeit Verlust", pct(pr["Verlust"])], ["Wahrscheinlichkeit Gewinn", pct(pr["Gewinn"])],
                ["Wahrscheinlichkeit Verdoppelung", pct(pr["Verdoppelung"])], ["Wahrscheinlichkeit Verdreifachung", pct(pr["Verdreifachung"])],
                ["Wahrscheinlichkeit Vervierfachung", pct(pr["Vervierfachung"])],
                ["Erwarteter Endwert (Mittel)", chf(sm["Erwarteter Endwert (Mittel)"] * d["amount"], 0, d["base"].currency)],
                ["CAGR (Median)", pct(sm["CAGR (Median)"])], ["Max. Drawdown (Median Pfad)", pct(sm["Max. Drawdown (Median)"])],
                ["Volatilität p.a.", pct(sm["Volatilität p.a. (Ø Pfade)"])], ["Sharpe Ratio", f"{sm['Sharpe Ratio']:.2f}"], ["Sortino Ratio", f"{sm['Sortino Ratio']:.2f}"]]
        e.append(_tbl(rows, [80 * mm, 50 * mm]))
    else:
        e.append(Paragraph(f"Nicht verfügbar: {d.get('mc_error') or 'zu wenig Daten'}", S["warn"]))
    # --- Renditeszenarien
    e.append(Paragraph("6. Renditeszenarien (Einmalanlage)", S["h1"]))
    if d.get("lump") is not None and len(d["lump"]):
        from .analytics import scenarios as SC
        piv = SC.pivot_for_amount(d["lump"], d["amount"] if d["amount"] in d["lump"]["Betrag"].values else d["lump"]["Betrag"].iloc[0])
        piv = piv.rename_axis("Horizont (J)")
        e.append(Paragraph(f"Endwert bei {chf(d['amount'], 0, d['base'].currency)} Einmalanlage (Perzentile der Simulation; nominal, vor Steuern):", S["p"]))
        e.append(_tbl(_df_rows(piv, {c: (lambda v: f"{v:,.0f}".replace(",", "'")) for c in piv.columns}), None))
    # --- Risiko
    e.append(Paragraph("7. Risikoanalyse", S["h1"]))
    rt = d["ratios"]
    rows = [["Kennzahl", "Wert"]] + [[k, f"{v:.3f}" if not k.endswith(("p.a.", "CAGR", "Drawdown")) else pct(v)] for k, v in rt.items()]
    e.append(_tbl(rows, [80 * mm, 40 * mm]))
    e.append(Spacer(1, 3))
    vt = d["var"][d["var"]["Konfidenz"].isin([0.95, 0.99])].copy()
    vt["Konfidenz"] = vt["Konfidenz"].apply(lambda v: f"{v:.0%}")
    e.append(_tbl(_df_rows(vt[["Haltedauer (Handelstage)", "Konfidenz", "VaR historisch", "CVaR historisch", "VaR Normal (√h)", "VaR Cornish-Fisher (√h)"]],
                           {c: (lambda v: f"{v*100:.1f} %") for c in ["VaR historisch", "CVaR historisch", "VaR Normal (√h)", "VaR Cornish-Fisher (√h)"]}, index=False), None))
    b = d["beta"]
    if b.get("ok"):
        e.append(Paragraph(f"Beta vs. {d['bench'][1]}: {b['beta']:.2f} (SE {b['beta_se']:.2f}), Alpha p.a. {pct(b['alpha_ann'])}, R² {b['r2']:.2f}, Korrelation {b['corr']:.2f}, Tracking Error {pct(b['tracking_error'])}.", S["p"]))
    cr = d["crises"].copy()
    for c in ["Wertpapier (gemessen)", "Max. Drawdown im Fenster", "Benchmark", "Beta-Schätzung"]:
        cr[c] = cr[c].apply(lambda v: "n/v" if pd.isna(v) else f"{v*100:.1f} %")
    e.append(Spacer(1, 3))
    e.append(_tbl(_df_rows(cr[["Krise", "Beginn", "Ende", "Wertpapier (gemessen)", "Benchmark", "Beta-Schätzung", "Quelle"]], index=False), None))
    hy = d["hypo"].copy()
    hy["Geschätzte Rendite"] = hy["Geschätzte Rendite"].apply(lambda v: f"{v*100:.1f} %")
    hy["Betrag"] = hy["Betrag"].apply(lambda v: chf(v, 0, d["base"].currency))
    e.append(Spacer(1, 3))
    e.append(_tbl(_df_rows(hy[["Szenario", "Geschätzte Rendite", "Betrag"]], index=False), [80 * mm, 40 * mm, 40 * mm]))
    # --- Schluss
    e.append(Paragraph("8. Schlussfolgerung", S["h1"]))
    for line in d["conclusion"]:
        e.append(Paragraph("• " + line.replace("&", "&amp;"), S["p"]))
    e.append(Spacer(1, 6))
    e.append(Paragraph(DISCLAIMER, S["small"]))

    def footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 6.5)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawString(16 * mm, 8 * mm, f"{inst.symbol} · Analyse vom {d['created']:%d.%m.%Y} · Keine Anlageberatung")
        canvas.drawRightString(A4[0] - 16 * mm, 8 * mm, f"Seite {doc_.page}")
        canvas.restoreState()
    doc.build(e, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


# ----------------------------------------------------------------------------- Excel / CSV
def _frames(d: dict) -> dict[str, pd.DataFrame]:
    inst = d["inst"]
    fr: dict[str, pd.DataFrame] = {}
    fr["Wertpapier"] = pd.DataFrame({"Feld": ["Name", "Symbol", "ISIN", "Börse", "Land", "Handelswährung", "Berichtswährung", "Typ", "Erstellt (UTC)"],
                                     "Wert": [inst.name, inst.symbol, inst.isin or "n/v", inst.exchange, inst.country, inst.currency, d["report_ccy"], inst.type_de,
                                              f"{d['created']:%Y-%m-%d %H:%M}"]})
    fr["Datenquellen"] = pd.DataFrame(d["sources"])
    fr["Hinweise"] = pd.DataFrame({"Hinweis": d["warnings"]})
    q = d["quality"]
    fr["Datenqualität"] = pd.DataFrame({"Feld": ["Status", "Beobachtungen", "Beginn", "Ende", "Jahre", "Dividenden", "Splits", "Abdeckung"],
                                        "Wert": [q["status"], q["n"], q["first"], q["last"], round(q["years"], 2), q["n_dividends"], q["n_splits"], f"{q['coverage']:.0%}"]})
    rows = []
    for name, h in [("Originalwährung", d["hist_local"]), (d["base"].currency, d["hist_rep"])]:
        rows.append({"Basis": name, "Start": h["start"], "Ende": h["end"], "Jahre": h["jahre"], "Gesamtrendite": h["gesamtrendite"], "CAGR": h["cagr_gesamt"],
                     "Kursrendite": h.get("kursrendite"), "CAGR Kurs": h.get("cagr_kurs"), "Volatilität": h["vol"], "Max Drawdown": h["mdd"]["mdd"],
                     "Positive Monate": h["monate_positiv"], "Negative Monate": h["monate_negativ"]})
    fr["Historie_Kennzahlen"] = pd.DataFrame(rows)
    fr["Jahresrenditen"] = d["hist_rep"]["jahre_tab"].reset_index()
    fr["Kursreihe"] = pd.DataFrame({"Gesamtrendite-Index (Orig.)": d["ser_local"].total, "Kurs (Orig.)": d["ser_local"].price}).reset_index().rename(columns={"index": "Datum"})
    fb = d.get("fund")
    if fb is not None and not fb.table.empty:
        fr["Fundamentaldaten"] = fb.table.reset_index().rename(columns={"index": "Geschäftsjahr"})
        fr["Kennzahlen_Quoten"] = fb.ratios.reset_index().rename(columns={"index": "Geschäftsjahr"})
        if not fb.diffs.empty:
            fr["Quellenabweichungen"] = fb.diffs
    if d.get("etf_meta") is not None:
        fr["ETF_Merkmale"] = d["etf_meta"]
    if d.get("funds") and d["funds"].get("top_holdings"):
        fr["ETF_Holdings"] = pd.DataFrame(d["funds"]["top_holdings"])
    x = d.get("dcf")
    if x:
        i = x["inputs"]
        fr["DCF_Annahmen"] = pd.DataFrame({"Annahme": ["Umsatz Basis", "FCF-Marge heute", "Ziel-FCF-Marge", "Wachstum Jahr 1", "Wachstum Ende", "Jahre", "Ewiges Wachstum",
                                                       "WACC", "Nettoschulden", "Aktien", "Beta", "Risikofreier Zins", "ERP"],
                                           "Wert": [i.revenue0, i.fcf_margin0, i.target_margin, i.growth_start, i.growth_end, i.years, i.terminal_growth, i.wacc, i.net_debt,
                                                    i.shares, x["meta"]["beta"], x["meta"]["rf"], x["meta"]["erp"]]})
        fr["DCF_Prognose"] = x["result"]["table"]
        fr["DCF_Tornado"] = x["tornado"]
    if d.get("mc") is not None:
        res = d["mc"]
        fr["MC_Annahmen"] = pd.DataFrame({"Annahme": list(res.assumptions.keys()), "Wert": [str(v) for v in res.assumptions.values()]})
        fr["MC_Perzentile"] = d["mc_pct"].reset_index()
        fr["MC_Szenarien"] = d["mc_scen"]
        fr["MC_Statistik"] = pd.DataFrame({"Kennzahl": list(d["mc_summary"].keys()) + list(d["mc_prob"].keys()),
                                           "Wert": list(d["mc_summary"].values()) + list(d["mc_prob"].values())})
        fr["MC_Band"] = (mc.band(res) * d["amount"]).reset_index().rename(columns={"index": "Jahre"})
    if d.get("lump") is not None and len(d["lump"]):
        fr["Renditeszenarien"] = d["lump"]
    fr["Risiko_Kennzahlen"] = pd.DataFrame({"Kennzahl": list(d["ratios"].keys()), "Wert": list(d["ratios"].values())})
    fr["Risiko_VaR"] = d["var"]
    fr["Risiko_Krisen"] = d["crises"]
    fr["Risiko_Hypothetisch"] = d["hypo"]
    fr["Risiko_Drawdowns"] = d["dd_episodes"]
    fr["Schlussfolgerung"] = pd.DataFrame({"Aussage": d["conclusion"]})
    return fr


def build_excel(d: dict) -> bytes:
    fr = _frames(d)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="xlsxwriter", datetime_format="yyyy-mm-dd") as xw:
        wb = xw.book
        hdr = wb.add_format({"bold": True, "bg_color": "#222222", "font_color": "#F2B134", "border": 1})
        for name, df in fr.items():
            df = df.copy()
            for c in df.columns:
                if pd.api.types.is_datetime64_any_dtype(df[c]):
                    df[c] = pd.to_datetime(df[c]).dt.tz_localize(None) if getattr(df[c].dt, "tz", None) is not None else df[c]
            df.to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            for j, c in enumerate(df.columns):
                ws.write(0, j, str(c), hdr)
                col = df.iloc[:, j]
                ql = col.astype(str).str.len().quantile(0.9) if len(df) else 8
                width = min(max(len(str(c)), int(ql) if pd.notna(ql) else 8) + 2, 60)
                ws.set_column(j, j, width)
            ws.freeze_panes(1, 0)
        # natives Excel-Diagramm: Monte-Carlo-Band
        if "MC_Band" in fr:
            ws = xw.sheets["MC_Band"]
            n = len(fr["MC_Band"])
            ch = wb.add_chart({"type": "line"})
            for j, col in enumerate(fr["MC_Band"].columns[1:], start=1):
                ch.add_series({"name": ["MC_Band", 0, j], "categories": ["MC_Band", 1, 0, n, 0], "values": ["MC_Band", 1, j, n, j]})
            ch.set_title({"name": "Monte-Carlo: Perzentilbänder des Vermögens"})
            ch.set_y_axis({"log_base": 10})
            ws.insert_chart(2, len(fr["MC_Band"].columns) + 1, ch, {"x_scale": 1.6, "y_scale": 1.4})
    return buf.getvalue()


def build_csv_zip(d: dict) -> bytes:
    fr = _frames(d)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, df in fr.items():
            z.writestr(f"{name}.csv", df.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"))
        z.writestr("README.txt", ("Export Investment Analytics Terminal\nTrennzeichen ';' Dezimalkomma, UTF-8.\n" + DISCLAIMER).encode("utf-8"))
    return buf.getvalue()
