"""ETF-Analyse: Metadaten (mit Herkunft je Feld), Holdings, Konzentration, Tracking Difference, CSV-/Factsheet-Import.
Währungen werden strikt getrennt: Handelswährung, Fondswährung, Basiswährung, Anlagewährungen, Absicherung."""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

from .. import db, identifiers as ids, markets
from . import returns as R

AUTO, DERIVED, MANUAL, MISSING = "automatisch (Quelle)", "abgeleitet (Heuristik)", "manuell/Import", "nicht verfügbar"

REF_INDICES = {  # Referenzindizes bei Yahoo (Näherungen; MSCI-Indizes sind nicht frei verfügbar)
    "S&P 500 Total Return (^SP500TR)": "^SP500TR", "S&P 500 Kursindex (^GSPC)": "^GSPC", "Nasdaq-100 (^NDX)": "^NDX",
    "SMI (^SSMI)": "^SSMI", "Euro Stoxx 50 (^STOXX50E)": "^STOXX50E", "DAX (^GDAXI)": "^GDAXI", "Nikkei 225 (^N225)": "^N225",
    "iShares MSCI World (URTH) – Proxy": "URTH", "iShares MSCI EM (EEM) – Proxy": "EEM", "Vanguard FTSE All-World (VT) – Proxy": "VT",
}


def detect_from_name(name: str, isin: str = "") -> dict:
    """Leitet Eigenschaften aus Fondsname/ISIN ab. Alles als 'abgeleitet' markiert, nie als gesichert."""
    n = (name or "").lower()
    out: dict[str, tuple] = {}
    if re.search(r"\b(acc|accumulating|thes|capitalisation|cap)\b", n):
        out["Ertragsverwendung"] = ("thesaurierend", DERIVED, "Name enthält 'Acc/Accumulating'")
    elif re.search(r"\b(dist|distributing|dis|ausschüttend|income)\b", n):
        out["Ertragsverwendung"] = ("ausschüttend", DERIVED, "Name enthält 'Dist/Distributing'")
    hm = re.search(r"\b(chf|eur|usd|gbp)\s*(hedged|hdg|h)\b|\bhedged\b|\b(chf|eur|gbp|usd)h\b", n)
    if hm:
        out["Währungsabsicherung"] = ("abgesichert (laut Name)" + (f": {hm.group(1).upper()}" if hm.group(1) else ""), DERIVED, "Name enthält 'Hedged'")
    if "ucits" in n:
        out["Regulierung"] = ("UCITS", DERIVED, "Name enthält 'UCITS'")
    if isin and len(isin) >= 2:
        cc = isin[:2].upper()
        out["Fondsdomizil"] = (markets.ISIN_COUNTRY.get(cc, cc), DERIVED, f"ISIN-Präfix {cc} (Emittentenland, meist = Domizil)")
    if re.search(r"swap|synthetic|synthet", n):
        out["Replikation"] = ("synthetisch (swap-basiert)", DERIVED, "Name deutet auf Swap hin")
    return out


def build_metadata(info: dict, funds: dict | None, inst, user: dict | None) -> pd.DataFrame:
    """Tabelle: Feld, Wert, Status (Herkunft), Hinweis – manuelle Eingaben überschreiben automatische."""
    rows = []
    def add(field, val, status, note=""):
        rows.append({"Merkmal": field, "Wert": val if val not in (None, "") else "—",
                     "Herkunft": status if val not in (None, "") else MISSING, "Hinweis": note})
    fo = (funds or {}).get("fund_operations", {}) or {}
    er = None
    for key in ("netExpenseRatio", "annualReportExpenseRatio"):
        if info.get(key) is not None:
            er = info[key]
            src = key
            break
    # Yahoo liefert 'netExpenseRatio' als Prozentzahl (z. B. 0.0945 = 0.0945 %)
    add("TER (laufende Kosten)", f"{er:.4f} %" if er is not None else None, AUTO, f"Yahoo-Feld {src}" if er is not None else "")
    add("Fondsvolumen (AuM)", info.get("totalAssets"), AUTO, "Yahoo totalAssets, in Fondswährung/USD je Anbieter")
    add("Fondsfamilie/Anbieter", info.get("fundFamily"), AUTO)
    add("Kategorie", info.get("category"), AUTO)
    add("Rechtsform", info.get("legalType"), AUTO)
    inc = info.get("fundInceptionDate")
    inc_s = str(pd.to_datetime(inc, unit="s").date()) if inc else None
    add("Auflagedatum", inc_s or (inst.first_trade or None), AUTO if inc_s else DERIVED,
        "Yahoo fundInceptionDate" if inc_s else "Ersatz: erster Handelstag der Notierung (nicht zwingend Auflage)")
    add("Handelswährung (Notierung)", inst.currency, AUTO, f"Börse: {inst.exchange}")
    add("Ausschüttungsrendite (TTM)", info.get("yield") if info.get("yield") is not None else info.get("trailingAnnualDividendYield"), AUTO)
    det = detect_from_name(inst.name, inst.isin)
    for k in ["Ertragsverwendung", "Fondsdomizil", "Replikation", "Währungsabsicherung", "Regulierung"]:
        if k in det:
            v, st, note = det[k]
            add(k, v, st, note)
        else:
            add(k, None, MISSING, "Weder Yahoo noch Fondsname liefern die Angabe – Factsheet-Import oder manuelle Eingabe")
    for k in ["Fondswährung", "Basiswährung (Index)", "Währung der Anlagen", "Benchmark/Index", "Replikation (manuell)"]:
        add(k, None, MISSING, "Nicht frei verfügbar – manuell/Factsheet")
    df = pd.DataFrame(rows)
    for k, v in (user or {}).items():
        if v in (None, ""):
            continue
        if (df["Merkmal"] == k).any():
            df.loc[df["Merkmal"] == k, ["Wert", "Herkunft", "Hinweis"]] = [v, MANUAL, "Vom Nutzer erfasst"]
        else:
            df.loc[len(df)] = {"Merkmal": k, "Wert": v, "Herkunft": MANUAL, "Hinweis": "Vom Nutzer erfasst"}
    return df


def concentration(weights: pd.Series) -> dict:
    w = weights.dropna()
    w = w[w > 0]
    if w.empty:
        return {}
    wn = w / w.sum()
    return {"Top-1": float(w.nlargest(1).sum()), "Top-5": float(w.nlargest(5).sum()), "Top-10": float(w.nlargest(10).sum()),
            "Summe erfasster Positionen": float(w.sum()), "HHI (erfasste Positionen)": float((wn ** 2).sum()),
            "Effektive Anzahl (1/HHI, erfasste Pos.)": float(1 / (wn ** 2).sum()), "Anzahl erfasst": int(len(w))}


def parse_holdings_csv(raw: bytes) -> tuple[pd.DataFrame, list[str]]:
    """Liest Holdings-CSV (Trennzeichen automatisch). Erkennt Spalten Name/Ticker/Gewicht/Land/Branche/Währung flexibel."""
    notes: list[str] = []
    txt = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            txt = raw.decode(enc)
            break
        except Exception:
            continue
    if txt is None:
        raise ValueError("Datei konnte nicht gelesen werden")
    sep = max([";", ",", "\t", "|"], key=lambda s: txt[:2000].count(s))
    # Kopfzeile finden (Factsheets haben oft Vorspann)
    lines = txt.splitlines()
    hdr = 0
    for i, ln in enumerate(lines[:40]):
        low = ln.lower()
        if any(k in low for k in ("weight", "gewicht", "% of", "anteil", "holding")) and ln.count(sep) >= 1:
            hdr = i
            break
    df = pd.read_csv(io.StringIO("\n".join(lines[hdr:])), sep=sep, engine="python", on_bad_lines="skip")
    cols = {c: c.strip().lower() for c in df.columns}
    def find(*keys):
        for c, l in cols.items():
            if any(k in l for k in keys):
                return c
        return None
    c_w = find("weight", "gewicht", "% of net", "% of", "anteil", "holding percent", "prozent", "%")
    c_n = find("name", "bezeichnung", "security", "holding", "emittent", "issuer")
    c_t = find("ticker", "symbol")
    c_c = find("country", "land", "location", "domizil")
    c_s = find("sector", "sektor", "branche", "industry")
    c_cur = find("currency", "währung", "waehrung", "ccy")
    if c_w is None:
        raise ValueError("Keine Gewichtungsspalte erkannt (erwartet z. B. 'Weight', 'Gewicht', '% of Net Assets')")
    out = pd.DataFrame({"Name": df[c_n] if c_n else df.iloc[:, 0], "Gewicht": pd.to_numeric(
        df[c_w].astype(str).str.replace("%", "").str.replace(",", ".").str.strip(), errors="coerce")})
    if c_t:
        out["Ticker"] = df[c_t]
    if c_c:
        out["Land"] = df[c_c]
    if c_s:
        out["Branche"] = df[c_s]
    if c_cur:
        out["Währung"] = df[c_cur]
    out = out.dropna(subset=["Gewicht"])
    tot = out["Gewicht"].sum()
    if tot > 1.5:  # Prozentangaben -> Anteile
        out["Gewicht"] = out["Gewicht"] / 100
        notes.append(f"Gewichte als Prozent interpretiert (Summe {tot:.1f} %).")
    notes.append(f"{len(out)} Positionen importiert; Summe der Gewichte {out['Gewicht'].sum():.1%} (Rest = nicht erfasst).")
    return out.reset_index(drop=True), notes


def exposure_from_holdings(h: pd.DataFrame, col: str) -> pd.Series:
    if col not in h:
        return pd.Series(dtype=float)
    s = h.groupby(col)["Gewicht"].sum().sort_values(ascending=False)
    rest = 1 - s.sum()
    if rest > 0.005:
        s["Nicht erfasst"] = rest
    return s


def parse_factsheet_text(text: str) -> dict:
    """Heuristische Extraktion aus Factsheet-Text (PDF-Textlayer). Jedes Ergebnis mit Fundstelle -> Nutzer prüft."""
    res: dict[str, tuple[str, str]] = {}
    pats = {
        "TER (laufende Kosten)": r"(?:TER|total expense ratio|laufende kosten|ongoing charges?)\D{0,25}(\d+[.,]\d+)\s*%",
        "Fondsdomizil": r"(?:domicile|fondsdomizil|domizil)\s*[:\-]?\s*([A-Za-zäöüÄÖÜ ]{3,25})",
        "Replikation": r"(physical|physisch|synthetic|synthetisch|swap|sampling|full replication|vollständig)",
        "Ertragsverwendung": r"(accumulating|thesaurierend|distributing|ausschüttend|income treatment[:\s]+\w+)",
        "Fondswährung": r"(?:fund currency|fondswährung|base currency|basiswährung)\s*[:\-]?\s*([A-Z]{3})",
        "Benchmark/Index": r"(?:benchmark|index|referenzindex)\s*[:\-]\s*([^\n]{5,70})",
        "Auflagedatum": r"(?:launch date|inception date|auflagedatum|auflegung)\s*[:\-]?\s*([0-9]{1,2}[./ -][0-9A-Za-z]{1,9}[./ -][0-9]{2,4})",
        "Währungsabsicherung": r"(currency hedged|hedged|abgesichert|unhedged|ungesichert)",
    }
    for k, pat in pats.items():
        m = re.search(pat, text, flags=re.I)
        if m:
            val = m.group(1).strip()
            if k == "TER (laufende Kosten)":
                val = val.replace(",", ".") + " %"
            ctx = text[max(0, m.start() - 20): m.end() + 20].replace("\n", " ")
            res[k] = (val, ctx)
    return res


def tracking(etf: pd.Series, ref: pd.Series) -> dict:
    """Tracking Difference (Differenz der annualisierten Gesamtrendite) und Tracking Error über gemeinsamen Zeitraum.
    Beide Reihen müssen in derselben Währung vorliegen."""
    df = pd.concat([etf, ref], axis=1, join="inner").dropna()
    if len(df) < 60:
        return {"ok": False, "reason": "Zu wenig gemeinsame Beobachtungen"}
    df = df / df.iloc[0]
    c1, c2 = R.cagr(df.iloc[:, 0]), R.cagr(df.iloc[:, 1])
    r = df.pct_change().dropna()
    te = (r.iloc[:, 0] - r.iloc[:, 1]).std(ddof=1) * np.sqrt(252)
    yearly = (df.resample("YE").last().pct_change().dropna())
    td_y = (yearly.iloc[:, 0] - yearly.iloc[:, 1]) if len(yearly) else pd.Series(dtype=float)
    return {"ok": True, "start": df.index[0], "end": df.index[-1], "years": R.years_between(df.iloc[:, 0]), "cagr_etf": c1, "cagr_ref": c2,
            "tracking_difference": c1 - c2, "tracking_error": float(te), "corr": float(r.iloc[:, 0].corr(r.iloc[:, 1])),
            "yearly_td": td_y}
