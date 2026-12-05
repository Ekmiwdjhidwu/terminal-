"""Globale Instrumenten-Suche: Ticker, ISIN, CUSIP, WKN, FIGI, Name. Keine geratenen Zuordnungen:
jeder Treffer wird gegen reale Kursdaten verifiziert; unsichere Zuordnungen werden markiert."""
from __future__ import annotations

import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from . import config, db, identifiers as ids, markets
from .http import SourceError
from .models import ASSET_CLASS_MAP, Instrument
from .sources import openfigi, sec, yahoo

QT_MAP = {"EQUITY": "EQUITY", "ETF": "ETF", "MUTUALFUND": "MUTUALFUND", "INDEX": "INDEX", "CRYPTOCURRENCY": "CRYPTOCURRENCY",
          "CURRENCY": "CURRENCY", "FUTURE": "FUTURE", "MONEYMARKET": "MUTUALFUND", "OPTION": "OPTION"}


@dataclass
class Candidate:
    inst: Instrument
    score: float
    reason: str
    warnings: list[str] = field(default_factory=list)


@dataclass
class ResolveResult:
    query: str
    kind: str
    candidates: list[Candidate]
    notes: list[str] = field(default_factory=list)
    bond: dict | None = None

    @property
    def unique(self) -> Candidate | None:
        """Eindeutiger Treffer: genau ein Kandidat oder ein klar führender exakter Symbol-/ISIN-Treffer."""
        if not self.candidates:
            return None
        if len(self.candidates) == 1:
            return self.candidates[0]
        top, second = self.candidates[0], self.candidates[1]
        if top.score >= 100 and second.score < 90:
            return top
        return None

    @property
    def best_guess(self) -> Candidate | None:
        """Höchstbewerteter Treffer, wenn er einen exakten Symbol-/Basis-Match hat (mit Mehrdeutigkeits-Hinweis anzeigen)."""
        return self.candidates[0] if self.candidates and self.candidates[0].score >= 85 else None


def _inst_from_meta(symbol: str, m: dict, isin: str = "") -> Instrument:
    cur, _ = yahoo.normalize_currency(m.get("currency"))
    raw = m.get("currency") or ""
    exch, country = markets.exchange_country(symbol, m.get("exchangeName"), m.get("fullExchangeName"))
    if markets.suffix_of(symbol) == "" and m.get("fullExchangeName") and m.get("exchangeName") not in markets.EXCH_NO_SUFFIX:
        exch = m.get("fullExchangeName")
    elif m.get("fullExchangeName") and not markets.suffix_of(symbol):
        exch = m.get("fullExchangeName")
    itype = QT_MAP.get((m.get("instrumentType") or "EQUITY").upper(), (m.get("instrumentType") or "EQUITY").upper())
    ft = ""
    if m.get("firstTradeDate"):
        try:
            import pandas as pd
            ft = str(pd.to_datetime(m["firstTradeDate"], unit="s").date())
        except Exception:
            pass
    note = f"Notierung in {raw} (Subeinheit von {cur})" if raw != cur and raw else ""
    if not country and isin:
        country = markets.ISIN_COUNTRY.get(isin[:2], "")
    return Instrument(symbol=symbol, name=m.get("longName") or m.get("shortName") or symbol, exchange=exch, country=country,
                      currency=cur, isin=isin, type=itype, first_trade=ft, note=note)


def describe(symbol: str, isin: str = "") -> Instrument:
    """Metadaten eines Symbols direkt aus Kursdaten-Abruf (Existenzprüfung!). Wirft SourceError, wenn nicht abrufbar."""
    def fetch():
        return yahoo.quote_meta(symbol)
    m, _ = db.cached_call(f"yahoo:meta:{symbol}", config.SETTINGS["ttl_hours"]["search"], fetch, "json", "Yahoo Finance")
    inst = _inst_from_meta(symbol, m, isin)
    if not inst.isin:
        inst.isin = lookup_isin(symbol)
    return inst


def lookup_isin(symbol: str) -> str:
    """ISIN über yfinance (nutzt externen Dienst; kann scheitern -> leer, wird als 'nicht verfügbar' angezeigt)."""
    key = f"isin:{symbol}"
    hit = db.cache_get(key, None)
    if hit:
        return hit[0].get("isin", "")
    try:
        import yfinance as yf
        v = yf.Ticker(symbol).isin
        v = v if (isinstance(v, str) and ids.is_isin(v)) else ""
    except Exception:
        v = ""
    if v:
        db.cache_put(key, {"isin": v}, "json", "yfinance")
    return v


def _fold(s: str) -> str:
    """Akzente/Umlaute entfernen (Nestlé -> nestle) für robuste Namensvergleiche."""
    return "".join(c for c in unicodedata.normalize("NFKD", s or "") if not unicodedata.combining(c))


def _tokens(s: str) -> set[str]:
    return {t for t in re.sub(r"[^a-z0-9 ]", " ", _fold(s).lower()).split() if len(t) > 2 and t not in {"inc", "corp", "ltd", "the", "sa", "ag", "plc", "nv", "se", "co", "class", "ord", "reg", "shs", "adr"}}


def _name_overlap(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def _probe(symbol: str):
    try:
        m, _ = db.cached_call(f"yahoo:meta:{symbol}", config.SETTINGS["ttl_hours"]["search"], lambda: yahoo.quote_meta(symbol),
                              "json", "Yahoo Finance")
        return symbol, m
    except Exception:
        return symbol, None


def _probe_many(symbols: list[str]) -> dict[str, dict]:
    out = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        for sym, m in ex.map(_probe, symbols):
            if m and m.get("regularMarketPrice") is not None:
                out[sym] = m
    return out


def _score(query: str, inst: Instrument, base: float = 0) -> float:
    q = query.strip().upper()
    sym = inst.symbol.upper()
    base_sym = sym.rsplit(".", 1)[0] if markets.suffix_of(sym) else sym
    s = base
    if sym == q:
        s = max(s, 100)
    elif base_sym == q or base_sym.replace("-", ".") == q.replace("-", "."):
        s = max(s, 85)
    nm = _fold(inst.name).upper()
    q = _fold(q).upper()
    if nm.startswith(q):
        s = max(s, 60)
    elif q in nm:
        s = max(s, 40)
    if inst.type in ("EQUITY", "ETF"):
        s += 2
    if "OTC" in (inst.country or ""):
        s -= 15
    return s


def resolve(query: str, limit: int = 12) -> ResolveResult:
    q = (query or "").strip()
    if not q:
        return ResolveResult(q, "leer", [], ["Bitte Ticker, ISIN, WKN, CUSIP, FIGI oder Namen eingeben."])
    kind = ids.classify(q)
    notes: list[str] = []
    if kind != "isin" and ids.ISIN_RE.match(q.upper().replace(" ", "")) and not q[:2].isdigit():
        return ResolveResult(q, "isin_ungültig", [], [f"'{q}' hat das Format einer ISIN, aber die Prüfziffer ist ungültig – bitte Eingabe prüfen (Tippfehler?)."])
    cands: dict[str, Candidate] = {}
    bond: dict | None = None

    def add(inst: Instrument, score: float, reason: str, warnings: list[str] | None = None):
        cur = cands.get(inst.symbol)
        if cur is None or score > cur.score:
            cands[inst.symbol] = Candidate(inst, score, reason, warnings or [])

    isin_for_search = ""
    if kind == "isin":
        isin_for_search = q.upper().replace(" ", "")
    elif kind == "cusip":
        isin_for_search = ids.isin_from_cusip(q.upper().replace(" ", ""))
        notes.append(f"CUSIP {q.upper()} → abgeleitete US-ISIN {isin_for_search} (Prüfziffer berechnet, Verifikation über Kursdaten).")
    elif kind == "wkn":
        # Offizielle Zuordnung über OpenFIGI (ID_WERTPAPIER); zusätzlich deutsche ISIN-Ableitung
        isin_for_search = ""
    # --------------------------------------------------------------- ISIN / CUSIP
    if isin_for_search:
        try:
            quotes, _ = yahoo.search(isin_for_search, 10)
        except Exception:
            quotes = []
        found = {x["symbol"]: x for x in quotes}
        metas = _probe_many(list(found))
        for sym, m in metas.items():
            inst = _inst_from_meta(sym, m, isin_for_search)
            add(inst, 100 if len(metas) == 1 else 95, f"ISIN {isin_for_search} (Yahoo-Suche)")
        # Weitere Börsenplätze über OpenFIGI
        try:
            figi, _ = openfigi.map_id("ID_ISIN", isin_for_search)
        except SourceError as e:
            figi = []
            notes.append(f"OpenFIGI: {e}")
        stock = [x for x in figi if x.get("marketSector") in ("Equity",) or x.get("securityType") in ("ETP", "Mutual Fund", "Open-End Fund")]
        bond_items = [x for x in figi if x.get("marketSector") in ("Govt", "Corp", "Muni", "Mtge")]
        if bond_items and not stock:
            b = bond_items[0]
            bond = {"isin": isin_for_search, "name": b.get("name"), "description": b.get("securityDescription") or b.get("ticker"),
                    "sector": b.get("marketSector"), "type": b.get("securityType"), **parse_bond_description(b.get("securityDescription") or b.get("ticker") or "")}
            notes.append("Die Kennung wurde als Anleihe identifiziert (OpenFIGI). Kurs/Rendite sind nicht frei verfügbar – Eingaben im Anleihenbereich.")
        seen = set(cands)
        guesses: dict[str, tuple[str, str]] = {}
        for x in stock:
            suf = markets.FIGI_TO_SUFFIX.get(x.get("exchCode"))
            if suf is None or not x.get("ticker"):
                continue
            tk = x["ticker"].replace("/", "-")
            sym = tk + suf
            if sym not in seen:
                guesses[sym] = (x.get("name") or "", x.get("exchCode"))
        if guesses:
            metas = _probe_many(list(guesses)[:30])
            ref_name = next(iter(cands.values())).inst.name if cands else (next(iter(guesses.values()))[0] if guesses else "")
            for sym, m in metas.items():
                inst = _inst_from_meta(sym, m, isin_for_search)
                nm = m.get("longName") or m.get("shortName") or ""
                ov = _name_overlap(nm, guesses[sym][0] or ref_name)
                if ov >= 0.5:
                    add(inst, 90, f"OpenFIGI-Börsenplatz ({guesses[sym][1]}), Name stimmt überein")
                else:
                    add(inst, 20, f"OpenFIGI-Börsenplatz ({guesses[sym][1]})",
                        [f"Name weicht ab (FIGI: '{guesses[sym][0]}', Kursquelle: '{nm}') – Zuordnung unsicher"])
        if not cands and not bond:
            notes.append("ISIN formal gültig, aber bei Yahoo/OpenFIGI wurde kein handelbares Instrument mit Kursdaten gefunden.")
    # --------------------------------------------------------------- FIGI / WKN
    elif kind in ("figi", "wkn"):
        id_type = "ID_BB_GLOBAL" if kind == "figi" else "ID_WERTPAPIER"
        try:
            figi, _ = openfigi.map_id(id_type, q.upper().replace(" ", ""))
        except SourceError as e:
            figi = []
            notes.append(f"OpenFIGI ({id_type}): {e}")
        guesses = {}
        for x in figi:
            suf = markets.FIGI_TO_SUFFIX.get(x.get("exchCode"))
            if suf is None or not x.get("ticker") or x.get("marketSector") != "Equity":
                continue
            guesses[x["ticker"].replace("/", "-") + suf] = (x.get("name") or "", x.get("exchCode"))
        if guesses:
            for sym, m in _probe_many(list(guesses)[:30]).items():
                nm = m.get("longName") or m.get("shortName") or ""
                ov = _name_overlap(nm, guesses[sym][0])
                inst = _inst_from_meta(sym, m)
                if ov >= 0.5:
                    add(inst, 90, f"{kind.upper()} {q.upper()} via OpenFIGI", [])
                else:
                    add(inst, 20, f"{kind.upper()} via OpenFIGI", [f"Name weicht ab (FIGI: '{guesses[sym][0]}', Kursquelle: '{nm}')"])
        if kind == "wkn" and not cands:
            derived = ids.isin_from_wkn_de(q.upper())
            try:
                quotes, _ = yahoo.search(derived, 5)
                for sym, m in _probe_many([x["symbol"] for x in quotes]).items():
                    add(_inst_from_meta(sym, m, derived), 80, f"WKN {q.upper()} → deutsche ISIN {derived}",
                        ["Abgeleitete ISIN (gilt nur für deutsche Emissionen) – bitte Namen prüfen"])
            except Exception:
                pass
        if kind == "wkn" and not cands:
            notes.append("WKN konnte nicht zugeordnet werden; versuche zusätzlich die Eingabe als Ticker.")
    # --------------------------------------------------------------- Ticker / Name (immer zusätzlich für ticker, name, WKN-Fallback)
    if kind in ("ticker", "name") or (kind in ("wkn",) and not cands):
        quotes: list[dict] = []
        try:
            quotes, _ = yahoo.search(q, 15)
        except Exception as e:
            notes.append(f"Yahoo-Suche ohne Treffer ({e})")
        syms = [x["symbol"] for x in quotes if QT_MAP.get(x.get("quoteType", ""), "X") != "X" and x.get("quoteType") != "OPTION"]
        probes: list[str] = []
        if kind != "name":
            up = q.upper().replace(" ", "")
            variants = {up}
            if "." in up and markets.suffix_of(up) == "":
                variants.add(up.replace(".", "-"))
            if "-" in up:
                variants.add(up.replace("-", "."))
            has_suffix = markets.suffix_of(up) != ""
            for v in variants:
                probes.append(v)
            if not has_suffix and not up.startswith("^"):
                for v in variants:
                    for suf in markets.PROBE_SUFFIXES[1:]:
                        probes.append(v + suf)
        all_syms = list(dict.fromkeys(probes + syms))
        metas = _probe_many(all_syms)
        rank = {sym: i for i, sym in enumerate(syms)}
        if kind == "name" and not metas:
            notes.append("Keine Treffer mit abrufbaren Kursen.")
        for sym, m in metas.items():
            inst = _inst_from_meta(sym, m)
            base = 50
            sc = _score(q, inst, base) + max(0.0, 3.0 - 0.3 * rank.get(sym, 10))   # Yahoo-Relevanz als Tie-Breaker
            add(inst, sc, "Ticker-Treffer" if sym in probes else "Namens-/Suchtreffer")
        dropped = [s for s in syms if s not in metas]
        if dropped:
            notes.append(f"{len(dropped)} Suchtreffer ohne abrufbare Kursdaten verworfen: {', '.join(dropped[:6])}")
        if kind == "name":
            try:
                for r in sec.name_search(q, 3):
                    if r["ticker"] not in cands and r["ticker"] in {s for s in cands}:
                        pass
            except Exception:
                pass
    # Scoring finalisieren
    for c in cands.values():
        c.score = max(c.score, _score(q, c.inst, 0)) if c.score < 90 else c.score
        if c.inst.isin and kind == "isin":
            c.score = max(c.score, 90)
    out = sorted(cands.values(), key=lambda c: (-c.score, c.inst.symbol))[:limit]
    # ISIN nachladen NUR für wenige Top-Kandidaten (extern, kann scheitern)
    if len(out) > 1 and out[0].score < 100:
        notes.append("Mehrdeutig: dieselbe Kennung existiert an mehreren Börsen/Instrumenten. Bitte Börse und Währung prüfen und auswählen.")
    return ResolveResult(q, kind, out, notes, bond)


def parse_bond_description(desc: str) -> dict:
    """Parst OpenFIGI-Anleihenbeschreibung wie 'T 4 1/4 11/15/34' -> Kupon & Fälligkeit (unverifiziert)."""
    m = re.match(r"^\s*(?P<issuer>[A-Z0-9&\.\- ]+?)\s+(?P<cpn>\d+(?:\.\d+)?(?:\s+\d+/\d+)?|\d+/\d+)\s+(?P<mat>\d{2}/\d{2}/\d{2,4})\s*$", desc or "")
    if not m:
        return {}
    cpn_txt = m.group("cpn")
    cpn = 0.0
    for part in cpn_txt.split():
        if "/" in part:
            a, b = part.split("/")
            cpn += float(a) / float(b)
        else:
            cpn += float(part)
    mm, dd, yy = m.group("mat").split("/")
    yy = int(yy)
    yy = yy + (2000 if yy < 70 else 1900) if yy < 100 else yy
    return {"coupon_pct": round(cpn, 4), "maturity": f"{yy:04d}-{int(mm):02d}-{int(dd):02d}", "parsed_from": desc,
            "parse_note": "Aus OpenFIGI-Beschreibung geparst – bitte mit dem Emissionsprospekt abgleichen."}
