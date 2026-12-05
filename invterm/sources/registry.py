"""Verzeichnis aller Datenquellen inkl. Limits, Registrierungslinks und Live-Verbindungstest."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from .. import config
from . import keyed, macro, openfigi, sec, stooq, yahoo


@dataclass
class SourceInfo:
    name: str
    category: str
    needs_key: str | None
    limits: str
    used_for: str
    link: str
    test: Callable[[], str] | None
    note: str = ""


def _t_yahoo():
    m = yahoo.quote_meta("AAPL")
    return f"AAPL {m['regularMarketPrice']} {m['currency']}"


def _t_yahoo_search():
    q, _ = yahoo.search("nestle")
    return f"{len(q)} Treffer, z. B. {q[0]['symbol']}"


def _t_sec():
    r = sec.cik_for("AAPL")
    return f"AAPL → CIK {r[0]}"


def _t_figi():
    d, _ = openfigi.map_id("ID_ISIN", "CH0038863350")
    return f"{len(d)} Börsenplätze für Nestlé-ISIN"


def _t_ecb():
    s, _ = macro.ecb_series("CHF", start="2025-01-01")
    return f"EUR/CHF {s.iloc[-1]:.4f} ({s.index[-1].date()})"


def _t_frank():
    d, _ = macro.frankfurter_latest("USD", "CHF")
    return f"USD/CHF {d['rate']} ({d['date']})"


def _t_wb():
    d, _ = macro.inflation_wb("CHF")
    return f"CH-Inflation {d[-1][0]}: {d[-1][1]:.2f} %"


def _t_snb():
    s, _ = macro.snb_saron()
    return f"SARON {s.iloc[-1]:.3f} % ({s.index[-1].date()})"


def _t_tsy():
    js, _ = macro.treasury_curve()
    return f"Kurve vom {js['date']}, 10J {[r for r in js['curve'] if r['Laufzeit (J)']==10][0]['Rendite %']} %"


def _t_fred():
    s, _ = macro.fred_series("DGS10", retries=0)
    return f"DGS10 {s.iloc[-1]} % ({s.index[-1].date()})"


def _t_stooq():
    stooq.history("AAPL")
    return "OK"


SOURCES: list[SourceInfo] = [
    SourceInfo("Yahoo Finance (Chart-API)", "Kurse", None, "inoffiziell, keine feste Quote; bei starker Nutzung Drosselung (HTTP 429)",
               "Kurshistorie, Dividenden, Splits, Währungen, FX-Kurse", "https://finance.yahoo.com", _t_yahoo,
               "Hauptquelle. Inoffizielle Schnittstelle – kann sich ändern."),
    SourceInfo("Yahoo Finance (Suche)", "Suche", None, "wie oben", "Ticker-/Namens-/ISIN-Suche", "https://finance.yahoo.com", _t_yahoo_search),
    SourceInfo("yfinance (Info, Abschlüsse, Fonds, News)", "Fundamentaldaten", None, "wie oben (Python-Bibliothek)",
               "Kennzahlen, Jahresabschlüsse (ca. 4–5 J.), ETF-Holdings, Analystenkonsens", "https://github.com/ranaroussi/yfinance", None,
               "Wird bei jeder Analyse real abgerufen; Status siehe Protokoll."),
    SourceInfo("SEC EDGAR", "Fundamentaldaten", None, "10 Anfragen/s; identifizierender User-Agent Pflicht (config/settings.json)",
               "US-Jahreskennzahlen 10+ Jahre (XBRL), Firmenverzeichnis", "https://www.sec.gov/edgar/sec-api-documentation", _t_sec),
    SourceInfo("OpenFIGI", "Identifikation", None, "ohne Schlüssel 25 Anfragen/Min.; mit Schlüssel mehr",
               "ISIN/CUSIP/FIGI → Börsenplätze, Anleihen", "https://www.openfigi.com/api", _t_figi, "Schlüssel optional (kostenlos)."),
    SourceInfo("EZB Referenzkurse", "Wechselkurse", None, "keine bekannte Begrenzung", "Wechselkurs-Abgleich", "https://data.ecb.europa.eu", _t_ecb),
    SourceInfo("Frankfurter (EZB-Daten)", "Wechselkurse", None, "keine Begrenzung dokumentiert", "Aktueller FX-Abgleich", "https://frankfurter.dev", _t_frank),
    SourceInfo("Weltbank", "Makro", None, "keine Begrenzung dokumentiert", "Inflation (Standardannahme im Rechner)", "https://api.worldbank.org", _t_wb),
    SourceInfo("SNB (data.snb.ch)", "Makro", None, "keine Begrenzung dokumentiert", "SARON, Rendite Eidgenossen", "https://data.snb.ch", _t_snb),
    SourceInfo("US Treasury", "Makro", None, "keine Begrenzung dokumentiert", "US-Zinskurve (risikoloser Zins, Anleihen)",
               "https://home.treasury.gov/resource-center/data-chart-center/interest-rates", _t_tsy),
    SourceInfo("FRED (St. Louis Fed)", "Makro", None, "ohne Schlüssel über CSV; Server teils sehr träge",
               "optional: lange FX-/Zinsreihen", "https://fred.stlouisfed.org", _t_fred, "Optional; Ausfälle werden toleriert."),
    SourceInfo("Stooq", "Kurse", None, "–", "wäre zweite Kursquelle", "https://stooq.com", _t_stooq,
               "Seit 2025 JavaScript-Prüfung am CSV-Endpunkt → automatisierter Abruf nicht möglich, wird nicht umgangen."),
    SourceInfo("Twelve Data", "Kurse (2. Quelle)", "twelvedata", "kostenlos: 8 Anfragen/Min., 800/Tag", "Kurs-Abgleich", "https://twelvedata.com/register", None,
               "Code vorhanden; ohne Schlüssel nicht getestet."),
    SourceInfo("Tiingo", "Kurse (2. Quelle)", "tiingo", "kostenlos: ca. 50 Symbole/Std., 1000 Anfragen/Tag", "Kurs-Abgleich", "https://api.tiingo.com/account/token", None,
               "Code vorhanden; ohne Schlüssel nicht getestet."),
    SourceInfo("Alpha Vantage", "Kurse (2. Quelle)", "alphavantage", "kostenlos: ca. 25 Anfragen/Tag", "Kurs-Abgleich", "https://www.alphavantage.co/support/#api-key", None,
               "Code vorhanden; ohne Schlüssel nicht getestet."),
    SourceInfo("Finnhub", "Fundamentaldaten", "finnhub", "kostenlos: 60 Anfragen/Min.", "–", "https://finnhub.io/register", None, "NICHT integriert."),
    SourceInfo("Financial Modeling Prep", "Fundamentaldaten", "fmp", "kostenlos: 250 Anfragen/Tag", "–", "https://site.financialmodelingprep.com/register", None, "NICHT integriert."),
    SourceInfo("EODHD", "Kurse/Fundamentaldaten", "eodhd", "kostenlos: 20 Anfragen/Tag", "–", "https://eodhd.com/register", None, "NICHT integriert."),
    SourceInfo("SimFin", "Fundamentaldaten", "simfin", "kostenlos mit Verzögerung/Einschränkung", "–", "https://app.simfin.com/login", None, "NICHT integriert."),
    SourceInfo("Nasdaq Data Link", "Diverse", "nasdaqdatalink", "kostenlos: begrenzte Datensätze", "–", "https://data.nasdaq.com/sign-up", None, "NICHT integriert."),
    SourceInfo("IMF", "Makro", None, "–", "–", "https://data.imf.org", None, "NICHT integriert (Weltbank deckt Inflation ab)."),
    SourceInfo("StockAnalysis / JustETF / SIX", "Fundamentaldaten/ETF", None, "–", "–", "https://www.justetf.com",
               None, "NICHT automatisiert angebunden: kein offizieller freier Datenzugang; Scraping verstösst gegen Nutzungsbedingungen. "
                     "Stattdessen: CSV-/Factsheet-Import im ETF-Bereich."),
]


def run_test(src: SourceInfo) -> dict:
    if src.test is None:
        status = "nicht testbar/nicht integriert"
        return {"Quelle": src.name, "Status": status, "Detail": src.note, "ms": None}
    t0 = time.time()
    try:
        msg = src.test()
        return {"Quelle": src.name, "Status": "OK", "Detail": msg, "ms": round((time.time() - t0) * 1000)}
    except Exception as e:
        return {"Quelle": src.name, "Status": "FEHLER", "Detail": str(e)[:200], "ms": round((time.time() - t0) * 1000)}


def key_status(src: SourceInfo) -> str:
    if not src.needs_key:
        return "kein Schlüssel nötig"
    return "Schlüssel hinterlegt" if config.get_key(src.needs_key) else "Schlüssel fehlt (optional)"
