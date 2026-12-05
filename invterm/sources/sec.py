"""SEC EDGAR (kostenlos, rechtmässig): Firmenverzeichnis und XBRL-Jahreskennzahlen für US-Emittenten (10+ Jahre)."""
from __future__ import annotations

import pandas as pd

from .. import config, db, http
from ..http import SourceError

SRC = "SEC EDGAR"


def _h() -> dict:
    ua = config.SETTINGS["sec_user_agent"]
    if "@" not in ua:
        raise SourceError("SEC EDGAR verlangt einen User-Agent mit eigener Kontakt-E-Mail (Fair-Access-Richtlinie). "
                          "Bitte unter 'Datenquellen' bzw. in config/settings.json (sec_user_agent) eintragen – bis dahin "
                          "werden Yahoo-Abschlüsse (ca. 4–5 Jahre) verwendet.")
    return {"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}


def company_tickers():
    def fetch():
        js = http.request(SRC, "https://www.sec.gov/files/company_tickers.json", headers=_h())
        return [{"cik": int(v["cik_str"]), "ticker": v["ticker"], "title": v["title"]} for v in js.values()]
    return db.cached_call("sec:tickers", 24 * 7, fetch, "json", SRC)


def cik_for(ticker: str) -> tuple[int, str] | None:
    t = ticker.upper().replace("-", ".")
    rows, _ = company_tickers()
    for r in rows:
        if r["ticker"].upper().replace("-", ".") == t:
            return r["cik"], r["title"]
    return None


def name_search(q: str, limit: int = 8) -> list[dict]:
    rows, _ = company_tickers()
    ql = q.lower()
    hits = [r for r in rows if ql in r["title"].lower()]
    hits.sort(key=lambda r: (not r["title"].lower().startswith(ql), len(r["title"])))
    return hits[:limit]


# Kennzahl -> mögliche us-gaap-Tags (erste mit Daten gewinnt, für Zeitreihen werden Lücken aus Folgetags gefüllt)
TAGS = {
    "Umsatz": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "Bruttogewinn": ["GrossProfit"],
    "EBIT": ["OperatingIncomeLoss"],
    "Nettogewinn": ["NetIncomeLoss", "ProfitLoss"],
    "EPS verwässert": ["EarningsPerShareDiluted"],
    "Operativer Cashflow": ["NetCashProvidedByUsedInOperatingActivities"],
    "Capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "Abschreibungen": ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization", "DepreciationAmortizationAndAccretionNet"],
    "Zinsaufwand": ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"],
    "Ertragsteuern": ["IncomeTaxExpenseBenefit"],
    "Aktienrückkäufe": ["PaymentsForRepurchaseOfCommonStock"],
    "Dividenden gezahlt": ["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"],
    "Dividende je Aktie": ["CommonStockDividendsPerShareDeclared", "CommonStockDividendsPerShareCashPaid"],
    "Aktien (verwässert)": ["WeightedAverageNumberOfDilutedSharesOutstanding"],
    "Total Aktiven": ["Assets"],
    "Eigenkapital": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "Kasse": ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "Langfristige Schulden": ["LongTermDebtNoncurrent", "LongTermDebt"],
    "Kurzfristige Schulden": ["LongTermDebtCurrent", "DebtCurrent", "ShortTermBorrowings"],
}
STOCK_ITEMS = {"Total Aktiven", "Eigenkapital", "Kasse", "Langfristige Schulden", "Kurzfristige Schulden"}


def annual_fundamentals(ticker: str, force: bool = False):
    """Jahreskennzahlen aus XBRL-Company-Facts (10-K). Index = Geschäftsjahresende."""
    hit = cik_for(ticker)
    if not hit:
        raise SourceError(f"{ticker}: nicht im SEC-Verzeichnis (kein US-Emittent?)")
    cik, title = hit

    def fetch():
        js = http.request(SRC, f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json", headers=_h(), timeout=60)
        facts = js.get("facts", {})
        gaap = facts.get("us-gaap", {})
        out: dict[str, pd.Series] = {}
        for label, tags in TAGS.items():
            merged: dict[str, float] = {}
            for tg in tags:
                node = gaap.get(tg)
                if not node:
                    continue
                units = node["units"]
                unit = "USD" if "USD" in units else ("USD/shares" if "USD/shares" in units else ("shares" if "shares" in units else None))
                if unit is None:
                    continue
                for e in units[unit]:
                    if e.get("form") not in ("10-K", "10-K/A", "20-F", "40-F") or e.get("fp") != "FY":
                        continue
                    end = e["end"]
                    if label not in STOCK_ITEMS:
                        # Jahreswerte: Dauer ~1 Jahr
                        try:
                            dur = (pd.Timestamp(end) - pd.Timestamp(e["start"])).days
                        except Exception:
                            continue
                        if not 340 <= dur <= 380:
                            continue
                    prev = merged.get(end)
                    if prev is None or e.get("filed", "") >= prev[1]:
                        merged[end] = (e["val"], e.get("filed", ""))
            if merged:
                out[label] = pd.Series({pd.Timestamp(k): v[0] for k, v in merged.items()}).sort_index()
        df = pd.DataFrame(out).sort_index()
        if df.empty:
            raise SourceError("keine XBRL-Jahresdaten")
        # Geschäftsjahre auf eindeutige Jahresenden verdichten (max. 1 Eintrag je 330 Tage)
        keep, last = [], None
        for d in df.index:
            if last is None or (d - last).days > 300:
                keep.append(d)
                last = d
            else:
                keep[-1] = d
                last = d
        df = df.loc[keep]
        df.attrs["entity"] = js.get("entityName", title)
        return df
    df, meta = db.cached_call(f"sec:fund:{cik}", config.SETTINGS["ttl_hours"]["fundamentals"], fetch, "df", SRC, force)
    meta["entity"] = title
    meta["cik"] = cik
    return df, meta
