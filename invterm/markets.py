"""Börsen-Stammdaten: Yahoo-Suffixe, Länder, Währungen, OpenFIGI-Börsencodes, ISIN-Länder."""
from __future__ import annotations

# Yahoo-Suffix -> (Börse, Land)
SUFFIX = {
    "": ("US-Börse (NYSE/NASDAQ/…)", "USA"),
    ".SW": ("SIX Swiss Exchange", "Schweiz"), ".VX": ("SIX Swiss (Blue Chips)", "Schweiz"),
    ".DE": ("Xetra", "Deutschland"), ".F": ("Börse Frankfurt", "Deutschland"), ".BE": ("Börse Berlin", "Deutschland"),
    ".DU": ("Börse Düsseldorf", "Deutschland"), ".HM": ("Börse Hamburg", "Deutschland"), ".MU": ("Börse München", "Deutschland"),
    ".SG": ("Börse Stuttgart", "Deutschland"),
    ".L": ("London Stock Exchange", "Grossbritannien"), ".IL": ("LSE (IOB)", "Grossbritannien"),
    ".PA": ("Euronext Paris", "Frankreich"), ".AS": ("Euronext Amsterdam", "Niederlande"),
    ".BR": ("Euronext Brüssel", "Belgien"), ".LS": ("Euronext Lissabon", "Portugal"), ".IR": ("Euronext Dublin", "Irland"),
    ".MI": ("Borsa Italiana", "Italien"), ".MC": ("Bolsa de Madrid", "Spanien"), ".VI": ("Wiener Börse", "Österreich"),
    ".CO": ("Nasdaq Copenhagen", "Dänemark"), ".ST": ("Nasdaq Stockholm", "Schweden"), ".HE": ("Nasdaq Helsinki", "Finnland"),
    ".OL": ("Oslo Børs", "Norwegen"), ".IC": ("Nasdaq Island", "Island"), ".WA": ("Warschauer Börse", "Polen"),
    ".AT": ("Athener Börse", "Griechenland"), ".PR": ("Prager Börse", "Tschechien"), ".BD": ("Budapester Börse", "Ungarn"),
    ".T": ("Tokyo Stock Exchange", "Japan"), ".OS": ("Osaka Exchange", "Japan"), ".HK": ("Hong Kong Stock Exchange", "Hongkong"),
    ".SS": ("Shanghai Stock Exchange", "China"), ".SZ": ("Shenzhen Stock Exchange", "China"),
    ".KS": ("Korea Exchange (KOSPI)", "Südkorea"), ".KQ": ("Korea Exchange (KOSDAQ)", "Südkorea"),
    ".TW": ("Taiwan Stock Exchange", "Taiwan"), ".TWO": ("Taipei Exchange", "Taiwan"), ".SI": ("Singapore Exchange", "Singapur"),
    ".BK": ("Stock Exchange of Thailand", "Thailand"), ".JK": ("Indonesia Stock Exchange", "Indonesien"),
    ".KL": ("Bursa Malaysia", "Malaysia"), ".NS": ("National Stock Exchange of India", "Indien"), ".BO": ("BSE Mumbai", "Indien"),
    ".AX": ("Australian Securities Exchange", "Australien"), ".NZ": ("New Zealand Exchange", "Neuseeland"),
    ".TO": ("Toronto Stock Exchange", "Kanada"), ".V": ("TSX Venture", "Kanada"), ".NE": ("NEO Exchange", "Kanada"),
    ".SA": ("B3 São Paulo", "Brasilien"), ".MX": ("Bolsa Mexicana", "Mexiko"), ".BA": ("Buenos Aires", "Argentinien"),
    ".SN": ("Bolsa de Santiago", "Chile"), ".JO": ("Johannesburg Stock Exchange", "Südafrika"), ".TA": ("Tel Aviv Stock Exchange", "Israel"),
    ".IS": ("Borsa Istanbul", "Türkei"), ".SR": ("Saudi Exchange (Tadawul)", "Saudi-Arabien"), ".QA": ("Qatar Exchange", "Katar"),
    ".CA": ("Egyptian Exchange", "Ägypten"),
}
# Suffixe, die bei reinem Ticker zusätzlich geprüft werden (Reihenfolge = Priorität)
PROBE_SUFFIXES = ["", ".SW", ".DE", ".L", ".PA", ".AS", ".MI", ".MC", ".BR", ".CO", ".ST", ".HE", ".OL", ".VI", ".LS", ".IR",
                  ".F", ".T", ".HK", ".KS", ".SS", ".SZ", ".TW", ".SI", ".AX", ".TO", ".NS", ".SA", ".MX", ".JO", ".TA", ".WA"]

# Yahoo exchangeName-Codes ohne Suffix -> (Börse, Land)
EXCH_NO_SUFFIX = {
    "NMS": ("NASDAQ Global Select", "USA"), "NGM": ("NASDAQ Global Market", "USA"), "NCM": ("NASDAQ Capital Market", "USA"),
    "NYQ": ("NYSE", "USA"), "ASE": ("NYSE American", "USA"), "PCX": ("NYSE Arca", "USA"), "BTS": ("Cboe BZX", "USA"),
    "PNK": ("OTC Pink", "USA (OTC)"), "OQB": ("OTCQB", "USA (OTC)"), "OQX": ("OTCQX", "USA (OTC)"), "OEM": ("OTC", "USA (OTC)"),
    "NAS": ("NASDAQ", "USA"), "NYS": ("NYSE", "USA"), "CCC": ("Krypto", ""), "CCY": ("Währung", ""),
    "SNP": ("S&P Indizes", "USA"), "DJI": ("Dow Jones Indizes", "USA"), "NIM": ("Nasdaq Indizes", "USA"),
    "WCB": ("Cboe Indizes", "USA"), "CBT": ("CBOT", "USA"), "CME": ("CME", "USA"), "NYM": ("NYMEX", "USA"), "CMX": ("COMEX", "USA"),
}

# OpenFIGI exchCode -> Yahoo-Suffix (nur gesicherte Zuordnungen; unbekannte Codes werden NICHT geraten)
FIGI_TO_SUFFIX = {
    "US": "", "UN": "", "UW": "", "UQ": "", "UR": "", "UA": "", "UP": "", "UF": "", "UV": "",
    "SW": ".SW", "SE": ".SW", "VX": ".SW",
    "GY": ".DE", "GF": ".F", "GB": ".BE", "GD": ".DU", "GH": ".HM", "GM": ".MU", "GS": ".SG",
    "LN": ".L", "FP": ".PA", "NA": ".AS", "BB": ".BR", "PL": ".LS", "ID": ".IR", "IM": ".MI", "SM": ".MC", "AV": ".VI",
    "DC": ".CO", "SS": ".ST", "FH": ".HE", "NO": ".OL", "PW": ".WA",
    "JT": ".T", "HK": ".HK", "KS": ".KS", "KP": ".KS", "KQ": ".KQ", "TT": ".TW", "SP": ".SI", "AU": ".AX", "CT": ".TO",
    "IN": ".NS", "IB": ".BO", "BZ": ".SA", "MM": ".MX", "SJ": ".JO", "IT": ".TA", "CH": ".SS", "C2": ".SZ", "CS": ".SZ",
}
ISIN_COUNTRY = {
    "CH": "Schweiz", "US": "USA", "DE": "Deutschland", "FR": "Frankreich", "GB": "Grossbritannien", "IE": "Irland",
    "LU": "Luxemburg", "NL": "Niederlande", "IT": "Italien", "ES": "Spanien", "SE": "Schweden", "DK": "Dänemark",
    "NO": "Norwegen", "FI": "Finnland", "BE": "Belgien", "AT": "Österreich", "PT": "Portugal", "JP": "Japan",
    "HK": "Hongkong", "KR": "Südkorea", "CN": "China", "TW": "Taiwan", "SG": "Singapur", "AU": "Australien",
    "CA": "Kanada", "BR": "Brasilien", "MX": "Mexiko", "ZA": "Südafrika", "IN": "Indien", "KY": "Kaimaninseln",
    "BM": "Bermuda", "JE": "Jersey", "GG": "Guernsey", "IL": "Israel", "PL": "Polen", "XS": "Internat. (Euroclear/Clearstream)",
    "EU": "Supranational", "NZ": "Neuseeland", "TH": "Thailand", "ID": "Indonesien", "MY": "Malaysia", "TR": "Türkei",
}
OTC_CODES = {"PNK", "OQB", "OQX", "OEM", "OTC"}


def suffix_of(symbol: str) -> str:
    """Yahoo-Suffix (inkl. Punkt) eines Symbols, falls es ein bekanntes Börsensuffix ist (BRK.B ≠ Suffix)."""
    if "." not in symbol:
        return ""
    suf = "." + symbol.rsplit(".", 1)[1].upper()
    return suf if suf in SUFFIX else ""


def exchange_country(symbol: str, exch_code: str | None = None, full_name: str | None = None) -> tuple[str, str]:
    suf = suffix_of(symbol)
    if suf:
        return SUFFIX[suf]
    if exch_code in EXCH_NO_SUFFIX:
        return EXCH_NO_SUFFIX[exch_code]
    if symbol.startswith("^"):
        return (full_name or "Index", "")
    if symbol.endswith("=X"):
        return ("Devisen", "")
    return (full_name or exch_code or "", "USA" if not suf and full_name and "Nasdaq" in (full_name or "") else "")
