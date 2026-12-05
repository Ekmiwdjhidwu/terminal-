"""Erkennung und Prüfung von Wertpapierkennungen (ISIN, CUSIP, WKN, FIGI) inkl. Prüfziffern."""
from __future__ import annotations

import re

ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")
CUSIP_RE = re.compile(r"^[0-9A-Z*@#]{9}$")
FIGI_RE = re.compile(r"^BBG[0-9A-Z]{9}$")
WKN_RE = re.compile(r"^[A-Z0-9]{6}$")


def _luhn_digits(s: str) -> str:
    return "".join(str(int(c, 36)) for c in s)


def isin_check_digit(body11: str) -> str:
    digits = _luhn_digits(body11)
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return str((10 - total % 10) % 10)


def is_isin(s: str) -> bool:
    s = s.strip().upper()
    return bool(ISIN_RE.match(s)) and isin_check_digit(s[:11]) == s[11]


def cusip_check_digit(body8: str) -> str:
    total = 0
    for i, c in enumerate(body8):
        if c.isdigit():
            v = int(c)
        elif c.isalpha():
            v = ord(c) - 55
        else:
            v = {"*": 36, "@": 37, "#": 38}[c]
        if i % 2 == 1:
            v *= 2
        total += v // 10 + v % 10
    return str((10 - total % 10) % 10)


def is_cusip(s: str) -> bool:
    s = s.strip().upper()
    return bool(CUSIP_RE.match(s)) and any(c.isdigit() for c in s) and cusip_check_digit(s[:8]) == s[8]


def is_figi(s: str) -> bool:
    return bool(FIGI_RE.match(s.strip().upper()))


def looks_like_wkn(s: str) -> bool:
    s = s.strip().upper()
    return bool(WKN_RE.match(s)) and any(c.isdigit() for c in s) and not is_cusip(s)


def isin_from_cusip(cusip: str, country: str = "US") -> str:
    body = country + cusip.upper()
    return body + isin_check_digit(body)


def isin_from_wkn_de(wkn: str) -> str:
    """Deutsche ISIN = DE000 + WKN + Prüfziffer. Gilt nur für deutsche Emissionen – Ergebnis muss verifiziert werden."""
    body = "DE000" + wkn.upper()
    return body + isin_check_digit(body)


def classify(q: str) -> str:
    """isin | figi | cusip | wkn | ticker | name"""
    s = q.strip()
    u = s.upper().replace(" ", "")
    if is_isin(u):
        return "isin"
    if is_figi(u):
        return "figi"
    if is_cusip(u):
        return "cusip"
    if " " in s.strip() or len(s) > 14:
        return "name"
    if looks_like_wkn(u):
        return "wkn"
    return "ticker"


def isin_country_code(isin: str) -> str:
    return isin[:2].upper()
