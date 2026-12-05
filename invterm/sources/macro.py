"""Makro-/Referenzdaten: EZB, Frankfurter (EZB-Referenzkurse), Weltbank, SNB, US-Treasury, FRED."""
from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
from datetime import date

import pandas as pd

from .. import config, db, http
from ..http import SourceError


# ----------------------------------------------------------------------------- FX-Referenz
def frankfurter_latest(base: str, quote: str):
    """EZB-Referenzkurs (via Frankfurter) – dient als Abgleich der Yahoo-Wechselkurse."""
    def fetch():
        js = http.request("Frankfurter/EZB", "https://api.frankfurter.dev/v1/latest", params={"base": base, "symbols": quote})
        return {"date": js["date"], "rate": js["rates"][quote]}
    return db.cached_call(f"frank:{base}{quote}", config.SETTINGS["ttl_hours"]["fx"], fetch, "json", "Frankfurter/EZB")


def ecb_series(ccy: str, start: str = "1999-01-01"):
    """EZB-Referenzkurs EUR->ccy täglich (SDMX CSV)."""
    def fetch():
        txt = http.request("EZB", f"https://data-api.ecb.europa.eu/service/data/EXR/D.{ccy}.EUR.SP00.A",
                           params={"format": "csvdata", "startPeriod": start}, parse="text", timeout=60)
        df = pd.read_csv(io.StringIO(txt), usecols=["TIME_PERIOD", "OBS_VALUE"])
        s = pd.Series(df.OBS_VALUE.values, index=pd.to_datetime(df.TIME_PERIOD), name=f"EUR{ccy}")
        return s.to_frame()
    df, meta = db.cached_call(f"ecb:{ccy}", config.SETTINGS["ttl_hours"]["fx"], fetch, "df", "EZB")
    return df.iloc[:, 0], meta


# ----------------------------------------------------------------------------- Inflation
WB_ISO2 = {"CHF": "CH", "USD": "US", "EUR": "EU", "GBP": "GB", "JPY": "JP", "HKD": "HK", "KRW": "KR", "CAD": "CA",
           "AUD": "AU", "SEK": "SE", "DKK": "DK", "NOK": "NO", "CNY": "CN", "INR": "IN"}


def inflation_wb(ccy: str):
    """Jährliche Verbraucherpreisinflation (Weltbank FP.CPI.TOTL.ZG) zur Währung (Land/Währungsraum)."""
    iso = WB_ISO2.get(ccy)
    if not iso:
        raise SourceError(f"keine Länderzuordnung für {ccy}")
    iso = {"EU": "EMU"}.get(iso, iso)

    def fetch():
        js = http.request("Weltbank", f"https://api.worldbank.org/v2/country/{iso}/indicator/FP.CPI.TOTL.ZG",
                          params={"format": "json", "per_page": 80})
        rows = [(int(r["date"]), r["value"]) for r in js[1] if r["value"] is not None]
        if not rows:
            raise SourceError("keine Inflationsdaten")
        return sorted(rows)
    return db.cached_call(f"wb:infl:{iso}", config.SETTINGS["ttl_hours"]["macro"] * 7, fetch, "json", "Weltbank")


# ----------------------------------------------------------------------------- SNB
def _snb_cube(cube: str) -> pd.DataFrame:
    txt = http.request("SNB", f"https://data.snb.ch/api/cube/{cube}/data/csv/en", parse="text", timeout=60)
    txt = txt.lstrip("﻿")
    body = txt[txt.index('"Date"'):]
    df = pd.read_csv(io.StringIO(body), sep=";", quotechar='"')
    df["Date"] = pd.to_datetime(df["Date"])
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce")
    return df.dropna(subset=["Value"])


def snb_saron():
    """SARON (tagesgenau) als CHF-Geldmarktsatz; Referenz für risikolosen Zins in CHF. Werte in %."""
    def fetch():
        df = _snb_cube("snbgwdzid")
        s = df[df.D0 == "SARON"].set_index("Date")["Value"].rename("SARON")
        if s.empty:
            raise SourceError("SARON nicht in Datenwürfel gefunden")
        return s.to_frame()
    df, meta = db.cached_call("snb:saron", config.SETTINGS["ttl_hours"]["macro"], fetch, "df", "SNB")
    return df.iloc[:, 0], meta


def snb_confed_yields():
    """Rendite eidgenössischer Anleihen nach Laufzeit (SNB-Würfel rendoblid), Jahresrendite in %."""
    def fetch():
        df = _snb_cube("rendoblid")
        df = df[df.D0.isin(["1J", "2J", "3J", "4J", "5J", "6J", "7J", "8J", "9J", "10J0", "15J", "20J", "30J"])]
        p = df.pivot(index="Date", columns="D0", values="Value").sort_index()
        p = p.rename(columns={"10J0": "10J"})
        return p
    return db.cached_call("snb:confed", config.SETTINGS["ttl_hours"]["macro"], fetch, "df", "SNB")


# ----------------------------------------------------------------------------- US Treasury
TSY_MAP = {"BC_1MONTH": 1 / 12, "BC_2MONTH": 2 / 12, "BC_3MONTH": 0.25, "BC_6MONTH": 0.5, "BC_1YEAR": 1, "BC_2YEAR": 2,
           "BC_3YEAR": 3, "BC_5YEAR": 5, "BC_7YEAR": 7, "BC_10YEAR": 10, "BC_20YEAR": 20, "BC_30YEAR": 30}


def treasury_curve():
    """Letzte US-Treasury-Par-Yield-Kurve (home.treasury.gov). Rückgabe: DataFrame Laufzeit(J)->Rendite %."""
    def fetch():
        y = date.today().year
        txt = http.request("US Treasury", "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml",
                           params={"data": "daily_treasury_yield_curve", "field_tdr_date_value": y}, parse="text", timeout=60)
        root = ET.fromstring(txt)
        rows = []
        for props in root.iter("{http://schemas.microsoft.com/ado/2007/08/dataservices/metadata}properties"):
            rec = {}
            for el in props:
                tag = el.tag.split("}")[1]
                rec[tag] = el.text
            rows.append(rec)
        if not rows:
            raise SourceError("keine Treasury-Daten")
        last = sorted(rows, key=lambda r: r["NEW_DATE"])[-1]
        out = [{"Laufzeit (J)": TSY_MAP[k], "Rendite %": float(last[k])} for k in TSY_MAP if last.get(k)]
        df = pd.DataFrame(out)
        df.attrs["date"] = last["NEW_DATE"][:10]
        return {"date": last["NEW_DATE"][:10], "curve": out}
    js, meta = db.cached_call("tsy:curve", config.SETTINGS["ttl_hours"]["macro"], fetch, "json", "US Treasury")
    return js, meta


# ----------------------------------------------------------------------------- FRED
def fred_series(series_id: str, retries: int = 1):
    """FRED-CSV (ohne Schlüssel über fredgraph.csv). Server reagiert teils träge – daher optional."""
    def fetch():
        txt = http.request("FRED", "https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": series_id}, parse="text",
                           timeout=40, retries=retries)
        df = pd.read_csv(io.StringIO(txt))
        df.columns = ["date", "value"]
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        s = df.dropna().set_index(pd.to_datetime(df.dropna()["date"]))["value"].rename(series_id)
        return s.to_frame()
    df, meta = db.cached_call(f"fred:{series_id}", config.SETTINGS["ttl_hours"]["macro"], fetch, "df", "FRED")
    return df.iloc[:, 0], meta


def risk_free_rate(ccy: str) -> tuple[float, str, str]:
    """Risikoloser Zins p.a. (Dezimal), Quellenbeschreibung, Datum. Fällt offen auf den Standardwert zurück."""
    fb = config.SETTINGS["risk_free_fallback"]
    try:
        if ccy == "CHF":
            s, _ = snb_saron()
            return float(s.iloc[-1]) / 100, "SNB SARON (tagesgenau)", str(s.index[-1].date())
        if ccy == "USD":
            js, _ = treasury_curve()
            c = {r["Laufzeit (J)"]: r["Rendite %"] for r in js["curve"]}
            return c.get(0.25, list(c.values())[0]) / 100, "US Treasury 3 Monate (Par Yield)", js["date"]
    except Exception:
        pass
    return fb, "Standardannahme (keine freie Quelle für diese Währung eingebunden)", ""


def long_rate(ccy: str) -> tuple[float, str, str]:
    """10-jährige Staatsrendite (für WACC/CAPM). USD: US Treasury, CHF: Eidgenossen (SNB). Sonst offener Standardwert."""
    try:
        if ccy == "USD":
            js, _ = treasury_curve()
            c = {r["Laufzeit (J)"]: r["Rendite %"] for r in js["curve"]}
            return c[10] / 100, "US Treasury 10 Jahre (Par Yield)", js["date"]
        if ccy == "CHF":
            p, _ = snb_confed_yields()
            s = p["10J"].dropna()
            return float(s.iloc[-1]) / 100, "SNB Rendite Eidgenossen 10 Jahre", str(s.index[-1].date())
    except Exception:
        pass
    return 0.03, "Standardannahme 3,0 % (keine freie 10J-Quelle für diese Währung eingebunden)", ""
