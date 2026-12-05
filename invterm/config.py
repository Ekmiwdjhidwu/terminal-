"""Konfiguration, Pfade und API-Schlüssel (nur aus Umgebung oder lokaler Datei – nie erfunden)."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("INVTERM_DATA_DIR", ROOT / "data"))
CONFIG_DIR = ROOT / "config"
EXPORT_DIR = ROOT / "exports"
for _d in (DATA_DIR, CONFIG_DIR, EXPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SETTINGS_FILE = CONFIG_DIR / "settings.json"
KEYS_FILE = CONFIG_DIR / "api_keys.json"

DEFAULTS: dict = {
    "reporting_currency": "CHF",
    "ttl_hours": {"prices": 6, "fx": 6, "fundamentals": 24, "info": 12, "search": 168, "macro": 24, "peers": 72},
    "http_timeout": 25,
    "http_retries": 2,
    # SEC verlangt einen identifizierenden User-Agent. Bitte eigenen Kontakt eintragen.
    "sec_user_agent": "InvestmentTerminal/1.0 (lokale Recherche; Kontakt: BITTE-EIGENE-EMAIL-EINTRAGEN)",
    "risk_free_fallback": 0.01,
    "inflation_default": 0.015,
    # Konservative Langfrist-Annahmen (arithmetisch, nominal) für Shrinkage – explizit änderbar.
    "prior_return": {"EQUITY": 0.07, "ETF": 0.07, "MUTUALFUND": 0.06, "INDEX": 0.07, "BOND": 0.03,
                     "COMMODITY": 0.04, "CRYPTOCURRENCY": 0.08, "OTHER": 0.05},
    "prior_sd": 0.03,  # Unsicherheit (σ) der Prior-Annahme für die erwartete Rendite p.a.
    "ai": {"model": "claude-sonnet-5-5", "max_tokens": 3500, "endpoint": "https://api.anthropic.com/v1/messages"},
}

# Bekannte Schlüsselnamen -> (Umgebungsvariable, offizieller Registrierungslink)
KEY_REGISTRY = {
    "anthropic": ("ANTHROPIC_API_KEY", "https://console.anthropic.com/settings/keys"),
    "alphavantage": ("ALPHAVANTAGE_API_KEY", "https://www.alphavantage.co/support/#api-key"),
    "twelvedata": ("TWELVEDATA_API_KEY", "https://twelvedata.com/register"),
    "finnhub": ("FINNHUB_API_KEY", "https://finnhub.io/register"),
    "fmp": ("FMP_API_KEY", "https://site.financialmodelingprep.com/register"),
    "tiingo": ("TIINGO_API_KEY", "https://api.tiingo.com/account/token"),
    "eodhd": ("EODHD_API_KEY", "https://eodhd.com/register"),
    "fred": ("FRED_API_KEY", "https://fred.stlouisfed.org/docs/api/api_key.html"),
    "nasdaqdatalink": ("NASDAQ_DATA_LINK_API_KEY", "https://data.nasdaq.com/sign-up"),
    "simfin": ("SIMFIN_API_KEY", "https://app.simfin.com/login"),
    "openfigi": ("OPENFIGI_API_KEY", "https://www.openfigi.com/api#api-key"),
}


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_settings() -> dict:
    s = copy.deepcopy(DEFAULTS)
    if SETTINGS_FILE.exists():
        try:
            _deep_update(s, json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
        except Exception:  # defekte Datei -> Standardwerte, Fehler wird in UI sichtbar über Datenquellen
            pass
    mail = os.environ.get("SEC_CONTACT_EMAIL", "").strip()  # z. B. als Streamlit-Secret; nicht im Code/Repo speichern
    if "@" in mail and "." in mail:
        s["sec_user_agent"] = f"InvestmentTerminal/1.0 (Recherche; Kontakt: {mail})"
    return s


def save_settings(updates: dict) -> None:
    cur = {}
    if SETTINGS_FILE.exists():
        try:
            cur = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except Exception:
            cur = {}
    _deep_update(cur, updates)
    SETTINGS_FILE.write_text(json.dumps(cur, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_keys_file() -> dict:
    if KEYS_FILE.exists():
        try:
            return json.loads(KEYS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def get_key(name: str) -> str | None:
    """API-Schlüssel: zuerst Umgebungsvariable, dann config/api_keys.json. Sonst None."""
    env_name = KEY_REGISTRY.get(name, (name.upper() + "_API_KEY", ""))[0]
    v = os.environ.get(env_name) or _load_keys_file().get(name)
    v = (v or "").strip()
    return v or None


def set_key(name: str, value: str) -> None:
    keys = _load_keys_file()
    if value.strip():
        keys[name] = value.strip()
    else:
        keys.pop(name, None)
    KEYS_FILE.write_text(json.dumps(keys, indent=2), encoding="utf-8")


def registration_link(name: str) -> str:
    return KEY_REGISTRY.get(name, ("", ""))[1]


SETTINGS = load_settings()
