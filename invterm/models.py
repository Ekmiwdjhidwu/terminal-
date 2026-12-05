"""Gemeinsame Datenklassen."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd

ASSET_CLASS_MAP = {"EQUITY": "Aktie", "ETF": "ETF", "MUTUALFUND": "Fonds", "INDEX": "Index", "CRYPTOCURRENCY": "Krypto",
                   "CURRENCY": "Währung", "FUTURE": "Rohstoff/Future", "BOND": "Anleihe", "OPTION": "Option",
                   "ECNQUOTE": "Sonstiges", "MONEYMARKET": "Geldmarkt"}


@dataclass
class Instrument:
    symbol: str
    name: str = ""
    exchange: str = ""
    country: str = ""
    currency: str = ""           # Handelswährung (Subeinheiten wie GBp werden separat normalisiert)
    isin: str = ""
    type: str = "EQUITY"
    first_trade: str = ""
    source: str = "Yahoo Finance"
    verified: bool = True        # Kurs-/Metadaten wurden tatsächlich abgerufen
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Instrument":
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in fields})

    @property
    def type_de(self) -> str:
        return ASSET_CLASS_MAP.get(self.type.upper(), self.type.title())

    @property
    def is_fund(self) -> bool:
        return self.type.upper() in ("ETF", "MUTUALFUND")


@dataclass
class PriceData:
    symbol: str
    df: pd.DataFrame                     # Index: Datum; Spalten: Open High Low Close AdjClose Volume Dividends Splits
    currency: str = ""                   # normalisierte ISO-Währung (z. B. GBP statt GBp)
    raw_currency: str = ""
    divisor: float = 1.0                 # 100 bei Subeinheiten (GBp -> GBP)
    source: str = "Yahoo Finance"
    fetched_at: datetime | None = None
    from_cache: bool = False
    stale: bool = False
    error: str | None = None
    quality: dict = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def adj(self) -> pd.Series:
        return self.df["AdjClose"].dropna()

    @property
    def close(self) -> pd.Series:
        return self.df["Close"].dropna()
