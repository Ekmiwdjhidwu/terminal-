"""OpenFIGI: Zuordnung ISIN/CUSIP/FIGI/WKN -> Börsenplätze (kostenlos; ohne Schlüssel mit niedrigerem Limit)."""
from __future__ import annotations

from .. import config, db, http
from ..http import SourceError

SRC = "OpenFIGI"
URL = "https://api.openfigi.com/v3/mapping"


def _headers() -> dict:
    h = {"Content-Type": "application/json"}
    k = config.get_key("openfigi")
    if k:
        h["X-OPENFIGI-APIKEY"] = k
    return h


def map_id(id_type: str, value: str, extra: dict | None = None):
    """id_type: ID_ISIN | ID_CUSIP | ID_BB_GLOBAL | ID_WERTPAPIER | TICKER. Liefert Liste von Einträgen."""
    job = {"idType": id_type, "idValue": value}
    if extra:
        job.update(extra)

    def fetch():
        js = http.request(SRC, URL, method="POST", json_body=[job], headers=_headers(), retries=1)
        item = js[0] if js else {}
        if "data" not in item:
            raise SourceError(item.get("warning") or item.get("error") or "kein Treffer")
        return item["data"]
    return db.cached_call(f"figi:{id_type}:{value}", config.SETTINGS["ttl_hours"]["search"], fetch, "json", SRC)
