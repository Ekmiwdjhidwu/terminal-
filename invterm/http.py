"""Gemeinsamer HTTP-Client: Timeouts, Wiederholungen, Protokollierung jeder Anfrage in der Datenbank."""
from __future__ import annotations

import time
from typing import Any

import requests

from . import config, db

_UA = "Mozilla/5.0 (compatible; InvestmentTerminal/1.0; +local-research)"
_session = requests.Session()
_session.headers.update({"User-Agent": _UA, "Accept": "*/*"})


class SourceError(RuntimeError):
    pass


def request(source: str, url: str, *, method: str = "GET", params: dict | None = None, headers: dict | None = None,
            json_body: Any = None, timeout: float | None = None, retries: int | None = None, parse: str = "json") -> Any:
    """parse: json | text | bytes | response. Wirft SourceError bei Fehlschlag (nach Wiederholungen)."""
    timeout = timeout or config.SETTINGS["http_timeout"]
    retries = config.SETTINGS["http_retries"] if retries is None else retries
    last: Exception | None = None
    for attempt in range(retries + 1):
        t0 = time.time()
        try:
            r = _session.request(method, url, params=params, headers=headers, json=json_body, timeout=timeout)
            lat = (time.time() - t0) * 1000
            if r.status_code == 429:
                db.log_source(source, url, False, lat, "HTTP 429 (Rate-Limit)")
                last = SourceError("Rate-Limit erreicht (HTTP 429)")
                time.sleep(1.5 * (attempt + 1))
                continue
            if r.status_code >= 400:
                db.log_source(source, url, False, lat, f"HTTP {r.status_code}")
                raise SourceError(f"HTTP {r.status_code} von {source}")
            if parse == "response":
                out: Any = r
            elif parse == "json":
                out = r.json()
            elif parse == "bytes":
                out = r.content
            else:
                out = r.text
            db.log_source(source, url, True, lat, "OK")
            return out
        except SourceError as e:
            last = e
            if "HTTP 4" in str(e) and "429" not in str(e):
                break  # Client-Fehler wiederholen nichts
        except Exception as e:  # Netzwerk, JSON, Timeout
            lat = (time.time() - t0) * 1000
            db.log_source(source, url, False, lat, f"{type(e).__name__}: {str(e)[:200]}")
            last = SourceError(f"{source}: {type(e).__name__}: {str(e)[:160]}")
            time.sleep(0.6 * (attempt + 1))
    raise last if last else SourceError(f"{source}: unbekannter Fehler")
