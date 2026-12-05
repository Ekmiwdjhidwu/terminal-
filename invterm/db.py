"""SQLite-Persistenz (SQLAlchemy): Cache mit Zeitstempel, Quellenprotokoll, Portfolios, Metadaten."""
from __future__ import annotations

import io
import json
import time
import zlib
from datetime import datetime, timezone
from typing import Any, Callable

import pandas as pd
from sqlalchemy import Boolean, DateTime, Float, Integer, LargeBinary, String, Text, create_engine, delete, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from . import config


class Base(DeclarativeBase):
    pass


class CacheEntry(Base):
    __tablename__ = "cache_entries"
    key: Mapped[str] = mapped_column(String(300), primary_key=True)
    source: Mapped[str] = mapped_column(String(80), default="")
    kind: Mapped[str] = mapped_column(String(10), default="json")
    fetched_at: Mapped[datetime] = mapped_column(DateTime)
    payload: Mapped[bytes] = mapped_column(LargeBinary)


class SourceLog(Base):
    __tablename__ = "source_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime, index=True)
    source: Mapped[str] = mapped_column(String(80), index=True)
    endpoint: Mapped[str] = mapped_column(String(400), default="")
    ok: Mapped[bool] = mapped_column(Boolean, default=True)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    message: Mapped[str] = mapped_column(Text, default="")


class PortfolioRow(Base):
    __tablename__ = "portfolios"
    name: Mapped[str] = mapped_column(String(120), primary_key=True)
    updated: Mapped[datetime] = mapped_column(DateTime)
    payload: Mapped[str] = mapped_column(Text)


class InstrumentRow(Base):
    __tablename__ = "instruments"
    symbol: Mapped[str] = mapped_column(String(40), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), default="")
    payload: Mapped[str] = mapped_column(Text, default="{}")
    last_used: Mapped[datetime] = mapped_column(DateTime)


class UserMeta(Base):
    """Manuell erfasste Metadaten (z. B. ETF-Factsheet-Angaben), pro Symbol."""
    __tablename__ = "user_meta"
    symbol: Mapped[str] = mapped_column(String(40), primary_key=True)
    kind: Mapped[str] = mapped_column(String(40), primary_key=True)
    updated: Mapped[datetime] = mapped_column(DateTime)
    payload: Mapped[str] = mapped_column(Text)


_engine = None


def engine():
    global _engine
    if _engine is None:
        path = config.DATA_DIR / "terminal.db"
        _engine = create_engine(f"sqlite:///{path}", future=True, connect_args={"check_same_thread": False, "timeout": 30})
        Base.metadata.create_all(_engine)
    return _engine


def reset_engine_for_tests(path: str) -> None:
    global _engine
    _engine = create_engine(f"sqlite:///{path}", future=True, connect_args={"check_same_thread": False, "timeout": 30})
    Base.metadata.create_all(_engine)


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ---------------------------------------------------------------- Serialisierung
def _json_default(o: Any):
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    if hasattr(o, "item"):
        try:
            return o.item()
        except Exception:
            pass
    return str(o)


def encode(obj: Any, kind: str) -> bytes:
    if kind == "df":
        raw = obj.to_json(orient="split", date_format="iso", date_unit="s").encode("utf-8")
    elif kind == "dfdict":
        raw = json.dumps({k: json.loads(v.to_json(orient="split", date_format="iso", date_unit="s")) for k, v in obj.items()},
                         default=_json_default).encode("utf-8")
    else:
        raw = json.dumps(obj, default=_json_default).encode("utf-8")
    return zlib.compress(raw, 6)


def decode(blob: bytes, kind: str) -> Any:
    raw = zlib.decompress(blob).decode("utf-8")
    if kind == "df":
        df = pd.read_json(io.StringIO(raw), orient="split")
        return _fix_index(df)
    if kind == "dfdict":
        d = json.loads(raw)
        return {k: _fix_index(pd.read_json(io.StringIO(json.dumps(v)), orient="split")) for k, v in d.items()}
    return json.loads(raw)


def _fix_index(df: pd.DataFrame) -> pd.DataFrame:
    # Datums-Index wiederherstellen, falls er als Datum geschrieben wurde
    if len(df.index) and df.index.dtype.kind in "iuf" and df.index.max() > 1e9:
        df.index = pd.to_datetime(df.index, unit="ms" if df.index.max() > 1e11 else "s")
    elif df.index.dtype == object:
        try:
            df.index = pd.to_datetime(df.index)
        except Exception:
            pass
    if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df


# ---------------------------------------------------------------- Cache
def cache_get(key: str, ttl_hours: float | None) -> tuple[Any, datetime, bool] | None:
    """Liefert (Wert, Zeitstempel, ist_veraltet) oder None. ttl None = nie veraltet."""
    with Session(engine()) as s:
        row = s.get(CacheEntry, key)
        if row is None:
            return None
        try:
            val = decode(row.payload, row.kind)
        except Exception:
            return None
        stale = ttl_hours is not None and (utcnow() - row.fetched_at).total_seconds() > ttl_hours * 3600
        return val, row.fetched_at, stale


def cache_put(key: str, value: Any, kind: str = "json", source: str = "") -> datetime:
    now = utcnow()
    blob = encode(value, kind)
    with Session(engine()) as s:
        row = s.get(CacheEntry, key)
        if row is None:
            s.add(CacheEntry(key=key, source=source, kind=kind, fetched_at=now, payload=blob))
        else:
            row.source, row.kind, row.fetched_at, row.payload = source, kind, now, blob
        s.commit()
    return now


def cache_clear(prefix: str | None = None) -> int:
    with Session(engine()) as s:
        stmt = delete(CacheEntry)
        if prefix:
            stmt = stmt.where(CacheEntry.key.like(prefix + "%"))
        n = s.execute(stmt).rowcount
        s.commit()
        return n


def cached_call(key: str, ttl_hours: float | None, fn: Callable[[], Any], kind: str = "json", source: str = "",
                force: bool = False) -> tuple[Any, dict]:
    """Holt Wert aus dem Cache oder per fn(). Bei Fehler der Quelle wird – falls vorhanden – veralteter Cache
    geliefert und dies in meta['stale'] ausgewiesen (keine stille Datenverwendung).
    meta: {fetched_at, from_cache, stale, source, error}"""
    hit = cache_get(key, ttl_hours)
    if hit is not None and not hit[2] and not force:
        return hit[0], {"fetched_at": hit[1], "from_cache": True, "stale": False, "source": source, "error": None}
    try:
        val = fn()
        if val is None or (hasattr(val, "empty") and val.empty):
            raise ValueError("Quelle lieferte keine Daten")
        ts = cache_put(key, val, kind, source)
        return val, {"fetched_at": ts, "from_cache": False, "stale": False, "source": source, "error": None}
    except Exception as e:
        if hit is not None:
            return hit[0], {"fetched_at": hit[1], "from_cache": True, "stale": True, "source": source,
                            "error": f"{type(e).__name__}: {e}"}
        raise


# ---------------------------------------------------------------- Protokoll
def log_source(source: str, endpoint: str, ok: bool, latency_ms: float, message: str = "") -> None:
    try:
        with Session(engine()) as s:
            s.add(SourceLog(ts=utcnow(), source=source, endpoint=endpoint[:400], ok=ok,
                            latency_ms=latency_ms, message=message[:1000]))
            s.commit()
    except Exception:
        pass


def recent_log(limit: int = 200) -> pd.DataFrame:
    with Session(engine()) as s:
        rows = s.execute(select(SourceLog).order_by(SourceLog.id.desc()).limit(limit)).scalars().all()
    return pd.DataFrame([{"Zeit (UTC)": r.ts, "Quelle": r.source, "Endpunkt": r.endpoint, "OK": r.ok,
                          "Latenz ms": round(r.latency_ms), "Meldung": r.message} for r in rows])


def source_status() -> pd.DataFrame:
    """Letzter Status je Quelle + Fehlerquote."""
    with Session(engine()) as s:
        rows = s.execute(select(SourceLog).order_by(SourceLog.id.desc()).limit(3000)).scalars().all()
    df = pd.DataFrame([{"source": r.source, "ts": r.ts, "ok": r.ok, "lat": r.latency_ms, "msg": r.message} for r in rows])
    if df.empty:
        return df
    out = []
    for src, g in df.groupby("source"):
        last = g.iloc[0]
        out.append({"Quelle": src, "Letzter Abruf (UTC)": last.ts, "Letzter Status": "OK" if last.ok else "Fehler",
                    "Anrufe": len(g), "Fehler": int((~g.ok).sum()), "Ø Latenz ms": round(g.lat.mean()),
                    "Letzte Meldung": (last.msg or "")[:120]})
    return pd.DataFrame(out)


# ---------------------------------------------------------------- Portfolios / Metadaten
def save_portfolio(name: str, payload: dict) -> None:
    with Session(engine()) as s:
        row = s.get(PortfolioRow, name)
        txt = json.dumps(payload, default=_json_default)
        if row is None:
            s.add(PortfolioRow(name=name, updated=utcnow(), payload=txt))
        else:
            row.updated, row.payload = utcnow(), txt
        s.commit()


def load_portfolios() -> dict[str, dict]:
    with Session(engine()) as s:
        rows = s.execute(select(PortfolioRow)).scalars().all()
        return {r.name: json.loads(r.payload) for r in rows}


def delete_portfolio(name: str) -> None:
    with Session(engine()) as s:
        s.execute(delete(PortfolioRow).where(PortfolioRow.name == name))
        s.commit()


def save_user_meta(symbol: str, kind: str, payload: dict) -> None:
    with Session(engine()) as s:
        row = s.get(UserMeta, (symbol, kind))
        txt = json.dumps(payload, default=_json_default)
        if row is None:
            s.add(UserMeta(symbol=symbol, kind=kind, updated=utcnow(), payload=txt))
        else:
            row.updated, row.payload = utcnow(), txt
        s.commit()


def load_user_meta(symbol: str, kind: str) -> dict | None:
    with Session(engine()) as s:
        row = s.get(UserMeta, (symbol, kind))
        return json.loads(row.payload) if row else None


def remember_instrument(symbol: str, name: str, payload: dict) -> None:
    with Session(engine()) as s:
        row = s.get(InstrumentRow, symbol)
        txt = json.dumps(payload, default=_json_default)
        if row is None:
            s.add(InstrumentRow(symbol=symbol, name=name, payload=txt, last_used=utcnow()))
        else:
            row.name, row.payload, row.last_used = name, txt, utcnow()
        s.commit()


def recent_instruments(limit: int = 12) -> list[dict]:
    with Session(engine()) as s:
        rows = s.execute(select(InstrumentRow).order_by(InstrumentRow.last_used.desc()).limit(limit)).scalars().all()
        return [json.loads(r.payload) for r in rows]
