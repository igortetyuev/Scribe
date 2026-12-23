import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import event, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.types import JSON

from scribe.config import get_settings

ADVISORY_LOCK_KEY = 0x5C1B

JSONBType = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    pass


_engine: AsyncEngine | None = None
_sessionmaker: async_sessionmaker[AsyncSession] | None = None


def json_serializer(obj: Any) -> str:
    """Serialize JSON with UTF-8 text preserved (Cyrillic stays readable/searchable)."""
    return json.dumps(obj, ensure_ascii=False)


def utcnow() -> datetime:
    return datetime.now(UTC)


def _make_engine(url: str) -> AsyncEngine:
    engine = create_async_engine(url, json_serializer=json_serializer)
    if engine.dialect.name == "sqlite":

        @event.listens_for(engine.sync_engine, "connect")
        def _enable_sqlite_fks(dbapi_connection: Any, _connection_record: Any) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        _engine = _make_engine(get_settings().database_url)
    return _engine


def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    global _sessionmaker
    if _sessionmaker is None:
        _sessionmaker = async_sessionmaker(get_engine(), expire_on_commit=False)
    return _sessionmaker


async def get_session() -> AsyncIterator[AsyncSession]:
    async with get_sessionmaker()() as session:
        yield session


@asynccontextmanager
async def session_scope() -> AsyncIterator[AsyncSession]:
    async with get_sessionmaker()() as session:
        yield session


def set_engine(engine: AsyncEngine | None) -> None:
    """Replace the global engine (tests)."""
    global _engine, _sessionmaker
    _engine = engine
    _sessionmaker = None


async def dispose_engine() -> None:
    global _engine, _sessionmaker
    if _engine is not None:
        await _engine.dispose()
    _engine = None
    _sessionmaker = None


async def acquire_advisory_lock(
    engine: AsyncEngine, key: int = ADVISORY_LOCK_KEY
) -> AsyncConnection | None:
    """Acquire a PostgreSQL session advisory lock; no-op on other dialects."""
    if engine.dialect.name != "postgresql":
        return None
    connection = await engine.connect()
    try:
        acquired = await connection.scalar(
            text("SELECT pg_try_advisory_lock(:key)"), {"key": key}
        )
    except Exception:
        await connection.close()
        raise
    if not bool(acquired):
        await connection.close()
        raise RuntimeError("advisory_lock_unavailable")
    return connection


async def release_advisory_lock(
    connection: AsyncConnection | None, key: int = ADVISORY_LOCK_KEY
) -> None:
    if connection is None:
        return
    try:
        await connection.scalar(text("SELECT pg_advisory_unlock(:key)"), {"key": key})
    finally:
        await connection.close()
