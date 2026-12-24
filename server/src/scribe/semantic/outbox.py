"""Durable per-document semantic indexing outbox/state transitions."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Any, Literal, cast

from sqlalchemy import (
    CursorResult,
    DateTime,
    bindparam,
    func,
    or_,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from scribe.db import utcnow
from scribe.models import SemanticIndexState
from scribe.services.settings import is_semantic_indexing_enabled

MAX_RETRY_DELAY_S = 300.0
MAX_RETRY_EXPONENT = 8
MAX_ERROR_CODE_CHARS = 64

IndexMode = Literal["full", "cleanup"]


def _rowcount(result: Any) -> int:
    return int(cast(CursorResult[Any], result).rowcount)


def _safe_error_code(code: str) -> str:
    value = code.strip()[:MAX_ERROR_CODE_CHARS]
    return value or "indexing_error"


async def mark_document_dirty(
    session: AsyncSession,
    doc_id: int,
    *,
    create_if_enabled: bool,
    force: bool = False,
    now: datetime | None = None,
) -> bool:
    """Mark one tracked document dirty in the caller's transaction.

    Existing rows are always incremented (including while indexing is paused).
    New rows are created only when forced or when full semantic indexing is
    currently enabled. Live claims are intentionally preserved.
    """
    timestamp = now if now is not None else utcnow()
    update_statement = text(
        "UPDATE semantic_index_state SET "
        "dirty_seq = dirty_seq + 1, "
        "first_dirty_at = COALESCE(first_dirty_at, :now), "
        "last_dirty_at = :now, "
        "attempts = 0, "
        "next_attempt_at = NULL, "
        "updated_at = :now "
        "WHERE document_id = :doc_id"
    ).bindparams(bindparam("now", type_=DateTime(timezone=True)))
    result = await session.execute(
        update_statement, {"now": timestamp, "doc_id": doc_id}
    )
    if _rowcount(result) == 1:
        return True

    if not force and not create_if_enabled:
        return False
    if not force and not await is_semantic_indexing_enabled(session):
        return False

    dialect = session.get_bind().dialect.name
    values: dict[str, Any] = {
        "document_id": doc_id,
        "dirty_seq": 1,
        "indexed_seq": 0,
        "cleanup_seq": 0,
        "first_dirty_at": timestamp,
        "last_dirty_at": timestamp,
        "attempts": 0,
        "next_attempt_at": None,
        "last_error_code": None,
        "last_error_at": None,
        "last_success_at": None,
        "claim_token": None,
        "claim_expires_at": None,
        "created_at": timestamp,
        "updated_at": timestamp,
    }
    conflict_values: dict[str, Any] = {
        "dirty_seq": SemanticIndexState.dirty_seq + 1,
        "first_dirty_at": func.coalesce(
            SemanticIndexState.first_dirty_at, timestamp
        ),
        "last_dirty_at": timestamp,
        "attempts": 0,
        "next_attempt_at": None,
        "updated_at": timestamp,
    }
    statement: Any
    if dialect == "postgresql":
        statement = postgresql_insert(SemanticIndexState).values(**values)
    else:
        statement = sqlite_insert(SemanticIndexState).values(**values)
    statement = statement.on_conflict_do_update(
        index_elements=[SemanticIndexState.document_id],
        set_=conflict_values,
    )
    await session.execute(statement)
    return True


async def claim_document(
    session: AsyncSession,
    doc_id: int,
    *,
    target_seq: int,
    mode: IndexMode,
    now: datetime,
    lease_seconds: float,
    token: str | None = None,
) -> str | None:
    """Atomically claim one unclaimed/expired dirty generation."""
    claim_token = token if token is not None else str(uuid.uuid4())
    pending_condition = (
        SemanticIndexState.indexed_seq < target_seq
        if mode == "full"
        else SemanticIndexState.cleanup_seq < target_seq
    )
    result = await session.execute(
        update(SemanticIndexState)
        .where(
            SemanticIndexState.document_id == doc_id,
            SemanticIndexState.dirty_seq == target_seq,
            pending_condition,
            or_(
                SemanticIndexState.claim_token.is_(None),
                SemanticIndexState.claim_expires_at.is_(None),
                SemanticIndexState.claim_expires_at <= now,
            ),
        )
        .values(
            claim_token=claim_token,
            claim_expires_at=now + timedelta(seconds=lease_seconds),
            updated_at=now,
        )
        .execution_options(synchronize_session=False)
    )
    if _rowcount(result) != 1:
        return None
    return claim_token


async def refresh_claim(
    session: AsyncSession,
    doc_id: int,
    *,
    target_seq: int,
    token: str,
    now: datetime,
    lease_seconds: float,
) -> bool:
    result = await session.execute(
        update(SemanticIndexState)
        .where(
            SemanticIndexState.document_id == doc_id,
            SemanticIndexState.dirty_seq == target_seq,
            SemanticIndexState.claim_token == token,
        )
        .values(
            claim_expires_at=now + timedelta(seconds=lease_seconds),
            updated_at=now,
        )
        .execution_options(synchronize_session=False)
    )
    return _rowcount(result) == 1


async def complete_full(
    session: AsyncSession,
    doc_id: int,
    *,
    target_seq: int,
    token: str,
    now: datetime,
) -> bool:
    result = await session.execute(
        update(SemanticIndexState)
        .where(
            SemanticIndexState.document_id == doc_id,
            SemanticIndexState.dirty_seq == target_seq,
            SemanticIndexState.claim_token == token,
        )
        .values(
            indexed_seq=target_seq,
            cleanup_seq=target_seq,
            first_dirty_at=None,
            last_dirty_at=None,
            attempts=0,
            next_attempt_at=None,
            last_error_code=None,
            last_error_at=None,
            last_success_at=now,
            claim_token=None,
            claim_expires_at=None,
            updated_at=now,
        )
        .execution_options(synchronize_session=False)
    )
    return _rowcount(result) == 1


async def complete_cleanup(
    session: AsyncSession,
    doc_id: int,
    *,
    target_seq: int,
    token: str,
    now: datetime,
) -> bool:
    result = await session.execute(
        update(SemanticIndexState)
        .where(
            SemanticIndexState.document_id == doc_id,
            SemanticIndexState.dirty_seq == target_seq,
            SemanticIndexState.claim_token == token,
        )
        .values(
            cleanup_seq=target_seq,
            attempts=0,
            next_attempt_at=None,
            last_error_code=None,
            last_error_at=None,
            claim_token=None,
            claim_expires_at=None,
            updated_at=now,
        )
        .execution_options(synchronize_session=False)
    )
    return _rowcount(result) == 1


async def record_failure(
    session: AsyncSession,
    doc_id: int,
    *,
    target_seq: int,
    token: str,
    now: datetime,
    attempts_at_claim: int,
    debounce_s: float,
    error_code: str,
) -> bool:
    exponent = min(MAX_RETRY_EXPONENT, max(0, attempts_at_claim))
    delay = min(MAX_RETRY_DELAY_S, max(0.0, debounce_s) * (2**exponent))
    result = await session.execute(
        update(SemanticIndexState)
        .where(
            SemanticIndexState.document_id == doc_id,
            SemanticIndexState.dirty_seq == target_seq,
            SemanticIndexState.claim_token == token,
        )
        .values(
            attempts=SemanticIndexState.attempts + 1,
            next_attempt_at=now + timedelta(seconds=delay),
            last_error_code=_safe_error_code(error_code),
            last_error_at=now,
            claim_token=None,
            claim_expires_at=None,
            updated_at=now,
        )
        .execution_options(synchronize_session=False)
    )
    return _rowcount(result) == 1


async def release_claim(
    session: AsyncSession,
    doc_id: int,
    *,
    token: str,
    now: datetime,
) -> bool:
    result = await session.execute(
        update(SemanticIndexState)
        .where(
            SemanticIndexState.document_id == doc_id,
            SemanticIndexState.claim_token == token,
        )
        .values(
            claim_token=None,
            claim_expires_at=None,
            updated_at=now,
        )
        .execution_options(synchronize_session=False)
    )
    return _rowcount(result) == 1


async def get_state(
    session: AsyncSession, doc_id: int
) -> SemanticIndexState | None:
    return await session.get(SemanticIndexState, doc_id)


async def get_dirty_document_ids(session: AsyncSession) -> list[int]:
    result = await session.execute(
        select(SemanticIndexState.document_id)
        .where(
            or_(
                SemanticIndexState.indexed_seq < SemanticIndexState.dirty_seq,
                SemanticIndexState.cleanup_seq < SemanticIndexState.dirty_seq,
            )
        )
        .order_by(SemanticIndexState.document_id.asc())
    )
    return [int(doc_id) for doc_id in result.scalars().all()]


__all__ = [
    "MAX_ERROR_CODE_CHARS",
    "MAX_RETRY_DELAY_S",
    "MAX_RETRY_EXPONENT",
    "IndexMode",
    "claim_document",
    "complete_cleanup",
    "complete_full",
    "get_dirty_document_ids",
    "get_state",
    "mark_document_dirty",
    "record_failure",
    "refresh_claim",
    "release_claim",
]
