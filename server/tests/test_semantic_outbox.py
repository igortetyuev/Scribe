from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from scribe.models import AppSetting, SemanticIndexState
from scribe.semantic.outbox import (
    claim_document,
    complete_cleanup,
    complete_full,
    mark_document_dirty,
    record_failure,
    refresh_claim,
    release_claim,
)

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


async def _set_semantic(session: AsyncSession, *, enabled: bool, indexing: bool) -> None:
    row = await session.get(AppSetting, "semantic")
    value: dict[str, Any] = {
        "enabled": enabled,
        "indexing_enabled": indexing,
        "retrieval_enabled": False,
        "qdrant_url": "http://qdrant.example.test:6333",
        "embedding_base_url": "http://embedding.example.test:11434",
    }
    if row is None:
        session.add(AppSetting(key="semantic", value=value))
    else:
        row.value = value
    await session.commit()


async def _state(session: AsyncSession, doc_id: int) -> SemanticIndexState | None:
    session.expire_all()
    return await session.get(SemanticIndexState, doc_id)


async def test_first_enabled_mutation_creates_dirty_row(session: AsyncSession) -> None:
    await _set_semantic(session, enabled=True, indexing=True)
    assert await mark_document_dirty(
        session, 10, create_if_enabled=True, now=NOW
    )
    await session.commit()
    state = await _state(session, 10)
    assert state is not None
    assert state.dirty_seq == 1
    assert state.indexed_seq == 0
    assert state.cleanup_seq == 0
    assert state.first_dirty_at is not None
    assert state.last_dirty_at is not None
    assert state.attempts == 0
    assert state.last_error_code is None


async def test_untracked_mutation_while_disabled_creates_no_row(
    session: AsyncSession,
) -> None:
    await _set_semantic(session, enabled=True, indexing=False)
    assert not await mark_document_dirty(
        session, 11, create_if_enabled=True, now=NOW
    )
    await session.commit()
    assert await _state(session, 11) is None


async def test_tracked_mutation_while_disabled_increments_and_preserves_claim(
    session: AsyncSession,
) -> None:
    await _set_semantic(session, enabled=True, indexing=True)
    await mark_document_dirty(session, 12, create_if_enabled=True, now=NOW)
    await session.commit()
    token = await claim_document(
        session,
        12,
        target_seq=1,
        mode="full",
        now=NOW + timedelta(seconds=1),
        lease_seconds=120,
    )
    assert token is not None
    await session.commit()

    await _set_semantic(session, enabled=True, indexing=False)
    assert await mark_document_dirty(
        session,
        12,
        create_if_enabled=True,
        now=NOW + timedelta(seconds=2),
    )
    await session.commit()
    state = await _state(session, 12)
    assert state is not None
    assert state.dirty_seq == 2
    assert state.claim_token == token
    assert state.first_dirty_at is not None


async def test_title_style_create_if_enabled_false_only_updates_existing(
    session: AsyncSession,
) -> None:
    await _set_semantic(session, enabled=True, indexing=True)
    assert not await mark_document_dirty(
        session, 13, create_if_enabled=False, now=NOW
    )
    await session.commit()
    assert await _state(session, 13) is None

    await mark_document_dirty(session, 14, create_if_enabled=True, now=NOW)
    await session.commit()
    assert await mark_document_dirty(
        session, 14, create_if_enabled=False, now=NOW + timedelta(seconds=1)
    )
    await session.commit()
    state = await _state(session, 14)
    assert state is not None
    assert state.dirty_seq == 2


async def test_forced_deletion_tombstone_created_even_when_disabled(
    session: AsyncSession,
) -> None:
    await _set_semantic(session, enabled=False, indexing=False)
    assert await mark_document_dirty(
        session, 15, create_if_enabled=False, force=True, now=NOW
    )
    await session.commit()
    state = await _state(session, 15)
    assert state is not None
    assert state.dirty_seq == 1


async def test_repeated_mutations_coalesce_and_preserve_first_dirty_at(
    session: AsyncSession,
) -> None:
    await _set_semantic(session, enabled=True, indexing=True)
    times = [NOW + timedelta(seconds=index) for index in range(3)]
    for timestamp in times:
        assert await mark_document_dirty(
            session, 16, create_if_enabled=True, now=timestamp
        )
        await session.commit()
    rows = list((await session.execute(select(SemanticIndexState))).scalars())
    assert len(rows) == 1
    state = rows[0]
    assert state.dirty_seq == 3
    assert state.first_dirty_at == times[0].replace(tzinfo=None)
    assert state.last_dirty_at == times[2].replace(tzinfo=None)


async def test_insert_conflict_race_increments_existing_row(
    session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _set_semantic(session, enabled=True, indexing=True)
    await mark_document_dirty(session, 17, create_if_enabled=True, now=NOW)
    await session.commit()

    class _ZeroRows:
        rowcount = 0

    original_execute = session.execute
    calls = 0

    async def fake_execute(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _ZeroRows()
        return await original_execute(*args, **kwargs)

    monkeypatch.setattr(session, "execute", fake_execute)
    assert await mark_document_dirty(
        session, 17, create_if_enabled=True, now=NOW + timedelta(seconds=1)
    )
    await session.commit()
    monkeypatch.setattr(session, "execute", original_execute)
    state = await _state(session, 17)
    assert state is not None
    assert state.dirty_seq == 2


async def test_claim_is_single_winner_and_expired_lease_is_reclaimable(
    session: AsyncSession,
) -> None:
    await mark_document_dirty(
        session, 18, create_if_enabled=False, force=True, now=NOW
    )
    await session.commit()
    first = await claim_document(
        session,
        18,
        target_seq=1,
        mode="full",
        now=NOW,
        lease_seconds=120,
    )
    assert first is not None
    await session.commit()
    second = await claim_document(
        session,
        18,
        target_seq=1,
        mode="full",
        now=NOW,
        lease_seconds=120,
    )
    assert second is None
    await session.rollback()
    reclaim = await claim_document(
        session,
        18,
        target_seq=1,
        mode="full",
        now=NOW + timedelta(seconds=121),
        lease_seconds=120,
    )
    assert reclaim is not None
    await session.commit()
    state = await _state(session, 18)
    assert state is not None
    assert state.claim_token == reclaim


async def test_refresh_and_release_are_token_and_generation_fenced(
    session: AsyncSession,
) -> None:
    await mark_document_dirty(
        session, 19, create_if_enabled=False, force=True, now=NOW
    )
    await session.commit()
    token = await claim_document(
        session,
        19,
        target_seq=1,
        mode="full",
        now=NOW,
        lease_seconds=120,
    )
    assert token is not None
    await session.commit()
    assert not await refresh_claim(
        session,
        19,
        target_seq=1,
        token="wrong-token",
        now=NOW,
        lease_seconds=120,
    )
    await session.rollback()
    assert await refresh_claim(
        session,
        19,
        target_seq=1,
        token=token,
        now=NOW + timedelta(seconds=10),
        lease_seconds=120,
    )
    await session.commit()
    assert not await release_claim(
        session, 19, token="wrong-token", now=NOW
    )
    await session.rollback()
    assert await release_claim(session, 19, token=token, now=NOW)
    await session.commit()
    state = await _state(session, 19)
    assert state is not None
    assert state.claim_token is None


async def test_full_completion_is_fenced_and_cleanup_completion_is_partial(
    session: AsyncSession,
) -> None:
    await mark_document_dirty(
        session, 20, create_if_enabled=False, force=True, now=NOW
    )
    await session.commit()
    token = await claim_document(
        session,
        20,
        target_seq=1,
        mode="full",
        now=NOW,
        lease_seconds=120,
    )
    assert token is not None
    await session.commit()
    assert not await complete_full(
        session, 20, target_seq=1, token="wrong", now=NOW
    )
    await session.rollback()
    assert await complete_full(
        session, 20, target_seq=1, token=token, now=NOW
    )
    await session.commit()
    state = await _state(session, 20)
    assert state is not None
    assert state.indexed_seq == 1
    assert state.cleanup_seq == 1
    assert state.first_dirty_at is None
    assert state.last_dirty_at is None
    assert state.last_success_at is not None
    assert state.claim_token is None

    await mark_document_dirty(
        session, 20, create_if_enabled=False, force=True, now=NOW + timedelta(seconds=1)
    )
    await session.commit()
    token2 = await claim_document(
        session,
        20,
        target_seq=2,
        mode="cleanup",
        now=NOW + timedelta(seconds=1),
        lease_seconds=120,
    )
    assert token2 is not None
    await session.commit()
    assert await complete_cleanup(
        session, 20, target_seq=2, token=token2, now=NOW + timedelta(seconds=2)
    )
    await session.commit()
    state = await _state(session, 20)
    assert state is not None
    assert state.cleanup_seq == 2
    assert state.indexed_seq == 1
    assert state.first_dirty_at is not None
    assert state.last_success_at is not None
    assert state.claim_token is None


async def test_stale_completion_and_failure_do_not_overwrite_newer_generation(
    session: AsyncSession,
) -> None:
    await mark_document_dirty(
        session, 21, create_if_enabled=False, force=True, now=NOW
    )
    await session.commit()
    token = await claim_document(
        session,
        21,
        target_seq=1,
        mode="full",
        now=NOW,
        lease_seconds=120,
    )
    assert token is not None
    await session.commit()
    await mark_document_dirty(
        session, 21, create_if_enabled=False, force=True, now=NOW + timedelta(seconds=1)
    )
    await session.commit()
    assert not await complete_full(
        session, 21, target_seq=1, token=token, now=NOW + timedelta(seconds=2)
    )
    await session.rollback()
    assert not await record_failure(
        session,
        21,
        target_seq=1,
        token=token,
        now=NOW + timedelta(seconds=2),
        attempts_at_claim=0,
        debounce_s=10,
        error_code="timeout",
    )
    await session.rollback()
    state = await _state(session, 21)
    assert state is not None
    assert state.dirty_seq == 2
    assert state.indexed_seq == 0
    assert state.last_error_code is None
    assert state.attempts == 0


async def test_retry_backoff_formula_and_cap(session: AsyncSession) -> None:
    await mark_document_dirty(
        session, 22, create_if_enabled=False, force=True, now=NOW
    )
    await session.commit()
    token = await claim_document(
        session,
        22,
        target_seq=1,
        mode="full",
        now=NOW,
        lease_seconds=120,
    )
    assert token is not None
    await session.commit()
    assert await record_failure(
        session,
        22,
        target_seq=1,
        token=token,
        now=NOW,
        attempts_at_claim=0,
        debounce_s=10,
        error_code="timeout",
    )
    await session.commit()
    state = await _state(session, 22)
    assert state is not None
    assert state.attempts == 1
    assert state.last_error_code == "timeout"
    expected = NOW + timedelta(seconds=10)
    assert state.next_attempt_at == expected.replace(tzinfo=None)

    await mark_document_dirty(
        session, 23, create_if_enabled=False, force=True, now=NOW
    )
    await session.commit()
    token = await claim_document(
        session,
        23,
        target_seq=1,
        mode="full",
        now=NOW,
        lease_seconds=120,
    )
    assert token is not None
    await session.commit()
    assert await record_failure(
        session,
        23,
        target_seq=1,
        token=token,
        now=NOW,
        attempts_at_claim=20,
        debounce_s=10,
        error_code="x" * 100,
    )
    await session.commit()
    capped = await _state(session, 23)
    assert capped is not None
    assert capped.attempts == 1
    assert len(capped.last_error_code or "") <= 64
    assert capped.next_attempt_at == (NOW + timedelta(seconds=300)).replace(tzinfo=None)
