from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from scribe import db
from scribe.models import (
    AppSetting,
    Document,
    SemanticIndexState,
    Utterance,
)
from scribe.semantic import notify
from scribe.services import documents as documents_service
from scribe.services.documents import (
    HeadMovedError,
    ManualOpRequest,
    ManualReplaceRequest,
    edit_leases,
)

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}


@pytest.fixture(autouse=True)
def _reset_semantic_state(engine: AsyncEngine) -> Iterator[None]:
    del engine
    notify.reset_listeners()
    edit_leases.clear()
    yield
    notify.reset_listeners()
    edit_leases.clear()


def _sm() -> async_sessionmaker[AsyncSession]:
    return db.get_sessionmaker()


async def _set_semantic(
    *, enabled: bool, indexing: bool, session: AsyncSession | None = None
) -> None:
    if session is not None:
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
        return
    async with _sm()() as session:
        await _set_semantic(enabled=enabled, indexing=indexing, session=session)


async def _state(doc_id: int) -> SemanticIndexState | None:
    async with _sm()() as session:
        return await session.get(SemanticIndexState, doc_id)


async def _state_snapshot(doc_id: int) -> dict[str, Any] | None:
    async with _sm()() as session:
        state = await session.get(SemanticIndexState, doc_id)
        if state is None:
            return None
        return {
            column.name: getattr(state, column.name)
            for column in SemanticIndexState.__table__.columns
        }


async def _import_doc(markdown: str = "Alpha\n\nBeta\n") -> tuple[int, int, int]:
    async with _sm()() as session:
        doc = await documents_service.import_document(
            session, filename="doc.md", content=markdown, title="Doc"
        )
        detail = await documents_service.load_document_detail(session, doc.id)
        utterance = detail.utterances[-1]
        head_id = doc.head_version_id or 0
        return int(doc.id), head_id, int(utterance.id)


async def _add_utterance(
    doc_id: int, *, kind: str = "manual", status: str = "noop"
) -> int:
    async with _sm()() as session:
        seq = await documents_service.allocate_utterance_seq(session, doc_id)
        utterance = Utterance(
            document_id=doc_id,
            seq=seq,
            kind=kind,
            status=status,
            text="noop",
        )
        session.add(utterance)
        await session.commit()
        return int(utterance.id)


async def test_untracked_import_while_disabled_creates_no_row_or_wakeup() -> None:
    calls: list[int] = []
    notify.set_listener(calls.append)
    doc_id, _, _ = await _import_doc()
    assert await _state(doc_id) is None
    assert calls == []


async def test_hook_matrix_rows_and_wakeups() -> None:
    await _set_semantic(enabled=True, indexing=True)
    calls: list[int] = []
    notify.set_listener(calls.append)

    doc_id, head_id, _import_utterance_id = await _import_doc()
    state = await _state(doc_id)
    assert state is not None and state.dirty_seq == 1
    assert calls == [doc_id]

    async with _sm()() as session:
        detail = await documents_service.load_document_detail(session, doc_id)
        block_id = documents_service.parse_blocks(
            detail.head_version.content  # type: ignore[union-attr]
        )[0].id
        await documents_service.apply_manual_op(
            session,
            doc_id,
            ManualOpRequest(root=ManualReplaceRequest(
                id=block_id, md="Alpha changed", base_version_id=head_id
            )),
        )
    state = await _state(doc_id)
    assert state is not None and state.dirty_seq == 2
    assert calls == [doc_id, doc_id]

    async with _sm()() as session:
        detail = await documents_service.load_document_detail(session, doc_id)
        await documents_service.update_document_content(
            session,
            doc_id,
            f"# New head\n\n{detail.head_version.seq} content",  # type: ignore[union-attr]
            detail.head_version.id,  # type: ignore[union-attr]
        )
    state = await _state(doc_id)
    assert state is not None and state.dirty_seq == 3
    assert len(calls) == 3

    async with _sm()() as session:
        detail = await documents_service.load_document_detail(session, doc_id)
        versions = detail.versions
        await documents_service.restore_document_version(
            session,
            doc_id,
            versions[0].id,
            detail.head_version.id,  # type: ignore[union-attr]
        )
    state = await _state(doc_id)
    assert state is not None and state.dirty_seq == 4
    assert len(calls) == 4

    # Worker/reprocess commit paths both funnel through commit_version.
    for kind in ("speech", "reprocess"):
        async with _sm()() as session:
            doc = await documents_service.get_document(session, doc_id)
            head = await documents_service._get_head_version(session, doc)
            seq = await documents_service.allocate_utterance_seq(session, doc_id)
            utterance = Utterance(
                document_id=doc_id,
                seq=seq,
                kind=kind,
                status="pending",
                text="worker",
            )
            session.add(utterance)
            await session.flush()
            await session.commit()
            utterance_id = int(utterance.id)
            new_content = documents_service.serialize_blocks(
                documents_service.parse_blocks(head.content)  # type: ignore[union-attr]
            )
            await documents_service.commit_version(
                session,
                doc_id,
                head.id if head is not None else None,
                new_content,
                utterance_id,
                [],
            )
    state = await _state(doc_id)
    assert state is not None and state.dirty_seq == 6
    assert len(calls) == 6

    # Title patch updates tracked rows.
    async with _sm()() as session:
        await documents_service.update_document_title(session, doc_id, "Renamed")
    state = await _state(doc_id)
    assert state is not None and state.dirty_seq == 7

    # Parent rollback branch dirties and wakes.
    async with _sm()() as session:
        # Create a fresh manual-producing head to delete with parent.
        doc = await documents_service.get_document(session, doc_id)
        head = await documents_service._get_head_version(session, doc)
        seq = await documents_service.allocate_utterance_seq(session, doc_id)
        utterance = Utterance(
            document_id=doc_id, seq=seq, kind="manual", status="pending", text="m"
        )
        session.add(utterance)
        await session.flush()
        await session.commit()
        utt_id = int(utterance.id)
        await documents_service.commit_version(
            session,
            doc_id,
            head.id if head is not None else None,
            documents_service.serialize_blocks([]),
            utt_id,
            [],
        )
    before = (await _state(doc_id)).dirty_seq  # type: ignore[union-attr]
    responses_before = len(calls)
    async with _sm()() as session:
        await documents_service.delete_last_utterance(session, doc_id, utt_id)
    state = await _state(doc_id)
    assert state is not None and state.dirty_seq == before + 1
    assert len(calls) == responses_before + 1

    # Version-0 / no-parent rollback branch dirties too.
    version0_doc, _, version0_import_utterance = await _import_doc("Root")
    v0_before = (await _state(version0_doc)).dirty_seq  # type: ignore[union-attr]
    async with _sm()() as session:
        await documents_service.delete_last_utterance(
            session, version0_doc, version0_import_utterance
        )
    v0_state = await _state(version0_doc)
    assert v0_state is not None and v0_state.dirty_seq == v0_before + 1

    # produced is None branch does not change semantic state or wake.
    before_none = (await _state(doc_id)).dirty_seq  # type: ignore[union-attr]
    calls_before_none = len(calls)
    noop_id = await _add_utterance(doc_id)
    async with _sm()() as session:
        await documents_service.delete_last_utterance(session, doc_id, noop_id)
    state = await _state(doc_id)
    assert state is not None and state.dirty_seq == before_none
    assert len(calls) == calls_before_none


async def test_title_untracked_and_delete_tombstone_while_disabled() -> None:
    calls: list[int] = []
    notify.set_listener(calls.append)
    async with _sm()() as session:
        doc = await documents_service.create_document(session, "Untracked")
        doc_id = int(doc.id)
    assert await _state(doc_id) is None
    async with _sm()() as session:
        await documents_service.update_document_title(session, doc_id, "New title")
    assert await _state(doc_id) is None
    assert calls == []

    async with _sm()() as session:
        await documents_service.delete_document(session, doc_id)
    state = await _state(doc_id)
    assert state is not None and state.dirty_seq == 1
    assert calls == [doc_id]


async def test_sqlite_create_document_high_water_skips_deleted_tombstone() -> None:
    calls: list[int] = []
    notify.set_listener(calls.append)
    async with _sm()() as session:
        first = await documents_service.create_document(session, "First")
        first_id = int(first.id)
    async with _sm()() as session:
        last = await documents_service.create_document(session, "Last")
        last_id = int(last.id)
    assert last_id > first_id
    async with _sm()() as session:
        await documents_service.delete_document(session, last_id)
    tombstone_before = await _state_snapshot(last_id)
    assert tombstone_before is not None
    assert tombstone_before["dirty_seq"] == 1
    assert calls == [last_id]

    async with _sm()() as session:
        replacement = await documents_service.create_document(session, "Replacement")
        replacement_id = int(replacement.id)
    assert replacement_id > max(first_id, last_id)
    assert replacement_id != last_id
    assert replacement_id == last_id + 1
    assert await _state(replacement_id) is None
    assert await _state_snapshot(last_id) == tombstone_before
    assert calls == [last_id]

    async with _sm()() as session:
        await documents_service.update_document_title(
            session, replacement_id, "Renamed replacement"
        )
    assert await _state(replacement_id) is None
    assert await _state_snapshot(last_id) == tombstone_before

    async with _sm()() as session:
        replacement = await documents_service.get_document(session, replacement_id)
        assert replacement.head_version_id is not None
        await documents_service.update_document_content(
            session,
            replacement_id,
            "Replacement body changed while indexing is disabled",
            replacement.head_version_id,
        )
    assert await _state(replacement_id) is None
    assert await _state_snapshot(last_id) == tombstone_before
    assert calls == [last_id]


async def test_sqlite_import_document_high_water_skips_deleted_tombstone() -> None:
    async with _sm()() as session:
        first = await documents_service.create_document(session, "First")
        first_id = int(first.id)
    async with _sm()() as session:
        last = await documents_service.create_document(session, "Last")
        last_id = int(last.id)
    async with _sm()() as session:
        await documents_service.delete_document(session, last_id)
    tombstone_before = await _state_snapshot(last_id)
    assert tombstone_before is not None

    async with _sm()() as session:
        imported = await documents_service.import_document(
            session, filename="replacement.md", content="Replacement\n"
        )
        imported_id = int(imported.id)
    assert imported_id > max(first_id, last_id)
    assert imported_id == last_id + 1
    assert await _state(imported_id) is None
    assert await _state_snapshot(last_id) == tombstone_before

    async with _sm()() as session:
        third = await documents_service.create_document(session, "Third")
        third_id = int(third.id)
    assert third_id == imported_id + 1
    assert await _state(third_id) is None
    async with _sm()() as session:
        imported_again = await documents_service.import_document(
            session, filename="again.md", content="Again\n"
        )
        imported_again_id = int(imported_again.id)
    assert imported_again_id == third_id + 1
    assert await _state(imported_again_id) is None
    assert await _state_snapshot(last_id) == tombstone_before


async def test_tracked_mutation_while_paused_increments_row() -> None:
    await _set_semantic(enabled=True, indexing=True)
    calls: list[int] = []
    notify.set_listener(calls.append)
    doc_id, _, _ = await _import_doc()
    assert (await _state(doc_id)).dirty_seq == 1  # type: ignore[union-attr]
    await _set_semantic(enabled=True, indexing=False)
    async with _sm()() as session:
        await documents_service.import_document(
            session, filename="other.md", content="Other"
        )
    async with _sm()() as session:
        doc = await documents_service.get_document(session, doc_id)
        head = await documents_service._get_head_version(session, doc)
        seq = await documents_service.allocate_utterance_seq(session, doc_id)
        utterance = Utterance(
            document_id=doc_id, seq=seq, kind="manual", status="pending", text="x"
        )
        session.add(utterance)
        await session.flush()
        await session.commit()
        await documents_service.commit_version(
            session,
            doc_id,
            head.id if head is not None else None,
            documents_service.serialize_blocks([]),
            int(utterance.id),
            [],
        )
    state = await _state(doc_id)
    assert state is not None and state.dirty_seq == 2


async def test_failed_commit_leaves_no_new_generation_or_wakeup() -> None:
    await _set_semantic(enabled=True, indexing=True)
    calls: list[int] = []
    notify.set_listener(calls.append)
    doc_id, head_id, _ = await _import_doc()
    calls_before = len(calls)
    async with _sm()() as session:
        seq = await documents_service.allocate_utterance_seq(session, doc_id)
        utterance = Utterance(
            document_id=doc_id, seq=seq, kind="manual", status="pending", text="x"
        )
        session.add(utterance)
        await session.flush()
        await session.commit()
        utterance_id = int(utterance.id)
        with pytest.raises(HeadMovedError):
            await documents_service.commit_version(
                session,
                doc_id,
                head_id + 999,
                documents_service.serialize_blocks([]),
                utterance_id,
                [],
            )
        await session.rollback()
    state = await _state(doc_id)
    assert state is not None and state.dirty_seq == 1
    assert len(calls) == calls_before


async def test_rolled_back_outbox_write_is_atomic() -> None:
    await _set_semantic(enabled=True, indexing=True)
    async with _sm()() as session:
        doc = await documents_service.create_document(session, "Rollback")
        doc_id = int(doc.id)
        await session.rollback()
        # Simulate a mutation transaction that writes the outbox then rolls back.
        from scribe.semantic.outbox import mark_document_dirty

        assert await mark_document_dirty(
            session, doc_id, create_if_enabled=True
        )
        await session.rollback()
    assert await _state(doc_id) is None


async def test_failed_commit_rolls_back_outbox_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _set_semantic(enabled=True, indexing=True)
    doc_id, head_id, _ = await _import_doc()
    async with _sm()() as session:
        seq = await documents_service.allocate_utterance_seq(session, doc_id)
        utterance = Utterance(
            document_id=doc_id, seq=seq, kind="manual", status="pending", text="x"
        )
        session.add(utterance)
        await session.flush()
        await session.commit()
        utterance_id = int(utterance.id)
        original_commit = session.commit

        async def failing_commit() -> None:
            raise RuntimeError("commit failed")

        monkeypatch.setattr(session, "commit", failing_commit)
        with pytest.raises(RuntimeError):
            await documents_service.commit_version(
                session,
                doc_id,
                head_id,
                documents_service.serialize_blocks([]),
                utterance_id,
                [],
            )
        await session.rollback()
        monkeypatch.setattr(session, "commit", original_commit)
    state = await _state(doc_id)
    assert state is not None and state.dirty_seq == 1


async def test_copy_document_dirty_row_mirrors_import() -> None:
    calls: list[int] = []
    notify.set_listener(calls.append)
    async with _sm()() as session:
        source = await documents_service.create_document(session, "Source")
        source_id = int(source.id)

    # Indexing disabled: no dirty row and no wakeup for the copy.
    async with _sm()() as session:
        disabled_copy = await documents_service.copy_document(session, source_id)
        disabled_copy_id = int(disabled_copy.id)
    assert await _state(disabled_copy_id) is None
    assert calls == []

    # Indexing enabled: dirty row created in the copy transaction, with wakeup.
    await _set_semantic(enabled=True, indexing=True)
    enabled_calls: list[int] = []
    notify.set_listener(enabled_calls.append)
    async with _sm()() as session:
        enabled_copy = await documents_service.copy_document(session, source_id)
        enabled_copy_id = int(enabled_copy.id)
    state = await _state(enabled_copy_id)
    assert state is not None and state.dirty_seq == 1
    assert enabled_calls == [enabled_copy_id]


async def test_copy_failure_rolls_back_document_and_dirty_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _set_semantic(enabled=True, indexing=True)
    async with _sm()() as session:
        source = await documents_service.create_document(session, "Src")
        source_id = int(source.id)
    async with _sm()() as session:
        original_commit = session.commit

        async def failing_commit() -> None:
            raise RuntimeError("commit failed")

        monkeypatch.setattr(session, "commit", failing_commit)
        with pytest.raises(RuntimeError):
            await documents_service.copy_document(session, source_id)
        await session.rollback()
        monkeypatch.setattr(session, "commit", original_commit)

    async with _sm()() as session:
        count = int(
            await session.scalar(select(func.count()).select_from(Document)) or 0
        )
    assert count == 1
    assert await _state(source_id) is None


async def test_raising_listener_does_not_break_api(
    client: AsyncClient,
) -> None:
    await _set_semantic(enabled=True, indexing=True)

    def boom(_doc_id: int) -> None:
        raise RuntimeError("listener failed")

    notify.set_listener(boom)
    response = await client.post(
        "/api/documents/import",
        headers=JSON_HEADERS,
        json={"filename": "doc.md", "content": "Alpha\n"},
    )
    assert response.status_code == 200
    doc_id = response.json()["id"]
    state = await _state(doc_id)
    assert state is not None and state.dirty_seq == 1

    deleted = await client.delete(
        f"/api/documents/{doc_id}", headers=JSON_HEADERS
    )
    assert deleted.status_code == 204
