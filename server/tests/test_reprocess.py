"""Reprocess: reset+requeue worker flow, adaptive replays, REST, transfer."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import TEST_ADMIN_USERNAME, seeded_user_id
from httpx import AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from scribe import db
from scribe.db import Base
from scribe.doc.blocks import Block
from scribe.doc.ops import AppendOp, NoopOp, ReplaceOp, apply_ops
from scribe.llm.client import LlmError
from scribe.llm.editor import OPERATION_SCHEMAS_TEXT, EditorOutcome
from scribe.llm.manual_transfer import (
    MANUAL_TRANSFER_SYSTEM_PROMPT,
    ManualEditTransfer,
    ManualHunk,
    build_transfer_payload,
)
from scribe.models import Utterance, Version
from scribe.services import documents as documents_service
from scribe.services import worker as worker_service
from scribe.services.costs import LLM_QUOTA_UNITS_PER_USER_PER_HOUR, CostLimiter
from scribe.services.documents import (
    ManualOpRequest,
    edit_leases,
)
from scribe.services.events import Hub
from scribe.services.reprocess import (
    REPROCESS_TEXT,
    adapt_manual_edit,
)
from scribe.services.settings import LlmCredentials, LlmSettings
from scribe.services.worker import (
    WorkerManager,
    enqueue_reprocess,
    retry_failed_utterance,
)

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}

FAKE_CREDENTIALS = LlmCredentials(
    api_key="sk-reprocess-test-key",
    source="env",
    origin_matches=True,
    error_code=None,
)


@pytest.fixture
async def engine(tmp_path: Path) -> AsyncIterator[AsyncEngine]:
    eng = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'reprocess.sqlite'}",
        connect_args={"timeout": 30},
    )
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    db.set_engine(eng)
    try:
        yield eng
    finally:
        await db.dispose_engine()


@pytest.fixture(autouse=True)
def clear_shared_state() -> Any:
    edit_leases.clear()
    yield
    edit_leases.clear()


def _sessions() -> async_sessionmaker[AsyncSession]:
    return db.get_sessionmaker()


def _block(block_id: str, md: str, type_: str = "paragraph") -> Block:
    return Block(id=block_id, type=type_, md=md)  # type: ignore[arg-type]


# --- adapt_manual_edit ------------------------------------------------------


def test_adapt_manual_edit_exact() -> None:
    state = [_block("baaaaaaa", "Alpha"), _block("baaaaaab", "Beta")]
    after = [_block("baaaaaaa", "Alpha fixed"), _block("baaaaaab", "Beta")]
    blocks, method = adapt_manual_edit(state, state, after)
    assert method == "exact"
    assert blocks is not None
    assert [block.md for block in blocks] == ["Alpha fixed", "Beta"]


def test_adapt_manual_edit_mapped_insert_by_context() -> None:
    before = [_block("baaaaaaa", "Alpha"), _block("baaaaaab", "Beta")]
    after = [
        _block("baaaaaaa", "Alpha"),
        _block("baaaaaac", "Inserted"),
        _block("baaaaaab", "Beta"),
    ]
    state = [
        _block("baaaaaaa", "Alpha"),
        _block("baaaaaab", "Beta"),
        _block("baaaaaad", "Tail"),
    ]
    blocks, method = adapt_manual_edit(state, before, after)
    assert method == "mapped"
    assert blocks is not None
    assert [block.md for block in blocks] == [
        "Alpha",
        "Inserted",
        "Beta",
        "Tail",
    ]


def test_adapt_manual_edit_none_when_ambiguous() -> None:
    before = [_block("baaaaaaa", "Alpha"), _block("baaaaaab", "Beta")]
    after = [_block("baaaaaaa", "Alpha"), _block("baaaaaab", "Beta fixed")]
    state = [
        _block("baaaaaaa", "Alpha"),
        _block("baaaaaab", "Beta"),
        _block("baaaaaac", "Beta"),
    ]
    blocks, method = adapt_manual_edit(state, before, after)
    assert method == "none"
    assert blocks is None


# --- Worker helpers ---------------------------------------------------------


class StubEditor:
    def __init__(
        self,
        handler: Callable[
            [Sequence[Block], str, Sequence[str], LlmSettings],
            Awaitable[EditorOutcome] | EditorOutcome,
        ]
        | None = None,
    ) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def run(
        self,
        blocks: Sequence[Block | Mapping[str, Any]],
        replica: str,
        recent: Sequence[str],
        settings: LlmSettings,
        *,
        title: str | None = None,
    ) -> EditorOutcome:
        normalized = [
            block if isinstance(block, Block) else Block.model_validate(block)
            for block in blocks
        ]
        self.calls.append(
            {
                "blocks": normalized,
                "replica": replica,
                "recent": list(recent),
                "settings": settings,
                "title": title,
            }
        )
        if self._handler is None:
            return EditorOutcome(ops=[NoopOp()])
        result = self._handler(normalized, replica, recent, settings)
        if isinstance(result, EditorOutcome):
            return result
        return await result


class StubTransfer:
    def __init__(
        self,
        handler: Callable[
            [Sequence[Block], Sequence[ManualHunk], LlmSettings],
            Awaitable[EditorOutcome] | EditorOutcome,
        ]
        | None = None,
    ) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def transfer(
        self,
        blocks: Sequence[Block | Mapping[str, Any]],
        hunks: Sequence[ManualHunk],
        settings: LlmSettings,
        *,
        title: str | None = None,
    ) -> EditorOutcome:
        normalized = [
            block if isinstance(block, Block) else Block.model_validate(block)
            for block in blocks
        ]
        self.calls.append(
            {
                "blocks": normalized,
                "hunks": list(hunks),
                "settings": settings,
                "title": title,
            }
        )
        if self._handler is None:
            return EditorOutcome(ops=[NoopOp()])
        result = self._handler(normalized, hunks, settings)
        if isinstance(result, EditorOutcome):
            return result
        return await result


def _manager(
    sm: async_sessionmaker[AsyncSession],
    hub: Hub | None = None,
    *,
    editor: StubEditor | None = None,
    transfer: StubTransfer | None = None,
) -> WorkerManager:
    return WorkerManager(
        sessionmaker=sm,
        hub=hub if hub is not None else Hub(),
        editor=editor if editor is not None else StubEditor(),
        manual_transfer=transfer if transfer is not None else StubTransfer(),
        lease_poll_interval=0.005,
    )


async def _drain(manager: WorkerManager, doc_id: int) -> None:
    while await manager.process_next(doc_id):
        pass


async def _import_document(
    sm: async_sessionmaker[AsyncSession],
    markdown: str = "Alpha\n\nBeta\n",
    title: str = "Reprocess doc",
) -> tuple[int, documents_service.DocumentDetailOut]:
    owner_id = await seeded_user_id(sm, TEST_ADMIN_USERNAME)
    async with sm() as session:
        doc = await documents_service.import_document(
            session,
            filename="doc.md",
            content=markdown,
            title=title,
            owner_id=owner_id,
        )
        detail = await documents_service.get_document_detail_response(
            session, doc.id
        )
    return doc.id, detail


async def _create_document(
    sm: async_sessionmaker[AsyncSession], title: str = "Empty doc"
) -> int:
    owner_id = await seeded_user_id(sm, TEST_ADMIN_USERNAME)
    async with sm() as session:
        doc = await documents_service.create_document(session, title, owner_id=owner_id)
        return doc.id


async def _enqueue(
    sm: async_sessionmaker[AsyncSession],
    doc_id: int,
    text: str,
    *,
    kind: str = "speech",
    status: str = "applied",
) -> int:
    async with sm() as session:
        seq = await documents_service.allocate_utterance_seq(session, doc_id)
        utterance = Utterance(
            document_id=doc_id,
            seq=seq,
            kind=kind,
            status=status,
            text=text,
        )
        session.add(utterance)
        await session.commit()
        return int(utterance.id)


async def _apply_speech(
    sm: async_sessionmaker[AsyncSession],
    doc_id: int,
    text: str,
    md: str,
) -> tuple[int, int]:
    """Commit one applied speech utterance and its version via commit_version."""
    async with sm() as session:
        seq = await documents_service.allocate_utterance_seq(session, doc_id)
        utterance = Utterance(
            document_id=doc_id,
            seq=seq,
            kind="speech",
            status="pending",
            text=text,
        )
        session.add(utterance)
        await session.flush()
        doc = await documents_service.get_document(session, doc_id)
        assert doc.head_version_id is not None
        head = await session.get(Version, doc.head_version_id)
        assert head is not None
        op = AppendOp(md=md)
        blocks = apply_ops(documents_service.parse_blocks(head.content), [op])
        version = await documents_service.commit_version(
            session,
            doc_id,
            int(head.id),
            documents_service.serialize_blocks(blocks),
            utterance.id,
            [op],
        )
        return int(utterance.id), int(version.id)


async def _manual_edit(
    sm: async_sessionmaker[AsyncSession],
    doc_id: int,
    markdown: str,
) -> tuple[int, int]:
    """Apply a manual whole-document edit; returns (utterance_id, version_id)."""
    async with sm() as session:
        doc = await documents_service.get_document(session, doc_id)
        assert doc.head_version_id is not None
        version = await documents_service.update_document_content(
            session, doc_id, markdown, doc.head_version_id
        )
        return int(version.utterance_id), int(version.id)  # type: ignore[arg-type]


async def _restore(
    sm: async_sessionmaker[AsyncSession],
    doc_id: int,
    version_id: int,
) -> tuple[int, int]:
    async with sm() as session:
        version = await documents_service.restore_document_version(
            session, doc_id, version_id, None
        )
        return int(version.utterance_id), int(version.id)  # type: ignore[arg-type]


async def _utterance(
    sm: async_sessionmaker[AsyncSession], utterance_id: int
) -> dict[str, Any] | None:
    async with sm() as session:
        utterance = await session.get(Utterance, utterance_id)
        if utterance is None:
            return None
        return {
            "id": utterance.id,
            "seq": utterance.seq,
            "kind": utterance.kind,
            "status": utterance.status,
            "text": utterance.text,
            "understanding": utterance.understanding,
            "reasoning": utterance.reasoning,
            "error_code": utterance.error_code,
            "error_detail": utterance.error_detail,
            "llm_attempts": utterance.llm_attempts,
            "version_id": utterance.version_id,
            "ended_at": utterance.ended_at,
        }


async def _version(
    sm: async_sessionmaker[AsyncSession], version_id: int
) -> dict[str, Any] | None:
    async with sm() as session:
        version = await session.get(Version, version_id)
        if version is None:
            return None
        return {
            "id": version.id,
            "seq": version.seq,
            "utterance_id": version.utterance_id,
            "origin_utterance_id": version.origin_utterance_id,
            "content": version.content,
        }


async def _detail(
    sm: async_sessionmaker[AsyncSession], doc_id: int
) -> documents_service.DocumentDetailOut:
    async with sm() as session:
        return await documents_service.get_document_detail_response(
            session, doc_id
        )


async def _head_mds(
    sm: async_sessionmaker[AsyncSession], doc_id: int
) -> list[str]:
    detail = await _detail(sm, doc_id)
    assert detail.head_version is not None
    return [b["md"] for b in detail.head_version.content["blocks"]]


async def _version_count(
    sm: async_sessionmaker[AsyncSession], doc_id: int
) -> int:
    async with sm() as session:
        count = await session.scalar(
            select(func.count())
            .select_from(Version)
            .where(Version.document_id == doc_id)
        )
        return int(count or 0)


async def _drain_events(sub: Any) -> list[dict[str, Any]]:
    import asyncio

    events: list[dict[str, Any]] = []
    while sub.size > 0:
        events.append(await asyncio.wait_for(sub.get(), timeout=0.5))
    return events


def _appending_editor() -> StubEditor:
    def handler(
        _blocks: Sequence[Block],
        replica: str,
        _recent: Sequence[str],
        _s: LlmSettings,
    ) -> EditorOutcome:
        return EditorOutcome(
            ops=[AppendOp(md=f"replayed:{replica}")],
            understanding=f"replayed {replica}",
        )

    return StubEditor(handler)


# --- Reset + re-queue --------------------------------------------------------


async def test_reprocess_reset_detaches_and_requeues(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, detail = await _import_document(sm)
    assert detail.head_version is not None
    initial_id = detail.head_version_id
    s1_id, v1_id = await _apply_speech(sm, doc_id, "one", "M1")
    _s2_id, v2_id = await _apply_speech(sm, doc_id, "two", "M2")
    manual_id, mv_id = await _manual_edit(sm, doc_id, "Alpha\n\nBeta\n\nM1\n\nM2 fixed\n")
    restore_id, rv_id = await _restore(sm, doc_id, v1_id)
    empty_id = await _enqueue(sm, doc_id, "")
    proof_id = await _enqueue(sm, doc_id, "Вычитка", kind="proofread")

    hub = Hub()
    manager = _manager(sm, hub, editor=_appending_editor())
    sub = hub.subscribe(doc_id)
    async with sm() as session:
        row = await enqueue_reprocess(session, doc_id, manager=manager)
    assert row.text == REPROCESS_TEXT

    await manager.process_next(doc_id)

    row_after = await _utterance(sm, row.id)
    assert row_after is not None
    assert row_after["status"] == "applied"
    assert row_after["understanding"] == (
        "Документ возвращён к исходному состоянию. "
        "В очередь поставлено: реплик 2, ручных правок 1, "  # noqa: RUF001
        "восстановлений 1."
    )

    # The reset version carries the initial (seq-0) content.
    head_mds = await _head_mds(sm, doc_id)
    assert head_mds == ["Alpha", "Beta"]
    reset_version = await _version(sm, row_after["version_id"])
    assert reset_version is not None
    assert reset_version["utterance_id"] == row.id
    initial = await _version(sm, initial_id)
    assert initial is not None
    assert reset_version["seq"] == initial["seq"] + 5

    # Old versions are detached and keep their origin.
    for version_id, origin in (
        (v1_id, s1_id),
        (v2_id, _s2_id),
        (mv_id, manual_id),
        (rv_id, restore_id),
    ):
        stored = await _version(sm, version_id)
        assert stored is not None
        assert stored["utterance_id"] is None
        assert stored["origin_utterance_id"] == origin

    # Replayable rows are back to pending with cleared fields.
    for utterance_id in (s1_id, _s2_id, manual_id, restore_id):
        stored = await _utterance(sm, utterance_id)
        assert stored is not None
        assert stored["status"] == "pending"
        assert stored["version_id"] is None
        assert stored["understanding"] is None
        assert stored["error_code"] is None
        assert stored["ended_at"] is None

    # Untouched: empty-text speech, proofread, the seq-0 version.
    empty_row = await _utterance(sm, empty_id)
    assert empty_row is not None and empty_row["status"] == "applied"
    proof_row = await _utterance(sm, proof_id)
    assert proof_row is not None and proof_row["status"] == "applied"
    assert initial["origin_utterance_id"] is None

    events = await _drain_events(sub)
    types = [event["type"] for event in events]
    assert "version" in types
    utterance_events = [e for e in events if e["type"] == "utterance"]
    event_ids = {e["id"] for e in utterance_events}
    assert {row.id, s1_id, _s2_id, manual_id, restore_id} <= event_ids


async def test_reprocess_live_versions_in_seq_order(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, _imported = await _import_document(sm)
    s1_id, _v1 = await _apply_speech(sm, doc_id, "first replica", "Old 1")
    s2_id, _v2 = await _apply_speech(sm, doc_id, "second replica", "Old 2")

    editor = _appending_editor()
    manager = _manager(sm, editor=editor)
    async with sm() as session:
        row = await enqueue_reprocess(session, doc_id, manager=manager)
    await _drain(manager, doc_id)

    assert [call["replica"] for call in editor.calls] == [
        "first replica",
        "second replica",
    ]
    # The second replica saw the first replay's committed version.
    assert [b.md for b in editor.calls[1]["blocks"]] == [
        "Alpha",
        "Beta",
        "replayed:first replica",
    ]

    assert await _head_mds(sm, doc_id) == [
        "Alpha",
        "Beta",
        "replayed:first replica",
        "replayed:second replica",
    ]
    # seq0 + 2 old + reset + 2 replayed = 6 versions.
    assert await _version_count(sm, doc_id) == 6

    s1 = await _utterance(sm, s1_id)
    s2 = await _utterance(sm, s2_id)
    assert s1 is not None and s2 is not None
    assert s1["status"] == "applied" and s1["version_id"] is not None
    assert s2["status"] == "applied" and s2["version_id"] is not None
    assert s1["understanding"] == "replayed first replica"

    # Edits shown per utterance come only from its CURRENT version.
    doc_detail = await _detail(sm, doc_id)
    s1_out = next(u for u in doc_detail.utterances if u.id == s1_id)
    assert [e.op["op"] for e in s1_out.edits] == ["append"]
    assert s1_out.edits[0].op["md"] == "replayed:first replica"
    row_out = next(u for u in doc_detail.utterances if u.id == row.id)
    assert row_out.status == "applied"
    assert [e.op["op"] for e in row_out.edits] == ["delete", "delete"]


async def test_reprocess_manual_exact_and_noop_before_equals_after(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    # A noop replica: replay leaves the document at the manual edit's
    # parent content -> the exact path applies.
    noop_id = await _enqueue(sm, doc_id, "noop replica")
    m_exact, _ = await _manual_edit(sm, doc_id, "Alpha\n\nBeta exact\n")
    m_noop, _ = await _manual_edit(sm, doc_id, "Alpha\n\nBeta exact\n")

    manager = _manager(sm, editor=StubEditor())  # editor returns noop
    async with sm() as session:
        await enqueue_reprocess(session, doc_id, manager=manager)
    await _drain(manager, doc_id)

    noop_row = await _utterance(sm, noop_id)
    assert noop_row is not None and noop_row["status"] == "noop"
    exact_row = await _utterance(sm, m_exact)
    assert exact_row is not None
    assert exact_row["status"] == "applied"
    assert exact_row["understanding"] == "Правка перенесена без изменений"
    noop_manual = await _utterance(sm, m_noop)
    assert noop_manual is not None
    assert noop_manual["status"] == "noop"
    assert noop_manual["understanding"] == "Правка уже учтена"
    assert await _head_mds(sm, doc_id) == ["Alpha", "Beta exact"]


async def test_reprocess_manual_mapped(engine: AsyncEngine) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    await _apply_speech(sm, doc_id, "add tail", "Old tail")
    manual_id, _ = await _manual_edit(
        sm, doc_id, "Alpha\n\nBeta fixed\n\nOld tail\n"
    )

    manager = _manager(sm, editor=_appending_editor())
    async with sm() as session:
        await enqueue_reprocess(session, doc_id, manager=manager)
    await _drain(manager, doc_id)

    row = await _utterance(sm, manual_id)
    assert row is not None
    assert row["status"] == "applied"
    assert row["understanding"] == "Правка перенесена по совпадению текста"
    assert await _head_mds(sm, doc_id) == [
        "Alpha",
        "Beta fixed",
        "replayed:add tail",
    ]


async def test_reprocess_manual_llm_transfer(engine: AsyncEngine) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    await _apply_speech(sm, doc_id, "wipe", "New")
    manual_id, _ = await _manual_edit(
        sm, doc_id, "Alpha\n\nBeta fixed\n\nNew\n"
    )

    def editor(
        blocks: Sequence[Block],
        _replica: str,
        _recent: Sequence[str],
        _s: LlmSettings,
    ) -> EditorOutcome:
        # The replay wipes the document so the edit cannot be mapped.
        return EditorOutcome(
            ops=[
                ReplaceOp(id=blocks[0].id, md="Fresh"),
                ReplaceOp(id=blocks[1].id, md="Start"),
            ]
        )

    def transfer(
        blocks: Sequence[Block],
        _hunks: Sequence[ManualHunk],
        _s: LlmSettings,
    ) -> EditorOutcome:
        return EditorOutcome(
            ops=[ReplaceOp(id=blocks[0].id, md="Fresh fixed")],
            understanding="перенёс замену",
        )

    transfer_stub = StubTransfer(transfer)
    manager = _manager(
        sm, editor=StubEditor(editor), transfer=transfer_stub
    )
    async with sm() as session:
        await enqueue_reprocess(session, doc_id, manager=manager)
    await _drain(manager, doc_id)

    assert len(transfer_stub.calls) == 1
    assert [b.md for b in transfer_stub.calls[0]["blocks"]] == [
        "Fresh",
        "Start",
    ]
    row = await _utterance(sm, manual_id)
    assert row is not None
    assert row["status"] == "applied"
    assert row["understanding"] == (
        "Правка перенесена через LLM: перенёс замену"
    )
    assert await _head_mds(sm, doc_id) == ["Fresh fixed", "Start"]


async def test_reprocess_manual_llm_noop_and_failure_retry(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    await _apply_speech(sm, doc_id, "wipe", "New")
    m_noop, _ = await _manual_edit(sm, doc_id, "Alpha\n\nBeta noop\n\nNew\n")
    m_fail, _ = await _manual_edit(sm, doc_id, "Alpha\n\nBeta fail\n\nNew\n")
    later, _ = await _apply_speech(sm, doc_id, "later", "Later")

    def editor(
        blocks: Sequence[Block],
        replica: str,
        _recent: Sequence[str],
        _s: LlmSettings,
    ) -> EditorOutcome:
        if replica == "wipe":
            return EditorOutcome(
                ops=[
                    ReplaceOp(id=blocks[0].id, md="Fresh"),
                    ReplaceOp(id=blocks[1].id, md="Start"),
                ]
            )
        return EditorOutcome(ops=[AppendOp(md=f"replayed:{replica}")])

    state = {"calls": 0}

    def transfer(
        blocks: Sequence[Block],
        _hunks: Sequence[ManualHunk],
        _s: LlmSettings,
    ) -> EditorOutcome:
        state["calls"] += 1
        if state["calls"] == 1:
            return EditorOutcome(ops=[NoopOp()])
        if state["calls"] == 2:
            return EditorOutcome(
                error=LlmError("llm_timeout", retryable=True, detail="slow")
            )
        return EditorOutcome(
            ops=[ReplaceOp(id=blocks[0].id, md="Fresh retried")],
            understanding="перенёс",
        )

    transfer_stub = StubTransfer(transfer)
    manager = _manager(
        sm, editor=StubEditor(editor), transfer=transfer_stub
    )
    async with sm() as session:
        await enqueue_reprocess(session, doc_id, manager=manager)
    await _drain(manager, doc_id)

    noop_row = await _utterance(sm, m_noop)
    assert noop_row is not None
    assert noop_row["status"] == "noop"
    assert noop_row["understanding"] == "Правка уже учтена"

    fail_row = await _utterance(sm, m_fail)
    assert fail_row is not None
    assert fail_row["status"] == "failed"
    assert fail_row["error_code"] == "llm_timeout"

    # The queue continued: the later replica was still replayed.
    later_row = await _utterance(sm, later)
    assert later_row is not None and later_row["status"] == "applied"

    # Retry re-runs the adaptive path; the transfer now succeeds.
    async with sm() as session:
        retried = await retry_failed_utterance(
            session, doc_id, m_fail, manager=manager, wake=False
        )
    assert retried.status == "pending"
    await _drain(manager, doc_id)
    fail_final = await _utterance(sm, m_fail)
    assert fail_final is not None
    assert fail_final["status"] == "applied"
    assert fail_final["understanding"] == "Правка перенесена через LLM: перенёс"
    assert await _head_mds(sm, doc_id) == [
        "Fresh retried",
        "Start",
        "replayed:later",
    ]


async def test_reprocess_restore_maps_to_replayed_version(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    s1_id, v1_id = await _apply_speech(sm, doc_id, "one", "M1")
    _s2, _v2 = await _apply_speech(sm, doc_id, "two", "M2")
    restore_id, _rv = await _restore(sm, doc_id, v1_id)

    manager = _manager(sm, editor=_appending_editor())
    async with sm() as session:
        await enqueue_reprocess(session, doc_id, manager=manager)
    await _drain(manager, doc_id)

    s1 = await _utterance(sm, s1_id)
    assert s1 is not None and s1["status"] == "applied"
    row = await _utterance(sm, restore_id)
    assert row is not None
    assert row["status"] == "applied"
    assert row["understanding"] == (
        f"Восстановлено состояние после реплики #{s1['seq']}"
    )
    # The restore committed s1's REPLAYED version content, not the stored one.
    assert await _head_mds(sm, doc_id) == [
        "Alpha",
        "Beta",
        "replayed:one",
    ]


async def test_reprocess_restore_to_initial(engine: AsyncEngine) -> None:
    sm = _sessions()
    doc_id, detail = await _import_document(sm)
    initial_id = detail.head_version_id
    assert initial_id is not None
    await _apply_speech(sm, doc_id, "one", "M1")
    restore_id, _rv = await _restore(sm, doc_id, initial_id)

    manager = _manager(sm, editor=_appending_editor())
    async with sm() as session:
        await enqueue_reprocess(session, doc_id, manager=manager)
    await _drain(manager, doc_id)

    row = await _utterance(sm, restore_id)
    assert row is not None
    assert row["status"] == "applied"
    assert row["understanding"] == "Восстановлено исходное состояние"
    assert await _head_mds(sm, doc_id) == ["Alpha", "Beta"]


async def test_reprocess_restore_unmatched_falls_back(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    await _apply_speech(sm, doc_id, "one", "M1")
    # A restore row whose stored version content matches nothing earlier.
    async with sm() as session:
        seq = await documents_service.allocate_utterance_seq(session, doc_id)
        utterance = Utterance(
            document_id=doc_id,
            seq=seq,
            kind="restore",
            status="pending",
            text="Восстановление версии 0",
        )
        session.add(utterance)
        await session.flush()
        doc = await documents_service.get_document(session, doc_id)
        head = await session.get(Version, doc.head_version_id)  # type: ignore[arg-type]
        assert head is not None
        blocks = [
            _block("baaaaaaa", "Alpha"),
            _block("baaaaaab", "Beta"),
            _block("baaaaaac", "M1"),
            _block("baaaaaad", "From restore"),
        ]
        version = await documents_service.commit_version(
            session,
            doc_id,
            int(head.id),
            documents_service.serialize_blocks(blocks),
            utterance.id,
            [AppendOp(md="From restore")],
        )
        restore_id, rv_id = int(utterance.id), int(version.id)

    transfer = StubTransfer(
        lambda blocks, _hunks, _s: EditorOutcome(
            ops=[AppendOp(md="From restore")],
            understanding="перенёс восстановление",
        )
    )
    manager = _manager(sm, editor=_appending_editor(), transfer=transfer)
    async with sm() as session:
        await enqueue_reprocess(session, doc_id, manager=manager)
    await _drain(manager, doc_id)

    row = await _utterance(sm, restore_id)
    assert row is not None
    assert row["status"] == "applied"
    old = await _version(sm, rv_id)
    assert old is not None
    assert old["origin_utterance_id"] == restore_id
    # Nothing earlier exports the same content and the old edit cannot be
    # mapped onto the replayed state, so it fell back to the LLM transfer.
    assert len(transfer.calls) == 1
    assert row["understanding"] == (
        "Правка перенесена через LLM: перенёс восстановление"
    )
    assert await _head_mds(sm, doc_id) == [
        "Alpha",
        "Beta",
        "replayed:one",
        "From restore",
    ]


async def test_reprocess_user_manual_edit_mid_pass_preserved(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    await _apply_speech(sm, doc_id, "replica", "Old")

    fired = False

    async def handler(
        _blocks: Sequence[Block],
        _replica: str,
        _recent: Sequence[str],
        _settings: LlmSettings,
    ) -> EditorOutcome:
        nonlocal fired
        if not fired:
            fired = True
            async with sm() as session:
                doc = await documents_service.get_document(session, doc_id)
                head = await session.get(Version, doc.head_version_id)  # type: ignore[arg-type]
                alpha_id = documents_service.parse_blocks(head.content)[0].id  # type: ignore[union-attr]
                await documents_service.apply_manual_op(
                    session,
                    doc_id,
                    ManualOpRequest.model_validate(
                        {
                            "op": "replace",
                            "id": alpha_id,
                            "md": "Alpha edited",
                            "base_version_id": head.id,  # type: ignore[union-attr]
                        }
                    ),
                )
        return EditorOutcome(ops=[AppendOp(md="replayed:replica")])

    manager = _manager(sm, editor=StubEditor(handler))
    async with sm() as session:
        await enqueue_reprocess(session, doc_id, manager=manager)
    await _drain(manager, doc_id)

    assert await _head_mds(sm, doc_id) == [
        "Alpha edited",
        "Beta",
        "replayed:replica",
    ]


async def test_reprocess_speech_failure_marks_row_and_continues(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    s1_id, _ = await _apply_speech(sm, doc_id, "bad", "M1")
    s2_id, _ = await _apply_speech(sm, doc_id, "good", "M2")

    def editor(
        _blocks: Sequence[Block],
        replica: str,
        _recent: Sequence[str],
        _s: LlmSettings,
    ) -> EditorOutcome:
        if replica == "bad":
            return EditorOutcome(
                error=LlmError(
                    "llm_invalid_output", retryable=False, detail="bad"
                )
            )
        return EditorOutcome(ops=[AppendOp(md=f"replayed:{replica}")])

    manager = _manager(sm, editor=StubEditor(editor))
    async with sm() as session:
        await enqueue_reprocess(session, doc_id, manager=manager)
    await _drain(manager, doc_id)

    s1 = await _utterance(sm, s1_id)
    s2 = await _utterance(sm, s2_id)
    assert s1 is not None
    assert s1["status"] == "failed"
    assert s1["error_code"] == "llm_invalid_output"
    assert s2 is not None and s2["status"] == "applied"
    assert await _head_mds(sm, doc_id) == ["Alpha", "Beta", "replayed:good"]


async def test_reprocess_second_pass_resolves_origins(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    s1_id, v1_id = await _apply_speech(sm, doc_id, "one", "M1")
    await _apply_speech(sm, doc_id, "two", "M2")
    restore_id, _rv = await _restore(sm, doc_id, v1_id)

    manager = _manager(sm, editor=_appending_editor())
    for _ in range(2):
        async with sm() as session:
            await enqueue_reprocess(session, doc_id, manager=manager)
        await _drain(manager, doc_id)

    s1 = await _utterance(sm, s1_id)
    restore = await _utterance(sm, restore_id)
    assert s1 is not None and s1["status"] == "applied"
    assert restore is not None and restore["status"] == "applied"
    assert restore["understanding"] == (
        f"Восстановлено состояние после реплики #{s1['seq']}"
    )
    assert await _head_mds(sm, doc_id) == ["Alpha", "Beta", "replayed:one"]


async def test_reprocess_pending_rows_survive_crash(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    s1_id, _ = await _apply_speech(sm, doc_id, "one", "M1")

    manager = _manager(sm, editor=_appending_editor())
    async with sm() as session:
        await enqueue_reprocess(session, doc_id, manager=manager)
    # Only the reset runs; the re-queued replica stays pending.
    await manager.process_next(doc_id)
    s1 = await _utterance(sm, s1_id)
    assert s1 is not None and s1["status"] == "pending"

    # A new manager (crash recovery) picks the document up.
    recovered = _manager(sm, editor=_appending_editor())
    doc_ids = await recovered.recover()
    assert doc_id in doc_ids
    await _drain(recovered, doc_id)

    s1_final = await _utterance(sm, s1_id)
    assert s1_final is not None and s1_final["status"] == "applied"
    assert await _head_mds(sm, doc_id) == ["Alpha", "Beta", "replayed:one"]


# --- Enqueue / REST ----------------------------------------------------------


async def test_reprocess_enqueue_validations(engine: AsyncEngine) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    await _apply_speech(sm, doc_id, "replica", "M1")
    async with sm() as session:
        row = await enqueue_reprocess(session, doc_id, wake=False)
        assert row.kind == "reprocess"
        with pytest.raises(worker_service.UtteranceStateError) as exc:
            await enqueue_reprocess(session, doc_id, wake=False)
        assert exc.value.code == "document_busy"

    empty_doc = await _create_document(sm)
    async with sm() as session:
        with pytest.raises(documents_service.DocumentValidationError) as err:
            await enqueue_reprocess(session, empty_doc, wake=False)
        assert err.value.code == "nothing_to_reprocess"

    async with sm() as session:
        with pytest.raises(documents_service.DocumentNotFoundError):
            await enqueue_reprocess(session, 424242, wake=False)


async def test_reprocess_enqueue_document_busy_statuses(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    await _apply_speech(sm, doc_id, "done", "M1")
    for busy_status in ("collecting", "pending", "processing"):
        busy_id = await _enqueue(sm, doc_id, "busy", status=busy_status)
        async with sm() as session:
            with pytest.raises(worker_service.UtteranceStateError) as exc:
                await enqueue_reprocess(session, doc_id, wake=False)
            assert exc.value.code == "document_busy"
            row = await session.get(Utterance, busy_id)
            assert row is not None
            row.status = "applied"
            await session.commit()


async def test_endpoint_missing_document_returns_404(
    client: AsyncClient,
) -> None:
    response = await client.post(
        "/api/documents/999999/reprocess", headers=JSON_HEADERS
    )
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "document_not_found"


async def test_endpoint_nothing_to_reprocess_returns_422(
    client: AsyncClient,
) -> None:
    sm = _sessions()
    doc_id = await _create_document(sm)
    response = await client.post(
        f"/api/documents/{doc_id}/reprocess", headers=JSON_HEADERS
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "nothing_to_reprocess"


async def test_endpoint_document_busy_returns_409(client: AsyncClient) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    await _apply_speech(sm, doc_id, "replica", "M1")
    await _enqueue(sm, doc_id, "busy", status="pending")
    response = await client.post(
        f"/api/documents/{doc_id}/reprocess", headers=JSON_HEADERS
    )
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "document_busy"


async def test_endpoint_valid_post_returns_row(client: AsyncClient) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    await _apply_speech(sm, doc_id, "replica", "M1")
    response = await client.post(
        f"/api/documents/{doc_id}/reprocess", headers=JSON_HEADERS
    )
    assert response.status_code == 200, response.text
    rows = [
        item
        for item in response.json()["utterances"]
        if item["kind"] == "reprocess"
    ]
    assert len(rows) == 1
    assert rows[0]["status"] == "pending"
    assert rows[0]["text"] == REPROCESS_TEXT


# --- LLM admission quota (stage 073) ------------------------------------------


async def _acting_user_id(sm: async_sessionmaker[AsyncSession]) -> int:
    user_id = await seeded_user_id(sm, TEST_ADMIN_USERNAME)
    assert user_id is not None
    return user_id


async def _reprocess_row_count(
    sm: async_sessionmaker[AsyncSession], doc_id: int
) -> int:
    async with sm() as session:
        count = await session.scalar(
            select(func.count())
            .select_from(Utterance)
            .where(Utterance.document_id == doc_id, Utterance.kind == "reprocess")
        )
        return int(count or 0)


async def test_reprocess_quota_charges_replayable_row_count(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    await _apply_speech(sm, doc_id, "first replica", "M1")
    await _apply_speech(sm, doc_id, "second replica", "M2")
    limiter = CostLimiter()
    monkeypatch.setattr(worker_service.worker_manager, "_cost_limiter", limiter)
    user_id = await _acting_user_id(sm)
    # 238 prefilled + exactly 2 replayable rows reaches the 240 cap exactly.
    limiter.admit_llm(user_id, LLM_QUOTA_UNITS_PER_USER_PER_HOUR - 2)

    response = await client.post(
        f"/api/documents/{doc_id}/reprocess", headers=JSON_HEADERS
    )

    assert response.status_code == 200, response.text
    # The admission consumed 2 units (the replayable row count), not merely 1.
    assert not limiter.try_admit_llm(user_id)
    assert limiter.try_admit_llm(user_id + 1)


async def test_reprocess_quota_rejection_before_row_or_wake(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    await _apply_speech(sm, doc_id, "first replica", "M1")
    await _apply_speech(sm, doc_id, "second replica", "M2")
    limiter = CostLimiter()
    monkeypatch.setattr(worker_service.worker_manager, "_cost_limiter", limiter)
    user_id = await _acting_user_id(sm)
    # 239 prefilled leaves only 1 unit; the reprocess needs 2.
    limiter.admit_llm(user_id, LLM_QUOTA_UNITS_PER_USER_PER_HOUR - 1)

    response = await client.post(
        f"/api/documents/{doc_id}/reprocess", headers=JSON_HEADERS
    )

    assert response.status_code == 429
    assert response.json()["detail"] == {"code": "quota_exceeded"}
    assert await _reprocess_row_count(sm, doc_id) == 0
    assert worker_service.worker_manager.active_worker_documents() == []


# --- manual_transfer module --------------------------------------------------


def _transfer_reply(operations: list[dict[str, Any]]) -> httpx.Response:
    content = json.dumps(
        {"understanding": "Перенёс правку", "operations": operations},
        ensure_ascii=False,
    )
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ]
        },
    )


def _request_payload(request: httpx.Request) -> dict[str, Any]:
    return json.loads(request.content.decode("utf-8"))


async def test_manual_edit_transfer_payload_and_prompt() -> None:
    blocks = [
        _block("baaaaaaa", "Alpha"),
        _block("baaaaaab", "Beta"),
    ]
    hunks = [
        ManualHunk(
            before=["Alpha"],
            after=["Alpha fixed"],
            context_before=None,
            context_after="Beta",
        )
    ]
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _transfer_reply(
            [{"op": "replace", "id": "baaaaaaa", "md": "Alpha fixed"}]
        )

    async def resolver() -> LlmCredentials:
        return FAKE_CREDENTIALS

    transfer = ManualEditTransfer(
        credentials_resolver=resolver,
        transport=httpx.MockTransport(handler),
    )
    outcome = await transfer.transfer(
        blocks, hunks, LlmSettings(), title="Doc title"
    )
    assert outcome.error is None
    assert [op.op for op in outcome.ops] == ["replace"]

    assert len(requests) == 1
    body = _request_payload(requests[0])
    messages = body["messages"]
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == MANUAL_TRANSFER_SYSTEM_PROMPT
    assert OPERATION_SCHEMAS_TEXT in MANUAL_TRANSFER_SYSTEM_PROMPT
    user_payload = json.loads(messages[1]["content"])
    assert user_payload == build_transfer_payload(
        blocks, hunks, title="Doc title"
    )
    assert user_payload["document"]["title"] == "Doc title"
    assert user_payload["document"]["blocks"] == [
        {"id": "baaaaaaa", "type": "paragraph", "md": "Alpha"},
        {"id": "baaaaaab", "type": "paragraph", "md": "Beta"},
    ]
    assert user_payload["manual_edit"]["hunks"] == [
        {
            "before": ["Alpha"],
            "after": ["Alpha fixed"],
            "context_before": None,
            "context_after": "Beta",
        }
    ]
    assert "replica" not in user_payload
    assert "recent_replicas" not in user_payload


async def test_manual_edit_transfer_corrective_retry() -> None:
    blocks = [_block("baaaaaaa", "Alpha")]
    hunks = [
        ManualHunk(
            before=["Alpha"],
            after=["Alpha fixed"],
            context_before=None,
            context_after=None,
        )
    ]
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return _transfer_reply([{"op": "bogus_op"}])
        return _transfer_reply(
            [{"op": "replace", "id": "baaaaaaa", "md": "Alpha fixed"}]
        )

    async def resolver() -> LlmCredentials:
        return FAKE_CREDENTIALS

    transfer = ManualEditTransfer(
        credentials_resolver=resolver,
        transport=httpx.MockTransport(handler),
    )
    outcome = await transfer.transfer(
        blocks, hunks, LlmSettings(), title=None
    )
    assert outcome.error is None
    assert len(requests) == 2
    assert [op.op for op in outcome.ops] == ["replace"]
