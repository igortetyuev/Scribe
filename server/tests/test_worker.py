from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from conftest import TEST_ADMIN_USERNAME, seed_auth_user, seeded_user_id
from httpx import AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from scribe import db
from scribe.config import get_settings
from scribe.db import Base
from scribe.doc.blocks import Block
from scribe.doc.ops import (
    AppendOp,
    NoopOp,
    Operation,
    ReplaceOp,
)
from scribe.llm import editor as editor_module
from scribe.llm.client import ChatResult, LlmError
from scribe.llm.editor import EditorOutcome
from scribe.models import Utterance, Version
from scribe.services import documents as documents_service
from scribe.services import worker as worker_service
from scribe.services.costs import (
    LLM_QUOTA_UNITS_PER_USER_PER_HOUR,
    MAX_CONCURRENT_LLM_OPERATIONS,
    CostLimiter,
    QuotaExceededError,
)
from scribe.services.documents import (
    ManualOpRequest,
    edit_leases,
)
from scribe.services.events import Hub
from scribe.services.settings import (
    LlmSettings,
    LlmUpdate,
    SettingsUpdate,
    set_llm_key,
    update_settings,
)
from scribe.services.worker import (
    MAX_ACTIVE_DOCUMENT_WORKERS,
    WorkerManager,
    claim_next_utterance,
    enqueue_auto_proofread,
    enqueue_proofread,
    enqueue_reprocess,
    enqueue_text_utterance,
    retry_failed_utterance,
    try_claim_utterance,
)

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}


@pytest.fixture
async def engine(tmp_path: Path) -> AsyncIterator[AsyncEngine]:
    eng = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'worker.sqlite'}",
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


def _acquire_lease(doc_id: int) -> str:
    token, ttl = documents_service.edit_leases.acquire(doc_id)
    assert ttl == documents_service.EDIT_LEASE_TTL_SECONDS
    return token


def _outcome(
    ops: Sequence[Operation],
    *,
    understanding: str | None = "understood",
    reasoning: str | None = None,
    attempts: list[str] | None = None,
    error: LlmError | None = None,
) -> EditorOutcome:
    return EditorOutcome(
        understanding=understanding,
        reasoning=reasoning,
        ops=list(ops),
        attempts=attempts if attempts is not None else ["raw"],
        error=error,
    )


class StubEditor:
    def __init__(
        self,
        handler: Callable[
            [Sequence[Block], str, Sequence[str], LlmSettings],
            Awaitable[EditorOutcome] | EditorOutcome,
        ],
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
        result = self._handler(normalized, replica, recent, settings)
        if isinstance(result, EditorOutcome):
            return result
        return await result


def _sessions() -> async_sessionmaker[AsyncSession]:
    return db.get_sessionmaker()


async def _create_document(sm: async_sessionmaker[AsyncSession]) -> tuple[int, int]:
    owner_id = await seeded_user_id(sm, TEST_ADMIN_USERNAME)
    async with sm() as session:
        doc = await documents_service.create_document(
            session, "Worker doc", owner_id=owner_id
        )
        return doc.id, int(doc.head_version_id or 0)


async def _import_document(
    sm: async_sessionmaker[AsyncSession], markdown: str = "Alpha\n\nBeta\n"
) -> tuple[int, documents_service.DocumentDetailOut]:
    owner_id = await seeded_user_id(sm, TEST_ADMIN_USERNAME)
    async with sm() as session:
        doc = await documents_service.import_document(
            session,
            filename="doc.md",
            content=markdown,
            title="Worker doc",
            owner_id=owner_id,
        )
        detail = await documents_service.get_document_detail_response(session, doc.id)
    return doc.id, detail


async def _enqueue(
    sm: async_sessionmaker[AsyncSession],
    doc_id: int,
    text: str,
    *,
    status: str = "pending",
    kind: str = "speech",
    error_code: str | None = None,
    error_detail: str | None = None,
) -> int:
    async with sm() as session:
        seq = await documents_service.allocate_utterance_seq(session, doc_id)
        utterance = Utterance(
            document_id=doc_id,
            seq=seq,
            kind=kind,
            status=status,
            text=text,
            error_code=error_code,
            error_detail=error_detail,
        )
        session.add(utterance)
        await session.commit()
        return utterance.id


async def _utterance(
    sm: async_sessionmaker[AsyncSession], utterance_id: int
) -> dict[str, Any] | None:
    async with sm() as session:
        utterance = await session.get(Utterance, utterance_id)
        if utterance is None:
            return None
        return {
            "id": utterance.id,
            "document_id": utterance.document_id,
            "seq": utterance.seq,
            "status": utterance.status,
            "understanding": utterance.understanding,
            "reasoning": utterance.reasoning,
            "error_code": utterance.error_code,
            "error_detail": utterance.error_detail,
            "llm_attempts": utterance.llm_attempts,
            "version_id": utterance.version_id,
            "ended_at": utterance.ended_at,
        }


async def _utterance_status(
    sm: async_sessionmaker[AsyncSession], utterance_id: int
) -> str | None:
    row = await _utterance(sm, utterance_id)
    return None if row is None else str(row["status"])


async def _document_utterance_statuses(
    sm: async_sessionmaker[AsyncSession], doc_id: int
) -> list[str]:
    async with sm() as session:
        rows = (
            await session.execute(
                select(Utterance.status)
                .where(Utterance.document_id == doc_id)
                .order_by(Utterance.seq.asc())
            )
        ).scalars()
        return [str(status) for status in rows]


async def _versions_for_utterance(
    sm: async_sessionmaker[AsyncSession], utterance_id: int
) -> list[Version]:
    async with sm() as session:
        result = await session.execute(
            select(Version).where(Version.utterance_id == utterance_id)
        )
        return list(result.scalars().all())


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


async def _detail(
    sm: async_sessionmaker[AsyncSession], doc_id: int
) -> documents_service.DocumentDetailOut:
    async with sm() as session:
        return await documents_service.get_document_detail_response(session, doc_id)


async def _wait_for(
    predicate: Callable[[], Awaitable[bool]],
    *,
    timeout: float = 3.0,
    label: str = "condition",
) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        if await predicate():
            return
        if loop.time() >= deadline:
            raise AssertionError(f"timed out waiting for {label}")
        await asyncio.sleep(0.005)


async def _wait_status(
    sm: async_sessionmaker[AsyncSession],
    utterance_id: int,
    status: str,
    *,
    timeout: float = 3.0,
) -> None:
    await _wait_for(
        lambda: _status_is(sm, utterance_id, status),
        timeout=timeout,
        label=f"utterance {utterance_id} status {status}",
    )


async def _status_is(
    sm: async_sessionmaker[AsyncSession], utterance_id: int, status: str
) -> bool:
    return await _utterance_status(sm, utterance_id) == status


async def _all_statuses(
    sm: async_sessionmaker[AsyncSession], doc_id: int, expected: list[str]
) -> bool:
    return await _document_utterance_statuses(sm, doc_id) == expected


async def _events_so_far(sub: Any) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    while sub.size > 0:
        events.append(await asyncio.wait_for(sub.get(), timeout=0.5))
    return events


async def _wait_event(
    sub: Any,
    predicate: Callable[[dict[str, Any]], bool],
    *,
    timeout: float = 3.0,
) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise AssertionError("timed out waiting for hub event")
        event = await asyncio.wait_for(sub.get(), timeout=remaining)
        if predicate(event):
            return event


async def _has_pending_recovery(manager: WorkerManager, doc_id: int) -> bool:
    task = manager._recovery_tasks.get(doc_id)
    return task is not None and not task.done()


async def test_fifo_order_by_utterance_seq(engine: Any) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    for text in ("first", "second", "third"):
        await _enqueue(sm, doc_id, text)

    editor = StubEditor(
        lambda _blocks, replica, _recent, _settings: _outcome(
            [NoopOp()], understanding=f"understood {replica}"
        )
    )
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
    )
    try:
        await manager.startup()
        await _wait_for(
            lambda: _all_statuses(sm, doc_id, ["noop", "noop", "noop"]),
            label="all utterances noop",
        )
        assert [call["replica"] for call in editor.calls] == [
            "first",
            "second",
            "third",
        ]
    finally:
        await manager.shutdown()


async def test_duplicate_claim_is_noop(engine: Any) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    utterance_id = await _enqueue(sm, doc_id, "claim me")

    async with sm() as session:
        assert await try_claim_utterance(session, utterance_id) is True
    async with sm() as session:
        assert await try_claim_utterance(session, utterance_id) is False
        assert await claim_next_utterance(session, doc_id) is None

    row = await _utterance(sm, utterance_id)
    assert row is not None
    assert row["status"] == "processing"


async def test_concurrent_duplicate_claims_have_exactly_one_winner(
    engine: Any,
) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    utterance_id = await _enqueue(sm, doc_id, "raced claim")

    async def attempt() -> bool:
        async with sm() as session:
            return await try_claim_utterance(session, utterance_id)

    results = await asyncio.gather(*(attempt() for _ in range(4)))
    assert results.count(True) == 1
    assert results.count(False) == 3
    row = await _utterance(sm, utterance_id)
    assert row is not None
    assert row["status"] == "processing"


async def test_manual_edit_between_read_and_commit_rebases_same_ops(
    engine: Any,
) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm, "Alpha\n\nBeta\n")
    assert imported.head_version is not None
    blocks = imported.head_version.content["blocks"]
    alpha_id = blocks[0]["id"]
    beta_id = blocks[1]["id"]
    base_version_id = int(imported.head_version_id or 0)
    utterance_id = await _enqueue(sm, doc_id, "update alpha")

    calls = 0

    async def handler(
        _blocks: Sequence[Block],
        _replica: str,
        _recent: Sequence[str],
        _settings: LlmSettings,
    ) -> EditorOutcome:
        nonlocal calls
        calls += 1
        async with sm() as session:
            payload = ManualOpRequest.model_validate(
                {
                    "op": "replace",
                    "id": beta_id,
                    "md": "Beta manual",
                    "base_version_id": base_version_id,
                }
            )
            await documents_service.apply_manual_op(session, doc_id, payload)
        return _outcome(
            [ReplaceOp(id=alpha_id, md="Alpha LLM")],
            understanding="update alpha",
            reasoning="because",
            attempts=["raw reply"],
        )

    editor = StubEditor(handler)
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
    )
    try:
        await manager.startup()
        await _wait_status(sm, utterance_id, "applied")
    finally:
        await manager.shutdown()

    assert calls == 1
    detail = await _detail(sm, doc_id)
    assert detail.head_version is not None
    assert [
        block["md"] for block in detail.head_version.content["blocks"]
    ] == ["Alpha LLM", "Beta manual"]
    assert len(detail.versions) == 3
    row = await _utterance(sm, utterance_id)
    assert row is not None
    assert row["version_id"] == detail.head_version_id
    assert row["understanding"] == "update alpha"
    assert row["reasoning"] == "because"
    assert row["llm_attempts"] == ["raw reply"]
    assert len(await _versions_for_utterance(sm, utterance_id)) == 1


async def test_rebase_deleted_id_reasks_once_then_conflicts(
    engine: Any,
) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm, "Alpha\n\nBeta\n")
    assert imported.head_version is not None
    blocks = imported.head_version.content["blocks"]
    alpha_id = blocks[0]["id"]
    beta_id = blocks[1]["id"]
    base_version_id = int(imported.head_version_id or 0)
    utterance_id = await _enqueue(sm, doc_id, "replace beta")
    editor = StubEditor(
        lambda _blocks, _replica, _recent, _settings: _outcome([NoopOp()])
    )

    async def handler(
        current_blocks: Sequence[Block],
        _replica: str,
        _recent: Sequence[str],
        _settings: LlmSettings,
    ) -> EditorOutcome:
        call_number = len(editor.calls)
        if call_number == 1:
            assert [block.id for block in current_blocks] == [alpha_id, beta_id]
            async with sm() as session:
                payload = ManualOpRequest.model_validate(
                    {
                        "op": "delete",
                        "id": beta_id,
                        "base_version_id": base_version_id,
                    }
                )
                await documents_service.apply_manual_op(session, doc_id, payload)
            return _outcome(
                [ReplaceOp(id=beta_id, md="Beta LLM")],
                understanding="first",
                reasoning="r1",
                attempts=["one"],
            )
        assert [block.id for block in current_blocks] == [alpha_id]
        return _outcome(
            [ReplaceOp(id=beta_id, md="Still deleted")],
            understanding="second",
            reasoning="r2",
            attempts=["two"],
        )

    editor._handler = handler
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
    )
    try:
        await manager.startup()
        await _wait_status(sm, utterance_id, "failed")
    finally:
        await manager.shutdown()

    assert len(editor.calls) == 2
    row = await _utterance(sm, utterance_id)
    assert row is not None
    assert row["status"] == "failed"
    assert row["error_code"] == "conflict"
    assert row["reasoning"] == "r2"
    assert row["llm_attempts"] == ["one", "two"]
    assert await _versions_for_utterance(sm, utterance_id) == []
    detail = await _detail(sm, doc_id)
    assert detail.head_version is not None
    assert [b["id"] for b in detail.head_version.content["blocks"]] == [alpha_id]
    assert row["version_id"] == detail.head_version_id


async def test_rebase_reask_valid_commits_new_output(engine: Any) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm, "Alpha\n\nBeta\n")
    assert imported.head_version is not None
    blocks = imported.head_version.content["blocks"]
    alpha_id = blocks[0]["id"]
    beta_id = blocks[1]["id"]
    base_version_id = int(imported.head_version_id or 0)
    utterance_id = await _enqueue(sm, doc_id, "replace beta")

    async def handler(
        current_blocks: Sequence[Block],
        _replica: str,
        _recent: Sequence[str],
        _settings: LlmSettings,
    ) -> EditorOutcome:
        call_number = len(editor.calls)
        if call_number == 1:
            async with sm() as session:
                payload = ManualOpRequest.model_validate(
                    {
                        "op": "delete",
                        "id": beta_id,
                        "base_version_id": base_version_id,
                    }
                )
                await documents_service.apply_manual_op(session, doc_id, payload)
            return _outcome([ReplaceOp(id=beta_id, md="Beta LLM")])
        assert [block.id for block in current_blocks] == [alpha_id]
        return _outcome([ReplaceOp(id=alpha_id, md="Alpha reasked")])

    editor = StubEditor(handler)
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
    )
    try:
        await manager.startup()
        await _wait_status(sm, utterance_id, "applied")
    finally:
        await manager.shutdown()

    assert len(editor.calls) == 2
    detail = await _detail(sm, doc_id)
    assert detail.head_version is not None
    assert [b["md"] for b in detail.head_version.content["blocks"]] == [
        "Alpha reasked"
    ]
    assert len(await _versions_for_utterance(sm, utterance_id)) == 1


async def test_injected_commit_error_recovers_and_applies_once(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    utterance_id = await _enqueue(sm, doc_id, "add content")
    editor = StubEditor(
        lambda _blocks, _replica, _recent, _settings: _outcome(
            [AppendOp(md="Added")]
        )
    )
    first_failed = asyncio.Event()
    real_commit = documents_service.commit_version
    commit_calls = 0

    async def flaky_commit(
        session: AsyncSession,
        commit_doc_id: int,
        expected_head: int | None,
        content: Mapping[str, Any],
        commit_utterance_id: int,
        ops: Sequence[Any],
    ) -> Version:
        nonlocal commit_calls
        commit_calls += 1
        if commit_calls == 1:
            first_failed.set()
            raise RuntimeError("injected_commit_error")
        return await real_commit(
            session,
            commit_doc_id,
            expected_head,
            content,
            commit_utterance_id,
            ops,
        )

    monkeypatch.setattr(documents_service, "commit_version", flaky_commit)
    hub = Hub()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=hub,
        editor=editor,
        lease_poll_interval=0.005,
    )
    subscription = hub.subscribe(doc_id)
    wait_subscription = hub.subscribe(doc_id)
    try:
        await manager.startup()
        await asyncio.wait_for(first_failed.wait(), timeout=3.0)
        await _wait_for(
            lambda: _status_is(sm, utterance_id, "processing"),
            label="processing after commit error",
        )
        await asyncio.sleep(0.02)
        row = await _utterance(sm, utterance_id)
        assert row is not None
        assert row["status"] == "processing"
        assert len(editor.calls) == 1
        assert await _versions_for_utterance(sm, utterance_id) == []

        await manager.startup()
        await _wait_event(
            wait_subscription,
            lambda event: event["type"] == "utterance"
            and event["id"] == utterance_id
            and event["status"] == "applied",
        )
        assert len(editor.calls) == 2
        assert commit_calls == 2
        versions = await _versions_for_utterance(sm, utterance_id)
        assert len(versions) == 1
        assert await _version_count(sm, doc_id) == 2

        await manager.startup()
        await asyncio.sleep(0.02)
        assert len(await _versions_for_utterance(sm, utterance_id)) == 1
        events = await _events_so_far(subscription)
    finally:
        await manager.shutdown()

    statuses = [
        event["status"]
        for event in events
        if event["type"] == "utterance" and event["id"] == utterance_id
    ]
    assert "processing" in statuses
    assert "pending" in statuses
    assert statuses[-1] == "applied"
    version_events = [event for event in events if event["type"] == "version"]
    assert len(version_events) == 1
    assert version_events[0]["utterance_id"] == utterance_id


async def test_active_lease_defers_commit_until_expiry(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    utterance_id = await _enqueue(sm, doc_id, "add while editing")
    now = [1000.0]
    monkeypatch.setattr(edit_leases, "clock", lambda: now[0])
    editor = StubEditor(
        lambda _blocks, _replica, _recent, _settings: _outcome(
            [AppendOp(md="Deferred")]
        )
    )
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
    )
    try:
        _acquire_lease(doc_id)
        await manager.startup()
        await _wait_status(sm, utterance_id, "processing")
        await asyncio.sleep(0.03)
        assert len(editor.calls) == 0
        row = await _utterance(sm, utterance_id)
        assert row is not None
        assert row["status"] == "processing"
        assert await _version_count(sm, doc_id) == 1

        now[0] = 1030.0
        await _wait_status(sm, utterance_id, "applied")
        assert len(editor.calls) == 1
        assert await _version_count(sm, doc_id) == 2
    finally:
        await manager.shutdown()


async def test_lease_acquired_during_editor_postpones_commit_until_expiry(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    utterance_id = await _enqueue(sm, doc_id, "lease mid-flight")
    now = [1000.0]
    monkeypatch.setattr(edit_leases, "clock", lambda: now[0])
    lease_acquired = asyncio.Event()

    def handler(
        _blocks: Sequence[Block],
        _replica: str,
        _recent: Sequence[str],
        _settings: LlmSettings,
    ) -> EditorOutcome:
        _acquire_lease(doc_id)
        lease_acquired.set()
        return _outcome([AppendOp(md="After lease")])

    editor = StubEditor(handler)
    hub = Hub()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=hub,
        editor=editor,
        lease_poll_interval=0.005,
    )
    early_sub = hub.subscribe(doc_id)
    wait_sub = hub.subscribe(doc_id)
    try:
        await manager.startup()
        await asyncio.wait_for(lease_acquired.wait(), timeout=3.0)
        await asyncio.sleep(0.03)
        row = await _utterance(sm, utterance_id)
        assert row is not None
        assert row["status"] == "processing"
        assert await _versions_for_utterance(sm, utterance_id) == []
        assert await _version_count(sm, doc_id) == 1
        early_events = await _events_so_far(early_sub)
        assert not any(event["type"] == "version" for event in early_events)
        assert not any(
            event["type"] == "utterance" and event["status"] == "applied"
            for event in early_events
        )

        now[0] = 1030.0
        await _wait_event(
            wait_sub,
            lambda event: event["type"] == "utterance"
            and event["id"] == utterance_id
            and event["status"] == "applied",
        )
        assert len(editor.calls) == 1
        assert len(await _versions_for_utterance(sm, utterance_id)) == 1
        assert await _version_count(sm, doc_id) == 2
    finally:
        await manager.shutdown()


async def test_active_lease_before_commit_release_allows_progress(engine: Any) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    utterance_id = await _enqueue(sm, doc_id, "lease before commit")
    lease_acquired = asyncio.Event()
    lease_token: str | None = None

    def handler(
        _blocks: Sequence[Block],
        _replica: str,
        _recent: Sequence[str],
        _settings: LlmSettings,
    ) -> EditorOutcome:
        nonlocal lease_token
        lease_token = _acquire_lease(doc_id)
        lease_acquired.set()
        return _outcome([AppendOp(md="After release")])

    editor = StubEditor(handler)
    hub = Hub()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=hub,
        editor=editor,
        lease_poll_interval=0.005,
    )
    early_sub = hub.subscribe(doc_id)
    wait_sub = hub.subscribe(doc_id)
    try:
        await manager.startup()
        await asyncio.wait_for(lease_acquired.wait(), timeout=3.0)
        await asyncio.sleep(0.03)
        assert await _versions_for_utterance(sm, utterance_id) == []
        assert await _version_count(sm, doc_id) == 1
        early_events = await _events_so_far(early_sub)
        assert not any(event["type"] == "version" for event in early_events)
        assert not any(
            event["type"] == "utterance" and event["status"] == "applied"
            for event in early_events
        )

        assert lease_token is not None
        assert documents_service.edit_leases.release(doc_id, lease_token)
        await _wait_event(
            wait_sub,
            lambda event: event["type"] == "utterance"
            and event["id"] == utterance_id
            and event["status"] == "applied",
        )
        assert len(editor.calls) == 1
        assert len(await _versions_for_utterance(sm, utterance_id)) == 1
    finally:
        await manager.shutdown()


async def test_two_leases_keep_worker_blocked_until_last_released(
    engine: Any,
) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    utterance_id = await _enqueue(sm, doc_id, "two leases")
    leases_acquired = asyncio.Event()
    lease_tokens: list[str] = []

    def handler(
        _blocks: Sequence[Block],
        _replica: str,
        _recent: Sequence[str],
        _settings: LlmSettings,
    ) -> EditorOutcome:
        lease_tokens.append(_acquire_lease(doc_id))
        lease_tokens.append(_acquire_lease(doc_id))
        assert lease_tokens[0] != lease_tokens[1]
        leases_acquired.set()
        return _outcome([AppendOp(md="After two releases")])

    editor = StubEditor(handler)
    hub = Hub()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=hub,
        editor=editor,
        lease_poll_interval=0.005,
    )
    wait_sub = hub.subscribe(doc_id)
    try:
        await manager.startup()
        await asyncio.wait_for(leases_acquired.wait(), timeout=3.0)
        await asyncio.sleep(0.03)
        assert len(lease_tokens) == 2
        assert await _versions_for_utterance(sm, utterance_id) == []

        assert documents_service.edit_leases.release(doc_id, lease_tokens[0])
        assert documents_service.is_edit_lease_active(doc_id)
        await asyncio.sleep(0.03)
        assert await _versions_for_utterance(sm, utterance_id) == []
        assert await _version_count(sm, doc_id) == 1

        assert documents_service.edit_leases.release(doc_id, lease_tokens[1])
        assert not documents_service.is_edit_lease_active(doc_id)
        await _wait_event(
            wait_sub,
            lambda event: event["type"] == "utterance"
            and event["id"] == utterance_id
            and event["status"] == "applied",
        )
        assert len(await _versions_for_utterance(sm, utterance_id)) == 1
    finally:
        await manager.shutdown()


async def test_lease_recheck_postpones_rebased_commit(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm, "Alpha\n\nBeta\n")
    assert imported.head_version is not None
    blocks = imported.head_version.content["blocks"]
    alpha_id = blocks[0]["id"]
    beta_id = blocks[1]["id"]
    base_version_id = int(imported.head_version_id or 0)
    utterance_id = await _enqueue(sm, doc_id, "rebase with lease")
    now = [1000.0]
    monkeypatch.setattr(edit_leases, "clock", lambda: now[0])
    lease_acquired = asyncio.Event()
    real_commit = documents_service.commit_version
    intercepted = False

    async def commit_then_lease(
        session: AsyncSession,
        commit_doc_id: int,
        expected_head: int | None,
        content: Mapping[str, Any],
        commit_utterance_id: int,
        ops: Sequence[Any],
    ) -> Version:
        nonlocal intercepted
        if commit_utterance_id == utterance_id and not intercepted:
            intercepted = True
            try:
                return await real_commit(
                    session,
                    commit_doc_id,
                    expected_head,
                    content,
                    commit_utterance_id,
                    ops,
                )
            except documents_service.HeadMovedError:
                _acquire_lease(doc_id)
                lease_acquired.set()
                raise
        return await real_commit(
            session,
            commit_doc_id,
            expected_head,
            content,
            commit_utterance_id,
            ops,
        )

    async def handler(
        _blocks: Sequence[Block],
        _replica: str,
        _recent: Sequence[str],
        _settings: LlmSettings,
    ) -> EditorOutcome:
        async with sm() as session:
            payload = ManualOpRequest.model_validate(
                {
                    "op": "replace",
                    "id": beta_id,
                    "md": "Beta manual",
                    "base_version_id": base_version_id,
                }
            )
            await documents_service.apply_manual_op(session, doc_id, payload)
        return _outcome([ReplaceOp(id=alpha_id, md="Alpha LLM")])

    monkeypatch.setattr(documents_service, "commit_version", commit_then_lease)
    editor = StubEditor(handler)
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
    )
    try:
        await manager.startup()
        await asyncio.wait_for(lease_acquired.wait(), timeout=3.0)
        await asyncio.sleep(0.03)
        row = await _utterance(sm, utterance_id)
        assert row is not None
        assert row["status"] == "processing"
        assert await _versions_for_utterance(sm, utterance_id) == []
        assert await _version_count(sm, doc_id) == 2

        now[0] = 1030.0
        await _wait_status(sm, utterance_id, "applied")
        assert len(editor.calls) == 1
        versions = await _versions_for_utterance(sm, utterance_id)
        assert len(versions) == 1
        assert await _version_count(sm, doc_id) == 3
    finally:
        await manager.shutdown()


async def test_existing_version_for_utterance_reconciles_without_duplicate(
    engine: Any,
) -> None:
    sm = _sessions()
    doc_id, head_id = await _create_document(sm)
    utterance_id = await _enqueue(sm, doc_id, "race commit")
    existing_version_id: list[int] = []

    async def handler(
        _blocks: Sequence[Block],
        _replica: str,
        _recent: Sequence[str],
        _settings: LlmSettings,
    ) -> EditorOutcome:
        async with sm() as session:
            version = await documents_service.commit_version(
                session,
                doc_id,
                head_id,
                documents_service.serialize_blocks([]),
                utterance_id,
                [],
            )
            existing_version_id.append(int(version.id))
        return _outcome([AppendOp(md="Stale worker output")])

    editor = StubEditor(handler)
    hub = Hub()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=hub,
        editor=editor,
        lease_poll_interval=0.005,
    )
    subscription = hub.subscribe(doc_id)
    wait_subscription = hub.subscribe(doc_id)
    try:
        await manager.startup()
        await _wait_event(
            wait_subscription,
            lambda event: event["type"] == "utterance"
            and event["id"] == utterance_id
            and event["status"] == "applied",
        )
        await asyncio.sleep(0.01)
        events = await _events_so_far(subscription)
    finally:
        await manager.shutdown()

    assert len(existing_version_id) == 1
    assert len(await _versions_for_utterance(sm, utterance_id)) == 1
    assert await _version_count(sm, doc_id) == 2
    row = await _utterance(sm, utterance_id)
    assert row is not None
    assert row["status"] == "applied"
    assert row["version_id"] == existing_version_id[0]
    assert row["error_code"] is None
    version_events = [
        event
        for event in events
        if event["type"] == "version" and event["utterance_id"] == utterance_id
    ]
    assert len(version_events) == 1
    assert version_events[0]["id"] == existing_version_id[0]
    applied_events = [
        event
        for event in events
        if event["type"] == "utterance"
        and event["id"] == utterance_id
        and event["status"] == "applied"
    ]
    assert len(applied_events) == 1
    assert applied_events[0]["version_id"] == existing_version_id[0]
    assert not any(
        event["type"] == "utterance" and event["status"] == "failed"
        for event in events
    )
    assert len(editor.calls) == 1


async def test_editor_unexpected_exception_records_terminal_failed(engine: Any) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    utterance_id = await _enqueue(sm, doc_id, "explode")

    def handler(
        _blocks: Sequence[Block],
        _replica: str,
        _recent: Sequence[str],
        _settings: LlmSettings,
    ) -> EditorOutcome:
        raise RuntimeError("boom")

    editor = StubEditor(handler)
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
    )
    try:
        await manager.startup()
        await _wait_status(sm, utterance_id, "failed")
        row = await _utterance(sm, utterance_id)
        assert row is not None
        assert row["status"] == "failed"
        assert row["error_code"] == "editor_error"
        assert row["error_detail"] == "RuntimeError"
        assert await _version_count(sm, doc_id) == 1
        assert len(editor.calls) == 1
        assert await manager.recover() == []
        manager.wake(doc_id)
        await asyncio.sleep(0.03)
        assert len(editor.calls) == 1
    finally:
        await manager.shutdown()


async def test_default_editor_closes_credential_session_before_llm_call(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    utterance_id = await _enqueue(sm, doc_id, "noop")
    monkeypatch.setenv("SCRIBE_LLM_API_KEY", "sk-worker-test-key")
    get_settings.cache_clear()
    checked_out_during_call: list[int] = []
    llm_started = asyncio.Event()
    release_llm = asyncio.Event()

    class FakeLlmClient:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        async def chat_json(self, _messages: Any) -> ChatResult:
            checked_out_during_call.append(engine.sync_engine.pool.checkedout())
            llm_started.set()
            await asyncio.wait_for(release_llm.wait(), timeout=3.0)
            content = json.dumps(
                {
                    "understanding": "ok",
                    "operations": [{"op": "noop"}],
                }
            )
            return ChatResult(
                content=content,
                reasoning=None,
                finish_reason="stop",
            )

    monkeypatch.setattr(editor_module, "LlmClient", FakeLlmClient)
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        lease_poll_interval=0.005,
    )
    try:
        await manager.startup()
        await asyncio.wait_for(llm_started.wait(), timeout=3.0)
        assert checked_out_during_call == [0]
        release_llm.set()
        await _wait_status(sm, utterance_id, "noop")
    finally:
        release_llm.set()
        await manager.shutdown()


async def test_worker_surrogate_llm_output_fails_and_serializes(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    utterance_id = await _enqueue(sm, doc_id, "bad llm output")
    surrogate = chr(0xD800)
    monkeypatch.setenv("SCRIBE_LLM_API_KEY", "sk-worker-fake-key")
    get_settings.cache_clear()

    class SurrogateLlmClient:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        async def chat_json(self, _messages: Any) -> ChatResult:
            content = json.dumps(
                {
                    "understanding": "ok",
                    "operations": [
                        {"op": "append", "md": "bad " + surrogate}
                    ],
                },
                ensure_ascii=False,
            )
            return ChatResult(
                content=content,
                reasoning="reason " + surrogate,
                finish_reason="stop",
            )

    monkeypatch.setattr(editor_module, "LlmClient", SurrogateLlmClient)
    hub = Hub()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=hub,
        lease_poll_interval=0.005,
    )
    capture_subscription = hub.subscribe(doc_id)
    wait_subscription = hub.subscribe(doc_id)
    try:
        await manager.startup()
        await _wait_status(sm, utterance_id, "failed")
        await _wait_event(
            wait_subscription,
            lambda event: event["type"] == "utterance"
            and event["status"] == "failed",
        )
        events = await _events_so_far(capture_subscription)
    finally:
        await manager.shutdown()

    assert any(
        event["type"] == "utterance" and event["status"] == "failed"
        for event in events
    )
    row = await _utterance(sm, utterance_id)
    assert row is not None
    assert row["status"] == "failed"
    assert row["error_code"] == "llm_invalid_output"
    assert surrogate not in str(row["error_detail"])
    attempts = row["llm_attempts"]
    assert isinstance(attempts, list)
    assert attempts
    assert all(surrogate not in attempt for attempt in attempts)
    assert all("\ufffd" in attempt for attempt in attempts)
    assert row["reasoning"] is not None
    assert surrogate not in str(row["reasoning"])
    assert "\ufffd" in str(row["reasoning"])
    assert await _version_count(sm, doc_id) == 1
    serialized_events = json.dumps(events, ensure_ascii=False)
    assert surrogate not in serialized_events
    serialized_events.encode("utf-8")


async def test_worker_astral_llm_markdown_applies(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    utterance_id = await _enqueue(sm, doc_id, "astral")
    monkeypatch.setenv("SCRIBE_LLM_API_KEY", "sk-worker-fake-key")
    get_settings.cache_clear()

    class AstralLlmClient:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        async def chat_json(self, _messages: Any) -> ChatResult:
            content = json.dumps(
                {
                    "understanding": "Понял 😀",
                    "operations": [
                        {"op": "append", "md": "Astral 😀 🧪 🚀"}
                    ],
                },
                ensure_ascii=False,
            )
            return ChatResult(
                content=content,
                reasoning=None,
                finish_reason="stop",
            )

    monkeypatch.setattr(editor_module, "LlmClient", AstralLlmClient)
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        lease_poll_interval=0.005,
    )
    try:
        await manager.startup()
        await _wait_status(sm, utterance_id, "applied")
    finally:
        await manager.shutdown()

    detail = await _detail(sm, doc_id)
    assert detail.head_version is not None
    assert detail.head_version.content["blocks"][0]["md"] == "Astral 😀 🧪 🚀"


async def test_worker_origin_flip_between_context_and_credentials_sends_no_key(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    utterance_id = await _enqueue(sm, doc_id, "origin race")
    origin_a = "https://api.deepseek.com"
    origin_b = "https://attacker.example"
    fake_key = "sk-worker-race-key"
    async with sm() as session:
        await update_settings(
            session, SettingsUpdate(llm=LlmUpdate(base_url=origin_a))
        )
        await set_llm_key(session, fake_key)
        await update_settings(
            session, SettingsUpdate(llm=LlmUpdate(base_url=origin_b))
        )
    constructed_urls: list[str] = []
    llm_calls = 0

    class CountingLlmClient:
        def __init__(self, base_url: str, *_args: Any, **_kwargs: Any) -> None:
            constructed_urls.append(base_url)

        async def chat_json(self, _messages: Any) -> ChatResult:
            nonlocal llm_calls
            llm_calls += 1
            raise AssertionError("unexpected LLM request")

    monkeypatch.setattr(editor_module, "LlmClient", CountingLlmClient)
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        lease_poll_interval=0.005,
    )
    real_load_context = manager._load_context

    async def flip_after_context(
        doc_id_arg: int, utterance_id_arg: int
    ) -> Any:
        context = await real_load_context(doc_id_arg, utterance_id_arg)
        async with sm() as session:
            await update_settings(
                session, SettingsUpdate(llm=LlmUpdate(base_url=origin_a))
            )
        return context

    monkeypatch.setattr(manager, "_load_context", flip_after_context)
    try:
        await manager.startup()
        await _wait_status(sm, utterance_id, "failed")
    finally:
        await manager.shutdown()

    row = await _utterance(sm, utterance_id)
    assert row is not None
    assert row["status"] == "failed"
    assert row["error_code"] == "llm_key_missing"
    assert constructed_urls == []
    assert llm_calls == 0
    assert await _version_count(sm, doc_id) == 1


async def test_failed_version_id_uses_processing_time_head(engine: Any) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm, "Alpha\n\nBeta\n")
    assert imported.head_version is not None
    blocks = imported.head_version.content["blocks"]
    beta_id = blocks[1]["id"]
    base_version_id = int(imported.head_version_id or 0)
    utterance_id = await _enqueue(sm, doc_id, "fail after manual edit")

    async def handler(
        _blocks: Sequence[Block],
        _replica: str,
        _recent: Sequence[str],
        _settings: LlmSettings,
    ) -> EditorOutcome:
        async with sm() as session:
            payload = ManualOpRequest.model_validate(
                {
                    "op": "replace",
                    "id": beta_id,
                    "md": "Beta manual",
                    "base_version_id": base_version_id,
                }
            )
            await documents_service.apply_manual_op(session, doc_id, payload)
        return _outcome(
            [],
            understanding=None,
            error=LlmError(
                "llm_invalid_output",
                retryable=False,
                detail="bad",
            ),
        )

    editor = StubEditor(handler)
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
    )
    try:
        await manager.startup()
        await _wait_status(sm, utterance_id, "failed")
    finally:
        await manager.shutdown()

    row = await _utterance(sm, utterance_id)
    assert row is not None
    assert row["version_id"] == base_version_id
    detail = await _detail(sm, doc_id)
    assert detail.head_version_id != base_version_id


async def test_noop_version_id_uses_processing_time_head(engine: Any) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm, "Alpha\n\nBeta\n")
    assert imported.head_version is not None
    blocks = imported.head_version.content["blocks"]
    beta_id = blocks[1]["id"]
    base_version_id = int(imported.head_version_id or 0)
    utterance_id = await _enqueue(sm, doc_id, "noop after manual edit")

    async def handler(
        _blocks: Sequence[Block],
        _replica: str,
        _recent: Sequence[str],
        _settings: LlmSettings,
    ) -> EditorOutcome:
        async with sm() as session:
            payload = ManualOpRequest.model_validate(
                {
                    "op": "replace",
                    "id": beta_id,
                    "md": "Beta manual",
                    "base_version_id": base_version_id,
                }
            )
            await documents_service.apply_manual_op(session, doc_id, payload)
        return _outcome([NoopOp()])

    editor = StubEditor(handler)
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
    )
    try:
        await manager.startup()
        await _wait_status(sm, utterance_id, "noop")
    finally:
        await manager.shutdown()

    row = await _utterance(sm, utterance_id)
    assert row is not None
    assert row["version_id"] == base_version_id
    detail = await _detail(sm, doc_id)
    assert detail.head_version_id != base_version_id


async def test_retry_endpoint_and_state_validation(
    engine: Any,
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    failed_id = await _enqueue(
        sm,
        doc_id,
        "retry me",
        status="failed",
        error_code="conflict",
        error_detail="old failure",
    )
    noop_id = await _enqueue(sm, doc_id, "already done", status="noop")
    editor = StubEditor(
        lambda _blocks, replica, _recent, _settings: _outcome([NoopOp()])
    )
    hub = Hub()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=hub,
        editor=editor,
        lease_poll_interval=0.005,
    )
    monkeypatch.setattr(worker_service, "worker_manager", manager)
    subscription = hub.subscribe(doc_id)
    try:
        await manager.startup()
        response = await client.post(
            f"/api/documents/{doc_id}/utterances/{failed_id}/retry",
            headers=JSON_HEADERS,
        )
        assert response.status_code == 200, response.text
        data = response.json()
        retried = next(
            item for item in data["utterances"] if item["id"] == failed_id
        )
        assert retried["status"] == "pending"
        assert retried["error_code"] is None
        assert retried["error_detail"] is None
        assert retried["version_id"] is None

        await _wait_status(sm, failed_id, "noop")
        assert len(editor.calls) == 1
        assert editor.calls[0]["replica"] == "retry me"

        events = await _events_so_far(subscription)
        retry_event = next(
            event
            for event in events
            if event["type"] == "utterance"
            and event["id"] == failed_id
            and event["status"] == "pending"
        )
        assert retry_event["error_code"] is None

        rejected = await client.post(
            f"/api/documents/{doc_id}/utterances/{noop_id}/retry",
            headers=JSON_HEADERS,
        )
        assert rejected.status_code == 409
        assert rejected.json()["detail"]["code"] == "utterance_not_failed"

        missing_utterance = await client.post(
            f"/api/documents/{doc_id}/utterances/999999/retry",
            headers=JSON_HEADERS,
        )
        assert missing_utterance.status_code == 404

        other_doc_id, _ = await _create_document(sm)
        wrong_doc = await client.post(
            f"/api/documents/{other_doc_id}/utterances/{failed_id}/retry",
            headers=JSON_HEADERS,
        )
        assert wrong_doc.status_code == 404
    finally:
        await manager.shutdown()


async def test_noop_sets_head_version_without_new_version_or_version_event(
    engine: Any,
) -> None:
    sm = _sessions()
    doc_id, head_id = await _create_document(sm)
    utterance_id = await _enqueue(sm, doc_id, "nothing to change")
    editor = StubEditor(
        lambda _blocks, _replica, _recent, _settings: _outcome(
            [NoopOp()],
            understanding="no change",
            reasoning="same",
            attempts=["raw"],
        )
    )
    hub = Hub()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=hub,
        editor=editor,
        lease_poll_interval=0.005,
    )
    subscription = hub.subscribe(doc_id)
    try:
        await manager.startup()
        await _wait_status(sm, utterance_id, "noop")
        events: list[dict[str, Any]] = []
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 3.0
        while not any(
            event["type"] == "utterance"
            and event["id"] == utterance_id
            and event["status"] == "noop"
            for event in events
        ):
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise AssertionError("timed out waiting for noop event")
            events.append(
                await asyncio.wait_for(subscription.get(), timeout=remaining)
            )
    finally:
        await manager.shutdown()

    row = await _utterance(sm, utterance_id)
    assert row is not None
    assert row["status"] == "noop"
    assert row["version_id"] == head_id
    assert row["understanding"] == "no change"
    assert row["reasoning"] == "same"
    assert row["llm_attempts"] == ["raw"]
    assert await _version_count(sm, doc_id) == 1
    assert [event["type"] for event in events] == ["utterance", "utterance"]
    assert [event["status"] for event in events] == ["processing", "noop"]
    assert "llm_attempts" not in events[-1]
    assert events[-1]["version_id"] == head_id


async def test_applied_emits_version_and_utterance_events_without_content(
    engine: Any,
) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm, "Alpha\n")
    assert imported.head_version is not None
    block_id = imported.head_version.content["blocks"][0]["id"]
    utterance_id = await _enqueue(sm, doc_id, "replace alpha")
    editor = StubEditor(
        lambda _blocks, _replica, _recent, _settings: _outcome(
            [ReplaceOp(id=block_id, md="Alpha edited")]
        )
    )
    hub = Hub()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=hub,
        editor=editor,
        lease_poll_interval=0.005,
    )
    subscription = hub.subscribe(doc_id)
    try:
        await manager.startup()
        events: list[dict[str, Any]] = []
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 3.0
        while len(events) < 3:
            remaining = deadline - loop.time()
            if remaining <= 0:
                status = await _utterance_status(sm, utterance_id)
                raise AssertionError(
                    "timed out waiting for 3 hub events; "
                    f"utterance status is {status!r}"
                )
            events.append(
                await asyncio.wait_for(subscription.get(), timeout=remaining)
            )
        await _wait_status(sm, utterance_id, "applied")
    finally:
        await manager.shutdown()

    assert [event["type"] for event in events] == [
        "utterance",
        "version",
        "utterance",
    ]
    version_event = events[1]
    assert set(version_event) == {"type", "id", "seq", "utterance_id"}
    assert version_event["utterance_id"] == utterance_id
    applied_event = events[2]
    assert applied_event["status"] == "applied"
    assert applied_event["version_id"] == version_event["id"]
    assert applied_event["edits"][0]["op"] == {
        "op": "replace",
        "id": block_id,
        "md": "Alpha edited",
    }
    assert "llm_attempts" not in applied_event


async def test_editor_failure_marks_failed_and_is_not_retried(
    engine: Any,
) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    utterance_id = await _enqueue(sm, doc_id, "bad reply")
    editor = StubEditor(
        lambda _blocks, _replica, _recent, _settings: _outcome(
            [],
            understanding=None,
            reasoning="thinking",
            attempts=["raw reply"],
            error=LlmError(
                "llm_invalid_output",
                retryable=False,
                detail="bad json",
            ),
        )
    )
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
    )
    try:
        await manager.startup()
        await _wait_status(sm, utterance_id, "failed")
        assert len(editor.calls) == 1
        row = await _utterance(sm, utterance_id)
        assert row is not None
        assert row["status"] == "failed"
        assert row["error_code"] == "llm_invalid_output"
        assert row["error_detail"] == "bad json"
        assert row["reasoning"] == "thinking"
        assert row["llm_attempts"] == ["raw reply"]
        assert await _version_count(sm, doc_id) == 1
        assert await manager.recover() == []

        manager.wake(doc_id)
        await asyncio.sleep(0.03)
        assert len(editor.calls) == 1
        row_after = await _utterance(sm, utterance_id)
        assert row_after is not None
        assert row_after["status"] == "failed"
    finally:
        await manager.shutdown()


async def test_startup_recovery_maps_collecting_and_processing_to_pending(
    engine: Any,
) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    collecting_id = await _enqueue(sm, doc_id, "collecting", status="collecting")
    processing_id = await _enqueue(sm, doc_id, "processing", status="processing")
    editor = StubEditor(
        lambda _blocks, _replica, _recent, _settings: _outcome([NoopOp()])
    )
    hub = Hub()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=hub,
        editor=editor,
        lease_poll_interval=0.005,
    )
    subscription = hub.subscribe(doc_id)
    try:
        pending_docs = await manager.startup()
        assert pending_docs == [doc_id]
        await _wait_for(
            lambda: _all_statuses(sm, doc_id, ["noop", "noop"]),
            label="recovered utterances noop",
        )
        events = await _events_so_far(subscription)
    finally:
        await manager.shutdown()

    pending_events = [
        event
        for event in events
        if event["type"] == "utterance" and event["status"] == "pending"
    ]
    assert {event["id"] for event in pending_events} == {
        collecting_id,
        processing_id,
    }
    assert len(editor.calls) == 2


async def test_hub_subscriber_isolation_and_bounded_overflow() -> None:
    hub = Hub(max_queue_size=10)
    slow = hub.subscribe(1, max_queue_size=2)
    fast = hub.subscribe(1, max_queue_size=5)
    other = hub.subscribe(2, max_queue_size=5)

    for index in range(4):
        delivered = hub.publish(1, {"type": "test", "n": index})
        assert delivered == 2

    assert slow.dropped == 2
    assert fast.dropped == 0
    assert other.size == 0
    assert [(await slow.get())["n"] for _ in range(2)] == [2, 3]
    assert [(await fast.get())["n"] for _ in range(4)] == [0, 1, 2, 3]

    hub.publish(2, {"type": "other", "n": 9})
    assert (await other.get())["type"] == "other"
    assert hub.subscriber_count(1) == 2

    slow.close()
    assert hub.subscriber_count(1) == 1
    with pytest.raises(StopAsyncIteration):
        await slow.__anext__()
    assert hub.publish(1, {"type": "test", "n": 5}) == 1
    assert (await fast.get())["n"] == 5
    assert other.size == 0


async def test_single_document_workers_are_keyed_by_document(engine: Any) -> None:
    sm = _sessions()
    doc_a, _ = await _create_document(sm)
    doc_b, _ = await _create_document(sm)
    await _enqueue(sm, doc_a, "a")
    await _enqueue(sm, doc_b, "b")
    started: list[str] = []
    both_started = asyncio.Event()
    release = asyncio.Event()

    async def handler(
        _blocks: Sequence[Block],
        replica: str,
        _recent: Sequence[str],
        _settings: LlmSettings,
    ) -> EditorOutcome:
        started.append(replica)
        if len(started) == 2:
            both_started.set()
        await release.wait()
        return _outcome([NoopOp()])

    editor = StubEditor(handler)
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
    )
    try:
        assert await manager.startup() == [doc_a, doc_b]
        await asyncio.wait_for(both_started.wait(), timeout=3.0)
        assert sorted(manager.active_worker_documents()) == sorted([doc_a, doc_b])
        release.set()
        await _wait_for(
            lambda: _all_statuses(sm, doc_a, ["noop"]),
            label="doc a noop",
        )
        await _wait_for(
            lambda: _all_statuses(sm, doc_b, ["noop"]),
            label="doc b noop",
        )
        assert sorted(started) == ["a", "b"]
    finally:
        release.set()
        await manager.shutdown()


async def test_worker_loop_failure_recovers_pending_backlog_in_process(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    utterance_id = await _enqueue(sm, doc_id, "recover pending")
    editor = StubEditor(
        lambda _blocks, _replica, _recent, _settings: _outcome(
            [AppendOp(md="Recovered")]
        )
    )
    real_claim = worker_service.claim_next_utterance
    claim_calls = 0
    first_failed = asyncio.Event()

    async def flaky_claim(
        session: AsyncSession, doc_id_arg: int
    ) -> Utterance | None:
        nonlocal claim_calls
        claim_calls += 1
        if claim_calls == 1:
            first_failed.set()
            raise RuntimeError("claim_path_boom")
        return await real_claim(session, doc_id_arg)

    monkeypatch.setattr(
        worker_service, "claim_next_utterance", flaky_claim
    )
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
        failure_backoff_initial=0.01,
        failure_backoff_max=0.05,
    )
    try:
        await manager.startup()
        await asyncio.wait_for(first_failed.wait(), timeout=3.0)
        await _wait_status(sm, utterance_id, "applied")
        assert claim_calls >= 2
        assert len(editor.calls) == 1
        assert len(await _versions_for_utterance(sm, utterance_id)) == 1
    finally:
        await manager.shutdown()


async def test_repeated_worker_failures_back_off_without_duplicates(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    await _enqueue(sm, doc_id, "persistent failure")
    editor = StubEditor(
        lambda _blocks, _replica, _recent, _settings: _outcome([NoopOp()])
    )
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
        failure_backoff_initial=0.03,
        failure_backoff_max=0.12,
    )
    claim_times: list[float] = []
    worker_counts: list[int] = []
    recovery_counts: list[int] = []
    enough_failures = asyncio.Event()

    async def always_fail(
        _session: AsyncSession, _doc_id: int
    ) -> Utterance | None:
        claim_times.append(asyncio.get_running_loop().time())
        worker_counts.append(len(manager.active_worker_documents()))
        recovery_counts.append(
            sum(1 for task in manager._recovery_tasks.values() if not task.done())
        )
        if len(claim_times) >= 5:
            enough_failures.set()
        raise RuntimeError("persistent_claim_failure")

    monkeypatch.setattr(worker_service, "claim_next_utterance", always_fail)
    try:
        await manager.startup()
        await asyncio.wait_for(enough_failures.wait(), timeout=5.0)
        assert len(claim_times) >= 5
        assert max(worker_counts) <= 1
        assert max(recovery_counts) <= 1
        intervals = [
            claim_times[index + 1] - claim_times[index]
            for index in range(4)
        ]
        assert intervals[0] >= 0.02
        assert intervals[1] >= 0.045
        assert intervals[2] >= 0.09
        assert intervals[3] >= 0.09
        assert len(manager.active_worker_documents()) <= 1
        assert (
            sum(1 for task in manager._recovery_tasks.values() if not task.done())
            <= 1
        )
    finally:
        await manager.shutdown()


async def test_wake_before_delayed_recovery_avoids_duplicate_worker(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    utterance_id = await _enqueue(sm, doc_id, "wake before restart")
    editor = StubEditor(
        lambda _blocks, _replica, _recent, _settings: _outcome(
            [AppendOp(md="Once")]
        )
    )
    real_claim = worker_service.claim_next_utterance
    claim_calls = 0
    first_failed = asyncio.Event()

    async def fail_once(
        session: AsyncSession, doc_id_arg: int
    ) -> Utterance | None:
        nonlocal claim_calls
        claim_calls += 1
        if claim_calls == 1:
            first_failed.set()
            raise RuntimeError("once")
        return await real_claim(session, doc_id_arg)

    monkeypatch.setattr(worker_service, "claim_next_utterance", fail_once)
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
        failure_backoff_initial=0.3,
        failure_backoff_max=0.3,
    )
    try:
        await manager.startup()
        await asyncio.wait_for(first_failed.wait(), timeout=3.0)
        await _wait_for(
            lambda: _has_pending_recovery(manager, doc_id),
            label="pending delayed recovery",
        )
        old_recovery = manager._recovery_tasks[doc_id]
        manager.wake(doc_id)
        assert manager._recovery_tasks.get(doc_id) is None
        assert len(manager.active_worker_documents()) <= 1
        await _wait_status(sm, utterance_id, "applied")
        await asyncio.sleep(0.05)
        assert claim_calls >= 2
        assert len(editor.calls) == 1
        assert len(await _versions_for_utterance(sm, utterance_id)) == 1
        assert len(manager.active_worker_documents()) <= 1
        assert old_recovery.done()
    finally:
        await manager.shutdown()


async def test_shutdown_cancels_delayed_recovery_and_prevents_restart(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    await _enqueue(sm, doc_id, "never restart")
    editor = StubEditor(
        lambda _blocks, _replica, _recent, _settings: _outcome([NoopOp()])
    )
    claim_calls = 0
    first_failed = asyncio.Event()

    async def always_fail(
        _session: AsyncSession, _doc_id: int
    ) -> Utterance | None:
        nonlocal claim_calls
        claim_calls += 1
        first_failed.set()
        raise RuntimeError("down")

    monkeypatch.setattr(worker_service, "claim_next_utterance", always_fail)
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
        failure_backoff_initial=0.1,
        failure_backoff_max=0.1,
    )
    try:
        await manager.startup()
        await asyncio.wait_for(first_failed.wait(), timeout=3.0)
        await _wait_for(
            lambda: _has_pending_recovery(manager, doc_id),
            label="pending delayed recovery",
        )
        await manager.shutdown()
        calls_at_shutdown = claim_calls
        assert manager.active_worker_documents() == []
        assert manager._recovery_tasks == {}

        manager.wake(doc_id)
        await asyncio.sleep(0.15)
        assert claim_calls == calls_at_shutdown
        assert manager.active_worker_documents() == []
        assert manager._recovery_tasks == {}
    finally:
        await manager.shutdown()


async def test_normal_idle_worker_exit_does_not_schedule_recovery(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    editor = StubEditor(
        lambda _blocks, _replica, _recent, _settings: _outcome([NoopOp()])
    )
    process_calls = 0

    async def no_pending(_doc_id: int) -> bool:
        nonlocal process_calls
        process_calls += 1
        return False

    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
        failure_backoff_initial=0.02,
        failure_backoff_max=0.02,
    )
    monkeypatch.setattr(manager, "process_next", no_pending)

    async def processed_once() -> bool:
        return process_calls >= 1

    async def no_active_workers() -> bool:
        return manager.active_worker_documents() == []

    try:
        await manager.startup()
        manager.start_worker(doc_id)
        await _wait_for(
            processed_once,
            label="idle worker processed once",
        )
        await _wait_for(
            no_active_workers,
            label="idle worker exited",
        )
        calls_at_exit = process_calls
        await asyncio.sleep(0.05)
        assert process_calls == calls_at_exit
        assert manager._recovery_tasks == {}
        assert manager.active_worker_documents() == []
    finally:
        await manager.shutdown()


async def test_worker_failure_after_claim_recovers_processing_row(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    utterance_id = await _enqueue(sm, doc_id, "after claim")
    editor = StubEditor(
        lambda _blocks, _replica, _recent, _settings: _outcome(
            [AppendOp(md="Recovered")]
        )
    )
    real_claim = worker_service.claim_next_utterance
    claim_calls = 0
    first_failed = asyncio.Event()

    async def claim_then_fail(
        session: AsyncSession, doc_id_arg: int
    ) -> Utterance | None:
        nonlocal claim_calls
        claim_calls += 1
        if claim_calls == 1:
            claimed = await real_claim(session, doc_id_arg)
            assert claimed is not None
            first_failed.set()
            raise RuntimeError("after_claim")
        return await real_claim(session, doc_id_arg)

    monkeypatch.setattr(
        worker_service, "claim_next_utterance", claim_then_fail
    )
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
        failure_backoff_initial=0.01,
        failure_backoff_max=0.05,
    )
    try:
        await manager.startup()
        await asyncio.wait_for(first_failed.wait(), timeout=3.0)
        await _wait_status(sm, utterance_id, "applied")
        assert claim_calls >= 2
        assert len(editor.calls) == 1
        assert len(await _versions_for_utterance(sm, utterance_id)) == 1
    finally:
        await manager.shutdown()

async def test_worker_cap_fifo_and_idle_exit(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_ids: list[int] = []
    utterance_ids: list[int] = []
    for index in range(MAX_ACTIVE_DOCUMENT_WORKERS + 1):
        doc_id, _ = await _create_document(sm)
        doc_ids.append(doc_id)
        utterance_ids.append(await _enqueue(sm, doc_id, f"doc-{index}"))

    editor = StubEditor(
        lambda _blocks, _replica, _recent, _settings: _outcome([NoopOp()])
    )
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
    )
    real_process_next = manager.process_next
    real_start_worker_now = manager._start_worker_now
    promotion_order: list[int] = []
    processing_entries = 0
    cap_started = asyncio.Event()
    process_release = asyncio.Event()

    def recording_start_worker_now(doc_id_arg: int) -> None:
        promotion_order.append(doc_id_arg)
        real_start_worker_now(doc_id_arg)

    async def gated_process(doc_id_arg: int) -> bool:
        nonlocal processing_entries
        processing_entries += 1
        if processing_entries == MAX_ACTIVE_DOCUMENT_WORKERS:
            cap_started.set()
        await process_release.wait()
        return await real_process_next(doc_id_arg)

    async def no_active_workers() -> bool:
        return manager.active_worker_documents() == []

    monkeypatch.setattr(manager, "_start_worker_now", recording_start_worker_now)
    monkeypatch.setattr(manager, "process_next", gated_process)
    try:
        assert await manager.startup() == doc_ids
        await asyncio.wait_for(cap_started.wait(), timeout=3.0)
        assert len(manager.active_worker_documents()) == MAX_ACTIVE_DOCUMENT_WORKERS
        assert len(manager._queued_documents) == 1
        assert promotion_order == doc_ids[:MAX_ACTIVE_DOCUMENT_WORKERS]
        assert doc_ids[MAX_ACTIVE_DOCUMENT_WORKERS] not in promotion_order

        process_release.set()
        for utterance_id in utterance_ids:
            await _wait_status(sm, utterance_id, "noop")
        assert promotion_order == doc_ids
        await _wait_for(no_active_workers, label="workers idle exit")
        assert len(manager._queued_documents) == 0
    finally:
        process_release.set()
        await manager.shutdown()


async def test_wake_race_at_idle_exit_is_not_lost(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    editor = StubEditor(
        lambda _blocks, _replica, _recent, _settings: _outcome([NoopOp()])
    )
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
    )
    real_process_next = manager.process_next
    enqueued_ids: list[int] = []
    injected = False

    async def process_with_idle_wake(doc_id_arg: int) -> bool:
        nonlocal injected
        processed = await real_process_next(doc_id_arg)
        if not processed and not injected:
            injected = True
            enqueued_ids.append(await _enqueue(sm, doc_id_arg, "late wake"))
            manager.wake(doc_id_arg)
        return processed

    async def row_enqueued() -> bool:
        return bool(enqueued_ids)

    async def no_active_workers() -> bool:
        return manager.active_worker_documents() == []

    monkeypatch.setattr(manager, "process_next", process_with_idle_wake)
    try:
        assert await manager.startup() == []
        manager.start_worker(doc_id)
        await _wait_for(row_enqueued, label="injected late row")
        await _wait_status(sm, enqueued_ids[0], "noop")
        assert len(editor.calls) == 1
        await _wait_for(no_active_workers, label="worker idle exit")
    finally:
        await manager.shutdown()


async def test_llm_concurrency_cap_limits_overlapping_editor_operations(
    engine: Any,
) -> None:
    sm = _sessions()
    utterance_ids: list[int] = []
    for index in range(MAX_CONCURRENT_LLM_OPERATIONS + 1):
        doc_id, _ = await _create_document(sm)
        utterance_ids.append(await _enqueue(sm, doc_id, f"llm-{index}"))

    limiter = CostLimiter()
    started: list[str] = []
    active = 0
    peak = 0
    cap_started = asyncio.Event()
    release = asyncio.Event()

    async def handler(
        _blocks: Sequence[Block],
        replica: str,
        _recent: Sequence[str],
        _settings: LlmSettings,
    ) -> EditorOutcome:
        nonlocal active, peak
        started.append(replica)
        active += 1
        peak = max(peak, active)
        if len(started) == MAX_CONCURRENT_LLM_OPERATIONS:
            cap_started.set()
        try:
            await release.wait()
        finally:
            active -= 1
        return _outcome([NoopOp()])

    editor = StubEditor(handler)
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
        cost_limiter=limiter,
    )
    try:
        await manager.startup()
        await asyncio.wait_for(cap_started.wait(), timeout=3.0)
        await asyncio.sleep(0.05)
        assert len(started) == MAX_CONCURRENT_LLM_OPERATIONS
        assert peak == MAX_CONCURRENT_LLM_OPERATIONS

        release.set()
        for utterance_id in utterance_ids:
            await _wait_status(sm, utterance_id, "noop")
        assert len(started) == MAX_CONCURRENT_LLM_OPERATIONS + 1
        assert peak == MAX_CONCURRENT_LLM_OPERATIONS
    finally:
        release.set()
        await manager.shutdown()


@pytest.mark.parametrize("method_name", ["_run_transfer", "_run_propagation"])
async def test_manual_llm_concurrency_cap_limits_transfer_and_propagation(
    engine: Any, method_name: str
) -> None:
    sm = _sessions()
    active = 0
    peak = 0
    starts = 0
    cap_started = asyncio.Event()
    release = asyncio.Event()

    class BlockingManual:
        async def _run(self) -> EditorOutcome:
            nonlocal active, peak, starts
            starts += 1
            active += 1
            peak = max(peak, active)
            if starts == MAX_CONCURRENT_LLM_OPERATIONS:
                cap_started.set()
            try:
                await release.wait()
            finally:
                active -= 1
            return _outcome([NoopOp()])

        async def transfer(
            self,
            _blocks: Sequence[Block],
            _hunks: Sequence[Any],
            _settings: LlmSettings,
            *,
            title: str | None = None,
        ) -> EditorOutcome:
            return await self._run()

        async def propagate(
            self,
            _blocks: Sequence[Block],
            _hunks: Sequence[Any],
            _settings: LlmSettings,
            *,
            title: str | None = None,
        ) -> EditorOutcome:
            return await self._run()

    manual = BlockingManual()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        manual_transfer=manual,
        manual_propagation=manual,
        cost_limiter=CostLimiter(),
    )
    method = getattr(manager, method_name)
    settings = LlmSettings()
    tasks = [
        asyncio.create_task(method([], [], settings, None))
        for _ in range(MAX_CONCURRENT_LLM_OPERATIONS + 1)
    ]
    try:
        await asyncio.wait_for(cap_started.wait(), timeout=3.0)
        await asyncio.sleep(0.05)
        assert starts == MAX_CONCURRENT_LLM_OPERATIONS
        assert peak == MAX_CONCURRENT_LLM_OPERATIONS
        release.set()
        outcomes = await asyncio.gather(*tasks)
        assert len(outcomes) == MAX_CONCURRENT_LLM_OPERATIONS + 1
        assert starts == MAX_CONCURRENT_LLM_OPERATIONS + 1
        assert peak == MAX_CONCURRENT_LLM_OPERATIONS
    finally:
        release.set()
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await manager.shutdown()


# --- LLM admission quota (stage 073) -----------------------------------------


async def _kind_count(
    sm: async_sessionmaker[AsyncSession], doc_id: int, kind: str
) -> int:
    async with sm() as session:
        count = await session.scalar(
            select(func.count())
            .select_from(Utterance)
            .where(Utterance.document_id == doc_id, Utterance.kind == kind)
        )
        return int(count or 0)


def _quota_manager(
    sm: async_sessionmaker[AsyncSession], limiter: CostLimiter
) -> WorkerManager:
    return WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=StubEditor(
            lambda _blocks, _replica, _recent, _settings: _outcome([NoopOp()])
        ),
        lease_poll_interval=0.005,
        cost_limiter=limiter,
    )


async def test_quota_text_enqueue_rejection_before_row_or_wake(engine: Any) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    limiter = CostLimiter()
    manager = _quota_manager(sm, limiter)
    limiter.admit_llm(7, LLM_QUOTA_UNITS_PER_USER_PER_HOUR)

    async with sm() as session:
        with pytest.raises(QuotaExceededError):
            await enqueue_text_utterance(
                session,
                doc_id,
                "typed replica",
                manager=manager,
                wake=False,
                actor_user_id=7,
            )

    assert await _document_utterance_statuses(sm, doc_id) == []
    assert manager.active_worker_documents() == []
    assert len(manager._queued_documents) == 0


async def test_quota_proofread_rejection_before_row_or_wake(engine: Any) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm, "Alpha\n\nBeta\n")
    limiter = CostLimiter()
    manager = _quota_manager(sm, limiter)
    limiter.admit_llm(7, LLM_QUOTA_UNITS_PER_USER_PER_HOUR)

    async with sm() as session:
        with pytest.raises(QuotaExceededError):
            await enqueue_proofread(
                session,
                doc_id,
                manager=manager,
                wake=False,
                actor_user_id=7,
            )

    assert await _kind_count(sm, doc_id, "proofread") == 0
    assert manager.active_worker_documents() == []
    assert len(manager._queued_documents) == 0


async def test_quota_reprocess_charges_replayable_count(engine: Any) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm, "Alpha\n\nBeta\n")
    await _enqueue(sm, doc_id, "first replica", status="applied", kind="speech")
    await _enqueue(sm, doc_id, "second replica", status="applied", kind="speech")
    limiter = CostLimiter()
    manager = _quota_manager(sm, limiter)
    # 238 prefilled + 2 replayable rows exactly reaches the 240 cap.
    limiter.admit_llm(7, LLM_QUOTA_UNITS_PER_USER_PER_HOUR - 2)

    async with sm() as session:
        row = await enqueue_reprocess(
            session,
            doc_id,
            manager=manager,
            wake=False,
            actor_user_id=7,
        )

    assert row.kind == "reprocess"
    # The reprocess admission consumed 2 units, not merely 1.
    assert not limiter.try_admit_llm(7)
    assert limiter.try_admit_llm(8)


async def test_quota_reprocess_rejection_before_row(engine: Any) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm, "Alpha\n\nBeta\n")
    await _enqueue(sm, doc_id, "first replica", status="applied", kind="speech")
    await _enqueue(sm, doc_id, "second replica", status="applied", kind="speech")
    limiter = CostLimiter()
    manager = _quota_manager(sm, limiter)
    # 239 prefilled leaves only 1 unit; the reprocess needs 2.
    limiter.admit_llm(7, LLM_QUOTA_UNITS_PER_USER_PER_HOUR - 1)

    async with sm() as session:
        with pytest.raises(QuotaExceededError):
            await enqueue_reprocess(
                session,
                doc_id,
                manager=manager,
                wake=False,
                actor_user_id=7,
            )

    assert await _kind_count(sm, doc_id, "reprocess") == 0
    assert manager.active_worker_documents() == []
    assert len(manager._queued_documents) == 0


async def test_quota_retry_rejection_before_mutation(engine: Any) -> None:
    sm = _sessions()
    doc_id, _ = await _create_document(sm)
    failed_id = await _enqueue(
        sm,
        doc_id,
        "retry quota",
        status="failed",
        error_code="conflict",
        error_detail="old failure",
    )
    limiter = CostLimiter()
    manager = _quota_manager(sm, limiter)
    limiter.admit_llm(7, LLM_QUOTA_UNITS_PER_USER_PER_HOUR)

    async with sm() as session:
        with pytest.raises(QuotaExceededError):
            await retry_failed_utterance(
                session,
                doc_id,
                failed_id,
                manager=manager,
                wake=False,
                actor_user_id=7,
            )

    row = await _utterance(sm, failed_id)
    assert row is not None
    assert row["status"] == "failed"
    assert row["error_code"] == "conflict"
    assert row["error_detail"] == "old failure"
    assert manager.active_worker_documents() == []
    assert len(manager._queued_documents) == 0


async def test_auto_proofread_quota_exceeded_is_log_only_skip(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    owner_id = await seed_auth_user(sm)
    doc_id, _ = await _import_document(sm, "Alpha\n\nBeta\n")
    async with sm() as session:
        await set_llm_key(session, "sk-auto-proofread-quota-key")
    limiter = CostLimiter()
    monkeypatch.setattr(worker_service.worker_manager, "_cost_limiter", limiter)
    limiter.admit_llm(owner_id, LLM_QUOTA_UNITS_PER_USER_PER_HOUR)

    async with sm() as session:
        result = await enqueue_auto_proofread(session, doc_id)

    assert result == "quota_exceeded"
    assert await _kind_count(sm, doc_id, "proofread") == 0
