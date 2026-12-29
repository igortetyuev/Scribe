# ruff: noqa: RUF001
"""Stage 015 proofread worker dispatch, enqueue helpers, REST endpoint, and failures."""

from __future__ import annotations

import asyncio
import json
import logging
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
from scribe.doc.ops import NoopOp, Operation, ReplaceOp
from scribe.llm.client import LlmError
from scribe.llm.editor import EditorOutcome
from scribe.llm.proofread import (
    DEFAULT_PROOFREAD_MAX_DOC_CHARS,
    PROOFREAD_AUTO_TEXT,
    PROOFREAD_TEXT,
    Proofreader,
    ProofreadOutcome,
)
from scribe.models import Document, Utterance, Version
from scribe.services import documents as documents_service
from scribe.services import worker as worker_service
from scribe.services.costs import CostLimiter
from scribe.services.documents import (
    ManualOpRequest,
    edit_leases,
)
from scribe.services.events import Hub
from scribe.services.settings import (
    LlmCredentials,
    LlmSettings,
    LlmUpdate,
    ProofreadUpdate,
    SettingsUpdate,
    set_llm_key,
    update_settings,
)
from scribe.services.worker import (
    WorkerManager,
    enqueue_auto_proofread,
    enqueue_proofread,
)

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}


@pytest.fixture
async def engine(tmp_path: Path) -> AsyncIterator[AsyncEngine]:
    eng = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'proofread-worker.sqlite'}",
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


def _sessions() -> async_sessionmaker[AsyncSession]:
    return db.get_sessionmaker()


def _proof_outcome(
    ops: Sequence[Operation],
    *,
    understanding: str | None = "Тема: тест\nПонятно",
    reasoning: str | None = None,
    attempts: list[str] | None = None,
    error: LlmError | None = None,
) -> ProofreadOutcome:
    return ProofreadOutcome(
        understanding=understanding,
        reasoning=reasoning,
        ops=list(ops),
        attempts=attempts if attempts is not None else ["proofread-raw"],
        error=error,
    )


def _edit_outcome(ops: Sequence[Operation]) -> EditorOutcome:
    return EditorOutcome(
        understanding="understood",
        ops=list(ops),
        attempts=["editor-raw"],
    )


class StubProofreader:
    def __init__(
        self,
        handler: Callable[
            [Sequence[Block], LlmSettings, int],
            Awaitable[ProofreadOutcome | EditorOutcome]
            | ProofreadOutcome
            | EditorOutcome,
        ],
    ) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def proofread(
        self,
        blocks: Sequence[Block | Mapping[str, Any]],
        settings: LlmSettings,
        *,
        title: str | None = None,
        max_doc_chars: int = DEFAULT_PROOFREAD_MAX_DOC_CHARS,
    ) -> ProofreadOutcome | EditorOutcome:
        normalized = [
            block if isinstance(block, Block) else Block.model_validate(block)
            for block in blocks
        ]
        self.calls.append(
            {
                "blocks": normalized,
                "settings": settings,
                "title": title,
                "max_doc_chars": max_doc_chars,
            }
        )
        result = self._handler(normalized, settings, max_doc_chars)
        if isinstance(result, (ProofreadOutcome, EditorOutcome)):
            return result
        return await result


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
            return _edit_outcome([NoopOp()])
        result = self._handler(normalized, replica, recent, settings)
        if isinstance(result, EditorOutcome):
            return result
        return await result


class WakeSpyManager:
    def __init__(self, hub: Hub | None = None) -> None:
        self.hub = hub if hub is not None else Hub()
        self.woken: list[int] = []
        self._cost_limiter = CostLimiter()

    def wake(self, doc_id: int) -> None:
        self.woken.append(doc_id)


async def _import_document(
    sm: async_sessionmaker[AsyncSession],
    markdown: str = "Alpha\n\nBeta\n",
    title: str = "Proofread doc",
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
        detail = await documents_service.get_document_detail_response(session, doc.id)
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
    status: str = "pending",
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


async def _status_is(
    sm: async_sessionmaker[AsyncSession], utterance_id: int, status: str
) -> bool:
    row = await _utterance(sm, utterance_id)
    return row is not None and row["status"] == status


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
    sm: async_sessionmaker[AsyncSession], utterance_id: int, status: str
) -> None:
    await _wait_for(
        lambda: _status_is(sm, utterance_id, status),
        label=f"utterance {utterance_id} status {status}",
    )


async def _detail(
    sm: async_sessionmaker[AsyncSession], doc_id: int
) -> documents_service.DocumentDetailOut:
    async with sm() as session:
        return await documents_service.get_document_detail_response(session, doc_id)


async def _utterance_count(
    sm: async_sessionmaker[AsyncSession], doc_id: int, *, kind: str | None = None
) -> int:
    async with sm() as session:
        stmt = select(func.count()).select_from(Utterance).where(
            Utterance.document_id == doc_id
        )
        if kind is not None:
            stmt = stmt.where(Utterance.kind == kind)
        return int(await session.scalar(stmt) or 0)


async def _proofread_count(
    sm: async_sessionmaker[AsyncSession], doc_id: int
) -> int:
    return await _utterance_count(sm, doc_id, kind="proofread")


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


async def _versions_for_utterance(
    sm: async_sessionmaker[AsyncSession], utterance_id: int
) -> list[Version]:
    async with sm() as session:
        result = await session.execute(
            select(Version).where(Version.utterance_id == utterance_id)
        )
        return list(result.scalars().all())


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


async def _set_settings(
    sm: async_sessionmaker[AsyncSession],
    *,
    auto_pause_s: int | None = None,
    max_doc_chars: int | None = None,
) -> None:
    kwargs: dict[str, int] = {}
    if auto_pause_s is not None:
        kwargs["auto_pause_s"] = auto_pause_s
    if max_doc_chars is not None:
        kwargs["max_doc_chars"] = max_doc_chars
    async with sm() as session:
        await update_settings(
            session, SettingsUpdate(proofread=ProofreadUpdate(**kwargs))
        )


async def _configure_key(
    sm: async_sessionmaker[AsyncSession], key: str = "sk-proofread-test-key"
) -> None:
    async with sm() as session:
        await set_llm_key(session, key)


# --- REST enqueue matrix B1-B6, B16, B21 ---


async def test_b1_post_missing_document_returns_404(client: AsyncClient) -> None:
    response = await client.post(
        "/api/documents/999999/proofread", headers=JSON_HEADERS
    )
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "document_not_found"


async def test_b2_post_without_csrf_header_returns_403(
    client: AsyncClient,
) -> None:
    response = await client.post(
        "/api/documents/1/proofread",
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "csrf_required"


async def test_b3_empty_document_returns_422_without_row(
    client: AsyncClient,
) -> None:
    sm = _sessions()
    doc_id = await _create_document(sm)
    response = await client.post(
        f"/api/documents/{doc_id}/proofread", headers=JSON_HEADERS
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "document_empty"
    assert await _utterance_count(sm, doc_id) == 0


async def test_b4_over_default_cap_returns_422_without_row(
    client: AsyncClient,
) -> None:
    sm = _sessions()
    markdown = ("a" * 30_000) + "\n\n" + ("a" * 30_001)
    doc_id, _ = await _import_document(sm, markdown)
    response = await client.post(
        f"/api/documents/{doc_id}/proofread", headers=JSON_HEADERS
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "doc_too_large"
    assert await _proofread_count(sm, doc_id) == 0


@pytest.mark.parametrize("status", ["pending", "processing"])
async def test_b5_inflight_proofread_returns_409_without_duplicate(
    client: AsyncClient, status: str
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    await _enqueue(
        sm, doc_id, PROOFREAD_TEXT, kind="proofread", status=status
    )
    response = await client.post(
        f"/api/documents/{doc_id}/proofread", headers=JSON_HEADERS
    )
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "proofread_in_progress"
    assert await _proofread_count(sm, doc_id) == 1


async def test_b6_valid_post_returns_detail_pending_row_event_and_wake(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    hub = Hub()
    spy = WakeSpyManager(hub)
    monkeypatch.setattr(worker_service, "worker_manager", spy)
    subscription = hub.subscribe(doc_id)
    response = await client.post(
        f"/api/documents/{doc_id}/proofread", headers=JSON_HEADERS
    )
    assert response.status_code == 200, response.text
    data = response.json()
    rows = [item for item in data["utterances"] if item["kind"] == "proofread"]
    assert len(rows) == 1
    assert rows[0]["status"] == "pending"
    assert rows[0]["text"] == PROOFREAD_TEXT
    assert await _proofread_count(sm, doc_id) == 1
    event = await _wait_event(
        subscription,
        lambda item: item["type"] == "utterance"
        and item["kind"] == "proofread"
        and item["status"] == "pending",
    )
    assert event["text"] == PROOFREAD_TEXT
    assert spy.woken == [doc_id]


async def test_b6_post_wakes_when_detail_reconstruction_fails(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    hub = Hub()
    spy = WakeSpyManager(hub)
    monkeypatch.setattr(worker_service, "worker_manager", spy)

    async def fail_detail(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("detail reconstruction failed")

    monkeypatch.setattr(
        documents_service, "get_document_detail_response", fail_detail
    )
    with pytest.raises(RuntimeError, match="detail reconstruction failed"):
        await client.post(
            f"/api/documents/{doc_id}/proofread", headers=JSON_HEADERS
        )
    assert await _proofread_count(sm, doc_id) == 1
    assert spy.woken == [doc_id]


async def test_b6_simultaneous_manual_posts_allow_one_proofread(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    hub = Hub()
    spy = WakeSpyManager(hub)
    monkeypatch.setattr(worker_service, "worker_manager", spy)
    subscription = hub.subscribe(doc_id)

    responses = await asyncio.gather(
        client.post(f"/api/documents/{doc_id}/proofread", headers=JSON_HEADERS),
        client.post(f"/api/documents/{doc_id}/proofread", headers=JSON_HEADERS),
    )
    assert sorted(response.status_code for response in responses) == [200, 409]
    winner = next(item for item in responses if item.status_code == 200)
    loser = next(item for item in responses if item.status_code == 409)
    assert loser.json()["detail"]["code"] == "proofread_in_progress"

    winner_rows = [
        item
        for item in winner.json()["utterances"]
        if item["kind"] == "proofread"
    ]
    assert len(winner_rows) == 1
    assert winner_rows[0]["status"] == "pending"
    assert await _proofread_count(sm, doc_id) == 1

    async with sm() as session:
        utterances = list(
            (
                await session.execute(
                    select(Utterance)
                    .where(Utterance.document_id == doc_id)
                    .order_by(Utterance.seq)
                )
            )
            .scalars()
            .all()
        )
        doc = await session.get(Document, doc_id)
    assert doc is not None
    proofread_rows = [row for row in utterances if row.kind == "proofread"]
    assert len(proofread_rows) == 1
    assert proofread_rows[0].status == "pending"
    seqs = [row.seq for row in utterances]
    assert len(seqs) == len(set(seqs))
    assert doc.next_seq == max(seqs)
    assert await _version_count(sm, doc_id) == 1

    events = await _events_so_far(subscription)
    assert len(events) == 1
    assert events[0]["type"] == "utterance"
    assert events[0]["kind"] == "proofread"
    assert events[0]["status"] == "pending"
    assert spy.woken == [doc_id]


async def test_b16_configurable_limit_enforced_at_enqueue(
    client: AsyncClient,
) -> None:
    sm = _sessions()
    await _set_settings(sm, max_doc_chars=1000)
    too_large_doc, _ = await _import_document(sm, "a" * 1001)
    rejected = await client.post(
        f"/api/documents/{too_large_doc}/proofread", headers=JSON_HEADERS
    )
    assert rejected.status_code == 422
    assert rejected.json()["detail"]["code"] == "doc_too_large"
    assert await _proofread_count(sm, too_large_doc) == 0

    exact_doc, _ = await _import_document(sm, "a" * 1000)
    accepted = await client.post(
        f"/api/documents/{exact_doc}/proofread", headers=JSON_HEADERS
    )
    assert accepted.status_code == 200, accepted.text
    rows = [
        item
        for item in accepted.json()["utterances"]
        if item["kind"] == "proofread"
    ]
    assert len(rows) == 1
    assert rows[0]["status"] == "pending"
    assert rows[0]["text"] == PROOFREAD_TEXT


async def test_b21_manual_post_allowed_when_up_to_date(
    client: AsyncClient,
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    await _enqueue(sm, doc_id, "речь", kind="speech", status="applied")
    await _enqueue(
        sm, doc_id, PROOFREAD_TEXT, kind="proofread", status="applied"
    )
    response = await client.post(
        f"/api/documents/{doc_id}/proofread", headers=JSON_HEADERS
    )
    assert response.status_code == 200, response.text
    rows = [
        item
        for item in response.json()["utterances"]
        if item["kind"] == "proofread"
    ]
    assert [item["status"] for item in rows] == ["applied", "pending"]
    assert await _proofread_count(sm, doc_id) == 2


# --- Auto enqueue matrix B18, B19, B20, B22 ---


async def test_b18_enqueue_auto_proofread_all_outcomes(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    hub = Hub()

    # document_not_found
    async with sm() as session:
        assert await enqueue_auto_proofread(session, 999999, hub=hub) == (
            "document_not_found"
        )

    # document_empty (no key configured, validation precedes key check)
    empty_doc = await _create_document(sm)
    sub = hub.subscribe(empty_doc)
    async with sm() as session:
        assert await enqueue_auto_proofread(session, empty_doc, hub=hub) == (
            "document_empty"
        )
    assert await _events_so_far(sub) == []
    assert await _proofread_count(sm, empty_doc) == 0

    # doc_too_large at the configured enqueue limit
    await _set_settings(sm, max_doc_chars=1000)
    too_large_doc, _ = await _import_document(sm, "a" * 1001)
    sub = hub.subscribe(too_large_doc)
    async with sm() as session:
        assert await enqueue_auto_proofread(session, too_large_doc, hub=hub) == (
            "doc_too_large"
        )
    assert await _events_so_far(sub) == []
    assert await _proofread_count(sm, too_large_doc) == 0
    await _set_settings(sm, max_doc_chars=60_000)

    # llm_key_missing: no key
    doc_id, _ = await _import_document(sm)
    sub = hub.subscribe(doc_id)
    async with sm() as session:
        assert await enqueue_auto_proofread(session, doc_id, hub=hub) == (
            "llm_key_missing"
        )
    assert await _events_so_far(sub) == []
    assert await _proofread_count(sm, doc_id) == 0

    # llm_key_missing: stored key origin no longer matches base_url
    await _configure_key(sm)
    async with sm() as session:
        await update_settings(
            session,
            SettingsUpdate(llm=LlmUpdate(base_url="https://other.example")),
        )
    sub = hub.subscribe(doc_id)
    async with sm() as session:
        assert await enqueue_auto_proofread(session, doc_id, hub=hub) == (
            "llm_key_missing"
        )
    assert await _events_so_far(sub) == []
    async with sm() as session:
        await update_settings(
            session,
            SettingsUpdate(llm=LlmUpdate(base_url="https://api.deepseek.com")),
        )

    # enqueued
    sub = hub.subscribe(doc_id)
    async with sm() as session:
        assert await enqueue_auto_proofread(session, doc_id, hub=hub) == "enqueued"
        utterance = await session.scalar(
            select(Utterance).where(
                Utterance.document_id == doc_id,
                Utterance.kind == "proofread",
            )
        )
        assert utterance is not None
        utterance_id = int(utterance.id)
    assert await _proofread_count(sm, doc_id) == 1
    event = await _wait_event(
        sub,
        lambda item: item["type"] == "utterance"
        and item["id"] == utterance_id
        and item["status"] == "pending",
    )
    assert event["kind"] == "proofread"
    assert event["text"] == PROOFREAD_AUTO_TEXT

    # in_progress: pending
    sub = hub.subscribe(doc_id)
    async with sm() as session:
        assert await enqueue_auto_proofread(session, doc_id, hub=hub) == (
            "in_progress"
        )
    assert await _events_so_far(sub) == []
    assert await _proofread_count(sm, doc_id) == 1

    # in_progress: processing
    async with sm() as session:
        row = await session.get(Utterance, utterance_id)
        assert row is not None
        row.status = "processing"
        await session.commit()
    async with sm() as session:
        assert await enqueue_auto_proofread(session, doc_id, hub=hub) == (
            "in_progress"
        )
    assert await _proofread_count(sm, doc_id) == 1

    # up_to_date: newest proofread newer than newest speech
    up_doc, _ = await _import_document(sm)
    await _enqueue(sm, up_doc, "речь", kind="speech", status="applied")
    await _enqueue(
        sm, up_doc, PROOFREAD_AUTO_TEXT, kind="proofread", status="applied"
    )
    sub = hub.subscribe(up_doc)
    async with sm() as session:
        assert await enqueue_auto_proofread(session, up_doc, hub=hub) == (
            "up_to_date"
        )
    assert await _events_so_far(sub) == []
    assert await _proofread_count(sm, up_doc) == 1

    # disabled: auto_pause_s == 0
    await _set_settings(sm, auto_pause_s=0)
    disabled_doc, _ = await _import_document(sm)
    sub = hub.subscribe(disabled_doc)
    async with sm() as session:
        assert await enqueue_auto_proofread(session, disabled_doc, hub=hub) == (
            "disabled"
        )
    assert await _events_so_far(sub) == []
    assert await _proofread_count(sm, disabled_doc) == 0
    await _set_settings(sm, auto_pause_s=60)


async def test_b19_failed_proofread_is_not_up_to_date(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    await _configure_key(sm)
    doc_id, _ = await _import_document(sm)
    await _enqueue(sm, doc_id, "речь", kind="speech", status="applied")
    await _enqueue(
        sm, doc_id, PROOFREAD_TEXT, kind="proofread", status="failed"
    )
    async with sm() as session:
        assert await enqueue_auto_proofread(session, doc_id, hub=Hub()) == (
            "enqueued"
        )
    assert await _proofread_count(sm, doc_id) == 2
    detail = await _detail(sm, doc_id)
    proofread_rows = [
        item for item in detail.utterances if item.kind == "proofread"
    ]
    assert proofread_rows[-1].status == "pending"
    assert proofread_rows[-1].text == PROOFREAD_AUTO_TEXT


async def test_b19_manual_edit_after_proofread_stays_up_to_date(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    await _configure_key(sm)
    doc_id, imported = await _import_document(sm)
    await _enqueue(sm, doc_id, "речь", kind="speech", status="applied")
    await _enqueue(
        sm, doc_id, PROOFREAD_TEXT, kind="proofread", status="applied"
    )
    base_head = int(imported.head_version_id or 0)
    async with sm() as session:
        await documents_service.update_document_content(
            session, doc_id, "Alpha manual\n\nBeta\n", base_head
        )
    assert await _proofread_count(sm, doc_id) == 1
    async with sm() as session:
        assert await enqueue_auto_proofread(session, doc_id, hub=Hub()) == (
            "up_to_date"
        )
    assert await _proofread_count(sm, doc_id) == 1


async def test_b20_manual_and_auto_row_texts(
    engine: AsyncEngine,
) -> None:
    assert PROOFREAD_TEXT == "Вычитка документа"
    assert PROOFREAD_AUTO_TEXT == "Автовычитка документа"
    sm = _sessions()
    manual_doc, _ = await _import_document(sm)
    async with sm() as session:
        manual = await enqueue_proofread(
            session, manual_doc, hub=Hub(), wake=False
        )
        assert manual.text == PROOFREAD_TEXT
    await _configure_key(sm)
    auto_doc, _ = await _import_document(sm)
    async with sm() as session:
        assert await enqueue_auto_proofread(session, auto_doc, hub=Hub()) == (
            "enqueued"
        )
        auto = await session.scalar(
            select(Utterance).where(
                Utterance.document_id == auto_doc,
                Utterance.kind == "proofread",
            )
        )
        assert auto is not None
        assert auto.text == PROOFREAD_AUTO_TEXT
    assert manual.text == "Вычитка документа"
    assert auto.text == "Автовычитка документа"


async def test_b22_hub_parameter_publishes_on_provided_hub(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    provided = Hub()
    manager_hub = Hub()
    spy = WakeSpyManager(manager_hub)
    monkeypatch.setattr(worker_service, "worker_manager", spy)
    doc_id, _ = await _import_document(sm)
    sub = provided.subscribe(doc_id)
    manager_sub = manager_hub.subscribe(doc_id)
    async with sm() as session:
        utterance = await enqueue_proofread(
            session, doc_id, hub=provided, wake=False
        )
    event = await _wait_event(
        sub,
        lambda item: item["type"] == "utterance" and item["id"] == utterance.id,
    )
    assert event["kind"] == "proofread"
    assert event["status"] == "pending"
    assert await _events_so_far(manager_sub) == []
    assert spy.woken == []

    await _configure_key(sm)
    auto_doc, _ = await _import_document(sm)
    auto_sub = provided.subscribe(auto_doc)
    auto_manager_sub = manager_hub.subscribe(auto_doc)
    async with sm() as session:
        assert await enqueue_auto_proofread(
            session, auto_doc, hub=provided
        ) == "enqueued"
        auto = await session.scalar(
            select(Utterance).where(
                Utterance.document_id == auto_doc,
                Utterance.kind == "proofread",
            )
        )
        assert auto is not None
        auto_id = int(auto.id)
    auto_event = await _wait_event(
        auto_sub,
        lambda item: item["type"] == "utterance" and item["id"] == auto_id,
    )
    assert auto_event["kind"] == "proofread"
    assert auto_event["text"] == PROOFREAD_AUTO_TEXT
    assert await _events_so_far(auto_manager_sub) == []


# --- Worker processing matrix B7-B15 and B17 ---


async def test_b7_worker_applies_replacement_and_keeps_speech_transcript(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm)
    assert imported.head_version is not None
    blocks = imported.head_version.content["blocks"]
    alpha_id = blocks[0]["id"]
    beta_id = blocks[1]["id"]
    speech_id = await _enqueue(
        sm, doc_id, "Исходная расшифровка", kind="speech", status="applied"
    )
    proofreader = StubProofreader(
        lambda _blocks, _settings, _max: _proof_outcome(
            [ReplaceOp(id=alpha_id, md="Alpha corrected")],
            understanding="Тема: тест\nИсправлено",
        )
    )
    hub = Hub()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=hub,
        proofreader=proofreader,
        lease_poll_interval=0.005,
    )
    async with sm() as session:
        proofread = await enqueue_proofread(
            session, doc_id, manager=manager, wake=False
        )
    try:
        await manager.startup()
        await _wait_status(sm, proofread.id, "applied")
    finally:
        await manager.shutdown()

    assert len(proofreader.calls) == 1
    call = proofreader.calls[0]
    assert [block.id for block in call["blocks"]] == [alpha_id, beta_id]
    assert call["title"] == "Proofread doc"
    assert call["max_doc_chars"] == 60_000

    detail = await _detail(sm, doc_id)
    assert detail.head_version is not None
    assert [
        block["md"] for block in detail.head_version.content["blocks"]
    ] == ["Alpha corrected", "Beta"]
    assert len(detail.versions) == 2
    versions = await _versions_for_utterance(sm, proofread.id)
    assert len(versions) == 1
    assert detail.head_version_id == versions[0].id
    row = await _utterance(sm, proofread.id)
    assert row is not None
    assert row["status"] == "applied"
    assert row["version_id"] == versions[0].id
    assert row["understanding"] == "Тема: тест\nИсправлено"
    proofread_out = next(
        item for item in detail.utterances if item.id == proofread.id
    )
    assert [edit.op for edit in proofread_out.edits] == [
        {"op": "replace", "id": alpha_id, "md": "Alpha corrected"}
    ]
    speech = await _utterance(sm, speech_id)
    assert speech is not None
    assert speech["text"] == "Исходная расшифровка"
    assert speech["status"] == "applied"


async def test_b8_noop_marks_noop_without_version(engine: AsyncEngine) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm)
    proofreader = StubProofreader(
        lambda _blocks, _settings, _max: _proof_outcome(
            [NoopOp()], understanding="Тема: тест\nНет правок"
        )
    )
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        proofreader=proofreader,
        lease_poll_interval=0.005,
    )
    async with sm() as session:
        proofread = await enqueue_proofread(
            session, doc_id, manager=manager, wake=False
        )
    try:
        await manager.startup()
        await _wait_status(sm, proofread.id, "noop")
    finally:
        await manager.shutdown()

    row = await _utterance(sm, proofread.id)
    assert row is not None
    assert row["status"] == "noop"
    assert row["version_id"] == imported.head_version_id
    assert row["understanding"] == "Тема: тест\nНет правок"
    assert await _version_count(sm, doc_id) == 1
    assert await _versions_for_utterance(sm, proofread.id) == []


def _real_proofreader(block_id: str, replacement_md: str) -> Proofreader:
    async def resolver() -> LlmCredentials:
        return LlmCredentials(
            api_key="sk-proofread-test-key",
            source="env",
            origin_matches=True,
            error_code=None,
        )

    async def no_sleep(_seconds: float) -> None:
        return None

    async def handler(_request: httpx.Request) -> httpx.Response:
        content = json.dumps(
            {
                "topic": "Тест",
                "understanding": "Понял документ",
                "uncertain": [],
                "operations": [
                    {
                        "op": "replace",
                        "id": block_id,
                        "md": replacement_md,
                    }
                ],
            },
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

    return Proofreader(
        credentials_resolver=resolver,
        transport=httpx.MockTransport(handler),
        sleep=no_sleep,
    )


async def test_b8_canonical_equivalent_replacement_commits_no_version_or_edits(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm, "one\ntwo\n\nBeta\n")
    assert imported.head_version is not None
    alpha_id = imported.head_version.content["blocks"][0]["id"]
    assert imported.head_version.content["blocks"][0]["md"] == "one\ntwo"
    proofreader = _real_proofreader(alpha_id, "one\r\ntwo\n")
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        proofreader=proofreader,
        lease_poll_interval=0.005,
    )
    async with sm() as session:
        proofread = await enqueue_proofread(
            session, doc_id, manager=manager, wake=False
        )
    try:
        await manager.startup()
        await _wait_status(sm, proofread.id, "noop")
    finally:
        await manager.shutdown()

    row = await _utterance(sm, proofread.id)
    assert row is not None
    assert row["status"] == "noop"
    assert row["version_id"] == imported.head_version_id
    assert await _version_count(sm, doc_id) == 1
    assert await _versions_for_utterance(sm, proofread.id) == []
    detail = await _detail(sm, doc_id)
    proofread_out = next(
        item for item in detail.utterances if item.id == proofread.id
    )
    assert proofread_out.edits == []
    assert detail.head_version is not None
    assert detail.head_version.content["blocks"][0]["md"] == "one\ntwo"


async def test_b8_canonical_real_correction_commits_one_replace_version(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm)
    assert imported.head_version is not None
    alpha_id = imported.head_version.content["blocks"][0]["id"]
    proofreader = _real_proofreader(alpha_id, "Alpha corrected\r\n")
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        proofreader=proofreader,
        lease_poll_interval=0.005,
    )
    async with sm() as session:
        proofread = await enqueue_proofread(
            session, doc_id, manager=manager, wake=False
        )
    try:
        await manager.startup()
        await _wait_status(sm, proofread.id, "applied")
    finally:
        await manager.shutdown()

    assert await _version_count(sm, doc_id) == 2
    versions = await _versions_for_utterance(sm, proofread.id)
    assert len(versions) == 1
    detail = await _detail(sm, doc_id)
    assert detail.head_version is not None
    assert detail.head_version_id == versions[0].id
    assert [
        block["md"] for block in detail.head_version.content["blocks"]
    ] == ["Alpha corrected", "Beta"]
    proofread_out = next(
        item for item in detail.utterances if item.id == proofread.id
    )
    assert [edit.op for edit in proofread_out.edits] == [
        {"op": "replace", "id": alpha_id, "md": "Alpha corrected"}
    ]


async def test_b9_head_grows_over_cap_fails_and_retry_works(
    engine: AsyncEngine,
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sm = _sessions()
    await _set_settings(sm, max_doc_chars=1000)
    doc_id, imported = await _import_document(sm, "a" * 1000)
    base_head = int(imported.head_version_id or 0)

    async def handler(
        blocks: Sequence[Block], _settings: LlmSettings, max_doc_chars: int
    ) -> ProofreadOutcome:
        total = sum(len(block.md) for block in blocks)
        if total > max_doc_chars:
            return _proof_outcome(
                [],
                understanding=None,
                attempts=[],
                error=LlmError(
                    "doc_too_large", retryable=False, detail="too large"
                ),
            )
        return _proof_outcome([NoopOp()])

    proofreader = StubProofreader(handler)
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        proofreader=proofreader,
        lease_poll_interval=0.005,
    )
    async with sm() as session:
        proofread = await enqueue_proofread(
            session, doc_id, manager=manager, wake=False
        )
    async with sm() as session:
        await documents_service.update_document_content(
            session, doc_id, "a" * 1001, base_head
        )
    try:
        await manager.startup()
        await _wait_status(sm, proofread.id, "failed")
        row = await _utterance(sm, proofread.id)
        assert row is not None
        assert row["error_code"] == "doc_too_large"
        assert await _version_count(sm, doc_id) == 2
        assert len(proofreader.calls) == 1
        assert proofreader.calls[0]["max_doc_chars"] == 1000

        detail = await _detail(sm, doc_id)
        assert detail.head_version_id is not None
        async with sm() as session:
            await documents_service.update_document_content(
                session, doc_id, "a" * 1000, int(detail.head_version_id)
            )
        monkeypatch.setattr(worker_service, "worker_manager", manager)
        retried = await client.post(
            f"/api/documents/{doc_id}/utterances/{proofread.id}/retry",
            headers=JSON_HEADERS,
        )
        assert retried.status_code == 200, retried.text
        await _wait_status(sm, proofread.id, "noop")
        assert len(proofreader.calls) == 2
        assert await _version_count(sm, doc_id) == 3
    finally:
        await manager.shutdown()


async def test_b10_head_moved_edited_target_reasks_and_commits(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm)
    assert imported.head_version is not None
    blocks = imported.head_version.content["blocks"]
    alpha_id = blocks[0]["id"]
    beta_id = blocks[1]["id"]
    base_head = int(imported.head_version_id or 0)
    calls = 0

    async def handler(
        current_blocks: Sequence[Block],
        _settings: LlmSettings,
        _max_doc_chars: int,
    ) -> ProofreadOutcome:
        nonlocal calls
        calls += 1
        if calls == 1:
            assert [block.id for block in current_blocks] == [alpha_id, beta_id]
            async with sm() as session:
                payload = ManualOpRequest.model_validate(
                    {
                        "op": "replace",
                        "id": alpha_id,
                        "md": "Alpha manual",
                        "base_version_id": base_head,
                    }
                )
                await documents_service.apply_manual_op(session, doc_id, payload)
            return _proof_outcome(
                [ReplaceOp(id=alpha_id, md="Alpha proofread")]
            )
        assert [block.id for block in current_blocks] == [alpha_id, beta_id]
        assert current_blocks[0].md == "Alpha manual"
        return _proof_outcome(
            [ReplaceOp(id=alpha_id, md="Alpha proofread v2")]
        )

    proofreader = StubProofreader(handler)
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        proofreader=proofreader,
        lease_poll_interval=0.005,
    )
    async with sm() as session:
        proofread = await enqueue_proofread(
            session, doc_id, manager=manager, wake=False
        )
    try:
        await manager.startup()
        await _wait_status(sm, proofread.id, "applied")
    finally:
        await manager.shutdown()

    assert len(proofreader.calls) == 2
    detail = await _detail(sm, doc_id)
    assert detail.head_version is not None
    assert [
        block["md"] for block in detail.head_version.content["blocks"]
    ] == ["Alpha proofread v2", "Beta"]
    assert len(detail.versions) == 3
    assert len(await _versions_for_utterance(sm, proofread.id)) == 1


async def test_b11_head_moved_untouched_target_reapplies_without_reask(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm)
    assert imported.head_version is not None
    blocks = imported.head_version.content["blocks"]
    alpha_id = blocks[0]["id"]
    beta_id = blocks[1]["id"]
    base_head = int(imported.head_version_id or 0)
    calls = 0

    async def handler(
        _current_blocks: Sequence[Block],
        _settings: LlmSettings,
        _max_doc_chars: int,
    ) -> ProofreadOutcome:
        nonlocal calls
        calls += 1
        if calls > 1:
            raise AssertionError("unexpected second proofread call")
        async with sm() as session:
            payload = ManualOpRequest.model_validate(
                {
                    "op": "replace",
                    "id": beta_id,
                    "md": "Beta manual",
                    "base_version_id": base_head,
                }
            )
            await documents_service.apply_manual_op(session, doc_id, payload)
        return _proof_outcome([ReplaceOp(id=alpha_id, md="Alpha proofread")])

    proofreader = StubProofreader(handler)
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        proofreader=proofreader,
        lease_poll_interval=0.005,
    )
    async with sm() as session:
        proofread = await enqueue_proofread(
            session, doc_id, manager=manager, wake=False
        )
    try:
        await manager.startup()
        await _wait_status(sm, proofread.id, "applied")
    finally:
        await manager.shutdown()

    assert len(proofreader.calls) == 1
    detail = await _detail(sm, doc_id)
    assert detail.head_version is not None
    assert [
        block["md"] for block in detail.head_version.content["blocks"]
    ] == ["Alpha proofread", "Beta manual"]
    assert len(detail.versions) == 3
    assert len(await _versions_for_utterance(sm, proofread.id)) == 1


async def test_proofread_head_moves_twice_fails_conflict(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm)
    assert imported.head_version is not None
    blocks = imported.head_version.content["blocks"]
    alpha_id = blocks[0]["id"]
    base_head = int(imported.head_version_id or 0)
    calls = 0

    async def handler(
        current_blocks: Sequence[Block],
        _settings: LlmSettings,
        _max_doc_chars: int,
    ) -> ProofreadOutcome:
        nonlocal calls
        calls += 1
        if calls == 1:
            async with sm() as session:
                payload = ManualOpRequest.model_validate(
                    {
                        "op": "replace",
                        "id": alpha_id,
                        "md": "Alpha manual 1",
                        "base_version_id": base_head,
                    }
                )
                await documents_service.apply_manual_op(session, doc_id, payload)
            return _proof_outcome(
                [ReplaceOp(id=alpha_id, md="Alpha proofread 1")]
            )
        assert current_blocks[0].md == "Alpha manual 1"
        detail = await _detail(sm, doc_id)
        assert detail.head_version_id is not None
        async with sm() as session:
            payload = ManualOpRequest.model_validate(
                {
                    "op": "replace",
                    "id": alpha_id,
                    "md": "Alpha manual 2",
                    "base_version_id": int(detail.head_version_id),
                }
            )
            await documents_service.apply_manual_op(session, doc_id, payload)
        return _proof_outcome([ReplaceOp(id=alpha_id, md="Alpha proofread 2")])

    proofreader = StubProofreader(handler)
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        proofreader=proofreader,
        lease_poll_interval=0.005,
    )
    async with sm() as session:
        proofread = await enqueue_proofread(
            session, doc_id, manager=manager, wake=False
        )
    try:
        await manager.startup()
        await _wait_status(sm, proofread.id, "failed")
    finally:
        await manager.shutdown()

    assert len(proofreader.calls) == 2
    row = await _utterance(sm, proofread.id)
    assert row is not None
    assert row["error_code"] == "conflict"
    assert row["error_detail"] == "head_moved_again"
    assert await _versions_for_utterance(sm, proofread.id) == []
    assert await _version_count(sm, doc_id) == 3
    detail = await _detail(sm, doc_id)
    assert detail.head_version is not None
    assert next(
        block["md"] for block in detail.head_version.content["blocks"]
    ) == "Alpha manual 2"


async def test_b12_speech_queued_behind_proofread_stays_fifo(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    order: list[str] = []

    def proof_handler(
        _blocks: Sequence[Block], _settings: LlmSettings, _max: int
    ) -> ProofreadOutcome:
        order.append("proofread")
        return _proof_outcome([NoopOp()])

    def editor_handler(
        _blocks: Sequence[Block],
        _replica: str,
        _recent: Sequence[str],
        _settings: LlmSettings,
    ) -> EditorOutcome:
        order.append("editor")
        return _edit_outcome([NoopOp()])

    proofreader = StubProofreader(proof_handler)
    editor = StubEditor(editor_handler)
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        proofreader=proofreader,
        lease_poll_interval=0.005,
    )
    async with sm() as session:
        proofread = await enqueue_proofread(
            session, doc_id, manager=manager, wake=False
        )
    speech_id = await _enqueue(sm, doc_id, "речь после вычитки")
    try:
        await manager.startup()
        await _wait_status(sm, proofread.id, "noop")
        await _wait_status(sm, speech_id, "noop")
    finally:
        await manager.shutdown()

    assert order == ["proofread", "editor"]
    proof_row = await _utterance(sm, proofread.id)
    speech_row = await _utterance(sm, speech_id)
    assert proof_row is not None and speech_row is not None
    assert int(proof_row["seq"]) < int(speech_row["seq"])


async def test_b13_active_edit_lease_defers_proofread_commit(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm)
    assert imported.head_version is not None
    alpha_id = imported.head_version.content["blocks"][0]["id"]
    now = [1000.0]
    monkeypatch.setattr(edit_leases, "clock", lambda: now[0])
    proofreader = StubProofreader(
        lambda _blocks, _settings, _max: _proof_outcome(
            [ReplaceOp(id=alpha_id, md="Alpha edited")]
        )
    )
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        proofreader=proofreader,
        lease_poll_interval=0.005,
    )
    async with sm() as session:
        proofread = await enqueue_proofread(
            session, doc_id, manager=manager, wake=False
        )
    try:
        _acquire_lease(doc_id)
        await manager.startup()
        await _wait_status(sm, proofread.id, "processing")
        await asyncio.sleep(0.03)
        assert len(proofreader.calls) == 0
        assert await _version_count(sm, doc_id) == 1
        assert await _versions_for_utterance(sm, proofread.id) == []

        now[0] = 1030.0
        await _wait_status(sm, proofread.id, "applied")
        assert len(proofreader.calls) == 1
        assert await _version_count(sm, doc_id) == 2
        assert len(await _versions_for_utterance(sm, proofread.id)) == 1
    finally:
        await manager.shutdown()


async def test_proofread_lease_release_allows_commit(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm)
    assert imported.head_version is not None
    alpha_id = imported.head_version.content["blocks"][0]["id"]
    proofreader = StubProofreader(
        lambda _blocks, _settings, _max: _proof_outcome(
            [ReplaceOp(id=alpha_id, md="Alpha released")]
        )
    )
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        proofreader=proofreader,
        lease_poll_interval=0.005,
    )
    async with sm() as session:
        proofread = await enqueue_proofread(
            session, doc_id, manager=manager, wake=False
        )
    try:
        lease_token = _acquire_lease(doc_id)
        await manager.startup()
        await _wait_status(sm, proofread.id, "processing")
        await asyncio.sleep(0.03)
        assert len(proofreader.calls) == 0
        assert await _versions_for_utterance(sm, proofread.id) == []

        assert edit_leases.release(doc_id, lease_token)
        await _wait_status(sm, proofread.id, "applied")
        assert len(proofreader.calls) == 1
        assert len(await _versions_for_utterance(sm, proofread.id)) == 1
    finally:
        await manager.shutdown()


async def test_b14_later_speech_recent_excludes_proofread_text(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    await _enqueue(
        sm, doc_id, PROOFREAD_TEXT, kind="proofread", status="applied"
    )
    await _enqueue(sm, doc_id, "Первая речь", kind="speech", status="noop")
    speech_id = await _enqueue(
        sm, doc_id, "Вторая речь", kind="speech", status="pending"
    )
    editor = StubEditor()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
    )
    try:
        await manager.startup()
        await _wait_status(sm, speech_id, "noop")
    finally:
        await manager.shutdown()

    assert len(editor.calls) == 1
    assert editor.calls[0]["replica"] == "Вторая речь"
    assert editor.calls[0]["recent"] == ["Первая речь"]
    assert PROOFREAD_TEXT not in editor.calls[0]["recent"]


async def test_b15_logs_contain_no_document_text_prompt_or_completion(
    engine: AsyncEngine, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    sm = _sessions()
    secret_doc = "СекретныйДокументДляЛогирования"
    doc_id, imported = await _import_document(sm, secret_doc + "\n\nBeta\n")
    assert imported.head_version is not None
    block_id = imported.head_version.content["blocks"][0]["id"]
    proofreader = StubProofreader(
        lambda _blocks, _settings, _max: _proof_outcome(
            [ReplaceOp(id=block_id, md=secret_doc + " исправлен")],
            understanding="Тема: СекретнаяТема\nСекретноеПонимание",
            reasoning="СекретноеРассуждение",
            attempts=["СекретныйОтветМодели"],
        )
    )
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        proofreader=proofreader,
        lease_poll_interval=0.005,
    )
    async with sm() as session:
        proofread = await enqueue_proofread(
            session, doc_id, manager=manager, wake=False
        )
    try:
        await manager.startup()
        await _wait_status(sm, proofread.id, "applied")

        async def applied_logged() -> bool:
            return "utterance_applied" in caplog.text

        await _wait_for(applied_logged, label="utterance_applied log")
    finally:
        await manager.shutdown()

    logs = caplog.text
    assert "proofread_enqueued" in logs
    assert "utterance_applied" in logs
    for secret in (
        secret_doc,
        "СекретнаяТема",
        "СекретноеПонимание",
        "СекретноеРассуждение",
        "СекретныйОтветМодели",
        "Ты — вычитчик документов",
    ):
        assert secret not in logs


async def test_b17_limit_lowered_after_enqueue_fails_at_processing(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm, "a" * 1500)

    async def handler(
        blocks: Sequence[Block], _settings: LlmSettings, max_doc_chars: int
    ) -> ProofreadOutcome:
        total = sum(len(block.md) for block in blocks)
        if total > max_doc_chars:
            return _proof_outcome(
                [],
                understanding=None,
                attempts=[],
                error=LlmError(
                    "doc_too_large", retryable=False, detail="too large"
                ),
            )
        return _proof_outcome([NoopOp()])

    proofreader = StubProofreader(handler)
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        proofreader=proofreader,
        lease_poll_interval=0.005,
    )
    async with sm() as session:
        proofread = await enqueue_proofread(
            session, doc_id, manager=manager, wake=False
        )
    await _set_settings(sm, max_doc_chars=1000)
    try:
        await manager.startup()
        await _wait_status(sm, proofread.id, "failed")
    finally:
        await manager.shutdown()

    row = await _utterance(sm, proofread.id)
    assert row is not None
    assert row["status"] == "failed"
    assert row["error_code"] == "doc_too_large"
    assert len(proofreader.calls) == 1
    assert proofreader.calls[0]["max_doc_chars"] == 1000
    assert await _version_count(sm, doc_id) == 1


# --- Failure injection and recovery ---


async def test_startup_recovery_reprocesses_processing_proofread(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    proofread_id = await _enqueue(
        sm, doc_id, PROOFREAD_TEXT, kind="proofread", status="processing"
    )
    proofreader = StubProofreader(
        lambda _blocks, _settings, _max: _proof_outcome([NoopOp()])
    )
    hub = Hub()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=hub,
        proofreader=proofreader,
        lease_poll_interval=0.005,
    )
    subscription = hub.subscribe(doc_id)
    try:
        pending_docs = await manager.startup()
        assert pending_docs == [doc_id]
        await _wait_status(sm, proofread_id, "noop")
        events = await _events_so_far(subscription)
    finally:
        await manager.shutdown()

    pending_events = [
        event
        for event in events
        if event["type"] == "utterance"
        and event["id"] == proofread_id
        and event["status"] == "pending"
    ]
    assert len(pending_events) == 1
    assert len(proofreader.calls) == 1


async def test_proofread_existing_version_reconciles_without_duplicate(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm)
    assert imported.head_version is not None
    alpha_id = imported.head_version.content["blocks"][0]["id"]
    base_head = int(imported.head_version_id or 0)
    existing_version_ids: list[int] = []

    async def handler(
        _blocks: Sequence[Block], _settings: LlmSettings, _max: int
    ) -> ProofreadOutcome:
        async with sm() as session:
            version = await documents_service.commit_version(
                session,
                doc_id,
                base_head,
                documents_service.serialize_blocks([]),
                proofread_placeholder[0],
                [],
            )
            existing_version_ids.append(int(version.id))
        return _proof_outcome(
            [ReplaceOp(id=alpha_id, md="Stale proofread")]
        )

    proofreader = StubProofreader(handler)
    hub = Hub()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=hub,
        proofreader=proofreader,
        lease_poll_interval=0.005,
    )
    async with sm() as session:
        proofread = await enqueue_proofread(
            session, doc_id, manager=manager, wake=False
        )
    proofread_placeholder = [int(proofread.id)]
    subscription = hub.subscribe(doc_id)
    wait_sub = hub.subscribe(doc_id)
    try:
        await manager.startup()
        await _wait_event(
            wait_sub,
            lambda event: event["type"] == "utterance"
            and event["id"] == proofread.id
            and event["status"] == "applied",
        )
        await asyncio.sleep(0.01)
        events = await _events_so_far(subscription)
    finally:
        await manager.shutdown()

    assert len(existing_version_ids) == 1
    assert len(await _versions_for_utterance(sm, proofread.id)) == 1
    assert await _version_count(sm, doc_id) == 2
    row = await _utterance(sm, proofread.id)
    assert row is not None
    assert row["status"] == "applied"
    assert row["version_id"] == existing_version_ids[0]
    assert row["error_code"] is None
    version_events = [
        event
        for event in events
        if event["type"] == "version"
        and event["utterance_id"] == proofread.id
    ]
    assert len(version_events) == 1
    assert len(proofreader.calls) == 1


async def test_proofread_injected_commit_error_recovers_once(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm)
    assert imported.head_version is not None
    alpha_id = imported.head_version.content["blocks"][0]["id"]
    proofreader = StubProofreader(
        lambda _blocks, _settings, _max: _proof_outcome(
            [ReplaceOp(id=alpha_id, md="Alpha fixed")]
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
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        proofreader=proofreader,
        lease_poll_interval=0.005,
    )
    async with sm() as session:
        proofread = await enqueue_proofread(
            session, doc_id, manager=manager, wake=False
        )
    try:
        await manager.startup()
        await asyncio.wait_for(first_failed.wait(), timeout=3.0)
        await _wait_for(
            lambda: _status_is(sm, proofread.id, "processing"),
            label="processing after commit error",
        )
        await asyncio.sleep(0.02)
        assert len(proofreader.calls) == 1
        assert await _versions_for_utterance(sm, proofread.id) == []

        await manager.startup()
        await _wait_status(sm, proofread.id, "applied")
        assert len(proofreader.calls) == 2
        assert commit_calls == 2
        assert len(await _versions_for_utterance(sm, proofread.id)) == 1
        assert await _version_count(sm, doc_id) == 2
    finally:
        await manager.shutdown()


async def test_proofreader_exception_marks_editor_error_document_unchanged(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm)

    async def handler(
        _blocks: Sequence[Block], _settings: LlmSettings, _max: int
    ) -> ProofreadOutcome:
        raise RuntimeError("СекретнаяОшибкаВычитки")

    proofreader = StubProofreader(handler)
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        proofreader=proofreader,
        lease_poll_interval=0.005,
    )
    async with sm() as session:
        proofread = await enqueue_proofread(
            session, doc_id, manager=manager, wake=False
        )
    try:
        await manager.startup()
        await _wait_status(sm, proofread.id, "failed")
    finally:
        await manager.shutdown()

    row = await _utterance(sm, proofread.id)
    assert row is not None
    assert row["status"] == "failed"
    assert row["error_code"] == "editor_error"
    assert row["error_detail"] == "RuntimeError"
    assert "СекретнаяОшибкаВычитки" not in str(row["error_detail"])
    assert len(proofreader.calls) == 1
    assert await _version_count(sm, doc_id) == 1
    detail = await _detail(sm, doc_id)
    assert detail.head_version is not None
    assert detail.head_version_id == imported.head_version_id
    assert [
        block["md"] for block in detail.head_version.content["blocks"]
    ] == ["Alpha", "Beta"]


async def test_poison_proofreader_failure_is_not_retried_automatically(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    proofreader = StubProofreader(
        lambda _blocks, _settings, _max: _proof_outcome(
            [],
            understanding=None,
            attempts=["bad"],
            error=LlmError(
                "llm_invalid_output", retryable=False, detail="bad reply"
            ),
        )
    )
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        proofreader=proofreader,
        lease_poll_interval=0.005,
    )
    async with sm() as session:
        proofread = await enqueue_proofread(
            session, doc_id, manager=manager, wake=False
        )
    try:
        await manager.startup()
        await _wait_status(sm, proofread.id, "failed")
        row = await _utterance(sm, proofread.id)
        assert row is not None
        assert row["error_code"] == "llm_invalid_output"
        assert await _version_count(sm, doc_id) == 1
        manager.wake(doc_id)
        await asyncio.sleep(0.03)
        assert await manager.recover() == []
        assert len(proofreader.calls) == 1
        assert await _status_is(sm, proofread.id, "failed")
    finally:
        await manager.shutdown()


async def test_duplicate_proofread_wakeups_apply_once(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm)
    assert imported.head_version is not None
    alpha_id = imported.head_version.content["blocks"][0]["id"]
    proofreader = StubProofreader(
        lambda _blocks, _settings, _max: _proof_outcome(
            [ReplaceOp(id=alpha_id, md="Alpha once")]
        )
    )
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        proofreader=proofreader,
        lease_poll_interval=0.005,
    )
    async with sm() as session:
        proofread = await enqueue_proofread(
            session, doc_id, manager=manager, wake=False
        )
    try:
        await manager.startup()
        manager.wake(doc_id)
        manager.wake(doc_id)
        await _wait_status(sm, proofread.id, "applied")
        manager.wake(doc_id)
        await asyncio.sleep(0.03)
    finally:
        await manager.shutdown()

    assert len(proofreader.calls) == 1
    assert len(await _versions_for_utterance(sm, proofread.id)) == 1
    assert await _version_count(sm, doc_id) == 2


async def test_response_format_fallback_transparent_and_cached_across_rows(
    engine: AsyncEngine,
) -> None:
    """Release 5.2 integration: gpt2giga-style json_object rejection stays
    invisible to the worker (row completes normally) and the process-local
    capability cache spares the second document the discovery request."""
    sm = _sessions()
    doc_first, _ = await _import_document(sm, "Alpha one\n\nBeta one\n")
    doc_second, _ = await _import_document(sm, "Alpha two\n\nBeta two\n")

    modes: list[str | None] = []
    schema_names: list[str | None] = []

    async def resolver() -> LlmCredentials:
        return LlmCredentials(
            api_key="sk-proofread-test-key",
            source="env",
            origin_matches=True,
            error_code=None,
        )

    async def no_sleep(_seconds: float) -> None:
        return None

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        response_format = body.get("response_format")
        if isinstance(response_format, dict):
            modes.append(response_format.get("type"))
            schema = response_format.get("json_schema")
            schema_names.append(
                schema.get("name") if isinstance(schema, dict) else None
            )
        else:
            modes.append(None)
            schema_names.append(None)
        if modes[-1] == "json_object":
            return httpx.Response(
                400,
                json={
                    "error": {
                        "code": "unsupported_response_format",
                        "param": "response_format.type",
                        "message": "response_format.type is not supported",
                    }
                },
            )
        content = json.dumps(
            {
                "topic": "Тест",
                "understanding": "Понял документ",
                "uncertain": [],
                "operations": [{"op": "noop"}],
            },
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

    proofreader = Proofreader(
        credentials_resolver=resolver,
        transport=httpx.MockTransport(handler),
        sleep=no_sleep,
    )
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        proofreader=proofreader,
        lease_poll_interval=0.005,
    )
    async with sm() as session:
        first = await enqueue_proofread(
            session, doc_first, manager=manager, wake=False
        )
    try:
        await manager.startup()
        await _wait_status(sm, first.id, "noop")
        async with sm() as session:
            second = await enqueue_proofread(
                session, doc_second, manager=manager, wake=False
            )
        manager.wake(doc_second)
        await _wait_status(sm, second.id, "noop")
    finally:
        await manager.shutdown()

    assert modes == ["json_object", "json_schema", "json_schema"]
    assert schema_names == [None, "proofread_reply", "proofread_reply"]
    for row_id in (first.id, second.id):
        row = await _utterance(sm, row_id)
        assert row is not None
        assert row["status"] == "noop"
        assert row["error_code"] is None
        assert row["error_detail"] is None
