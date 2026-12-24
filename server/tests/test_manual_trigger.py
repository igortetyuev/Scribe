"""Manual edits as asynchronous semantic LLM triggers."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from scribe import db
from scribe.db import Base
from scribe.doc.blocks import Block
from scribe.doc.ops import NoopOp, ReplaceOp
from scribe.llm.client import LlmError
from scribe.llm.editor import EditorOutcome
from scribe.llm.manual_transfer import (
    MANUAL_PROPAGATION_SYSTEM_PROMPT,
    ManualEditPropagator,
    ManualHunk,
    build_transfer_payload,
)
from scribe.models import Utterance
from scribe.services import documents as documents_service
from scribe.services.events import Hub
from scribe.services.settings import LlmCredentials, LlmSettings
from scribe.services.worker import (
    WorkerManager,
    enqueue_reprocess,
    retry_failed_utterance,
)

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}

FAKE_CREDENTIALS = LlmCredentials(
    api_key="sk-manual-trigger-test-key",
    source="env",
    origin_matches=True,
    error_code=None,
)


@pytest.fixture
async def engine(tmp_path: Path) -> AsyncIterator[AsyncEngine]:
    eng = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'manual-trigger.sqlite'}",
        connect_args={"timeout": 30},
    )
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    db.set_engine(eng)
    try:
        yield eng
    finally:
        await db.dispose_engine()


def _sessions() -> async_sessionmaker[AsyncSession]:
    return db.get_sessionmaker()


class StubPropagation:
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

    async def propagate(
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
        result = self._handler(normalized, list(hunks), settings)
        if isinstance(result, EditorOutcome):
            return result
        return await result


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
            raise TimeoutError(f"timed out waiting for {label}")
        await asyncio.sleep(0.01)


async def _utterance_row(
    sm: async_sessionmaker[AsyncSession], utterance_id: int
) -> Utterance:
    async with sm() as session:
        row = await session.get(Utterance, utterance_id)
        assert row is not None
        return row


async def _utterance_status(
    sm: async_sessionmaker[AsyncSession], utterance_id: int
) -> str:
    return (await _utterance_row(sm, utterance_id)).status


async def _wait_status(
    sm: async_sessionmaker[AsyncSession], utterance_id: int, status: str
) -> None:
    await _wait_for(
        lambda: _status_is(sm, utterance_id, status),
        label=f"utterance {utterance_id} status {status}",
    )


async def _status_is(
    sm: async_sessionmaker[AsyncSession], utterance_id: int, status: str
) -> bool:
    return await _utterance_status(sm, utterance_id) == status


async def _drain(manager: WorkerManager, doc_id: int) -> None:
    async def drained() -> bool:
        async with _sessions()() as session:
            pending = await session.scalar(
                select(Utterance.id)
                .where(
                    Utterance.document_id == doc_id,
                    Utterance.status.in_(("collecting", "pending", "processing")),
                )
                .limit(1)
            )
            return pending is None

    try:
        await _wait_for(drained, timeout=5.0, label="document queue drain")
    finally:
        await manager.shutdown()


async def _head_mds(sm: async_sessionmaker[AsyncSession], doc_id: int) -> list[str]:
    async with sm() as session:
        detail = await documents_service.get_document_detail_response(session, doc_id)
    assert detail.head_version is not None
    return [str(block["md"]) for block in detail.head_version.content["blocks"]]


async def _imported_doc(client: AsyncClient) -> dict[str, Any]:
    response = await client.post(
        "/api/documents/import",
        headers=JSON_HEADERS,
        json={"filename": "notes.md", "content": "Alpha\n\nBeta\n"},
    )
    assert response.status_code == 200, response.text
    return response.json()


async def _replace_first_block(client: AsyncClient, imported: dict[str, Any]) -> dict[str, Any]:
    block_id = imported["head_version"]["content"]["blocks"][0]["id"]
    response = await client.post(
        f"/api/documents/{imported['id']}/manual-op",
        headers=JSON_HEADERS,
        json={
            "op": "replace",
            "id": block_id,
            "md": "Alpha fixed",
            "base_version_id": imported["head_version_id"],
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


async def test_manual_op_applies_edit_and_enqueues_manual_trigger(
    client: AsyncClient,
) -> None:
    imported = await _imported_doc(client)
    data = await _replace_first_block(client, imported)

    assert [block["md"] for block in data["head_version"]["content"]["blocks"]] == [
        "Alpha fixed",
        "Beta",
    ]
    manual_rows = [row for row in data["utterances"] if row["kind"] == "manual"]
    trigger_rows = [
        row for row in data["utterances"] if row["kind"] == "manual_trigger"
    ]
    assert len(manual_rows) == 1
    assert len(trigger_rows) == 1
    assert manual_rows[0]["status"] == "applied"
    assert manual_rows[0]["version_id"] == data["head_version_id"]
    assert trigger_rows[0]["status"] == "pending"
    assert trigger_rows[0]["text"] == "Учёт ручной правки"
    assert trigger_rows[0]["seq"] == manual_rows[0]["seq"] + 1


async def test_manual_content_update_enqueues_manual_trigger(
    client: AsyncClient,
) -> None:
    imported = await _imported_doc(client)
    response = await client.put(
        f"/api/documents/{imported['id']}/content",
        headers=JSON_HEADERS,
        json={
            "markdown": "Alpha fixed\n\nBeta\n",
            "base_version_id": imported["head_version_id"],
        },
    )
    assert response.status_code == 200, response.text
    rows = response.json()["utterances"]
    assert [row["kind"] for row in rows[-2:]] == ["manual", "manual_trigger"]
    assert rows[-1]["status"] == "pending"


async def test_manual_content_update_without_changes_skips_trigger(
    client: AsyncClient,
) -> None:
    imported = await _imported_doc(client)
    response = await client.put(
        f"/api/documents/{imported['id']}/content",
        headers=JSON_HEADERS,
        json={
            "markdown": "Alpha\n\nBeta\n",
            "base_version_id": imported["head_version_id"],
        },
    )
    assert response.status_code == 200, response.text
    assert not any(
        row["kind"] == "manual_trigger" for row in response.json()["utterances"]
    )


async def test_manual_trigger_propagates_followup_without_replacing_user_edit(
    client: AsyncClient,
) -> None:
    imported = await _imported_doc(client)
    data = await _replace_first_block(client, imported)
    doc_id = int(data["id"])
    trigger = next(row for row in data["utterances"] if row["kind"] == "manual_trigger")
    beta_id = data["head_version"]["content"]["blocks"][1]["id"]

    propagation = StubPropagation(
        lambda _blocks, _hunks, _settings: EditorOutcome(
            ops=[ReplaceOp(id=beta_id, md="Beta uses Alpha fixed")],
            understanding="уточнил связанный блок",
        )
    )
    manager = WorkerManager(
        sessionmaker=_sessions(),
        hub=Hub(),
        manual_propagation=propagation,
        lease_poll_interval=0.005,
    )
    try:
        await manager.startup()
        await _wait_status(_sessions(), int(trigger["id"]), "applied")
    finally:
        await manager.shutdown()

    assert len(propagation.calls) == 1
    call = propagation.calls[0]
    assert [block.md for block in call["blocks"]] == ["Alpha fixed", "Beta"]
    assert len(call["hunks"]) == 1
    assert call["hunks"][0].before == ["Alpha"]
    assert call["hunks"][0].after == ["Alpha fixed"]
    assert await _head_mds(_sessions(), doc_id) == [
        "Alpha fixed",
        "Beta uses Alpha fixed",
    ]
    row = await _utterance_row(_sessions(), int(trigger["id"]))
    assert row.understanding == (
        "Ручная правка учтена в контексте документа: уточнил связанный блок"
    )


async def test_manual_trigger_failure_preserves_edit_and_retry_succeeds(
    client: AsyncClient,
) -> None:
    imported = await _imported_doc(client)
    data = await _replace_first_block(client, imported)
    doc_id = int(data["id"])
    trigger = next(row for row in data["utterances"] if row["kind"] == "manual_trigger")
    beta_id = data["head_version"]["content"]["blocks"][1]["id"]
    state = {"calls": 0}

    def propagate(
        _blocks: Sequence[Block], _hunks: Sequence[ManualHunk], _settings: LlmSettings
    ) -> EditorOutcome:
        state["calls"] += 1
        if state["calls"] == 1:
            return EditorOutcome(
                error=LlmError("llm_key_missing", retryable=False, detail="missing")
            )
        return EditorOutcome(
            ops=[ReplaceOp(id=beta_id, md="Beta corrected by context")],
            understanding="исправил следствие",
        )

    manager = WorkerManager(
        sessionmaker=_sessions(),
        hub=Hub(),
        manual_propagation=StubPropagation(propagate),
        lease_poll_interval=0.005,
    )
    try:
        await manager.startup()
        await _wait_status(_sessions(), int(trigger["id"]), "failed")
        assert await _head_mds(_sessions(), doc_id) == ["Alpha fixed", "Beta"]

        async with _sessions()() as session:
            await retry_failed_utterance(
                session, doc_id, int(trigger["id"]), manager=manager, wake=False
            )
        manager.wake(doc_id)
        await _wait_status(_sessions(), int(trigger["id"]), "applied")
    finally:
        await manager.shutdown()

    assert state["calls"] == 2
    assert await _head_mds(_sessions(), doc_id) == [
        "Alpha fixed",
        "Beta corrected by context",
    ]


async def test_manual_trigger_is_replayed_after_reprocess(
    client: AsyncClient, engine: AsyncEngine
) -> None:
    del engine
    imported = await _imported_doc(client)
    data = await _replace_first_block(client, imported)
    doc_id = int(data["id"])
    trigger = next(row for row in data["utterances"] if row["kind"] == "manual_trigger")
    beta_id = data["head_version"]["content"]["blocks"][1]["id"]

    propagation = StubPropagation(
        lambda blocks, _hunks, _settings: EditorOutcome(
            ops=[ReplaceOp(id=blocks[1].id, md="Beta follows Alpha fixed")],
            understanding="обновил следствие",
        )
    )
    manager = WorkerManager(
        sessionmaker=_sessions(),
        hub=Hub(),
        manual_propagation=propagation,
        lease_poll_interval=0.005,
    )
    await manager.startup()
    await _wait_status(_sessions(), int(trigger["id"]), "applied")

    async with _sessions()() as session:
        await enqueue_reprocess(session, doc_id, manager=manager, wake=False)
    manager.wake(doc_id)
    await _drain(manager, doc_id)

    assert len(propagation.calls) == 2
    assert await _head_mds(_sessions(), doc_id) == [
        "Alpha fixed",
        "Beta follows Alpha fixed",
    ]
    rows = (await _utterance_row(_sessions(), int(trigger["id"])),)
    assert rows[0].status == "applied"
    assert beta_id is not None  # source ids remain stable through exact replay


def _propagation_reply(operations: list[dict[str, Any]]) -> httpx.Response:
    content = json.dumps(
        {"understanding": "Учёл правку", "operations": operations},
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


@pytest.mark.asyncio
async def test_manual_edit_propagator_payload_and_prompt() -> None:
    blocks = [
        Block(id="baaaaaaa", type="paragraph", md="Alpha fixed"),
        Block(id="baaaaaab", type="paragraph", md="Beta"),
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
        return _propagation_reply(
            [{"op": "replace", "id": "baaaaaab", "md": "Beta uses Alpha fixed"}]
        )

    async def resolver() -> LlmCredentials:
        return FAKE_CREDENTIALS

    propagator = ManualEditPropagator(
        credentials_resolver=resolver,
        transport=httpx.MockTransport(handler),
    )
    outcome = await propagator.propagate(
        blocks, hunks, LlmSettings(), title="Doc title"
    )

    assert outcome.error is None
    assert [op.op for op in outcome.ops] == ["replace"]
    assert len(requests) == 1
    body = json.loads(requests[0].content.decode("utf-8"))
    messages = body["messages"]
    assert messages[0]["content"] == MANUAL_PROPAGATION_SYSTEM_PROMPT
    assert "логические цепочки" in MANUAL_PROPAGATION_SYSTEM_PROMPT
    assert "унифицируй названия" in MANUAL_PROPAGATION_SYSTEM_PROMPT
    assert json.loads(messages[1]["content"]) == build_transfer_payload(
        blocks, hunks, title="Doc title"
    )

