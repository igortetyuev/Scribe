"""Durable manual-edit CAS conflict markers."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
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
from scribe.doc.ops import NoopOp
from scribe.llm.editor import EditorOutcome
from scribe.models import Document, Edit, SemanticIndexState, Utterance, Version
from scribe.services import documents as documents_service
from scribe.services import scribing
from scribe.services import worker as worker_service
from scribe.services.documents import (
    MANUAL_CONFLICT_ERROR_CODE,
    MANUAL_CONFLICT_ERROR_DETAIL,
    MANUAL_CONFLICT_TEXT,
    edit_leases,
    is_unapplied_manual_conflict,
)
from scribe.services.events import Hub
from scribe.services.settings import LlmSettings
from scribe.services.worker import (
    UtteranceStateError,
    WorkerManager,
    claim_next_utterance,
    enqueue_reprocess,
    retry_failed_utterance,
)

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}


class _StubEditor:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def run(
        self,
        blocks: Sequence[Block | Mapping[str, Any]],
        replica: str,
        recent: Sequence[str],
        settings: LlmSettings,
        *,
        title: str | None = None,
    ) -> EditorOutcome:
        self.calls.append(replica)
        return EditorOutcome(ops=[NoopOp()], understanding="unexpected call")


@pytest.fixture
async def engine(tmp_path: Path) -> AsyncIterator[AsyncEngine]:
    eng = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'manual-conflicts.sqlite'}",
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


async def _import_document(
    client: AsyncClient,
    content: str = "Alpha\n\nBeta\n",
) -> dict[str, Any]:
    response = await client.post(
        "/api/documents/import",
        headers=JSON_HEADERS,
        json={"filename": "notes.md", "content": content},
    )
    assert response.status_code == 200, response.text
    return response.json()


async def _put_content(
    client: AsyncClient,
    doc_id: int,
    markdown: str,
    base_version_id: int,
) -> Any:
    return await client.put(
        f"/api/documents/{doc_id}/content",
        headers=JSON_HEADERS,
        json={"markdown": markdown, "base_version_id": base_version_id},
    )


async def _manual_op(
    client: AsyncClient,
    doc_id: int,
    block_id: str,
    md: str,
    base_version_id: int,
) -> Any:
    return await client.post(
        f"/api/documents/{doc_id}/manual-op",
        headers=JSON_HEADERS,
        json={
            "op": "replace",
            "id": block_id,
            "md": md,
            "base_version_id": base_version_id,
        },
    )


async def _advance_head(
    doc_id: int,
    base_version_id: int,
    markdown: str = "Alpha winner\n\nBeta\n",
) -> Version:
    async with _sessions()() as session:
        return await documents_service.update_document_content(
            session, doc_id, markdown, base_version_id, enqueue_trigger=False
        )


async def _utterance_rows(doc_id: int) -> list[Utterance]:
    async with _sessions()() as session:
        return list(
            (
                await session.execute(
                    select(Utterance)
                    .where(Utterance.document_id == doc_id)
                    .order_by(Utterance.seq.asc(), Utterance.id.asc())
                )
            )
            .scalars()
            .all()
        )


async def _conflict_rows(doc_id: int) -> list[Utterance]:
    return [
        row
        for row in await _utterance_rows(doc_id)
        if is_unapplied_manual_conflict(row)
    ]


async def _all_conflict_rows() -> list[Utterance]:
    async with _sessions()() as session:
        rows = list(
            (
                await session.execute(
                    select(Utterance).order_by(Utterance.seq.asc(), Utterance.id.asc())
                )
            )
            .scalars()
            .all()
        )
    return [row for row in rows if is_unapplied_manual_conflict(row)]


def _snapshot(utterance: Utterance) -> dict[str, Any]:
    return {
        "id": utterance.id,
        "document_id": utterance.document_id,
        "seq": utterance.seq,
        "kind": utterance.kind,
        "status": utterance.status,
        "text": utterance.text,
        "started_at": utterance.started_at,
        "ended_at": utterance.ended_at,
        "understanding": utterance.understanding,
        "reasoning": utterance.reasoning,
        "error_code": utterance.error_code,
        "error_detail": utterance.error_detail,
        "version_id": utterance.version_id,
        "source_utterance_id": utterance.source_utterance_id,
        "created_at": utterance.created_at,
    }


async def _head_id(doc_id: int) -> int:
    async with _sessions()() as session:
        doc = await session.get(Document, doc_id)
        assert doc is not None
        assert doc.head_version_id is not None
        return int(doc.head_version_id)


async def _count_rows(model: Any) -> int:
    async with _sessions()() as session:
        return int(
            await session.scalar(select(func.count()).select_from(model)) or 0
        )


async def _queued_events(subscription: Any) -> list[dict[str, Any]]:
    await asyncio.sleep(0)
    events: list[dict[str, Any]] = []
    while subscription.size:
        events.append(await asyncio.wait_for(subscription.get(), timeout=0.5))
    return events


def _assert_conflict_marker(
    row: Utterance,
    *,
    doc_id: int,
    expected_next_seq: int | None = None,
) -> None:
    assert row.document_id == doc_id
    assert row.kind == "manual"
    assert row.status == "failed"
    assert row.text == MANUAL_CONFLICT_TEXT
    assert row.error_code == MANUAL_CONFLICT_ERROR_CODE
    assert row.error_detail == MANUAL_CONFLICT_ERROR_DETAIL
    assert row.version_id is None
    assert row.started_at is not None
    assert row.ended_at is not None
    assert row.understanding is None
    assert row.reasoning is None
    assert row.source_utterance_id is None
    if expected_next_seq is not None:
        assert row.seq == expected_next_seq


async def test_stale_manual_op_records_single_terminal_conflict_marker(
    client: AsyncClient,
    caplog: pytest.LogCaptureFixture,
) -> None:
    imported = await _import_document(client)
    doc_id = int(imported["id"])
    v0 = int(imported["head_version_id"])
    block_id = imported["head_version"]["content"]["blocks"][0]["id"]

    winner = await _manual_op(client, doc_id, block_id, "Alpha winner", v0)
    assert winner.status_code == 200, winner.text
    v1 = int(winner.json()["head_version_id"])
    winner_rows = winner.json()["utterances"]
    winner_version_ids = [row["id"] for row in winner.json()["versions"]]
    edits_before = await _count_rows(Edit)

    async with _sessions()() as session:
        session.add(
            SemanticIndexState(
                document_id=doc_id,
                dirty_seq=4,
                indexed_seq=2,
                cleanup_seq=2,
                created_at=db.utcnow(),
                updated_at=db.utcnow(),
            )
        )
        await session.commit()

    caplog.clear()
    with caplog.at_level(logging.INFO):
        stale = await _manual_op(
            client,
            doc_id,
            block_id,
            "SECRET DRAFT MARKDOWN: stale change",
            v0,
        )
    assert stale.status_code == 409
    assert stale.json()["detail"]["code"] == "head_moved"

    markers = await _conflict_rows(doc_id)
    assert len(markers) == 1
    marker = markers[0]
    _assert_conflict_marker(marker, doc_id=doc_id)
    assert marker.seq == max(row["seq"] for row in winner_rows) + 1

    detail = await client.get(f"/api/documents/{doc_id}")
    assert detail.status_code == 200
    data = detail.json()
    assert data["head_version_id"] == v1
    assert [row["id"] for row in data["versions"]] == winner_version_ids
    assert await _count_rows(Version) == 2
    assert await _count_rows(Edit) == edits_before
    all_rows = await _utterance_rows(doc_id)
    assert [row.kind for row in all_rows] == [
        "import",
        "manual",
        "manual_trigger",
        "manual",
    ]
    assert all_rows[1].status == "applied"
    assert all_rows[1].version_id == v1
    assert all_rows[2].status == "pending"
    assert all_rows[3].status == "failed"
    assert sum(1 for row in all_rows if row.kind == "manual_trigger") == 1
    assert all(row.error_code != "conflict" for row in all_rows[:3])
    assert "SECRET DRAFT MARKDOWN" not in json.dumps(
        [_snapshot(row) for row in all_rows], ensure_ascii=False, default=str
    )

    async with _sessions()() as session:
        state = await session.get(SemanticIndexState, doc_id)
        assert state is not None
        assert (state.dirty_seq, state.indexed_seq, state.cleanup_seq) == (4, 2, 2)

    assert "manual_conflict_recorded" in caplog.text
    assert f"doc_id={doc_id}" in caplog.text
    assert f"utterance_id={marker.id}" in caplog.text
    assert "SECRET DRAFT MARKDOWN" not in caplog.text


async def test_conflict_marker_broadcast_to_all_subscribers(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = Hub()
    monkeypatch.setattr(worker_service.worker_manager, "hub", hub)
    imported = await _import_document(client)
    doc_id = int(imported["id"])
    v0 = int(imported["head_version_id"])
    block_id = imported["head_version"]["content"]["blocks"][0]["id"]
    await _advance_head(doc_id, v0)
    other = await _import_document(client, "Other\n")

    first = hub.subscribe(doc_id)
    second = hub.subscribe(doc_id)
    other_sub = hub.subscribe(int(other["id"]))
    try:
        stale = await _manual_op(
            client, doc_id, block_id, "SECRET EVENT DRAFT", v0
        )
        assert stale.status_code == 409
        marker = (await _conflict_rows(doc_id))[0]

        events = [
            await asyncio.wait_for(first.get(), timeout=1.0),
            await asyncio.wait_for(second.get(), timeout=1.0),
        ]
        assert events[0] == events[1]
        event = events[0]
        assert event["type"] == "utterance"
        assert event["id"] == marker.id
        assert event["document_id"] == doc_id
        assert event["seq"] == marker.seq
        assert event["kind"] == "manual"
        assert event["status"] == "failed"
        assert event["text"] == MANUAL_CONFLICT_TEXT
        assert event["error_code"] == MANUAL_CONFLICT_ERROR_CODE
        assert event["error_detail"] == MANUAL_CONFLICT_ERROR_DETAIL
        assert event["version_id"] is None
        assert event["started_at"] is not None
        assert event["ended_at"] is not None
        assert event["edits"] == []
        assert "SECRET EVENT DRAFT" not in json.dumps(events)
        assert first.size == 0
        assert second.size == 0
        assert await _queued_events(other_sub) == []
    finally:
        first.close()
        second.close()
        other_sub.close()


async def test_stale_raw_content_and_malformed_stale_precedence(
    client: AsyncClient,
) -> None:
    imported = await _import_document(client)
    doc_id = int(imported["id"])
    v0 = int(imported["head_version_id"])
    winner = await _put_content(client, doc_id, "Alpha winner\n\nBeta\n", v0)
    assert winner.status_code == 200, winner.text
    v1 = int(winner.json()["head_version_id"])

    stale = await _put_content(client, doc_id, "SECRET RAW OVERWRITE\n", v0)
    assert stale.status_code == 409
    assert stale.json()["detail"]["code"] == "head_moved"
    assert len(await _conflict_rows(doc_id)) == 1
    assert await _head_id(doc_id) == v1

    malformed_stale_payload = json.dumps(
        {"markdown": "Bad\x00SECRET STALE\n", "base_version_id": v0}
    )
    malformed_stale = await client.put(
        f"/api/documents/{doc_id}/content",
        headers=JSON_HEADERS,
        content=malformed_stale_payload,
    )
    assert malformed_stale.status_code == 409
    assert malformed_stale.json()["detail"]["code"] == "head_moved"
    markers = await _conflict_rows(doc_id)
    assert len(markers) == 2
    assert await _head_id(doc_id) == v1
    assert all("SECRET" not in row.text for row in markers)

    malformed_current_payload = json.dumps(
        {"markdown": "Bad\x00SECRET CURRENT\n", "base_version_id": v1}
    )
    malformed_current = await client.put(
        f"/api/documents/{doc_id}/content",
        headers=JSON_HEADERS,
        content=malformed_current_payload,
    )
    assert malformed_current.status_code == 422
    assert malformed_current.json()["detail"]["code"] == "invalid_document_text"
    assert len(await _conflict_rows(doc_id)) == 2


async def test_unknown_block_on_current_head_creates_no_marker_or_event(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = Hub()
    monkeypatch.setattr(worker_service.worker_manager, "hub", hub)
    imported = await _import_document(client)
    doc_id = int(imported["id"])
    v0 = int(imported["head_version_id"])
    await _advance_head(doc_id, v0)
    subscription = hub.subscribe(doc_id)
    before = len(await _utterance_rows(doc_id))
    try:
        rejected = await _manual_op(
            client, doc_id, "bmissing", "No such block", await _head_id(doc_id)
        )
        assert rejected.status_code == 422
        assert rejected.json()["detail"]["code"] == "invalid_operation"
        assert len(await _utterance_rows(doc_id)) == before
        assert await _conflict_rows(doc_id) == []
        assert await _queued_events(subscription) == []
    finally:
        subscription.close()


async def test_stale_restore_is_not_marked_as_manual_conflict(
    client: AsyncClient,
) -> None:
    imported = await _import_document(client)
    doc_id = int(imported["id"])
    v0 = int(imported["head_version_id"])
    await _advance_head(doc_id, v0)

    stale_restore = await client.post(
        f"/api/documents/{doc_id}/restore/{v0}",
        headers=JSON_HEADERS,
        json={"base_version_id": v0},
    )
    assert stale_restore.status_code == 409
    assert await _conflict_rows(doc_id) == []


async def test_foreign_missing_and_null_owned_documents_create_no_rows_or_events(
    client: AsyncClient,
    non_admin_client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub = Hub()
    monkeypatch.setattr(worker_service.worker_manager, "hub", hub)
    foreign = await _import_document(non_admin_client, "Foreign secret\n")
    foreign_id = int(foreign["id"])
    foreign_v0 = int(foreign["head_version_id"])
    foreign_block = foreign["head_version"]["content"]["blocks"][0]["id"]

    async with _sessions()() as session:
        null_doc = await documents_service.create_document(
            session, "Null owned", owner_id=None
        )
        null_id = int(null_doc.id)
        null_head = int(null_doc.head_version_id or 0)
    missing_id = 999_999

    foreign_before = await _utterance_rows(foreign_id)
    total_before = await _count_rows(Utterance)
    subscriptions = [
        hub.subscribe(foreign_id),
        hub.subscribe(missing_id),
        hub.subscribe(null_id),
    ]
    try:
        cases = [
            (foreign_id, foreign_v0, foreign_block),
            (missing_id, 1, "bmissing"),
            (null_id, null_head, "bmissing"),
        ]
        for doc_id, base_version_id, block_id in cases:
            manual = await _manual_op(
                client, doc_id, block_id, "Nope secret", base_version_id
            )
            content = await _put_content(
                client, doc_id, "Nope secret\n", base_version_id
            )
            for response in (manual, content):
                assert response.status_code == 404
                assert response.json() == {
                    "detail": {"code": "document_not_found"}
                }
        assert await _count_rows(Utterance) == total_before
        assert [row.id for row in await _utterance_rows(foreign_id)] == [
            row.id for row in foreign_before
        ]
        assert await _utterance_rows(null_id) == []
        assert await _head_id(foreign_id) == foreign_v0
        assert await _head_id(null_id) == null_head
        for subscription in subscriptions:
            assert await _queued_events(subscription) == []
    finally:
        for subscription in subscriptions:
            subscription.close()


async def test_conflict_recording_failure_preserves_409_integrity_and_safe_log(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    hub = Hub()
    monkeypatch.setattr(worker_service.worker_manager, "hub", hub)
    imported = await _import_document(client)
    doc_id = int(imported["id"])
    v0 = int(imported["head_version_id"])
    block_id = imported["head_version"]["content"]["blocks"][0]["id"]
    winner = await _put_content(client, doc_id, "Alpha winner\n\nBeta\n", v0)
    assert winner.status_code == 200, winner.text
    v1 = int(winner.json()["head_version_id"])
    before_utterances = len(await _utterance_rows(doc_id))
    before_versions = await _count_rows(Version)
    before_edits = await _count_rows(Edit)
    subscription = hub.subscribe(doc_id)

    async def fail_record(_session: AsyncSession, _doc_id: int) -> Utterance:
        raise RuntimeError("SECRET RECORDING FAILURE BODY")

    monkeypatch.setattr(
        documents_service, "record_manual_conflict", fail_record
    )
    caplog.clear()
    try:
        with caplog.at_level(logging.WARNING):
            stale_manual = await _manual_op(
                client,
                doc_id,
                block_id,
                "SECRET DRAFT MANUAL",
                v0,
            )
            stale_content = await _put_content(
                client, doc_id, "SECRET DRAFT CONTENT\n", v0
            )
        for response in (stale_manual, stale_content):
            assert response.status_code == 409
            assert response.json()["detail"] == {"code": "head_moved"}
        assert await _head_id(doc_id) == v1
        assert len(await _utterance_rows(doc_id)) == before_utterances
        assert await _count_rows(Version) == before_versions
        assert await _count_rows(Edit) == before_edits
        assert await _all_conflict_rows() == []
        assert await _queued_events(subscription) == []
        assert "manual_conflict_record_error" in caplog.text
        assert f"doc_id={doc_id}" in caplog.text
        assert "code=RuntimeError" in caplog.text
        assert "SECRET" not in caplog.text
        assert "SECRET RECORDING FAILURE BODY" not in caplog.text
    finally:
        subscription.close()


async def test_conflict_event_publish_failure_preserves_409_and_marker(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    hub = Hub()
    monkeypatch.setattr(worker_service.worker_manager, "hub", hub)
    imported = await _import_document(client)
    doc_id = int(imported["id"])
    v0 = int(imported["head_version_id"])
    block_id = imported["head_version"]["content"]["blocks"][0]["id"]
    winner = await _put_content(client, doc_id, "Alpha winner\n\nBeta\n", v0)
    assert winner.status_code == 200, winner.text
    v1 = int(winner.json()["head_version_id"])

    def fail_publish(_doc_id: int, _event: dict[str, Any]) -> int:
        raise RuntimeError("SECRET PUBLISH FAILURE BODY")

    monkeypatch.setattr(hub, "publish", fail_publish)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        stale = await _manual_op(
            client, doc_id, block_id, "SECRET PUBLISH DRAFT", v0
        )
    assert stale.status_code == 409
    assert stale.json()["detail"] == {"code": "head_moved"}
    assert await _head_id(doc_id) == v1
    markers = await _conflict_rows(doc_id)
    assert len(markers) == 1
    _assert_conflict_marker(markers[0], doc_id=doc_id)
    assert "manual_conflict_record_error" in caplog.text
    assert f"doc_id={doc_id}" in caplog.text
    assert f"utterance_id={markers[0].id}" in caplog.text
    assert "code=RuntimeError" in caplog.text
    assert "SECRET" not in caplog.text
    assert "SECRET PUBLISH FAILURE BODY" not in caplog.text


async def test_retry_conflict_marker_rejected_and_row_unchanged(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = Hub()
    monkeypatch.setattr(worker_service.worker_manager, "hub", hub)
    imported = await _import_document(client)
    doc_id = int(imported["id"])
    v0 = int(imported["head_version_id"])
    block_id = imported["head_version"]["content"]["blocks"][0]["id"]
    await _advance_head(doc_id, v0)
    stale = await _manual_op(client, doc_id, block_id, "Stale", v0)
    assert stale.status_code == 409
    marker = (await _conflict_rows(doc_id))[0]
    before = _snapshot(marker)
    head_before = await _head_id(doc_id)
    versions_before = await _count_rows(Version)
    subscription = hub.subscribe(doc_id)
    try:
        response = await client.post(
            f"/api/documents/{doc_id}/utterances/{marker.id}/retry",
            headers=JSON_HEADERS,
        )
        assert response.status_code == 409
        assert response.json()["detail"] == {"code": "utterance_not_retryable"}
        assert await _queued_events(subscription) == []

        async with _sessions()() as session:
            with pytest.raises(UtteranceStateError) as caught:
                await retry_failed_utterance(
                    session, doc_id, int(marker.id), wake=False
                )
        assert caught.value.code == "utterance_not_retryable"

        after = (await _conflict_rows(doc_id))[0]
        assert _snapshot(after) == before
        assert await _head_id(doc_id) == head_before
        assert await _count_rows(Version) == versions_before
        assert await _queued_events(subscription) == []
    finally:
        subscription.close()


def test_unapplied_manual_conflict_predicate_is_exact() -> None:
    base = dict(
        document_id=1,
        seq=1,
        kind="manual",
        status="failed",
        text=MANUAL_CONFLICT_TEXT,
        error_code=MANUAL_CONFLICT_ERROR_CODE,
        error_detail=MANUAL_CONFLICT_ERROR_DETAIL,
        version_id=None,
    )
    assert is_unapplied_manual_conflict(Utterance(**base)) is True
    for field, value in (
        ("kind", "speech"),
        ("status", "applied"),
        ("status", "pending"),
        ("status", "noop"),
        ("error_code", None),
        ("error_code", "manual_transfer_failed"),
        ("error_detail", None),
        ("error_detail", "other"),
        ("version_id", 7),
    ):
        changed = {**base, field: value}
        assert is_unapplied_manual_conflict(Utterance(**changed)) is False


async def test_conflict_marker_not_claimed_by_worker_scan(
    client: AsyncClient,
) -> None:
    imported = await _import_document(client)
    doc_id = int(imported["id"])
    v0 = int(imported["head_version_id"])
    await _advance_head(doc_id, v0)
    stale = await _put_content(client, doc_id, "Stale\n", v0)
    assert stale.status_code == 409
    marker = (await _conflict_rows(doc_id))[0]
    before = _snapshot(marker)

    editor = _StubEditor()
    manager = WorkerManager(
        sessionmaker=_sessions(),
        hub=Hub(),
        editor=editor,
        lease_poll_interval=0.005,
    )
    assert await manager.process_next(doc_id) is False
    async with _sessions()() as session:
        assert await claim_next_utterance(session, doc_id) is None
    assert editor.calls == []
    assert _snapshot((await _conflict_rows(doc_id))[0]) == before


async def test_conflict_marker_is_not_replayed_by_reprocess(
    client: AsyncClient,
) -> None:
    imported = await _import_document(client)
    doc_id = int(imported["id"])
    v0 = int(imported["head_version_id"])
    await _advance_head(doc_id, v0)
    stale = await _put_content(client, doc_id, "Stale\n", v0)
    assert stale.status_code == 409
    marker = (await _conflict_rows(doc_id))[0]
    before = _snapshot(marker)

    manager = WorkerManager(
        sessionmaker=_sessions(),
        hub=Hub(),
        lease_poll_interval=0.005,
    )
    async with _sessions()() as session:
        reprocess = await enqueue_reprocess(
            session, doc_id, manager=manager, wake=False
        )
    assert reprocess.kind == "reprocess"
    assert await manager.process_next(doc_id) is True
    assert await manager.process_next(doc_id) is True

    assert _snapshot((await _conflict_rows(doc_id))[0]) == before
    assert await _head_id(doc_id) != v0


async def test_overwrite_after_conflict_creates_separate_rows_and_keeps_marker(
    client: AsyncClient,
) -> None:
    imported = await _import_document(client)
    doc_id = int(imported["id"])
    v0 = int(imported["head_version_id"])
    await _advance_head(doc_id, v0)
    stale = await _put_content(client, doc_id, "Stale overwrite\n", v0)
    assert stale.status_code == 409
    marker = (await _conflict_rows(doc_id))[0]
    before = _snapshot(marker)
    versions_before = await _count_rows(Version)
    edits_before = await _count_rows(Edit)

    current_head = await _head_id(doc_id)
    overwrite = await _put_content(
        client, doc_id, "Alpha recovered\n\nBeta\n", current_head
    )
    assert overwrite.status_code == 200, overwrite.text
    data = overwrite.json()
    new_head = int(data["head_version_id"])
    assert new_head != current_head
    assert await _count_rows(Version) == versions_before + 1
    assert await _count_rows(Edit) == edits_before + 1

    rows = await _utterance_rows(doc_id)
    assert _snapshot((await _conflict_rows(doc_id))[0]) == before
    applied = [row for row in rows if row.kind == "manual" and row.status == "applied"]
    triggers = [row for row in rows if row.kind == "manual_trigger"]
    assert len(applied) == 2
    assert applied[-1].version_id == new_head
    assert len(triggers) == 1
    assert triggers[0].status == "pending"
    assert triggers[0].source_utterance_id == applied[-1].id


async def test_duplicate_and_concurrent_conflicts_create_one_marker_per_attempt(
    client: AsyncClient,
) -> None:
    imported = await _import_document(client)
    doc_id = int(imported["id"])
    v0 = int(imported["head_version_id"])
    block_id = imported["head_version"]["content"]["blocks"][0]["id"]
    await _advance_head(doc_id, v0)

    first, second = await asyncio.gather(
        _manual_op(client, doc_id, block_id, "Stale manual", v0),
        _put_content(client, doc_id, "Stale content\n", v0),
    )
    assert first.status_code == 409
    assert first.json()["detail"]["code"] == "head_moved"
    assert second.status_code == 409
    assert second.json()["detail"]["code"] == "head_moved"
    assert len(await _conflict_rows(doc_id)) == 2

    duplicate = await _put_content(client, doc_id, "Stale content\n", v0)
    assert duplicate.status_code == 409
    markers = await _conflict_rows(doc_id)
    assert len(markers) == 3
    assert len({row.seq for row in markers}) == 3
    assert len({row.id for row in markers}) == 3
    rows = await _utterance_rows(doc_id)
    assert len(rows) == 5
    assert [row.kind for row in rows].count("manual") == 4
    assert sum(1 for row in rows if row.kind == "manual_trigger") == 0
    assert await _count_rows(Version) == 2


async def test_terminal_conflict_marker_deletable_only_as_newest_step(
    client: AsyncClient,
) -> None:
    imported = await _import_document(client)
    doc_id = int(imported["id"])
    v0 = int(imported["head_version_id"])
    await _advance_head(doc_id, v0)
    stale = await _put_content(client, doc_id, "Stale conflict marker\n", v0)
    assert stale.status_code == 409
    marker = (await _conflict_rows(doc_id))[0]
    rows = await _utterance_rows(doc_id)
    assert rows[-1].id == marker.id
    head_before = await _head_id(doc_id)
    versions_before = await _count_rows(Version)

    deleted = await client.delete(
        f"/api/documents/{doc_id}/utterances/{marker.id}",
        headers=JSON_HEADERS,
    )
    assert deleted.status_code == 200, deleted.text
    data = deleted.json()
    assert all(row["id"] != marker.id for row in data["utterances"])
    assert await _conflict_rows(doc_id) == []
    assert await _head_id(doc_id) == head_before
    assert await _count_rows(Version) == versions_before

    imported2 = await _import_document(client, "Second\n")
    doc_id2 = int(imported2["id"])
    v0b = int(imported2["head_version_id"])
    await _advance_head(doc_id2, v0b, markdown="Second winner\n")
    stale2 = await _put_content(client, doc_id2, "Stale second\n", v0b)
    assert stale2.status_code == 409
    marker2 = (await _conflict_rows(doc_id2))[0]
    marker2_before = _snapshot(marker2)
    head2 = await _head_id(doc_id2)
    await _advance_head(doc_id2, head2, markdown="Second newer\n")

    blocked = await client.delete(
        f"/api/documents/{doc_id2}/utterances/{marker2.id}",
        headers=JSON_HEADERS,
    )
    assert blocked.status_code == 409
    assert blocked.json()["detail"]["code"] == "utterance_not_last"
    remaining = await _conflict_rows(doc_id2)
    assert len(remaining) == 1
    assert _snapshot(remaining[0]) == marker2_before


async def test_document_save_commit_failure_leaves_no_partial_rows_or_events(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failure-injection: document save commit failure rolls back all write artifacts."""
    fail_commits = False
    real_commit = AsyncSession.commit

    async def selectively_failing_commit(self: AsyncSession) -> None:
        if fail_commits:
            raise RuntimeError("injected document save commit failure")
        await real_commit(self)

    monkeypatch.setattr(AsyncSession, "commit", selectively_failing_commit)

    async def assert_unchanged(
        doc_id: int,
        *,
        head_id: int,
        versions_before: int,
        edits_before: int,
        utterance_snapshots: list[dict[str, Any]],
    ) -> None:
        assert await _head_id(doc_id) == head_id
        assert await _count_rows(Version) == versions_before
        assert await _count_rows(Edit) == edits_before
        assert [_snapshot(row) for row in await _utterance_rows(doc_id)] == (
            utterance_snapshots
        )

    async def expect_commit_failure(
        doc_id: int,
        head_id: int,
        make_request: Any,
    ) -> None:
        versions_before = await _count_rows(Version)
        edits_before = await _count_rows(Edit)
        utterance_snapshots = [
            _snapshot(row) for row in await _utterance_rows(doc_id)
        ]
        subscription = scribing.scribing_service.hub.subscribe(doc_id)
        nonlocal fail_commits
        try:
            fail_commits = True
            with pytest.raises(
                RuntimeError, match="injected document save commit failure"
            ):
                await make_request()
            assert await _queued_events(subscription) == []
        finally:
            fail_commits = False
            subscription.close()
        await assert_unchanged(
            doc_id,
            head_id=head_id,
            versions_before=versions_before,
            edits_before=edits_before,
            utterance_snapshots=utterance_snapshots,
        )

    # Raw-markdown save path.
    raw_doc = await _import_document(client, "Alpha\n\nBeta\n")
    raw_id = int(raw_doc["id"])
    raw_head = int(raw_doc["head_version_id"])

    async def failing_raw_save() -> Any:
        return await _put_content(client, raw_id, "Changed raw\n", raw_head)

    await expect_commit_failure(raw_id, raw_head, failing_raw_save)

    # Structured block manual-op save path.
    op_doc = await _import_document(client, "One\n\nTwo\n")
    op_id = int(op_doc["id"])
    op_head = int(op_doc["head_version_id"])
    block_id = op_doc["head_version"]["content"]["blocks"][0]["id"]

    async def failing_manual_op() -> Any:
        return await _manual_op(client, op_id, block_id, "One changed", op_head)

    await expect_commit_failure(op_id, op_head, failing_manual_op)

    # Restore save path.
    restore_doc = await _import_document(client, "Original\n")
    restore_id = int(restore_doc["id"])
    restore_v0 = int(restore_doc["head_version_id"])
    updated = await _put_content(client, restore_id, "Updated\n", restore_v0)
    assert updated.status_code == 200, updated.text
    restore_head = int(updated.json()["head_version_id"])

    async def failing_restore() -> Any:
        return await client.post(
            f"/api/documents/{restore_id}/restore/{restore_v0}",
            headers=JSON_HEADERS,
            json={"base_version_id": restore_head},
        )

    await expect_commit_failure(restore_id, restore_head, failing_restore)
