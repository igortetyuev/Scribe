"""Stage 051 committed REST mutation realtime publication tests."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from test_scribe_ws import open_ws

from scribe import db
from scribe.app import create_app
from scribe.models import Document, Utterance, Version
from scribe.services import documents as documents_service
from scribe.services import scribing
from scribe.services import worker as worker_service
from scribe.services.events import Hub, Subscription, document_changed_event
from scribe.services.scribing import ScribingService

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}


@pytest.fixture
def hub() -> Hub:
    return Hub()


@pytest.fixture
async def service(
    hub: Hub, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[ScribingService]:
    svc = ScribingService(hub=hub)
    monkeypatch.setattr(scribing, "scribing_service", svc)
    yield svc
    await svc.shutdown()


@pytest.fixture(autouse=True)
def wake_spy(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    woke: list[int] = []

    def _wake(doc_id: int, **_kwargs: Any) -> None:
        woke.append(doc_id)

    monkeypatch.setattr(worker_service, "wake_document", _wake)
    return woke


async def _create_document(
    client: AsyncClient, title: str = "Realtime doc"
) -> dict[str, Any]:
    response = await client.post(
        "/api/documents", headers=JSON_HEADERS, json={"title": title}
    )
    assert response.status_code == 200, response.text
    return response.json()


async def _import_document(
    client: AsyncClient,
    filename: str = "doc.md",
    content: str = "Alpha\n\nBeta\n",
) -> dict[str, Any]:
    response = await client.post(
        "/api/documents/import",
        headers=JSON_HEADERS,
        json={"filename": filename, "content": content},
    )
    assert response.status_code == 200, response.text
    return response.json()


async def _next_event(subscription: Subscription) -> dict[str, Any]:
    event = await asyncio.wait_for(subscription.get(), timeout=1.0)
    assert subscription.size == 0
    return event


async def _queued_events(subscription: Subscription) -> list[dict[str, Any]]:
    await asyncio.sleep(0)
    events: list[dict[str, Any]] = []
    while subscription.size:
        events.append(await subscription.get())
    return events


async def _head_id(doc_id: int) -> int:
    async with db.get_sessionmaker()() as session:
        doc = await session.get(Document, doc_id)
        assert doc is not None
        assert doc.head_version_id is not None
        return int(doc.head_version_id)


async def _version_ids(doc_id: int) -> list[int]:
    async with db.get_sessionmaker()() as session:
        rows = (
            await session.execute(
                select(Version.id)
                .where(Version.document_id == doc_id)
                .order_by(Version.seq.asc())
            )
        ).scalars().all()
        return [int(row) for row in rows]


def test_document_changed_event_shape_and_fixed_reasons() -> None:
    event = document_changed_event(42, "manual_edit")
    assert event == {
        "type": "document_changed",
        "document_id": 42,
        "reason": "manual_edit",
    }
    assert set(event) == {"type", "document_id", "reason"}
    for reason in ("metadata", "restore", "utterance_delete"):
        assert document_changed_event(7, reason)["reason"] == reason
    for bad_reason in ("", "Metadata", "manual-edit", "free text", None):
        with pytest.raises(ValueError):
            document_changed_event(7, bad_reason)  # type: ignore[arg-type]


async def test_hub_fans_out_to_two_subscribers_without_cross_document_leak() -> None:
    hub = Hub()
    first = hub.subscribe(7)
    second = hub.subscribe(7)
    other = hub.subscribe(8)
    try:
        event = document_changed_event(7, "metadata")
        assert hub.publish(7, event) == 2
        assert await asyncio.wait_for(first.get(), timeout=1.0) == event
        assert await asyncio.wait_for(second.get(), timeout=1.0) == event
        assert hub.publish(7, event) == 2
        assert await asyncio.wait_for(first.get(), timeout=1.0) == event
        assert await asyncio.wait_for(second.get(), timeout=1.0) == event
        assert other.size == 0

        other_event = document_changed_event(8, "restore")
        assert hub.publish(8, other_event) == 1
        assert await asyncio.wait_for(other.get(), timeout=1.0) == other_event
        assert first.size == 0
        assert second.size == 0
    finally:
        first.close()
        second.close()
        other.close()


async def test_websocket_forwarding_to_two_connections_and_cross_document_isolation(
    client: AsyncClient,
    hub: Hub,
    service: ScribingService,
) -> None:
    app = create_app()
    imported = await _import_document(client)
    doc_id = int(imported["id"])
    other_doc = await _create_document(client, "Other")
    other_id = int(other_doc["id"])
    first_ws, _ = await open_ws(app, doc_id)
    second_ws, _ = await open_ws(app, doc_id)
    other_ws, _ = await open_ws(app, other_id)
    try:
        block_id = imported["head_version"]["content"]["blocks"][0]["id"]
        response = await client.post(
            f"/api/documents/{doc_id}/manual-op",
            headers=JSON_HEADERS,
            json={
                "op": "replace",
                "id": block_id,
                "md": "Alpha edited",
                "base_version_id": imported["head_version_id"],
            },
        )
        assert response.status_code == 200, response.text
        expected = {
            "type": "document_changed",
            "document_id": doc_id,
            "reason": "manual_edit",
        }
        first_event = await first_ws.receive_until(
            lambda event: event["type"] == "document_changed"
        )
        second_event = await second_ws.receive_until(
            lambda event: event["type"] == "document_changed"
        )
        assert first_event == expected
        assert second_event == expected
        with pytest.raises(AssertionError):
            await other_ws.receive_until(
                lambda event: event["type"] == "document_changed",
                timeout=0.1,
            )
        assert hub.subscriber_count(other_id) == 1
    finally:
        await first_ws.disconnect()
        await second_ws.disconnect()
        await other_ws.disconnect()


async def test_document_mutations_publish_fixed_reasons(
    client: AsyncClient,
    hub: Hub,
    service: ScribingService,
) -> None:
    imported = await _import_document(client)
    doc_id = int(imported["id"])
    v0 = int(imported["head_version_id"])
    block_id = imported["head_version"]["content"]["blocks"][0]["id"]
    subscription = hub.subscribe(doc_id)
    try:
        patched = await client.patch(
            f"/api/documents/{doc_id}",
            headers=JSON_HEADERS,
            json={"title": "Renamed"},
        )
        assert patched.status_code == 200, patched.text
        assert await _next_event(subscription) == {
            "type": "document_changed",
            "document_id": doc_id,
            "reason": "metadata",
        }

        manual = await client.post(
            f"/api/documents/{doc_id}/manual-op",
            headers=JSON_HEADERS,
            json={
                "op": "replace",
                "id": block_id,
                "md": "Alpha manual",
                "base_version_id": v0,
            },
        )
        assert manual.status_code == 200, manual.text
        assert await _next_event(subscription) == {
            "type": "document_changed",
            "document_id": doc_id,
            "reason": "manual_edit",
        }
        v1 = int(manual.json()["head_version_id"])

        content = await client.put(
            f"/api/documents/{doc_id}/content",
            headers=JSON_HEADERS,
            json={"markdown": "Alpha content\n\nBeta\n", "base_version_id": v1},
        )
        assert content.status_code == 200, content.text
        assert await _next_event(subscription) == {
            "type": "document_changed",
            "document_id": doc_id,
            "reason": "manual_edit",
        }
        v2 = int(content.json()["head_version_id"])

        restored = await client.post(
            f"/api/documents/{doc_id}/restore/{v0}",
            headers=JSON_HEADERS,
            json={"base_version_id": v2},
        )
        assert restored.status_code == 200, restored.text
        assert await _next_event(subscription) == {
            "type": "document_changed",
            "document_id": doc_id,
            "reason": "restore",
        }
    finally:
        subscription.close()

    delete_doc = await _import_document(client, "undo.md", "Undo\n")
    delete_id = int(delete_doc["id"])
    utterance_id = int(delete_doc["utterances"][0]["id"])
    delete_sub = hub.subscribe(delete_id)
    try:
        deleted = await client.delete(
            f"/api/documents/{delete_id}/utterances/{utterance_id}",
            headers=JSON_HEADERS,
        )
        assert deleted.status_code == 200, deleted.text
        assert await _next_event(delete_sub) == {
            "type": "document_changed",
            "document_id": delete_id,
            "reason": "utterance_delete",
        }
    finally:
        delete_sub.close()


async def test_no_document_changed_for_create_import_copy_or_document_delete(
    client: AsyncClient,
    hub: Hub,
    service: ScribingService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    published: list[tuple[int, dict[str, Any]]] = []
    original_publish = hub.publish

    def record_publish(doc_id: int, event: dict[str, Any]) -> int:
        published.append((doc_id, event))
        return original_publish(doc_id, event)

    monkeypatch.setattr(hub, "publish", record_publish)
    created = await _create_document(client, "Created")
    imported = await _import_document(client, "import.md", "Imported\n")
    copied = await client.post(
        f"/api/documents/{created['id']}/copy", headers=JSON_HEADERS
    )
    assert copied.status_code == 200, copied.text
    deleted = await client.delete(
        f"/api/documents/{imported['id']}", headers=JSON_HEADERS
    )
    assert deleted.status_code == 204, deleted.text
    assert all(event["type"] != "document_changed" for _, event in published)


async def test_enqueue_operations_emit_granular_utterances_without_document_changed(
    client: AsyncClient,
    hub: Hub,
    service: ScribingService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker_service.worker_manager, "hub", hub)

    text_doc = await _import_document(client, "text.md", "Text\n")
    text_id = int(text_doc["id"])
    sub = hub.subscribe(text_id)
    try:
        response = await client.post(
            f"/api/documents/{text_id}/utterances",
            headers=JSON_HEADERS,
            json={"text": "typed"},
        )
        assert response.status_code == 200, response.text
        events = await _queued_events(sub)
        assert [event["type"] for event in events] == ["utterance"]
        assert await _queued_events(sub) == []
    finally:
        sub.close()

    proof_doc = await _import_document(client, "proof.md", "Proof\n")
    proof_id = int(proof_doc["id"])
    sub = hub.subscribe(proof_id)
    try:
        response = await client.post(
            f"/api/documents/{proof_id}/proofread", headers=JSON_HEADERS
        )
        assert response.status_code == 200, response.text
        events = await _queued_events(sub)
        assert [event["type"] for event in events] == ["utterance"]
        assert events[0]["kind"] == "proofread"
        assert await _queued_events(sub) == []
    finally:
        sub.close()

    repro_doc = await _import_document(client, "repro.md", "Repro\n")
    repro_id = int(repro_doc["id"])
    repro_head = int(repro_doc["head_version_id"])
    async with db.get_sessionmaker()() as session:
        await documents_service.update_document_content(
            session, repro_id, "Repro edited\n", repro_head, enqueue_trigger=False
        )
    sub = hub.subscribe(repro_id)
    try:
        response = await client.post(
            f"/api/documents/{repro_id}/reprocess", headers=JSON_HEADERS
        )
        assert response.status_code == 200, response.text
        events = await _queued_events(sub)
        assert [event["type"] for event in events] == ["utterance"]
        assert events[0]["kind"] == "reprocess"
        assert await _queued_events(sub) == []
    finally:
        sub.close()

    retry_doc = await _import_document(client, "retry.md", "Retry\n")
    retry_id = int(retry_doc["id"])
    created = await client.post(
        f"/api/documents/{retry_id}/utterances",
        headers=JSON_HEADERS,
        json={"text": "retry me"},
    )
    assert created.status_code == 200, created.text
    utterance_id = int(created.json()["utterances"][-1]["id"])
    async with db.get_sessionmaker()() as session:
        utterance = await session.get(Utterance, utterance_id)
        assert utterance is not None
        utterance.status = "failed"
        utterance.error_code = "conflict"
        await session.commit()
    sub = hub.subscribe(retry_id)
    try:
        response = await client.post(
            f"/api/documents/{retry_id}/utterances/{utterance_id}/retry",
            headers=JSON_HEADERS,
        )
        assert response.status_code == 200, response.text
        events = await _queued_events(sub)
        assert [event["type"] for event in events] == ["utterance"]
        assert events[0]["id"] == utterance_id
        assert await _queued_events(sub) == []
    finally:
        sub.close()


async def test_failed_validation_cas_and_delete_publish_nothing(
    client: AsyncClient,
    hub: Hub,
    service: ScribingService,
) -> None:
    imported = await _import_document(client)
    doc_id = int(imported["id"])
    v0 = int(imported["head_version_id"])
    block_id = imported["head_version"]["content"]["blocks"][0]["id"]
    first_utterance_id = int(imported["utterances"][0]["id"])
    async with db.get_sessionmaker()() as session:
        second_version = await documents_service.update_document_content(
            session, doc_id, "Alpha second\n\nBeta\n", v0, enqueue_trigger=False
        )
    current_head = int(second_version.id)
    subscription = hub.subscribe(doc_id)
    try:
        bad_patch = await client.patch(
            f"/api/documents/{doc_id}",
            headers=JSON_HEADERS,
            json={"title": "x" * 201},
        )
        assert bad_patch.status_code == 422
        empty_patch = await client.patch(
            f"/api/documents/{doc_id}", headers=JSON_HEADERS, json={}
        )
        assert empty_patch.status_code == 422

        bad_op = await client.post(
            f"/api/documents/{doc_id}/manual-op",
            headers=JSON_HEADERS,
            json={
                "op": "replace",
                "id": "missing-block",
                "md": "Nope",
                "base_version_id": current_head,
            },
        )
        assert bad_op.status_code == 422
        stale_op = await client.post(
            f"/api/documents/{doc_id}/manual-op",
            headers=JSON_HEADERS,
            json={
                "op": "replace",
                "id": block_id,
                "md": "Stale",
                "base_version_id": v0,
            },
        )
        assert stale_op.status_code == 409

        stale_content = await client.put(
            f"/api/documents/{doc_id}/content",
            headers=JSON_HEADERS,
            json={"markdown": "Stale\n", "base_version_id": v0},
        )
        assert stale_content.status_code == 409
        invalid_content = await client.put(
            f"/api/documents/{doc_id}/content",
            headers=JSON_HEADERS,
            json={"markdown": "Bad\x00text", "base_version_id": current_head},
        )
        assert invalid_content.status_code == 422

        stale_restore = await client.post(
            f"/api/documents/{doc_id}/restore/{v0}",
            headers=JSON_HEADERS,
            json={"base_version_id": v0},
        )
        assert stale_restore.status_code == 409
        missing_version = await client.post(
            f"/api/documents/{doc_id}/restore/999999",
            headers=JSON_HEADERS,
        )
        assert missing_version.status_code == 404

        non_last_delete = await client.delete(
            f"/api/documents/{doc_id}/utterances/{first_utterance_id}",
            headers=JSON_HEADERS,
        )
        assert non_last_delete.status_code == 409
        missing_utterance = await client.delete(
            f"/api/documents/{doc_id}/utterances/999999",
            headers=JSON_HEADERS,
        )
        assert missing_utterance.status_code == 404
        assert await _queued_events(subscription) == []
    finally:
        subscription.close()


async def test_foreign_and_missing_documents_404_publish_nothing(
    client: AsyncClient,
    non_admin_client: AsyncClient,
    hub: Hub,
    service: ScribingService,
) -> None:
    foreign = await _import_document(non_admin_client, "foreign.md", "Foreign\n")
    foreign_id = int(foreign["id"])
    foreign_version = int(foreign["head_version_id"])
    foreign_block = foreign["head_version"]["content"]["blocks"][0]["id"]
    foreign_utterance = int(foreign["utterances"][0]["id"])
    missing_id = 999_999
    foreign_sub = hub.subscribe(foreign_id)
    missing_sub = hub.subscribe(missing_id)
    try:
        for doc_id, version, block, utterance in (
            (foreign_id, foreign_version, foreign_block, foreign_utterance),
            (missing_id, 1, "missing-block", 1),
        ):
            patch = await client.patch(
                f"/api/documents/{doc_id}",
                headers=JSON_HEADERS,
                json={"title": "Nope"},
            )
            manual = await client.post(
                f"/api/documents/{doc_id}/manual-op",
                headers=JSON_HEADERS,
                json={
                    "op": "replace",
                    "id": block,
                    "md": "Nope",
                    "base_version_id": version,
                },
            )
            content = await client.put(
                f"/api/documents/{doc_id}/content",
                headers=JSON_HEADERS,
                json={"markdown": "Nope\n", "base_version_id": version},
            )
            restore = await client.post(
                f"/api/documents/{doc_id}/restore/{version}",
                headers=JSON_HEADERS,
            )
            delete = await client.delete(
                f"/api/documents/{doc_id}/utterances/{utterance}",
                headers=JSON_HEADERS,
            )
            for response in (patch, manual, content, restore, delete):
                assert response.status_code == 404
                assert response.json() == {
                    "detail": {"code": "document_not_found"}
                }
        assert await _queued_events(foreign_sub) == []
        assert await _queued_events(missing_sub) == []
    finally:
        foreign_sub.close()
        missing_sub.close()


async def test_post_commit_event_survives_detail_and_response_failure(
    client: AsyncClient,
    hub: Hub,
    service: ScribingService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_detail(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("detail reconstruction failed")

    # manual-op
    manual_doc = await _import_document(client, "manual-fail.md", "Manual\n")
    manual_id = int(manual_doc["id"])
    manual_v0 = int(manual_doc["head_version_id"])
    manual_block = manual_doc["head_version"]["content"]["blocks"][0]["id"]
    manual_sub = hub.subscribe(manual_id)
    try:
        with monkeypatch.context() as m:
            m.setattr(
                documents_service,
                "get_document_detail_response",
                fail_detail,
            )
            with pytest.raises(RuntimeError, match="detail reconstruction failed"):
                await client.post(
                    f"/api/documents/{manual_id}/manual-op",
                    headers=JSON_HEADERS,
                    json={
                        "op": "replace",
                        "id": manual_block,
                        "md": "Committed despite failure",
                        "base_version_id": manual_v0,
                    },
                )
        assert await _next_event(manual_sub) == {
            "type": "document_changed",
            "document_id": manual_id,
            "reason": "manual_edit",
        }
        assert await _head_id(manual_id) != manual_v0
        assert len(await _version_ids(manual_id)) == 2
    finally:
        manual_sub.close()

    # put content
    content_doc = await _import_document(client, "content-fail.md", "Content\n")
    content_id = int(content_doc["id"])
    content_v0 = int(content_doc["head_version_id"])
    content_sub = hub.subscribe(content_id)
    try:
        with monkeypatch.context() as m:
            m.setattr(
                documents_service,
                "get_document_detail_response",
                fail_detail,
            )
            with pytest.raises(RuntimeError, match="detail reconstruction failed"):
                await client.put(
                    f"/api/documents/{content_id}/content",
                    headers=JSON_HEADERS,
                    json={
                        "markdown": "Committed content\n",
                        "base_version_id": content_v0,
                    },
                )
        assert await _next_event(content_sub) == {
            "type": "document_changed",
            "document_id": content_id,
            "reason": "manual_edit",
        }
        assert await _head_id(content_id) != content_v0
        assert len(await _version_ids(content_id)) == 2
    finally:
        content_sub.close()

    # restore
    restore_doc = await _import_document(client, "restore-fail.md", "Original\n")
    restore_id = int(restore_doc["id"])
    restore_v0 = int(restore_doc["head_version_id"])
    edited = await client.put(
        f"/api/documents/{restore_id}/content",
        headers=JSON_HEADERS,
        json={"markdown": "Changed\n", "base_version_id": restore_v0},
    )
    assert edited.status_code == 200, edited.text
    restore_v1 = int(edited.json()["head_version_id"])
    restore_sub = hub.subscribe(restore_id)
    try:
        with monkeypatch.context() as m:
            m.setattr(
                documents_service,
                "get_document_detail_response",
                fail_detail,
            )
            with pytest.raises(RuntimeError, match="detail reconstruction failed"):
                await client.post(
                    f"/api/documents/{restore_id}/restore/{restore_v0}",
                    headers=JSON_HEADERS,
                    json={"base_version_id": restore_v1},
                )
        assert await _next_event(restore_sub) == {
            "type": "document_changed",
            "document_id": restore_id,
            "reason": "restore",
        }
        assert await _head_id(restore_id) != restore_v1
        assert len(await _version_ids(restore_id)) == 3
    finally:
        restore_sub.close()

    # utterance delete
    delete_doc = await _import_document(client, "delete-fail.md", "Delete me\n")
    delete_id = int(delete_doc["id"])
    delete_utterance = int(delete_doc["utterances"][0]["id"])
    delete_sub = hub.subscribe(delete_id)
    try:
        with monkeypatch.context() as m:
            m.setattr(
                documents_service,
                "get_document_detail_response",
                fail_detail,
            )
            with pytest.raises(RuntimeError, match="detail reconstruction failed"):
                await client.delete(
                    f"/api/documents/{delete_id}/utterances/{delete_utterance}",
                    headers=JSON_HEADERS,
                )
        assert await _next_event(delete_sub) == {
            "type": "document_changed",
            "document_id": delete_id,
            "reason": "utterance_delete",
        }
        async with db.get_sessionmaker()() as session:
            assert await session.get(Utterance, delete_utterance) is None
    finally:
        delete_sub.close()

    # patch response construction
    patch_doc = await _create_document(client, "Patch response")
    patch_id = int(patch_doc["id"])
    patch_sub = hub.subscribe(patch_id)
    try:
        with monkeypatch.context() as m:
            m.setattr(
                documents_service,
                "document_out",
                lambda *_args, **_kwargs: (_ for _ in ()).throw(
                    RuntimeError("response construction failed")
                ),
            )
            with pytest.raises(RuntimeError, match="response construction failed"):
                await client.patch(
                    f"/api/documents/{patch_id}",
                    headers=JSON_HEADERS,
                    json={"title": "Committed title"},
                )
        assert await _next_event(patch_sub) == {
            "type": "document_changed",
            "document_id": patch_id,
            "reason": "metadata",
        }
        async with db.get_sessionmaker()() as session:
            doc = await session.get(Document, patch_id)
            assert doc is not None
            assert doc.title == "Committed title"
    finally:
        patch_sub.close()


async def test_publish_failure_is_best_effort_and_logs_no_sensitive_data(
    client: AsyncClient,
    hub: Hub,
    service: ScribingService,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    created = await _create_document(client, "Secret Draft Title")
    doc_id = int(created["id"])

    def failing_publish(_doc_id: int, _event: dict[str, Any]) -> int:
        raise RuntimeError("secret document body")

    monkeypatch.setattr(hub, "publish", failing_publish)
    with caplog.at_level(logging.WARNING):
        response = await client.patch(
            f"/api/documents/{doc_id}",
            headers=JSON_HEADERS,
            json={"title": "Updated Secret Title"},
        )
    assert response.status_code == 200, response.text
    assert response.json()["title"] == "Updated Secret Title"
    assert "document_changed_publish_failed" in caplog.text
    assert "doc_id=" in caplog.text
    assert "code=RuntimeError" in caplog.text
    assert "Secret Draft Title" not in caplog.text
    assert "Updated Secret Title" not in caplog.text
    assert "secret document body" not in caplog.text
