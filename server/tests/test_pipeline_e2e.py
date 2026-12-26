"""Cross-stage in-process release pipeline test.

Ties together, in one real fast-path: REST document creation, websocket PCM
ingestion, VAD segmentation, fake-STT transcription, the real per-document
worker (claim -> CAS commit) driven by a scripted fake editor, utterance and
version events delivered over the websocket, manual content editing, export,
and version history. No external infrastructure is required, so this runs in
the default unit suite.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from conftest import AUTH_COOKIE_NAME, TEST_SESSION_TOKEN, seed_auth_user
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from test_auto_proofread import ControlledAutoSleep
from test_scribe_ws import (
    FakeClock,
    FakeSttServer,
    WSClient,
    open_ws,
    send_audio_timed,
    silence_pcm,
    start_recording,
    tone_pcm,
    wait_for_utterances,
)

from scribe import db
from scribe.app import create_app
from scribe.db import Base
from scribe.doc.ops import AppendOp, NoopOp, ReplaceOp
from scribe.llm.client import LlmError
from scribe.llm.editor import EditorOutcome
from scribe.llm.proofread import (
    DEFAULT_PROOFREAD_MAX_DOC_CHARS,
    PROOFREAD_AUTO_TEXT,
    PROOFREAD_TEXT,
    ProofreadOutcome,
)
from scribe.services import scribing
from scribe.services import worker as worker_service
from scribe.services.documents import (
    acquire_edit_lease,
    edit_leases,
    release_edit_lease,
)
from scribe.services.scribing import ScribingService
from scribe.services.settings import set_llm_key
from scribe.services.worker import WorkerManager

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}
AUTH_JSON_HEADERS = {
    **JSON_HEADERS,
    "Cookie": f"{AUTH_COOKIE_NAME}={TEST_SESSION_TOKEN}",
}


@pytest.fixture
async def engine(tmp_path: Path) -> AsyncIterator[AsyncEngine]:
    eng = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'pipeline.sqlite'}",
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
async def _use_test_engine(engine: AsyncEngine) -> AsyncIterator[None]:
    _ = engine
    edit_leases.clear()
    yield
    edit_leases.clear()


class PipelineEditor:
    """Scripted fake editor keyed on the utterance (replica) text."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def run(
        self,
        blocks: Any,
        replica: str,
        recent: Any,
        settings: Any,
        *,
        title: str | None = None,
    ) -> EditorOutcome:
        self.calls.append(
            {
                "replica": replica,
                "block_count": len(blocks),
                "recent": list(recent),
                "title": title,
            }
        )
        if "первое решение" in replica:
            return EditorOutcome(
                understanding="записываю первое решение",
                ops=[AppendOp(md="# Решения\n\nПервое решение зафиксировано")],  # noqa: RUF001
                attempts=["attempt-1"],
            )
        if "второе решение" in replica:
            return EditorOutcome(
                understanding="записываю второе решение",
                ops=[AppendOp(md="Второе решение зафиксировано")],
                attempts=["attempt-2"],
            )
        if "сломайся" in replica:
            return EditorOutcome(
                understanding=None,
                ops=[],
                attempts=["attempt-err"],
                error=LlmError("llm_unavailable", detail="fake editor failure"),
            )
        return EditorOutcome(ops=[NoopOp()], attempts=["attempt-noop"])


class PipelineProofreader:
    """Scripted whole-document proofreader for the cross-stage pipeline."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.mode = "replace"

    async def proofread(
        self,
        blocks: Any,
        settings: Any,
        *,
        title: str | None = None,
        max_doc_chars: int = DEFAULT_PROOFREAD_MAX_DOC_CHARS,
    ) -> ProofreadOutcome:
        self.calls.append(
            {
                "blocks": list(blocks),
                "settings": settings,
                "title": title,
                "max_doc_chars": max_doc_chars,
            }
        )
        if self.mode == "noop":
            return ProofreadOutcome(
                understanding="proofread noop",
                ops=[NoopOp()],
                attempts=["proofread-noop"],
            )
        target = next(
            block
            for block in blocks
            if "Первое решение зафиксировано" in block.md
        )
        return ProofreadOutcome(
            understanding="proofread replace",
            ops=[ReplaceOp(id=target.id, md="Первое решение подтверждено")],
            attempts=["proofread-replace"],
        )


@pytest.fixture
async def pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[dict[str, Any]]:
    fake_stt = FakeSttServer()
    clock = FakeClock()
    auto_sleep = ControlledAutoSleep(clock)
    service = ScribingService(
        stt_client_factory=fake_stt.factory,
        monotonic_clock=clock.monotonic,
        auto_proofread_sleep=auto_sleep.sleep,
    )
    monkeypatch.setattr(scribing, "scribing_service", service)
    editor = PipelineEditor()
    proofreader = PipelineProofreader()
    manager = WorkerManager(editor=editor, proofreader=proofreader)
    monkeypatch.setattr(worker_service, "worker_manager", manager)
    await manager.startup()
    await seed_auth_user(db.get_sessionmaker())
    app = create_app()
    try:
        yield {
            "app": app,
            "fake_stt": fake_stt,
            "clock": clock,
            "editor": editor,
            "proofreader": proofreader,
            "auto_sleep": auto_sleep,
            "manager": manager,
        }
    finally:
        await service.shutdown()
        await manager.shutdown()


async def create_document_rest(app: Any, title: str) -> int:
    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport, base_url="http://127.0.0.1"
    ) as client:
        response = await client.post(
            "/api/documents", json={"title": title}, headers=AUTH_JSON_HEADERS
        )
        assert response.status_code == 200, response.text
        return int(response.json()["id"])


async def rest_get(app: Any, path: str) -> Any:
    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport, base_url="http://127.0.0.1"
    ) as client:
        response = await client.get(path, headers=AUTH_JSON_HEADERS)
        assert response.status_code == 200, response.text
        return response


async def post_text_utterance(app: Any, doc_id: int, text: str) -> Any:
    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport, base_url="http://127.0.0.1"
    ) as client:
        response = await client.post(
            f"/api/documents/{doc_id}/utterances",
            json={"text": text},
            headers=AUTH_JSON_HEADERS,
        )
        assert response.status_code == 200, response.text
        return response


async def speak_segment(
    client: WSClient, clock: FakeClock, *, speech_s: float = 1.0
) -> None:
    await send_audio_timed(
        client, tone_pcm(speech_s) + silence_pcm(5.0), clock
    )


async def test_pipeline_speech_to_committed_version_export_and_history(
    pipeline: dict[str, Any],
) -> None:
    app = pipeline["app"]
    fake_stt: FakeSttServer = pipeline["fake_stt"]
    clock: FakeClock = pipeline["clock"]
    editor: PipelineEditor = pipeline["editor"]
    fake_stt.stream_transcripts = [
        "первое решение принято единогласно",
        "второе решение принято единогласно",
    ]

    doc_id = await create_document_rest(app, "pipeline-release-e2e")
    client, ready = await open_ws(app, doc_id)
    assert ready == {
        "type": "ready",
        "recording": False,
        "active_sessions": 0,
        "paused_sessions": 0,
    }
    state = await start_recording(client)
    assert state["recording"] is True

    # --- first utterance: speech -> pending -> processing -> version+applied
    await speak_segment(client, clock)
    seen: list[dict[str, Any]] = []
    applied = await client.receive_until(
        lambda ev: ev["type"] == "utterance" and ev["status"] == "applied",
        timeout=5.0,
        seen=seen,
    )
    kinds = [(ev["type"], ev.get("status")) for ev in seen]
    assert ("utterance", "pending") in kinds, kinds
    assert ("utterance", "processing") in kinds, kinds
    pending_events = [
        ev for ev in seen if ev["type"] == "utterance" and ev["status"] == "pending"
    ]
    assert pending_events[0]["text"] == "первое решение принято единогласно"
    assert pending_events[0]["kind"] == "speech"
    version_events = [ev for ev in seen if ev["type"] == "version"]
    assert len(version_events) == 1
    first_version_id = version_events[0]["id"]
    assert version_events[0]["seq"] == 1
    assert version_events[0]["utterance_id"] == applied["id"]
    assert applied["version_id"] == first_version_id
    assert applied["text"] == "первое решение принято единогласно"
    assert applied["understanding"] == "записываю первое решение"
    assert len(editor.calls) == 1
    assert editor.calls[0]["title"] == "pipeline-release-e2e"

    detail = await rest_get(app, f"/api/documents/{doc_id}")
    body = detail.json()
    assert body["head_version_id"] == first_version_id
    assert len(body["versions"]) == 2
    assert body["versions"][0]["seq"] == 0
    assert body["versions"][1]["seq"] == 1
    assert body["versions"][1]["parent_id"] == body["versions"][0]["id"]
    assert body["utterances"][0]["status"] == "applied"
    assert body["utterances"][0]["version_id"] == first_version_id
    assert len(body["utterances"][0]["edits"]) == 1

    export1 = await rest_get(app, f"/api/documents/{doc_id}/export")
    assert "Первое решение зафиксировано" in export1.text
    assert "# Решения" in export1.text

    # --- second utterance: pipeline keeps ordering and version chain
    await speak_segment(client, clock)
    seen2: list[dict[str, Any]] = []
    applied2 = await client.receive_until(
        lambda ev: ev["type"] == "utterance"
        and ev["status"] == "applied"
        and ev["text"] == "второе решение принято единогласно",
        timeout=5.0,
        seen=seen2,
    )
    version_events2 = [ev for ev in seen2 if ev["type"] == "version"]
    assert len(version_events2) == 1
    assert version_events2[0]["seq"] == 2
    detail2 = await rest_get(app, f"/api/documents/{doc_id}")
    body2 = detail2.json()
    assert len(body2["versions"]) == 3
    assert body2["versions"][2]["parent_id"] == first_version_id
    assert body2["head_version_id"] == version_events2[0]["id"]
    assert applied2["version_id"] == version_events2[0]["id"]
    # recent-replica context passed to the editor includes the first utterance
    assert len(editor.calls) == 2
    assert "первое решение принято единогласно" in editor.calls[1]["recent"]

    export2 = await rest_get(app, f"/api/documents/{doc_id}/export")
    assert "Первое решение зафиксировано" in export2.text
    assert "Второе решение зафиксировано" in export2.text

    # --- manual edit through REST participates in the same version chain
    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport, base_url="http://127.0.0.1"
    ) as http:
        put = await http.put(
            f"/api/documents/{doc_id}/content",
            json={
                "markdown": export2.text + "\n\nРучная правка релиза\n",  # noqa: RUF001
                "base_version_id": body2["head_version_id"],
            },
            headers=AUTH_JSON_HEADERS,
        )
        assert put.status_code == 200, put.text
    detail3 = await rest_get(app, f"/api/documents/{doc_id}")
    body3 = detail3.json()
    assert len(body3["versions"]) == 4
    assert body3["versions"][3]["parent_id"] == body2["head_version_id"]
    manual_utterances = [u for u in body3["utterances"] if u["kind"] == "manual"]
    assert len(manual_utterances) == 1
    assert body3["versions"][3]["utterance_id"] == manual_utterances[0]["id"]
    manual_head = body3["head_version_id"]
    assert manual_head == body3["versions"][3]["id"]

    export3 = await rest_get(app, f"/api/documents/{doc_id}/export")
    assert "Ручная правка релиза" in export3.text
    assert "Второе решение зафиксировано" in export3.text

    # --- history: historical export reflects the state at that version
    hist = await rest_get(
        app, f"/api/documents/{doc_id}/export?version_id={first_version_id}"
    )
    assert "Первое решение зафиксировано" in hist.text
    assert "Второе решение зафиксировано" not in hist.text
    assert "Ручная правка релиза" not in hist.text

    await client.send_json({"type": "stop"})
    await client.receive_until(
        lambda ev: ev["type"] == "state" and ev["recording"] is False
    )
    await client.disconnect()


async def test_pipeline_noop_and_failure_surface_without_new_versions(
    pipeline: dict[str, Any],
) -> None:
    app = pipeline["app"]
    fake_stt: FakeSttServer = pipeline["fake_stt"]
    clock: FakeClock = pipeline["clock"]
    fake_stt.stream_transcripts = [
        "просто светская беседа без вывода",
        "сломайся пожалуйста",
    ]

    doc_id = await create_document_rest(app, "pipeline-negative-e2e")
    client, _ = await open_ws(app, doc_id)
    await start_recording(client)

    # noop: editor decides there is nothing to write
    await speak_segment(client, clock)
    seen: list[dict[str, Any]] = []
    noop = await client.receive_until(
        lambda ev: ev["type"] == "utterance" and ev["status"] == "noop",
        timeout=5.0,
        seen=seen,
    )
    assert noop["text"] == "просто светская беседа без вывода"
    assert not any(ev["type"] == "version" for ev in seen), seen
    detail = await rest_get(app, f"/api/documents/{doc_id}")
    body = detail.json()
    assert len(body["versions"]) == 1  # only the initial empty version
    export_before = await rest_get(app, f"/api/documents/{doc_id}/export")

    # editor failure: surfaced as failed utterance with safe error, no version
    await speak_segment(client, clock)
    seen2: list[dict[str, Any]] = []
    failed = await client.receive_until(
        lambda ev: ev["type"] == "utterance" and ev["status"] == "failed",
        timeout=5.0,
        seen=seen2,
    )
    assert failed["text"] == "сломайся пожалуйста"
    assert failed["error_code"] == "llm_unavailable"
    assert "fake editor failure" in (failed["error_detail"] or "")
    assert not any(ev["type"] == "version" for ev in seen2), seen2
    detail2 = await rest_get(app, f"/api/documents/{doc_id}")
    body2 = detail2.json()
    assert len(body2["versions"]) == 1
    export_after = await rest_get(app, f"/api/documents/{doc_id}/export")
    assert export_after.text == export_before.text

    await client.send_json({"type": "stop"})
    await client.receive_until(
        lambda ev: ev["type"] == "state" and ev["recording"] is False
    )
    await client.disconnect()


async def test_pipeline_manual_proofread_correction_restore_and_noop(
    pipeline: dict[str, Any],
) -> None:
    app = pipeline["app"]
    fake_stt: FakeSttServer = pipeline["fake_stt"]
    clock: FakeClock = pipeline["clock"]
    proofreader: PipelineProofreader = pipeline["proofreader"]
    fake_stt.stream_transcripts = [
        "первое решение принято единогласно",
        "второе решение принято единогласно",
    ]

    doc_id = await create_document_rest(app, "pipeline-proofread-manual")
    client, _ = await open_ws(app, doc_id)
    await start_recording(client)

    await speak_segment(client, clock)
    first_seen: list[dict[str, Any]] = []
    first_applied = await client.receive_until(
        lambda ev: ev["type"] == "utterance"
        and ev.get("kind") == "speech"
        and ev["status"] == "applied",
        timeout=5.0,
        seen=first_seen,
    )
    await speak_segment(client, clock)
    second_seen: list[dict[str, Any]] = []
    second_applied = await client.receive_until(
        lambda ev: ev["type"] == "utterance"
        and ev.get("kind") == "speech"
        and ev["status"] == "applied",
        timeout=5.0,
        seen=second_seen,
    )
    speech_texts = {
        first_applied["id"]: first_applied["text"],
        second_applied["id"]: second_applied["text"],
    }
    detail_before = (
        await rest_get(app, f"/api/documents/{doc_id}")
    ).json()
    previous_version_id = detail_before["head_version_id"]
    assert previous_version_id is not None
    assert len(detail_before["versions"]) == 3

    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport, base_url="http://127.0.0.1"
    ) as http:
        posted = await http.post(
            f"/api/documents/{doc_id}/proofread", headers=AUTH_JSON_HEADERS
        )
        assert posted.status_code == 200, posted.text
        posted_body = posted.json()
    proofread_row = next(
        item
        for item in posted_body["utterances"]
        if item["kind"] == "proofread"
    )
    proofread_id = proofread_row["id"]
    assert proofread_row["status"] == "pending"
    assert proofread_row["text"] == PROOFREAD_TEXT

    seen: list[dict[str, Any]] = []
    applied = await client.receive_until(
        lambda ev: ev["type"] == "utterance"
        and ev.get("id") == proofread_id
        and ev["status"] == "applied",
        timeout=5.0,
        seen=seen,
    )
    pending_index = next(
        index
        for index, ev in enumerate(seen)
        if ev["type"] == "utterance"
        and ev.get("id") == proofread_id
        and ev["status"] == "pending"
    )
    processing_index = next(
        index
        for index, ev in enumerate(seen)
        if ev["type"] == "utterance"
        and ev.get("id") == proofread_id
        and ev["status"] == "processing"
    )
    version_index = next(
        index
        for index, ev in enumerate(seen)
        if ev["type"] == "version"
        and ev.get("utterance_id") == proofread_id
    )
    applied_index = max(
        index
        for index, ev in enumerate(seen)
        if ev["type"] == "utterance"
        and ev.get("id") == proofread_id
        and ev["status"] == "applied"
    )
    assert pending_index < processing_index < version_index < applied_index
    pending_event = seen[pending_index]
    assert pending_event["kind"] == "proofread"
    assert pending_event["text"] == PROOFREAD_TEXT
    version_event = seen[version_index]
    assert version_event["seq"] == 3
    assert applied["kind"] == "proofread"
    assert applied["text"] == PROOFREAD_TEXT
    assert applied["version_id"] == version_event["id"]
    assert [edit["op"]["op"] for edit in applied["edits"]] == ["replace"]
    assert len(proofreader.calls) == 1
    assert proofreader.calls[0]["title"] == "pipeline-proofread-manual"
    assert proofreader.calls[0]["max_doc_chars"] == 60_000

    detail_after = (
        await rest_get(app, f"/api/documents/{doc_id}")
    ).json()
    proofread_out = next(
        item
        for item in detail_after["utterances"]
        if item["id"] == proofread_id
    )
    assert proofread_out["kind"] == "proofread"
    assert proofread_out["status"] == "applied"
    assert proofread_out["text"] == PROOFREAD_TEXT
    assert proofread_out["version_id"] == applied["version_id"]
    assert proofread_out["understanding"] == "proofread replace"
    assert len(detail_after["versions"]) == 4
    assert detail_after["versions"][3]["seq"] == 3
    assert detail_after["versions"][3]["utterance_id"] == proofread_id
    assert detail_after["head_version_id"] == applied["version_id"]
    for speech_id, speech_text in speech_texts.items():
        speech_row = next(
            item
            for item in detail_after["utterances"]
            if item["id"] == speech_id
        )
        assert speech_row["kind"] == "speech"
        assert speech_row["status"] == "applied"
        assert speech_row["text"] == speech_text

    export_corrected = await rest_get(
        app, f"/api/documents/{doc_id}/export"
    )
    assert "Первое решение подтверждено" in export_corrected.text
    assert "Первое решение зафиксировано" not in export_corrected.text
    assert "Второе решение зафиксировано" in export_corrected.text

    async with AsyncClient(
        transport=transport, base_url="http://127.0.0.1"
    ) as http:
        restored = await http.post(
            f"/api/documents/{doc_id}/restore/{previous_version_id}",
            json={"base_version_id": detail_after["head_version_id"]},
            headers=AUTH_JSON_HEADERS,
        )
        assert restored.status_code == 200, restored.text
        restored_body = restored.json()
    assert len(restored_body["versions"]) == 5
    assert restored_body["head_version_id"] != detail_after["head_version_id"]
    restored_export = await rest_get(app, f"/api/documents/{doc_id}/export")
    assert "Первое решение зафиксировано" in restored_export.text
    assert "Первое решение подтверждено" not in restored_export.text
    assert "Второе решение зафиксировано" in restored_export.text
    for speech_id, speech_text in speech_texts.items():
        speech_row = next(
            item
            for item in restored_body["utterances"]
            if item["id"] == speech_id
        )
        assert speech_row["text"] == speech_text
    proofread_after_restore = next(
        item
        for item in restored_body["utterances"]
        if item["id"] == proofread_id
    )
    assert proofread_after_restore["kind"] == "proofread"
    assert proofread_after_restore["status"] == "applied"
    assert proofread_after_restore["text"] == PROOFREAD_TEXT

    # noop proofread: terminal noop row is visible, but no new version is created
    proofreader.mode = "noop"
    head_before_noop = restored_body["head_version_id"]
    version_count_before_noop = len(restored_body["versions"])
    async with AsyncClient(
        transport=transport, base_url="http://127.0.0.1"
    ) as http:
        posted_noop = await http.post(
            f"/api/documents/{doc_id}/proofread", headers=AUTH_JSON_HEADERS
        )
        assert posted_noop.status_code == 200, posted_noop.text
        posted_noop_body = posted_noop.json()
    noop_id = [
        item
        for item in posted_noop_body["utterances"]
        if item["kind"] == "proofread"
    ][-1]["id"]
    noop_seen: list[dict[str, Any]] = []
    await client.receive_until(
        lambda ev: ev["type"] == "utterance"
        and ev.get("id") == noop_id
        and ev["status"] == "noop",
        timeout=5.0,
        seen=noop_seen,
    )
    assert not any(
        ev["type"] == "version" and ev.get("utterance_id") == noop_id
        for ev in noop_seen
    ), noop_seen
    detail_noop = (
        await rest_get(app, f"/api/documents/{doc_id}")
    ).json()
    noop_out = next(
        item
        for item in detail_noop["utterances"]
        if item["id"] == noop_id
    )
    assert noop_out["kind"] == "proofread"
    assert noop_out["status"] == "noop"
    assert noop_out["text"] == PROOFREAD_TEXT
    assert noop_out["version_id"] == head_before_noop
    assert len(detail_noop["versions"]) == version_count_before_noop
    assert detail_noop["head_version_id"] == head_before_noop
    for speech_id, speech_text in speech_texts.items():
        speech_row = next(
            item
            for item in detail_noop["utterances"]
            if item["id"] == speech_id
        )
        assert speech_row["text"] == speech_text
    assert len(proofreader.calls) == 2

    await client.send_json({"type": "stop"})
    await client.receive_until(
        lambda ev: ev["type"] == "state" and ev["recording"] is False
    )
    await client.disconnect()


async def test_pipeline_auto_proofread_after_pause_preserves_transcripts(
    pipeline: dict[str, Any],
) -> None:
    app = pipeline["app"]
    fake_stt: FakeSttServer = pipeline["fake_stt"]
    clock: FakeClock = pipeline["clock"]
    proofreader: PipelineProofreader = pipeline["proofreader"]
    auto_sleep: ControlledAutoSleep = pipeline["auto_sleep"]
    fake_stt.stream_transcripts = ["первое решение принято единогласно"]

    async with db.get_sessionmaker()() as session:
        await set_llm_key(session, "sk-pipeline-auto-proofread-key")

    doc_id = await create_document_rest(app, "pipeline-proofread-auto")
    client, _ = await open_ws(app, doc_id)
    await start_recording(client)

    await speak_segment(client, clock)
    speech_seen: list[dict[str, Any]] = []
    speech_applied = await client.receive_until(
        lambda ev: ev["type"] == "utterance"
        and ev.get("kind") == "speech"
        and ev["status"] == "applied",
        timeout=5.0,
        seen=speech_seen,
    )
    speech_id = speech_applied["id"]
    assert speech_applied["text"] == "первое решение принято единогласно"

    await auto_sleep.wait_for_calls(1, timeout=5.0)
    assert auto_sleep.calls[0][0] == pytest.approx(60.0)
    detail_before = (
        await rest_get(app, f"/api/documents/{doc_id}")
    ).json()
    assert [
        item
        for item in detail_before["utterances"]
        if item["kind"] == "proofread"
    ] == []

    auto_sleep.release(0)
    auto_seen: list[dict[str, Any]] = []
    auto_applied = await client.receive_until(
        lambda ev: ev["type"] == "utterance"
        and ev.get("kind") == "proofread"
        and ev["status"] == "applied",
        timeout=5.0,
        seen=auto_seen,
    )
    proofread_id = auto_applied["id"]
    assert auto_applied["text"] == PROOFREAD_AUTO_TEXT
    auto_pending_index = next(
        index
        for index, ev in enumerate(auto_seen)
        if ev["type"] == "utterance"
        and ev.get("id") == proofread_id
        and ev["status"] == "pending"
    )
    auto_processing_index = next(
        index
        for index, ev in enumerate(auto_seen)
        if ev["type"] == "utterance"
        and ev.get("id") == proofread_id
        and ev["status"] == "processing"
    )
    auto_version_index = next(
        index
        for index, ev in enumerate(auto_seen)
        if ev["type"] == "version"
        and ev.get("utterance_id") == proofread_id
    )
    auto_applied_index = max(
        index
        for index, ev in enumerate(auto_seen)
        if ev["type"] == "utterance"
        and ev.get("id") == proofread_id
        and ev["status"] == "applied"
    )
    assert (
        auto_pending_index
        < auto_processing_index
        < auto_version_index
        < auto_applied_index
    )
    auto_version_id = auto_seen[auto_version_index]["id"]
    assert auto_applied["version_id"] == auto_version_id
    assert [edit["op"]["op"] for edit in auto_applied["edits"]] == ["replace"]
    assert len(proofreader.calls) == 1

    detail_after = (
        await rest_get(app, f"/api/documents/{doc_id}")
    ).json()
    proofread_rows = [
        item
        for item in detail_after["utterances"]
        if item["kind"] == "proofread"
    ]
    assert len(proofread_rows) == 1
    proofread_out = proofread_rows[0]
    assert proofread_out["id"] == proofread_id
    assert proofread_out["kind"] == "proofread"
    assert proofread_out["status"] == "applied"
    assert proofread_out["text"] == PROOFREAD_AUTO_TEXT
    assert proofread_out["version_id"] == auto_version_id
    assert proofread_out["understanding"] == "proofread replace"
    speech_row = next(
        item
        for item in detail_after["utterances"]
        if item["id"] == speech_id
    )
    assert speech_row["kind"] == "speech"
    assert speech_row["status"] == "applied"
    assert speech_row["text"] == "первое решение принято единогласно"
    assert proofread_out["seq"] > speech_row["seq"]
    assert detail_after["head_version_id"] == auto_version_id
    assert len(detail_after["versions"]) == 3
    assert detail_after["versions"][2]["seq"] == 2
    assert detail_after["versions"][2]["utterance_id"] == proofread_id

    export_after = await rest_get(app, f"/api/documents/{doc_id}/export")
    assert "Первое решение подтверждено" in export_after.text
    assert "Первое решение зафиксировано" not in export_after.text

    await asyncio.sleep(0.05)
    detail_stable = (
        await rest_get(app, f"/api/documents/{doc_id}")
    ).json()
    assert [
        item
        for item in detail_stable["utterances"]
        if item["kind"] == "proofread"
    ] == [proofread_out]

    await client.send_json({"type": "stop"})
    await client.receive_until(
        lambda ev: ev["type"] == "state" and ev["recording"] is False
    )
    await client.disconnect()


async def test_pipeline_text_input_uses_speech_processing_pipeline(
    pipeline: dict[str, Any],
) -> None:
    app = pipeline["app"]
    editor: PipelineEditor = pipeline["editor"]

    doc_id = await create_document_rest(app, "pipeline-text-input-e2e")
    client, _ = await open_ws(app, doc_id)

    await post_text_utterance(
        app, doc_id, "  первое решение принято единогласно  "
    )
    first_applied = await client.receive_until(
        lambda ev: ev["type"] == "utterance"
        and ev.get("kind") == "speech"
        and ev["status"] == "applied",
        timeout=5.0,
    )
    assert first_applied["text"] == "первое решение принято единогласно"

    await post_text_utterance(app, doc_id, "второе решение принято единогласно")
    second_seen: list[dict[str, Any]] = []
    second_applied = await client.receive_until(
        lambda ev: ev["type"] == "utterance"
        and ev.get("kind") == "speech"
        and ev["status"] == "applied"
        and ev["text"] == "второе решение принято единогласно",
        timeout=5.0,
        seen=second_seen,
    )
    assert second_applied["version_id"] is not None
    assert any(event["type"] == "version" for event in second_seen)

    assert [call["replica"] for call in editor.calls[:2]] == [
        "первое решение принято единогласно",
        "второе решение принято единогласно",
    ]
    assert editor.calls[1]["recent"] == ["первое решение принято единогласно"]

    exported = await rest_get(app, f"/api/documents/{doc_id}/export")
    assert "Первое решение зафиксировано" in exported.text
    assert "Второе решение зафиксировано" in exported.text

    await client.disconnect()


async def test_cross_stage_two_recording_ws_clients_receive_manual_conflict(
    pipeline: dict[str, Any],
) -> None:
    """REST conflict publication reaches both active recording websocket clients."""
    app = pipeline["app"]
    doc_id = await create_document_rest(app, "pipeline-conflict-fanout")
    first, _ = await open_ws(app, doc_id)
    second, _ = await open_ws(app, doc_id)
    try:
        first_state = await start_recording(first)
        second_state = await start_recording(second)
        assert first_state["session_id"] != second_state["session_id"]

        initial = (await rest_get(app, f"/api/documents/{doc_id}")).json()
        base_version_id = int(initial["head_version_id"])
        transport = ASGITransport(app=app)
        async with AsyncClient(
            transport=transport, base_url="http://127.0.0.1"
        ) as http:
            winner = await http.put(
                f"/api/documents/{doc_id}/content",
                json={
                    "markdown": "Победившая правка\n",
                    "base_version_id": base_version_id,
                },
                headers=AUTH_JSON_HEADERS,
            )
            assert winner.status_code == 200, winner.text
            loser = await http.put(
                f"/api/documents/{doc_id}/content",
                json={
                    "markdown": "Проигравшая правка\n",
                    "base_version_id": base_version_id,
                },
                headers=AUTH_JSON_HEADERS,
            )
            assert loser.status_code == 409, loser.text
            assert loser.json()["detail"]["code"] == "head_moved"

        def is_conflict(event: dict[str, Any]) -> bool:
            return (
                event["type"] == "utterance"
                and event.get("kind") == "manual"
                and event.get("status") == "failed"
                and event.get("error_code") == "conflict"
                and event.get("error_detail") == "manual_edit_not_applied"
            )

        first_seen: list[dict[str, Any]] = []
        second_seen: list[dict[str, Any]] = []
        first_conflict = await first.receive_until(
            is_conflict, timeout=3.0, seen=first_seen
        )
        second_conflict = await second.receive_until(
            is_conflict, timeout=3.0, seen=second_seen
        )
        assert first_conflict == second_conflict
        assert first_conflict["version_id"] is None
        assert first_conflict["edits"] == []
        assert "Проигравшая правка" not in str(first_conflict)
        for seen in (first_seen, second_seen):
            expected_change = {
                "type": "document_changed",
                "document_id": doc_id,
                "reason": "manual_edit",
            }
            assert sum(1 for event in seen if event == expected_change) == 1
            assert sum(1 for event in seen if is_conflict(event)) == 1

        observer, ready = await open_ws(app, doc_id)
        try:
            assert ready["recording"] is True
            assert ready["active_sessions"] == 2
            assert ready["paused_sessions"] == 0
        finally:
            await observer.disconnect()
    finally:
        await first.disconnect()
        await second.disconnect()


async def test_cross_stage_interleaved_sessions_wait_for_lease_then_commit_in_seq_order(
    pipeline: dict[str, Any],
) -> None:
    """Concurrent session utterances are lease-delayed, then applied in utterance seq order."""
    app = pipeline["app"]
    fake_stt: FakeSttServer = pipeline["fake_stt"]
    clock: FakeClock = pipeline["clock"]
    editor: PipelineEditor = pipeline["editor"]
    fake_stt.stream_transcripts = [
        "первое решение из первой вкладки",
        "второе решение из второй вкладки",
    ]

    doc_id = await create_document_rest(app, "pipeline-lease-ordering")
    first, _ = await open_ws(app, doc_id)
    second, _ = await open_ws(app, doc_id)
    token: str | None = None
    try:
        await start_recording(first)
        await start_recording(second)

        # Interleave speech input while both sessions are active. Waiting for
        # each VAD onset makes the fake-stream assignment deterministic.
        await send_audio_timed(first, tone_pcm(1.0), clock)
        await first.receive_until(
            lambda ev: ev["type"] == "vad" and ev["speech"] is True
        )
        await send_audio_timed(second, tone_pcm(1.0), clock)
        await second.receive_until(
            lambda ev: ev["type"] == "vad" and ev["speech"] is True
        )

        token, _ttl = acquire_edit_lease(doc_id)
        await first.send_json({"type": "pause"})
        await first.receive_until(
            lambda ev: ev["type"] == "state" and ev["paused"] is True
        )
        await second.send_json({"type": "pause"})
        await second.receive_until(
            lambda ev: ev["type"] == "state" and ev["paused"] is True
        )

        processing_rows = await wait_for_utterances(
            doc_id, status="processing", count=1, timeout=3.0
        )
        pending_rows = await wait_for_utterances(
            doc_id, status="pending", count=1, timeout=3.0
        )
        assert [row["text"] for row in processing_rows + pending_rows] == [
            "первое решение из первой вкладки",
            "второе решение из второй вкладки",
        ]
        assert editor.calls == []

        assert release_edit_lease(doc_id, token)
        token = None
        seen: list[dict[str, Any]] = []
        await first.receive_until(
            lambda ev: ev["type"] == "utterance"
            and ev.get("kind") == "speech"
            and ev.get("status") == "applied"
            and ev.get("text") == "второе решение из второй вкладки",
            timeout=5.0,
            seen=seen,
        )

        applied_speech = [
            event
            for event in seen
            if event["type"] == "utterance"
            and event.get("kind") == "speech"
            and event.get("status") == "applied"
        ]
        assert [event["text"] for event in applied_speech] == [
            "первое решение из первой вкладки",
            "второе решение из второй вкладки",
        ]
        version_events = [event for event in seen if event["type"] == "version"]
        assert [event["seq"] for event in version_events] == [1, 2]
        assert [call["replica"] for call in editor.calls] == [
            "первое решение из первой вкладки",
            "второе решение из второй вкладки",
        ]

        detail = (await rest_get(app, f"/api/documents/{doc_id}")).json()
        assert len(detail["versions"]) == 3
        assert detail["versions"][1]["seq"] == 1
        assert detail["versions"][2]["seq"] == 2
        assert detail["versions"][2]["parent_id"] == detail["versions"][1]["id"]
        exported = await rest_get(app, f"/api/documents/{doc_id}/export")
        first_pos = exported.text.index("Первое решение зафиксировано")
        second_pos = exported.text.index("Второе решение зафиксировано")
        assert first_pos < second_pos
    finally:
        if token is not None:
            release_edit_lease(doc_id, token)
        await first.disconnect()
        await second.disconnect()


async def test_cross_stage_disconnect_finalizes_only_own_session_utterance(
    pipeline: dict[str, Any],
) -> None:
    """One owner's disconnect drains its speech while the other session keeps recording."""
    app = pipeline["app"]
    fake_stt: FakeSttServer = pipeline["fake_stt"]
    clock: FakeClock = pipeline["clock"]
    editor: PipelineEditor = pipeline["editor"]
    fake_stt.stream_transcripts = [
        "первое решение перед отключением",
        "второе решение после отключения",
    ]

    doc_id = await create_document_rest(app, "pipeline-disconnect-isolation")
    first, _ = await open_ws(app, doc_id)
    second, _ = await open_ws(app, doc_id)
    observer: WSClient | None = None
    try:
        await start_recording(first)
        await start_recording(second)
        await send_audio_timed(first, tone_pcm(1.0), clock)
        await first.receive_until(
            lambda ev: ev["type"] == "vad" and ev["speech"] is True
        )
        await send_audio_timed(second, tone_pcm(1.0), clock)
        await second.receive_until(
            lambda ev: ev["type"] == "vad" and ev["speech"] is True
        )

        await first.disconnect()
        observer, ready = await open_ws(app, doc_id)
        assert ready["recording"] is True
        assert ready["active_sessions"] == 1
        assert ready["paused_sessions"] == 0

        first_seen: list[dict[str, Any]] = []
        first_applied = await second.receive_until(
            lambda ev: ev["type"] == "utterance"
            and ev.get("kind") == "speech"
            and ev.get("status") == "applied"
            and ev.get("text") == "первое решение перед отключением",
            timeout=5.0,
            seen=first_seen,
        )
        assert first_applied["version_id"] is not None

        # The surviving session is still recording and can finish independently.
        await second.send_json({"type": "pause"})
        await second.receive_until(
            lambda ev: ev["type"] == "state" and ev["paused"] is True
        )
        second_applied = await second.receive_until(
            lambda ev: ev["type"] == "utterance"
            and ev.get("kind") == "speech"
            and ev.get("status") == "applied"
            and ev.get("text") == "второе решение после отключения",
            timeout=5.0,
        )
        assert second_applied["version_id"] is not None
        assert [call["replica"] for call in editor.calls] == [
            "первое решение перед отключением",
            "второе решение после отключения",
        ]

        detail = (await rest_get(app, f"/api/documents/{doc_id}")).json()
        speech_rows = [
            row for row in detail["utterances"] if row["kind"] == "speech"
        ]
        assert [row["text"] for row in speech_rows] == [
            "первое решение перед отключением",
            "второе решение после отключения",
        ]
        assert all(row["status"] == "applied" for row in speech_rows)
    finally:
        if observer is not None:
            await observer.disconnect()
        await first.disconnect()
        await second.disconnect()
