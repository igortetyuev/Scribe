"""Simultaneous same-owner recording sessions over independent WebSockets.

Document-wide ordered finalization remains serialized per document in v1: two
concurrent sessions may briefly head-of-line block each other's finalize steps.
That is the accepted performance tradeoff and is intentionally not redesigned
here.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from conftest import AUTH_COOKIE_NAME, TEST_SESSION_TOKEN, seed_auth_user
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from test_scribe_ws import (
    FakeClock,
    FakeSttClient,
    FakeSttServer,
    WSClient,
    create_document,
    ensure_ws_auth_user,
    load_utterances,
    open_ws,
    seed_accepted_share,
    send_audio,
    send_audio_timed,
    silence_pcm,
    start_recording,
    tone_pcm,
    wait_for_utterances,
    wait_until,
)

from scribe import db
from scribe.app import create_app
from scribe.db import Base, utcnow
from scribe.models import Utterance
from scribe.services import documents as documents_service
from scribe.services import scribing
from scribe.services import sharing as sharing_service
from scribe.services import worker as worker_service
from scribe.services.events import Subscription
from scribe.services.scribing import ScribingService


@pytest.fixture
async def engine(tmp_path: Path) -> AsyncIterator[AsyncEngine]:
    eng = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'multi_session.sqlite'}",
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
async def _use_test_engine(engine: Any) -> AsyncIterator[None]:
    _ = engine
    yield


@pytest.fixture
async def make_service(monkeypatch: pytest.MonkeyPatch) -> Any:
    created: list[ScribingService] = []

    def _make(fake_stt: FakeSttServer, **kwargs: Any) -> ScribingService:
        service = ScribingService(
            stt_client_factory=fake_stt.factory,
            **kwargs,
        )
        created.append(service)
        monkeypatch.setattr(scribing, "scribing_service", service)
        return service

    yield _make
    for service in created:
        await service.shutdown()


@pytest.fixture
def fake_stt() -> FakeSttServer:
    return FakeSttServer()


class GatedProbeSttServer(FakeSttServer):
    """Fake STT server whose probe can be held open deterministically."""

    def __init__(self) -> None:
        super().__init__()
        self.probe_gate_enabled = False
        self.probe_entered = asyncio.Event()
        self.probe_release = asyncio.Event()
        self.probe_entered_count = 0

    def factory(
        self,
        stt: Any,
        vad: Any,
        api_key: Any,
        timeout_s: Any,
    ) -> Any:
        self.factory_calls.append(
            {
                "stt": stt,
                "vad": vad,
                "api_key": api_key,
                "timeout_s": timeout_s,
            }
        )
        return GatedProbeSttClient(self)


class GatedProbeSttClient(FakeSttClient):
    def __init__(self, server: GatedProbeSttServer) -> None:
        super().__init__(server)
        self.gated_server = server

    async def probe_stream(self) -> bool:
        self.gated_server.probe_calls += 1
        if self.gated_server.probe_gate_enabled:
            self.gated_server.probe_entered_count += 1
            self.gated_server.probe_entered.set()
            await self.gated_server.probe_release.wait()
        return self.gated_server.probe_supported


START_PAYLOAD = {
    "type": "start",
    "encoding": "pcm_s16le",
    "sample_rate": 16000,
}


async def next_document_state(
    subscription: Subscription, *, timeout: float = 2.0
) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        remaining = max(0.001, deadline - loop.time())
        event = await asyncio.wait_for(subscription.get(), timeout=remaining)
        if event.get("type") == "document_state":
            return event


async def test_two_connections_start_microphone_with_distinct_session_ids(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    service = make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    first, first_ready = await open_ws(app, doc_id)
    assert first_ready == {
        "type": "ready",
        "recording": False,
        "active_sessions": 0,
        "paused_sessions": 0,
    }
    first_state = await start_recording(first)
    assert first_state["session_id"] == 1

    second, ready = await open_ws(app, doc_id)
    assert ready == {
        "type": "ready",
        "recording": True,
        "paused": False,
        "active_sessions": 1,
        "paused_sessions": 0,
    }
    second_state = await start_recording(second)
    assert second_state["recording"] is True
    assert second_state["paused"] is False
    assert second_state["session_id"] == 2
    assert second_state["session_id"] != first_state["session_id"]
    assert len(service._sessions[doc_id]) == 2

    await first.disconnect()
    await second.disconnect()


async def test_repeated_start_same_connection_is_already_recording(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    service = make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)
    await start_recording(client)

    await client.send_json(
        {"type": "start", "encoding": "pcm_s16le", "sample_rate": 16000}
    )
    error = await client.receive_until(lambda ev: ev["type"] == "error")
    assert error["code"] == "already_recording"
    assert len(service._sessions[doc_id]) == 1

    await client.send_json({"type": "ping"})
    assert await client.receive_until(lambda ev: ev["type"] == "pong") == {
        "type": "pong"
    }
    await client.disconnect()


async def test_eight_sessions_accepted_and_ninth_rejected(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    service = make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    clients: list[WSClient] = []
    session_ids: list[int] = []
    for _ in range(8):
        client, _ = await open_ws(app, doc_id)
        state = await start_recording(client)
        assert state["recording"] is True
        session_ids.append(state["session_id"])
        clients.append(client)
    assert len(set(session_ids)) == 8
    assert sorted(session_ids) == list(range(1, 9))

    ninth, ready = await open_ws(app, doc_id)
    assert ready["recording"] is True
    assert ready["active_sessions"] == 8
    assert ready["paused_sessions"] == 0
    factory_calls_before = len(fake_stt.factory_calls)
    await ninth.send_json(
        {"type": "start", "encoding": "pcm_s16le", "sample_rate": 16000}
    )
    error = await ninth.receive_until(lambda ev: ev["type"] == "error")
    assert error == {
        "type": "error",
        "code": "recording_session_limit_reached",
        "detail": "recording_session_limit_reached",
    }
    assert len(service._sessions[doc_id]) == 8
    ninth_connection = max(service._connections[doc_id], key=lambda conn: conn.id)
    assert ninth_connection.session_id is None
    assert len(fake_stt.factory_calls) == factory_calls_before
    assert not any(
        task.get_name() == f"scribe-backstop-{doc_id}-9"
        for task in asyncio.all_tasks()
    )

    await ninth.send_json({"type": "ping"})
    assert await ninth.receive_until(lambda ev: ev["type"] == "pong") == {
        "type": "pong"
    }
    for client in [*clients, ninth]:
        await client.disconnect()


async def test_recording_session_limit_error_precedence_table(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    service = make_service(fake_stt)

    def active_session(user_id: int) -> Any:
        return SimpleNamespace(
            active=True,
            deleted=False,
            paused=False,
            owner=SimpleNamespace(user_id=user_id),
        )

    cases = [
        (
            "document before user and global",
            {1: [1] * 8, 2: [2] * 4},
            "recording_session_limit_reached",
        ),
        (
            "user before global",
            {1: [1], 2: [1] * 7, 3: [2] * 4},
            "recording_user_session_limit_reached",
        ),
        (
            "user alone",
            {1: [1], 2: [1] * 7, 3: [2] * 3},
            "recording_user_session_limit_reached",
        ),
        (
            "global alone",
            {1: [1], 2: [2] * 11},
            "recording_global_session_limit_reached",
        ),
        (
            "document can belong to other users",
            {1: [2] * 8},
            "recording_session_limit_reached",
        ),
    ]
    for name, documents, expected_code in cases:
        service._sessions.clear()
        for doc_id, owner_ids in documents.items():
            sessions = scribing._DocumentSessions()
            for index, owner_id in enumerate(owner_ids, start=1):
                sessions[index] = active_session(owner_id)
            inactive = active_session(1)
            inactive.active = False
            sessions[900] = inactive
            deleted = active_session(1)
            deleted.deleted = True
            sessions[901] = deleted
            service._sessions[doc_id] = sessions

        assert service._recording_start_limit_error(1, 1) == (
            expected_code,
            expected_code,
        ), name
    service._sessions.clear()


async def test_pause_first_and_all_paused_aggregate_counts(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    service = make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    watcher = service.hub.subscribe(doc_id)
    try:
        first, _ = await open_ws(app, doc_id)
        second, _ = await open_ws(app, doc_id)
        first_state = await start_recording(first)
        second_state = await start_recording(second)
        first_id = first_state["session_id"]
        second_id = second_state["session_id"]
        assert first_id != second_id

        started1 = await next_document_state(watcher)
        started2 = await next_document_state(watcher)
        assert started1["active_sessions"] == 1
        assert started1["paused_sessions"] == 0
        assert started2["active_sessions"] == 2
        assert started2["paused_sessions"] == 0
        assert started2["paused"] is False

        await first.send_json({"type": "pause"})
        first_paused = await first.receive_until(
            lambda ev: ev["type"] == "state" and ev["paused"] is True
        )
        assert first_paused["session_id"] == first_id
        mixed = await next_document_state(watcher)
        assert mixed == {
            "type": "document_state",
            "recording": True,
            "paused": False,
            "active_sessions": 2,
            "paused_sessions": 1,
        }

        await second.send_json({"type": "pause"})
        second_paused = await second.receive_until(
            lambda ev: ev["type"] == "state" and ev["paused"] is True
        )
        assert second_paused["session_id"] == second_id
        all_paused = await next_document_state(watcher)
        assert all_paused == {
            "type": "document_state",
            "recording": True,
            "paused": True,
            "active_sessions": 2,
            "paused_sessions": 2,
        }

        observer, ready = await open_ws(app, doc_id)
        assert ready == {
            "type": "ready",
            "recording": True,
            "paused": True,
            "active_sessions": 2,
            "paused_sessions": 2,
        }
        await observer.disconnect()
        await first.disconnect()
        await second.disconnect()
    finally:
        watcher.close()


async def test_stop_first_session_only_ends_first_and_other_continues(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    fake_stt.default_stream_text = "shared doc speech"
    service = make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    watcher = service.hub.subscribe(doc_id)
    try:
        first, _ = await open_ws(app, doc_id)
        second, _ = await open_ws(app, doc_id)
        first_state = await start_recording(first)
        second_state = await start_recording(second)
        await next_document_state(watcher)
        await next_document_state(watcher)

        await send_audio(first, tone_pcm(1.0))
        await first.send_json({"type": "stop"})
        stopped = await first.receive_until(
            lambda ev: ev["type"] == "state" and ev["recording"] is False
        )
        assert stopped["session_id"] == first_state["session_id"]
        aggregate = await next_document_state(watcher)
        assert aggregate == {
            "type": "document_state",
            "recording": True,
            "paused": False,
            "active_sessions": 1,
            "paused_sessions": 0,
        }
        assert len(service._sessions[doc_id]) == 1
        assert second_state["session_id"] in service._sessions[doc_id]

        await wait_for_utterances(doc_id, status="pending", count=1, timeout=3.0)
        await first.send_bytes(b"\x00\x00" * 160)
        error = await first.receive_until(lambda ev: ev["type"] == "error")
        assert error["code"] == "not_recording"
        await first.send_json({"type": "pause"})
        pause_error = await first.receive_until(lambda ev: ev["type"] == "error")
        assert pause_error["code"] == "not_recording"

        await send_audio(second, tone_pcm(1.0))
        await second.send_json({"type": "stop"})
        second_stopped = await second.receive_until(
            lambda ev: ev["type"] == "state" and ev["recording"] is False
        )
        assert second_stopped["session_id"] == second_state["session_id"]
        rows = await wait_for_utterances(
            doc_id, status="pending", count=2, timeout=3.0
        )
        assert len({row["seq"] for row in rows}) == 2
        assert await next_document_state(watcher) == {
            "type": "document_state",
            "recording": False,
            "paused": False,
            "active_sessions": 0,
            "paused_sessions": 0,
        }
        await first.disconnect()
        await second.disconnect()
    finally:
        watcher.close()


async def test_disconnect_first_only_finalizes_first_and_other_continues(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    fake_stt.default_stream_text = "disconnect shared speech"
    service = make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    watcher = service.hub.subscribe(doc_id)
    try:
        first, _ = await open_ws(app, doc_id)
        second, _ = await open_ws(app, doc_id)
        first_state = await start_recording(first)
        second_state = await start_recording(second)
        await next_document_state(watcher)
        await next_document_state(watcher)

        await send_audio(first, tone_pcm(1.0))
        await send_audio(second, tone_pcm(1.0))
        await first.disconnect()
        aggregate = await next_document_state(watcher)
        assert aggregate == {
            "type": "document_state",
            "recording": True,
            "paused": False,
            "active_sessions": 1,
            "paused_sessions": 0,
        }
        assert len(service._sessions[doc_id]) == 1
        assert second_state["session_id"] in service._sessions[doc_id]
        assert first_state["session_id"] not in service._sessions[doc_id]
        await wait_for_utterances(doc_id, status="pending", count=1, timeout=3.0)

        await second.send_json({"type": "pause"})
        await second.receive_until(
            lambda ev: ev["type"] == "state" and ev["paused"] is True
        )
        rows = await wait_for_utterances(
            doc_id, status="pending", count=2, timeout=3.0
        )
        assert len(rows) == 2
        await second.disconnect()
    finally:
        watcher.close()


async def test_foreign_unknown_and_malformed_session_ids_rejected_without_mutation(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    service = make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    first, _ = await open_ws(app, doc_id)
    second, _ = await open_ws(app, doc_id)
    first_state = await start_recording(first)
    second_state = await start_recording(second)
    first_id = first_state["session_id"]
    second_id = second_state["session_id"]
    sessions = service._sessions[doc_id]
    assert sessions[first_id].paused is False
    assert sessions[second_id].paused is False

    for control_type, bad_id in (
        ("pause", second_id),
        ("resume", 999999),
        ("stop", second_id),
    ):
        await first.send_json(
            {"type": control_type, "session_id": bad_id}
        )
        error = await first.receive_until(lambda ev: ev["type"] == "error")
        assert error == {
            "type": "error",
            "code": "not_recording",
            "detail": "invalid_session",
        }
        assert sessions[first_id].active is True
        assert sessions[second_id].active is True
        assert sessions[first_id].paused is False
        assert sessions[second_id].paused is False

    for control_type in ("pause", "resume", "stop"):
        for bad_id in ("1", 1.5, True, None, [], {}):
            await first.send_json(
                {"type": control_type, "session_id": bad_id}
            )
            error = await first.receive_until(lambda ev: ev["type"] == "error")
            assert error == {
                "type": "error",
                "code": "bad_message",
                "detail": "invalid_session_id",
            }
            assert sessions[first_id].active is True
            assert sessions[second_id].active is True
            assert sessions[first_id].paused is False
            assert sessions[second_id].paused is False

    # Explicit correct ids control only their own session.
    await first.send_json({"type": "pause", "session_id": first_id})
    first_paused = await first.receive_until(
        lambda ev: ev["type"] == "state" and ev["paused"] is True
    )
    assert first_paused["session_id"] == first_id
    assert sessions[first_id].paused is True
    assert sessions[second_id].paused is False

    await second.send_json({"type": "pause", "session_id": second_id})
    second_paused = await second.receive_until(
        lambda ev: ev["type"] == "state" and ev["paused"] is True
    )
    assert second_paused["session_id"] == second_id
    assert sessions[first_id].paused is True
    assert sessions[second_id].paused is True

    await first.send_json({"type": "resume", "session_id": first_id})
    first_resumed = await first.receive_until(
        lambda ev: ev["type"] == "state" and ev["paused"] is False
    )
    assert first_resumed["session_id"] == first_id
    assert sessions[first_id].paused is False
    assert sessions[second_id].paused is True

    await first.disconnect()
    await second.disconnect()


async def test_binary_is_scoped_to_owning_session_after_pause_and_stop(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    fake_stt.default_stream_text = "second session speech"
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    first, _ = await open_ws(app, doc_id)
    second, _ = await open_ws(app, doc_id)
    first_state = await start_recording(first)
    await start_recording(second)

    await first.send_json({"type": "pause"})
    await first.receive_until(
        lambda ev: ev["type"] == "state" and ev["paused"] is True
    )
    await first.send_bytes(b"\x00\x00" * 160)
    error = await first.receive_until(lambda ev: ev["type"] == "error")
    assert error["code"] == "not_recording"

    await send_audio(second, tone_pcm(1.0))
    await second.send_json({"type": "pause"})
    await second.receive_until(
        lambda ev: ev["type"] == "state" and ev["paused"] is True
    )
    pending = await second.receive_until(
        lambda ev: ev["type"] == "utterance" and ev["status"] == "pending",
        timeout=3.0,
    )
    assert pending["text"] == "second session speech"

    await first.send_json({"type": "resume"})
    await first.receive_until(
        lambda ev: ev["type"] == "state" and ev["paused"] is False
    )
    await first.send_json({"type": "stop"})
    stopped = await first.receive_until(
        lambda ev: ev["type"] == "state" and ev["recording"] is False
    )
    assert stopped["session_id"] == first_state["session_id"]
    await first.send_bytes(b"\x00\x00" * 160)
    error = await first.receive_until(lambda ev: ev["type"] == "error")
    assert error["code"] == "not_recording"

    await second.send_json({"type": "ping"})
    assert await second.receive_until(lambda ev: ev["type"] == "pong") == {
        "type": "pong"
    }
    await first.disconnect()
    await second.disconnect()


@pytest.mark.parametrize("mode", ["odd", "oversize", "rate_limit"])
async def test_binary_failure_isolated_to_offending_connection(
    mode: str,
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    fake_stt.default_stream_text = "healthy session speech"
    service = make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    watcher = service.hub.subscribe(doc_id)
    try:
        offender, _ = await open_ws(app, doc_id)
        healthy, _ = await open_ws(app, doc_id)
        await start_recording(offender)
        healthy_state = await start_recording(healthy)
        assert healthy_state["session_id"] == 2
        await next_document_state(watcher)
        await next_document_state(watcher)

        if mode == "odd":
            await offender.send_bytes(b"\x00")
            expected_close = 1003
        elif mode == "oversize":
            await offender.send_bytes(b"\x00" * (33 * 1024))
            expected_close = 1009
        else:
            await send_audio(offender, silence_pcm(6.0))
            expected_close = 1008
        assert await offender.expect_close() == expected_close
        await offender.finish()

        aggregate = await next_document_state(watcher)
        assert aggregate == {
            "type": "document_state",
            "recording": True,
            "paused": False,
            "active_sessions": 1,
            "paused_sessions": 0,
        }
        assert len(service._sessions[doc_id]) == 1

        await healthy.send_json({"type": "ping"})
        assert await healthy.receive_until(lambda ev: ev["type"] == "pong") == {
            "type": "pong"
        }
        await send_audio(healthy, tone_pcm(1.0))
        await healthy.send_json({"type": "pause"})
        await healthy.receive_until(
            lambda ev: ev["type"] == "state" and ev["paused"] is True
        )
        pending = await healthy.receive_until(
            lambda ev: ev["type"] == "utterance" and ev["status"] == "pending",
            timeout=3.0,
        )
        assert pending["text"] == "healthy session speech"
        await healthy.disconnect()
    finally:
        watcher.close()


async def test_microphone_and_file_upload_coexist_with_scoped_upload_complete(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    fake_stt.default_stream_text = "uploaded file speech"
    clock = FakeClock()
    service = make_service(fake_stt, monotonic_clock=clock.monotonic)
    app = create_app()
    doc_id = await create_document()
    mic, _ = await open_ws(app, doc_id)
    uploader, _ = await open_ws(app, doc_id)
    mic_state = await start_recording(mic)
    pcm = tone_pcm(1.0) + silence_pcm(5.0)
    await uploader.send_json(
        {
            "type": "start",
            "encoding": "pcm_s16le",
            "sample_rate": 16000,
            "source": "file",
            "expected_bytes": len(pcm),
        }
    )
    upload_state = await uploader.receive_until(
        lambda ev: ev["type"] == "state"
    )
    assert upload_state["recording"] is True
    assert upload_state["session_id"] != mic_state["session_id"]

    await send_audio_timed(uploader, pcm, clock)
    await uploader.send_json({"type": "stop"})
    seen: list[dict[str, Any]] = []
    complete = await uploader.receive_until(
        lambda ev: ev["type"] == "upload_complete",
        timeout=3.0,
        seen=seen,
    )
    assert complete["session_id"] == upload_state["session_id"]
    assert complete["utterance_ids"]
    assert any(
        ev["type"] == "state"
        and ev["recording"] is False
        and ev["session_id"] == upload_state["session_id"]
        for ev in seen
    )

    with pytest.raises(AssertionError):
        await mic.receive_until(
            lambda ev: ev["type"] == "upload_complete",
            timeout=0.2,
        )
    assert len(service._sessions[doc_id]) == 1
    assert mic_state["session_id"] in service._sessions[doc_id]
    observer, ready = await open_ws(app, doc_id)
    assert ready == {
        "type": "ready",
        "recording": True,
        "paused": False,
        "active_sessions": 1,
        "paused_sessions": 0,
    }
    await observer.disconnect()
    await mic.send_json({"type": "ping"})
    assert await mic.receive_until(lambda ev: ev["type"] == "pong") == {
        "type": "pong"
    }
    await uploader.disconnect()
    await mic.disconnect()


async def test_document_deletion_cleans_all_sessions_and_closes_sockets(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    service = make_service(fake_stt)
    app = create_app()
    user_id = await ensure_ws_auth_user()
    doc_id = await create_document(owner_id=user_id)
    first, _ = await open_ws(app, doc_id)
    second, _ = await open_ws(app, doc_id)
    await start_recording(first)
    await start_recording(second)
    await send_audio(first, tone_pcm(1.0))
    await send_audio(second, tone_pcm(1.0))

    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport, base_url="http://127.0.0.1"
    ) as http:
        response = await http.delete(
            f"/api/documents/{doc_id}",
            headers={
                "X-Scribe": "1",
                "Cookie": f"{AUTH_COOKIE_NAME}={TEST_SESSION_TOKEN}",
            },
        )
    assert response.status_code == 204
    assert await first.expect_close() == 4410
    assert await second.expect_close() == 4410
    await first.finish()
    await second.finish()
    await asyncio.sleep(0.02)
    assert doc_id not in service._sessions
    assert await load_utterances(doc_id) == []


async def test_shutdown_cleans_all_sessions_without_logging_content(
    fake_stt: FakeSttServer,
    make_service: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_transcript = "SECRET_TRANSCRIPT_NEVER_LOG"
    fake_stt.default_stream_text = secret_transcript
    caplog.set_level("DEBUG")
    service = make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    first, _ = await open_ws(app, doc_id)
    second, _ = await open_ws(app, doc_id)
    await start_recording(first)
    await start_recording(second)

    await send_audio(first, tone_pcm(1.0))
    await first.send_json({"type": "stop"})
    await first.receive_until(
        lambda ev: ev["type"] == "state" and ev["recording"] is False
    )
    await wait_for_utterances(doc_id, status="pending", count=1, timeout=3.0)
    await send_audio(second, tone_pcm(1.0))

    await service.shutdown()
    assert service._sessions == {}
    assert await first.expect_close() == 1001
    assert await second.expect_close() == 1001
    await first.finish()
    await second.finish()
    assert secret_transcript not in caplog.text
    assert TEST_SESSION_TOKEN not in caplog.text


async def test_concurrent_sessions_create_distinct_utterance_seqs(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    fake_stt.default_stream_text = "concurrent speech"
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    first, _ = await open_ws(app, doc_id)
    second, _ = await open_ws(app, doc_id)
    await start_recording(first)
    await start_recording(second)

    await send_audio(first, tone_pcm(1.0))
    await send_audio(second, tone_pcm(1.0))
    await first.send_json({"type": "pause"})
    await second.send_json({"type": "pause"})
    rows = await wait_for_utterances(
        doc_id, status="pending", count=2, timeout=3.0
    )
    seqs = sorted(row["seq"] for row in rows)
    assert len(set(seqs)) == 2
    assert seqs == [1, 2]
    assert all(row["text"] == "concurrent speech" for row in rows)

    await first.disconnect()
    await second.disconnect()


async def test_worker_claims_lowest_actually_pending_sequence() -> None:
    doc_id = await create_document()
    async with db.get_sessionmaker()() as session:
        lower_seq = await documents_service.allocate_utterance_seq(session, doc_id)
        lower = Utterance(
            document_id=doc_id,
            seq=lower_seq,
            kind="speech",
            status="collecting",
            text="lower collecting",
            started_at=utcnow(),
        )
        session.add(lower)
        higher_seq = await documents_service.allocate_utterance_seq(session, doc_id)
        higher = Utterance(
            document_id=doc_id,
            seq=higher_seq,
            kind="speech",
            status="pending",
            text="higher pending",
            started_at=utcnow(),
        )
        session.add(higher)
        await session.commit()
        higher_id = int(higher.id)
        lower_id = int(lower.id)

        claimed = await worker_service.claim_next_utterance(session, doc_id)
        assert claimed is not None
        assert claimed.id == higher_id
        assert claimed.seq == higher_seq
        lower_row = await session.get(Utterance, lower_id)
        assert lower_row is not None
        assert lower_row.status == "collecting"


async def test_slow_probe_does_not_block_other_session_pause_stop(
    make_service: Any,
) -> None:
    server = GatedProbeSttServer()
    service = make_service(server)
    app = create_app()
    doc_id = await create_document()
    active, _ = await open_ws(app, doc_id)
    await start_recording(active)
    starting, _ = await open_ws(app, doc_id)
    server.probe_gate_enabled = True

    await starting.send_json(START_PAYLOAD)
    await asyncio.wait_for(server.probe_entered.wait(), timeout=1.0)

    await active.send_json({"type": "pause"})
    paused = await asyncio.wait_for(
        active.receive_until(
            lambda ev: ev["type"] == "state" and ev["paused"] is True
        ),
        timeout=0.5,
    )
    assert paused["recording"] is True
    await active.send_json({"type": "stop"})
    stopped = await asyncio.wait_for(
        active.receive_until(
            lambda ev: ev["type"] == "state" and ev["recording"] is False
        ),
        timeout=0.5,
    )
    assert stopped["recording"] is False
    assert doc_id not in service._sessions

    server.probe_release.set()
    started = await asyncio.wait_for(
        starting.receive_until(lambda ev: ev["type"] == "state"),
        timeout=2.0,
    )
    assert started["recording"] is True
    assert len(service._sessions[doc_id]) == 1
    await active.disconnect()
    await starting.disconnect()


async def test_slow_resume_probe_does_not_block_other_session_controls(
    make_service: Any,
) -> None:
    server = GatedProbeSttServer()
    make_service(server)
    app = create_app()
    doc_id = await create_document()
    resuming, _ = await open_ws(app, doc_id)
    resume_state = await start_recording(resuming)
    await resuming.send_json({"type": "pause"})
    await resuming.receive_until(
        lambda ev: ev["type"] == "state" and ev["paused"] is True
    )
    other, _ = await open_ws(app, doc_id)
    await start_recording(other)
    server.probe_gate_enabled = True

    await resuming.send_json({"type": "resume"})
    await asyncio.wait_for(server.probe_entered.wait(), timeout=1.0)

    await other.send_json({"type": "pause"})
    paused = await asyncio.wait_for(
        other.receive_until(
            lambda ev: ev["type"] == "state" and ev["paused"] is True
        ),
        timeout=0.5,
    )
    assert paused["recording"] is True
    await other.send_json({"type": "stop"})
    await asyncio.wait_for(
        other.receive_until(
            lambda ev: ev["type"] == "state" and ev["recording"] is False
        ),
        timeout=0.5,
    )

    server.probe_release.set()
    resumed = await asyncio.wait_for(
        resuming.receive_until(
            lambda ev: ev["type"] == "state" and ev["paused"] is False
        ),
        timeout=2.0,
    )
    assert resumed["session_id"] == resume_state["session_id"]
    assert resumed["recording"] is True
    await resuming.disconnect()
    await other.disconnect()


async def test_stale_implicit_resume_during_slow_probe_does_not_resume_replacement(
    make_service: Any,
) -> None:
    server = GatedProbeSttServer()
    service = make_service(server)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)
    connection = next(iter(service._connections[doc_id]))
    first_state = await start_recording(client)
    first_id = first_state["session_id"]
    await client.send_json({"type": "pause"})
    await client.receive_until(
        lambda ev: ev["type"] == "state" and ev["paused"] is True
    )

    server.probe_gate_enabled = True
    resume_task = asyncio.create_task(
        service.handle_text_frame(connection, json.dumps({"type": "resume"}))
    )
    await asyncio.wait_for(server.probe_entered.wait(), timeout=1.0)

    # Same connection stops session1, then starts and pauses session2 while
    # the stale resume probe remains in flight.
    server.probe_gate_enabled = False
    await client.send_json({"type": "stop"})
    await client.receive_until(
        lambda ev: ev["type"] == "state" and ev["recording"] is False
    )
    second_state = await start_recording(client)
    second_id = second_state["session_id"]
    assert second_id != first_id
    await client.send_json({"type": "pause"})
    await client.receive_until(
        lambda ev: ev["type"] == "state" and ev["paused"] is True
    )

    server.probe_release.set()
    await asyncio.wait_for(resume_task, timeout=2.0)
    error = await client.receive_until(
        lambda ev: ev["type"] == "error", timeout=2.0
    )
    assert error["code"] == "not_recording"
    sessions = service._sessions[doc_id]
    assert len(sessions) == 1
    assert second_id in sessions
    assert sessions[second_id].paused is True
    await client.disconnect()


async def test_explicit_session_resume_across_slow_probe_resumes_same_session(
    make_service: Any,
) -> None:
    server = GatedProbeSttServer()
    service = make_service(server)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)
    state = await start_recording(client)
    session_id = state["session_id"]
    await client.send_json({"type": "pause"})
    await client.receive_until(
        lambda ev: ev["type"] == "state" and ev["paused"] is True
    )

    server.probe_gate_enabled = True
    await client.send_json({"type": "resume", "session_id": session_id})
    await asyncio.wait_for(server.probe_entered.wait(), timeout=1.0)
    server.probe_release.set()

    resumed = await asyncio.wait_for(
        client.receive_until(
            lambda ev: ev["type"] == "state" and ev["paused"] is False
        ),
        timeout=2.0,
    )
    assert resumed["session_id"] == session_id
    assert service._sessions[doc_id][session_id].paused is False
    await client.disconnect()


async def test_concurrent_starts_at_cap_boundary_never_exceed_eight(
    make_service: Any,
) -> None:
    server = GatedProbeSttServer()
    service = make_service(server)
    app = create_app()
    doc_id = await create_document()
    clients = [(await open_ws(app, doc_id))[0] for _ in range(10)]
    server.probe_gate_enabled = True

    for client in clients:
        await client.send_json(START_PAYLOAD)
    await wait_until(lambda: server.probe_entered_count == 10, timeout=2.0)
    server.probe_release.set()

    async def collect(client: WSClient) -> dict[str, Any]:
        return await asyncio.wait_for(
            client.receive_until(
                lambda ev: ev["type"] in {"state", "error"}
            ),
            timeout=3.0,
        )

    results = await asyncio.gather(*(collect(client) for client in clients))
    states = [event for event in results if event["type"] == "state"]
    errors = [event for event in results if event["type"] == "error"]
    assert len(states) == 8
    assert len(errors) == 2
    assert all(
        event["code"] == "recording_session_limit_reached"
        for event in errors
    )
    assert len(service._sessions[doc_id]) == 8
    assert sorted(event["session_id"] for event in states) == list(range(1, 9))
    await asyncio.gather(*(client.disconnect() for client in clients))


async def test_concurrent_starts_same_connection_create_one_session(
    make_service: Any,
) -> None:
    server = GatedProbeSttServer()
    service = make_service(server)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)
    connection = next(iter(service._connections[doc_id]))
    server.probe_gate_enabled = True

    tasks = [
        asyncio.create_task(
            service.handle_text_frame(connection, json.dumps(START_PAYLOAD))
        )
        for _ in range(2)
    ]
    await wait_until(lambda: server.probe_entered_count == 2, timeout=2.0)
    server.probe_release.set()
    await asyncio.gather(*tasks)

    seen: list[dict[str, Any]] = []
    await client.receive_until(
        lambda _ev: any(e["type"] == "state" for e in seen)
        and any(e["type"] == "error" for e in seen),
        seen=seen,
        timeout=2.0,
    )
    states = [event for event in seen if event["type"] == "state"]
    errors = [event for event in seen if event["type"] == "error"]
    assert len(states) == 1
    assert len(errors) == 1
    assert errors[0]["code"] == "already_recording"
    assert len(service._sessions[doc_id]) == 1
    assert states[0]["session_id"] == connection.session_id
    await client.disconnect()


@pytest.mark.parametrize("mode", ["disconnect", "close_document", "shutdown"])
async def test_interruption_during_config_load_creates_no_session(
    mode: str,
    make_service: Any,
) -> None:
    server = GatedProbeSttServer()
    service = make_service(server)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)
    connection = next(iter(service._connections[doc_id]))
    server.probe_gate_enabled = True
    start_task = asyncio.create_task(
        service.handle_text_frame(connection, json.dumps(START_PAYLOAD))
    )
    await wait_until(lambda: server.probe_entered_count == 1, timeout=2.0)

    if mode == "disconnect":
        await service.handle_disconnect(connection)
    elif mode == "close_document":
        await service.close_document(doc_id)
    else:
        await service.shutdown()
    server.probe_release.set()
    await start_task

    assert doc_id not in service._sessions
    assert connection.session_id is None
    if mode == "disconnect":
        await client.finish()
    elif mode == "close_document":
        assert await client.expect_close() == 4410
        await client.finish()
    else:
        assert await client.expect_close() == 1001
        await client.finish()



async def test_explicit_stop_while_segment_finalize_is_in_flight_preserves_one_utterance(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    """Stop racing an in-flight STT finalization neither loses nor duplicates speech."""
    finish_gate = asyncio.Event()
    fake_stt.stream_gates = [finish_gate]
    fake_stt.default_stream_text = "speech finalized across explicit stop"
    clock = FakeClock()
    service = make_service(fake_stt, monotonic_clock=clock.monotonic)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)
    state = await start_recording(client)

    await send_audio_timed(client, tone_pcm(1.0) + silence_pcm(1.0), clock)
    await wait_until(lambda: fake_stt.finish_started_indices == [0], timeout=2.0)

    await client.send_json({"type": "stop"})
    stopped = await client.receive_until(
        lambda ev: ev["type"] == "state" and ev["recording"] is False
    )
    assert stopped["session_id"] == state["session_id"]
    assert doc_id not in service._sessions
    assert await load_utterances(doc_id) == []

    finish_gate.set()
    rows = await wait_for_utterances(
        doc_id, status="pending", count=1, timeout=3.0
    )
    assert [row["text"] for row in rows] == [
        "speech finalized across explicit stop"
    ]
    await asyncio.sleep(0.05)
    assert [
        (row["seq"], row["status"], row["text"])
        for row in await load_utterances(doc_id)
    ] == [(1, "pending", "speech finalized across explicit stop")]
    await client.disconnect()


async def test_downgrade_during_config_load_prevents_session_creation(
    make_service: Any,
) -> None:
    server = GatedProbeSttServer()
    service = make_service(server, session_revalidation_interval=0.05)
    app = create_app()
    owner_id = await ensure_ws_auth_user()
    await seed_auth_user(
        db.get_sessionmaker(),
        username="ws-editor",
        token="ws-editor-token",
    )
    doc_id = await create_document(owner_id=owner_id)
    share_id = await seed_accepted_share(
        doc_id=doc_id,
        owner_id=owner_id,
        recipient_username="ws-editor",
        permission="edit",
    )
    editor, _ = await open_ws(app, doc_id, cookie="ws-editor-token")
    connection = next(iter(service._connections[doc_id]))
    server.probe_gate_enabled = True

    start_task = asyncio.create_task(
        service.handle_text_frame(connection, json.dumps(START_PAYLOAD))
    )
    await wait_until(lambda: server.probe_entered_count == 1, timeout=2.0)

    async with db.get_sessionmaker()() as session:
        await sharing_service.update_share_permission(
            session, share_id=share_id, owner_id=owner_id, permission="view"
        )
    await wait_until(lambda: not connection.can_edit, timeout=2.0)

    server.probe_release.set()
    await start_task

    error = await editor.receive_until(
        lambda ev: ev["type"] == "error", timeout=2.0
    )
    assert error == {
        "type": "error",
        "code": "edit_access_required",
        "detail": "edit_access_required",
    }
    assert doc_id not in service._sessions
    assert connection.session_id is None
    await editor.send_json({"type": "ping"})
    assert await editor.receive_until(lambda ev: ev["type"] == "pong") == {
        "type": "pong"
    }
    await editor.disconnect()


async def test_user_session_limit_accepts_eight_across_documents_and_rejects_ninth(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    service = make_service(fake_stt)
    app = create_app()
    owner_id = await ensure_ws_auth_user()
    doc_ids = [
        await create_document(title=f"user cap {index}", owner_id=owner_id)
        for index in range(9)
    ]
    clients: list[WSClient] = []
    for doc_id in doc_ids[:8]:
        client, _ = await open_ws(app, doc_id)
        state = await start_recording(client)
        assert state["recording"] is True
        clients.append(client)

    ninth_doc_id = doc_ids[8]
    ninth, _ = await open_ws(app, ninth_doc_id)
    factory_calls_before = len(fake_stt.factory_calls)
    await ninth.send_json(START_PAYLOAD)
    error = await ninth.receive_until(lambda ev: ev["type"] == "error")
    assert error == {
        "type": "error",
        "code": "recording_user_session_limit_reached",
        "detail": "recording_user_session_limit_reached",
    }

    active_sessions = [
        session
        for document_sessions in service._sessions.values()
        for session in document_sessions.values()
        if session.active and not session.deleted
    ]
    assert len(active_sessions) == 8
    assert all(session.owner.user_id == owner_id for session in active_sessions)
    assert ninth_doc_id not in service._sessions
    connection = next(iter(service._connections[ninth_doc_id]))
    assert connection.session_id is None
    assert len(fake_stt.factory_calls) == factory_calls_before
    assert not any(
        task.get_name().startswith(f"scribe-backstop-{ninth_doc_id}-")
        for task in asyncio.all_tasks()
    )

    await ninth.send_json({"type": "ping"})
    assert await ninth.receive_until(lambda ev: ev["type"] == "pong") == {
        "type": "pong"
    }
    for client in [*clients, ninth]:
        await client.disconnect()


async def test_global_session_limit_accepts_twelve_across_users_and_rejects_thirteenth(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    service = make_service(fake_stt)
    app = create_app()
    owner_a = await ensure_ws_auth_user()
    owner_b = await seed_auth_user(
        db.get_sessionmaker(),
        username="global-user",
        token="global-user-token",
    )
    docs_a = [
        await create_document(title=f"global a {index}", owner_id=owner_a)
        for index in range(6)
    ]
    docs_b = [
        await create_document(title=f"global b {index}", owner_id=owner_b)
        for index in range(6)
    ]
    extra_doc_id = await create_document(title="global extra", owner_id=owner_a)

    clients: list[WSClient] = []
    for doc_id in docs_a:
        client, _ = await open_ws(app, doc_id)
        state = await start_recording(client)
        assert state["recording"] is True
        clients.append(client)
    for doc_id in docs_b:
        client, _ = await open_ws(app, doc_id, cookie="global-user-token")
        state = await start_recording(client)
        assert state["recording"] is True
        clients.append(client)

    thirteenth, _ = await open_ws(app, extra_doc_id)
    factory_calls_before = len(fake_stt.factory_calls)
    await thirteenth.send_json(START_PAYLOAD)
    error = await thirteenth.receive_until(lambda ev: ev["type"] == "error")
    assert error == {
        "type": "error",
        "code": "recording_global_session_limit_reached",
        "detail": "recording_global_session_limit_reached",
    }

    active_sessions = [
        session
        for document_sessions in service._sessions.values()
        for session in document_sessions.values()
        if session.active and not session.deleted
    ]
    assert len(active_sessions) == 12
    assert sum(session.owner.user_id == owner_a for session in active_sessions) == 6
    assert sum(session.owner.user_id == owner_b for session in active_sessions) == 6
    assert extra_doc_id not in service._sessions
    connection = next(iter(service._connections[extra_doc_id]))
    assert connection.session_id is None
    assert len(fake_stt.factory_calls) == factory_calls_before
    assert not any(
        task.get_name().startswith(f"scribe-backstop-{extra_doc_id}-")
        for task in asyncio.all_tasks()
    )

    await thirteenth.send_json({"type": "ping"})
    assert await thirteenth.receive_until(lambda ev: ev["type"] == "pong") == {
        "type": "pong"
    }
    for client in [*clients, thirteenth]:
        await client.disconnect()
