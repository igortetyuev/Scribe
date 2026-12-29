from __future__ import annotations

import asyncio
import json
import math
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import (
    AUTH_COOKIE_NAME,
    TEST_ADMIN_USERNAME,
    TEST_SESSION_TOKEN,
    TEST_USER_SESSION_TOKEN,
    TEST_USER_USERNAME,
    seed_auth_user,
    seeded_user_id,
)
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from scribe import db
from scribe.app import create_app
from scribe.config import get_settings
from scribe.db import Base, utcnow
from scribe.models import Utterance
from scribe.services import documents as documents_service
from scribe.services import scribing
from scribe.services import settings as settings_service
from scribe.services import sharing as sharing_service
from scribe.services import worker as worker_service
from scribe.services.auth import revoke_session
from scribe.services.costs import (
    LLM_QUOTA_UNITS_PER_USER_PER_HOUR,
    STT_QUOTA_BYTES_PER_USER_PER_DAY,
    CostLimiter,
)
from scribe.services.events import Hub
from scribe.services.scribing import ScribingService
from scribe.services.settings import SettingsUpdate, SttSettings, VadSettings, VadUpdate
from scribe.stt.client import (
    SttAuthError,
    SttFailedError,
    SttStreamError,
)


def tone_pcm(duration_s: float, amplitude: int = 8000, freq: float = 440.0) -> bytes:
    count = round(duration_s * 16000)
    times = np.arange(count, dtype=np.float64) / 16000
    samples = np.round(amplitude * np.sin(2.0 * math.pi * freq * times)).astype("<i2")
    return samples.tobytes()


def silence_pcm(duration_s: float) -> bytes:
    return b"\x00\x00" * round(duration_s * 16000)


async def send_audio(
    client: WSClient, pcm: bytes, *, chunk_size: int = 32000
) -> None:
    for offset in range(0, len(pcm), chunk_size):
        chunk = pcm[offset : offset + chunk_size]
        if len(chunk) % 2:
            chunk = chunk[:-1]
        if chunk:
            await client.send_bytes(chunk)


@dataclass
class FakeStream:
    server: FakeSttServer
    index: int
    aborted: bool = False
    finished: bool = False
    pcm: bytearray = field(default_factory=bytearray)
    send_error: BaseException | None = None
    finish_error: BaseException | None = None
    finish_gate: asyncio.Event | None = None

    async def send_pcm(self, data: bytes) -> None:
        if self.send_error is not None:
            raise self.send_error
        self.pcm.extend(data)

    async def finish(self) -> str:
        self.server.finish_started_indices.append(self.index)
        self.server.finish_started_event.set()
        if self.finish_gate is not None:
            await self.finish_gate.wait()
        self.server.finished_indices.append(self.index)
        self.server.finished_event.set()
        self.finished = True
        if self.finish_error is not None:
            raise self.finish_error
        if self.index < len(self.server.stream_transcripts):
            return self.server.stream_transcripts[self.index]
        return self.server.default_stream_text

    async def abort(self) -> None:
        self.aborted = True


class FakeSttClient:
    def __init__(self, server: FakeSttServer) -> None:
        self.server = server

    async def probe_stream(self) -> bool:
        self.server.probe_calls += 1
        return self.server.probe_supported

    def open_stream(self) -> FakeStream:
        index = len(self.server.streams)
        stream = FakeStream(server=self.server, index=index)
        if index < len(self.server.stream_send_errors):
            stream.send_error = self.server.stream_send_errors[index]
        if index < len(self.server.stream_finish_errors):
            stream.finish_error = self.server.stream_finish_errors[index]
        if index < len(self.server.stream_gates):
            stream.finish_gate = self.server.stream_gates[index]
        self.server.streams.append(stream)
        return stream

    async def transcribe_batch(self, wav: bytes) -> str:
        index = len(self.server.batch_calls)
        self.server.batch_calls.append(wav)
        if index < len(self.server.batch_errors):
            error = self.server.batch_errors[index]
            if error is not None:
                raise error
        if index < len(self.server.batch_transcripts):
            return self.server.batch_transcripts[index]
        return self.server.default_batch_text


class FakeSttServer:
    def __init__(self) -> None:
        self.probe_supported = True
        self.probe_calls = 0
        self.streams: list[FakeStream] = []
        self.batch_calls: list[bytes] = []
        self.default_stream_text = "stream text"
        self.default_batch_text = "batch text"
        self.stream_transcripts: list[str] = []
        self.stream_gates: list[asyncio.Event | None] = []
        self.stream_finish_errors: list[BaseException | None] = []
        self.stream_send_errors: list[BaseException | None] = []
        self.batch_transcripts: list[str] = []
        self.batch_errors: list[BaseException | None] = []
        self.finish_started_indices: list[int] = []
        self.finished_indices: list[int] = []
        self.finish_started_event = asyncio.Event()
        self.finished_event = asyncio.Event()
        self.factory_calls: list[dict[str, Any]] = []

    def factory(
        self,
        stt: SttSettings,
        vad: VadSettings,
        api_key: str | None,
        timeout_s: float,
    ) -> FakeSttClient:
        self.factory_calls.append(
            {
                "stt": stt,
                "vad": vad,
                "api_key": api_key,
                "timeout_s": timeout_s,
            }
        )
        return FakeSttClient(self)


@pytest.fixture
async def engine(tmp_path: Path) -> AsyncIterator[AsyncEngine]:
    eng = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'scribe_ws.sqlite'}",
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
async def make_service(
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    created: list[ScribingService] = []

    def _make(
        fake_stt: FakeSttServer, **kwargs: Any
    ) -> ScribingService:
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


@pytest.fixture
def wake_spy(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    woke: list[int] = []

    def _wake(doc_id: int) -> None:
        woke.append(doc_id)

    monkeypatch.setattr(worker_service, "wake_document", _wake)
    return woke


_DEFAULT_COOKIE = object()  # use the fixed valid test session cookie
_NO_COOKIE = object()  # explicitly send no cookie at all
_UNSET_OWNER = object()  # create_document defaults to the seeded test owner


async def ensure_ws_auth_user() -> int:
    """Ensure the default fixed test auth user/session exists exactly once."""
    sessionmaker = db.get_sessionmaker()
    existing = await seeded_user_id(sessionmaker, TEST_ADMIN_USERNAME)
    if existing is not None:
        return existing
    return await seed_auth_user(sessionmaker)


class WSClient:
    """In-process ASGI WebSocket client (no network, single event loop)."""

    def __init__(
        self,
        app: Any,
        path: str,
        *,
        headers: dict[str, str] | None = None,
        cookie: Any = _DEFAULT_COOKIE,
    ) -> None:
        self._app = app
        self._to_app: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._from_app: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.send_gate: asyncio.Event | None = None
        merged = {key.lower(): value for key, value in (headers or {}).items()}
        if cookie is _DEFAULT_COOKIE:
            merged.setdefault(
                "cookie", f"{AUTH_COOKIE_NAME}={TEST_SESSION_TOKEN}"
            )
        elif cookie is not _NO_COOKIE and cookie is not None:
            merged["cookie"] = f"{AUTH_COOKIE_NAME}={cookie}"
        self._task = asyncio.create_task(self._run(path, merged))

    async def _run(self, path: str, headers: dict[str, str]) -> None:
        raw_headers: list[tuple[bytes, bytes]] = []
        normalized = {key.lower(): value for key, value in headers.items()}
        normalized.setdefault("host", "127.0.0.1:8765")
        for key, value in normalized.items():
            raw_headers.append((key.encode("latin1"), value.encode("latin1")))
        scope: dict[str, Any] = {
            "type": "websocket",
            "asgi": {"version": "3.0", "spec_version": "2.0"},
            "http_version": "1.1",
            "scheme": "ws",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": b"",
            "headers": raw_headers,
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8765),
            "subprotocols": [],
            "root_path": "",
            "state": {},
        }

        async def receive() -> dict[str, Any]:
            return await self._to_app.get()

        async def send(message: dict[str, Any]) -> None:
            if (
                self.send_gate is not None
                and message.get("type") == "websocket.send"
            ):
                await self.send_gate.wait()
            await self._from_app.put(message)

        try:
            await self._app(scope, receive, send)
        except Exception as exc:  # pragma: no cover - surfaced to test
            await self._from_app.put({"type": "client.error", "error": exc})

    async def connect(self, timeout: float = 2.0) -> dict[str, Any]:
        await self._to_app.put({"type": "websocket.connect"})
        return await self.receive_message(timeout)

    async def send_text(self, text: str) -> None:
        await self._to_app.put({"type": "websocket.receive", "text": text})

    async def send_json(self, data: dict[str, Any]) -> None:
        await self.send_text(json.dumps(data))

    async def send_bytes(self, data: bytes) -> None:
        await self._to_app.put(
            {"type": "websocket.receive", "bytes": data}
        )

    async def receive_message(self, timeout: float = 2.0) -> dict[str, Any]:
        try:
            message = await asyncio.wait_for(
                self._from_app.get(), timeout=timeout
            )
        except TimeoutError as exc:
            raise AssertionError("timed out waiting for websocket message") from exc
        if message["type"] == "websocket.send":
            if message.get("bytes") is not None:
                return {"type": "bytes", "data": message["bytes"]}
            raw_text = message.get("text") or ""
            return {"type": "json", "data": json.loads(raw_text)}
        if message["type"] == "websocket.close":
            return {
                "type": "close",
                "code": message.get("code", 1000),
                "reason": message.get("reason", ""),
            }
        if message["type"] == "websocket.accept":
            return {"type": "accept"}
        if message["type"] == "client.error":
            raise message["error"]
        return message

    async def receive_json(self, timeout: float = 2.0) -> dict[str, Any]:
        message = await self.receive_message(timeout)
        assert message["type"] == "json", message
        return message["data"]

    async def receive_until(
        self,
        predicate: Callable[[dict[str, Any]], bool],
        *,
        timeout: float = 2.0,
        seen: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            remaining = max(0.001, deadline - loop.time())
            message = await self.receive_message(remaining)
            assert message["type"] != "close", f"unexpected close: {message}"
            if message["type"] == "json":
                data = message["data"]
                if seen is not None:
                    seen.append(data)
                if predicate(data):
                    return data

    async def expect_close(
        self, timeout: float = 2.0, seen: list[dict[str, Any]] | None = None
    ) -> int:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            remaining = max(0.001, deadline - loop.time())
            message = await self.receive_message(remaining)
            if message["type"] == "close":
                return int(message["code"])
            if message["type"] == "json" and seen is not None:
                seen.append(message["data"])

    async def disconnect(self, code: int = 1000, timeout: float = 3.0) -> None:
        if self._task.done():
            return
        await self._to_app.put({"type": "websocket.disconnect", "code": code})
        await asyncio.wait_for(self._task, timeout=timeout)

    async def finish(self, timeout: float = 3.0) -> None:
        await asyncio.wait_for(self._task, timeout=timeout)


async def open_ws(
    app: Any,
    doc_id: int,
    *,
    headers: dict[str, str] | None = None,
    cookie: Any = _DEFAULT_COOKIE,
) -> tuple[WSClient, dict[str, Any]]:
    client = WSClient(
        app, f"/api/documents/{doc_id}/ws", headers=headers, cookie=cookie
    )
    message = await client.connect()
    assert message["type"] == "accept", message
    ready = await client.receive_json()
    assert ready["type"] == "ready"
    return client, ready


async def start_recording(client: WSClient) -> dict[str, Any]:
    await client.send_json(
        {
            "type": "start",
            "encoding": "pcm_s16le",
            "sample_rate": 16000,
        }
    )
    return await client.receive_until(lambda event: event["type"] == "state")


async def create_document(
    title: str = "Scribe WS", owner_id: Any = _UNSET_OWNER
) -> int:
    if owner_id is _UNSET_OWNER:
        owner_id = await ensure_ws_auth_user()
    async with db.get_sessionmaker()() as session:
        doc = await documents_service.create_document(session, title, owner_id=owner_id)
        return int(doc.id)


async def load_utterances(doc_id: int) -> list[dict[str, Any]]:
    async with db.get_sessionmaker()() as session:
        rows = (
            await session.execute(
                select(Utterance)
                .where(Utterance.document_id == doc_id)
                .order_by(Utterance.seq.asc())
            )
        ).scalars()
        return [
            {
                "id": row.id,
                "seq": row.seq,
                "kind": row.kind,
                "status": row.status,
                "text": row.text,
                "started_at": row.started_at,
                "ended_at": row.ended_at,
            }
            for row in rows
        ]


async def wait_for_utterances(
    doc_id: int,
    *,
    status: str | None = None,
    count: int = 1,
    timeout: float = 2.0,
) -> list[dict[str, Any]]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        rows = await load_utterances(doc_id)
        if status is not None:
            rows = [row for row in rows if row["status"] == status]
        if len(rows) >= count:
            return rows
        if loop.time() >= deadline:
            raise AssertionError(f"utterances not ready: {await load_utterances(doc_id)}")
        await asyncio.sleep(0.005)


async def wait_until(
    predicate: Callable[[], bool], *, timeout: float = 2.0
) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(0.005)


async def set_vad_pause(pause_s: float) -> None:
    async with db.get_sessionmaker()() as session:
        await settings_service.update_settings(
            session, SettingsUpdate(vad=VadUpdate(pause_s=pause_s))
        )


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        self.now += max(0.0, delay)
        await asyncio.sleep(0)


async def send_audio_timed(
    client: WSClient, pcm: bytes, clock: FakeClock, *, chunk_size: int = 32000
) -> None:
    for offset in range(0, len(pcm), chunk_size):
        chunk = pcm[offset : offset + chunk_size]
        if len(chunk) % 2:
            chunk = chunk[:-1]
        if not chunk:
            continue
        clock.now += len(chunk) / 32000.0
        await client.send_bytes(chunk)


async def test_start_speech_silence_creates_pending_utterance_and_wakes_worker(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    fake_stt.default_stream_text = "hello ordered world"
    clock = FakeClock()
    make_service(fake_stt, monotonic_clock=clock.monotonic)
    app = create_app()
    doc_id = await create_document()

    client, ready = await open_ws(app, doc_id)
    assert ready == {
        "type": "ready",
        "recording": False,
        "active_sessions": 0,
        "paused_sessions": 0,
    }
    state = await start_recording(client)
    assert state == {
        "type": "state",
        "recording": True,
        "paused": False,
        "session_id": 1,
    }

    await send_audio_timed(
        client, tone_pcm(1.0) + silence_pcm(5.0), clock
    )
    event = await client.receive_until(
        lambda ev: ev["type"] == "utterance" and ev["status"] == "pending",
        timeout=3.0,
    )
    assert event["kind"] == "speech"
    assert event["text"] == "hello ordered world"
    assert event["started_at"] is not None
    assert event["ended_at"] is not None
    rows = await wait_for_utterances(doc_id, status="pending")
    assert len(rows) == 1
    assert rows[0]["text"] == "hello ordered world"
    assert rows[0]["started_at"] is not None
    assert wake_spy == [doc_id]

    await client.send_json({"type": "stop"})
    await client.receive_until(
        lambda ev: ev["type"] == "state" and ev["recording"] is False
    )
    await client.disconnect()


async def test_pause_mid_speech_flushes_immediately_and_stays_open(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    fake_stt.default_stream_text = "mid speech text"
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)
    await start_recording(client)

    await send_audio(client, tone_pcm(1.0))
    await client.send_json({"type": "pause"})
    seen: list[dict[str, Any]] = []
    pending = await client.receive_until(
        lambda ev: ev["type"] == "utterance" and ev["status"] == "pending",
        seen=seen,
    )
    assert pending["text"] == "mid speech text"
    assert any(
        event["type"] == "state" and event["paused"] is True for event in seen
    )
    rows = await wait_for_utterances(doc_id, status="pending")
    assert len(rows) == 1
    assert wake_spy == [doc_id]

    await client.send_bytes(b"\x00\x00" * 160)
    error = await client.receive_until(lambda ev: ev["type"] == "error")
    assert error["code"] == "not_recording"

    await client.send_json({"type": "ping"})
    assert await client.receive_until(lambda ev: ev["type"] == "pong") == {
        "type": "pong"
    }

    await client.send_json({"type": "resume"})
    resumed = await client.receive_until(
        lambda ev: ev["type"] == "state" and ev["recording"] is True
    )
    assert resumed["paused"] is False
    await client.disconnect()


async def test_disconnect_flushes_active_utterance(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    fake_stt.default_stream_text = "disconnect text"
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)
    await start_recording(client)
    await send_audio(client, tone_pcm(1.0))

    await client.disconnect()
    rows = await wait_for_utterances(doc_id, status="pending")
    assert len(rows) == 1
    assert rows[0]["text"] == "disconnect text"
    assert wake_spy == [doc_id]


async def test_binary_before_start_is_error_and_socket_remains_usable(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)

    await client.send_bytes(b"\x00\x00" * 160)
    error = await client.receive_until(lambda ev: ev["type"] == "error")
    assert error["code"] == "not_recording"

    await client.send_json({"type": "ping"})
    assert await client.receive_until(lambda ev: ev["type"] == "pong") == {
        "type": "pong"
    }
    await client.send_json({"type": "start", "encoding": "pcm_f32le", "sample_rate": 16000})
    bad = await client.receive_until(lambda ev: ev["type"] == "error")
    assert bad["code"] == "invalid_start"
    await client.disconnect()
    assert await load_utterances(doc_id) == []


@pytest.mark.parametrize(
    ("payload", "expected_code"),
    [
        (b"\x00" * 3201, 1003),
        (b"\x00" * (33 * 1024), 1009),
    ],
)
async def test_binary_frame_validation_closes_with_expected_code(
    payload: bytes,
    expected_code: int,
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)
    await start_recording(client)

    await client.send_bytes(payload)
    assert await client.expect_close() == expected_code
    await client.finish()


async def test_audio_rate_guard_closes_1008(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)
    await start_recording(client)

    # 6 s of audio sent immediately; 10x-ish realtime exceeds wall*1.5 + 5s.
    await send_audio(client, silence_pcm(6.0))
    assert await client.expect_close() == 1008
    await client.finish()


async def test_origin_allows_matching_host_and_loopback_vite_but_rejects_foreign(
    monkeypatch: pytest.MonkeyPatch,
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    monkeypatch.setenv("SCRIBE_ALLOWED_HOSTS", "scribe.test,127.0.0.1,localhost,::1")
    get_settings.cache_clear()
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()

    accepted = WSClient(
        app,
        f"/api/documents/{doc_id}/ws",
        headers={"host": "scribe.test:9443", "origin": "https://scribe.test:9443"},
    )
    assert (await accepted.connect())["type"] == "accept"
    assert (await accepted.receive_json())["type"] == "ready"
    await accepted.disconnect()

    for origin in (
        "http://127.0.0.1:5173",
        "https://localhost:5173",
        "http://[::1]:5173",
    ):
        loopback = WSClient(
            app,
            f"/api/documents/{doc_id}/ws",
            headers={"host": "127.0.0.1:8765", "origin": origin},
        )
        assert (await loopback.connect())["type"] == "accept", origin
        assert (await loopback.receive_json())["type"] == "ready"
        await loopback.disconnect()

    for origin in (
        "http://evil.com",
        "http://localhost:5174",
        "https://127.0.0.1:5173.evil.com",
    ):
        rejected = WSClient(
            app,
            f"/api/documents/{doc_id}/ws",
            headers={"host": "scribe.test:9443", "origin": origin},
        )
        assert await rejected.expect_close() == 4403, origin
        await rejected.finish()


async def test_missing_document_closes_4404(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    make_service(fake_stt)
    app = create_app()
    await ensure_ws_auth_user()
    client = WSClient(app, "/api/documents/999999/ws")
    assert await client.expect_close() == 4404
    await client.finish()


async def test_second_session_starts_and_repeated_owner_start_is_explicit(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    fake_stt.default_stream_text = "owner text"
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    owner, _ = await open_ws(app, doc_id)
    first_state = await start_recording(owner)

    await owner.send_json(
        {"type": "start", "encoding": "pcm_s16le", "sample_rate": 16000}
    )
    repeated = await owner.receive_until(lambda ev: ev["type"] == "error")
    assert repeated["code"] == "already_recording"

    second, ready = await open_ws(app, doc_id)
    assert ready["type"] == "ready"
    assert ready["recording"] is True
    assert ready["active_sessions"] == 1
    assert ready["paused_sessions"] == 0
    second_state = await start_recording(second)
    assert second_state["recording"] is True
    assert second_state["session_id"] != first_state["session_id"]

    await send_audio(owner, tone_pcm(1.0))
    await owner.send_json({"type": "pause"})
    pending = await owner.receive_until(
        lambda ev: ev["type"] == "utterance" and ev["status"] == "pending"
    )
    assert pending["text"] == "owner text"

    await second.send_json({"type": "ping"})
    assert await second.receive_until(lambda ev: ev["type"] == "pong") == {
        "type": "pong"
    }
    await second.disconnect()
    await owner.disconnect()


async def test_empty_stt_text_creates_no_utterance(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    fake_stt.default_stream_text = "   "
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)
    await start_recording(client)
    await send_audio(client, tone_pcm(1.0))
    await client.send_json({"type": "pause"})
    await client.receive_until(
        lambda ev: ev["type"] == "state" and ev["paused"] is True
    )
    await client.send_json({"type": "stop"})
    await client.receive_until(
        lambda ev: ev["type"] == "state" and ev["recording"] is False
    )
    await client.disconnect()
    assert await load_utterances(doc_id) == []
    assert wake_spy == []


async def test_out_of_order_stt_completions_append_in_segment_order(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    gate = asyncio.Event()
    fake_stt.stream_transcripts = ["first", "second"]
    fake_stt.stream_gates = [gate, None]
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)
    await start_recording(client)

    pcm = tone_pcm(1.0) + silence_pcm(0.8) + tone_pcm(1.0)
    await send_audio(client, pcm)
    await client.send_json({"type": "pause"})

    await wait_until(lambda: 1 in fake_stt.finished_indices)
    assert await load_utterances(doc_id) == []

    gate.set()
    seen: list[dict[str, Any]] = []
    pending = await client.receive_until(
        lambda ev: ev["type"] == "utterance" and ev["status"] == "pending",
        seen=seen,
        timeout=3.0,
    )
    assert pending["text"] == "first second"
    utterance_events = [event for event in seen if event["type"] == "utterance"]
    texts = [event["text"] for event in utterance_events]
    assert "first" in texts
    assert texts.index("first") < texts.index("first second")
    rows = await wait_for_utterances(doc_id, status="pending")
    assert rows[0]["text"] == "first second"
    await client.disconnect()


async def test_stream_failure_falls_back_to_one_batch_call(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    fake_stt.stream_finish_errors = [
        SttStreamError("stream broken", fallback=True)
    ]
    fake_stt.batch_transcripts = ["fallback text"]
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)
    await start_recording(client)

    await send_audio(client, tone_pcm(1.0))
    await client.send_json({"type": "pause"})
    pending = await client.receive_until(
        lambda ev: ev["type"] == "utterance" and ev["status"] == "pending"
    )
    assert pending["text"] == "fallback text"
    assert len(fake_stt.streams) == 1
    assert len(fake_stt.batch_calls) == 1
    assert fake_stt.streams[0].aborted is True
    rows = await wait_for_utterances(doc_id, status="pending")
    assert rows[0]["text"] == "fallback text"
    await client.disconnect()


async def test_stream_auth_failure_does_not_fall_back_and_keeps_socket(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    fake_stt.stream_finish_errors = [
        SttStreamError("http_401", status_code=401, fallback=False)
    ]
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)
    await start_recording(client)

    await send_audio(client, tone_pcm(1.0))
    await client.send_json({"type": "pause"})
    error = await client.receive_until(
        lambda ev: ev["type"] == "error" and ev["code"] == "stt_auth"
    )
    assert error["detail"] == "stt_authentication_failed"
    assert fake_stt.batch_calls == []
    assert await load_utterances(doc_id) == []

    await client.send_json({"type": "ping"})
    assert await client.receive_until(lambda ev: ev["type"] == "pong") == {
        "type": "pong"
    }
    await client.disconnect()


@pytest.mark.parametrize(
    ("batch_error", "expected_code"),
    [
        (SttFailedError("http_500"), "stt_failed"),
        (SttAuthError("http_401"), "stt_auth"),
    ],
)
async def test_stream_and_batch_failure_emits_safe_error(
    batch_error: BaseException,
    expected_code: str,
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    fake_stt.stream_finish_errors = [
        SttStreamError("stream broken", fallback=True)
    ]
    fake_stt.batch_errors = [batch_error]
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)
    await start_recording(client)

    await send_audio(client, tone_pcm(1.0))
    await client.send_json({"type": "pause"})
    error = await client.receive_until(
        lambda ev: ev["type"] == "error" and ev["code"] == expected_code
    )
    assert error["detail"] in {
        "transcription_failed",
        "stt_authentication_failed",
    }
    assert len(fake_stt.batch_calls) == 1
    assert await load_utterances(doc_id) == []
    await client.send_json({"type": "ping"})
    assert await client.receive_until(lambda ev: ev["type"] == "pong") == {
        "type": "pong"
    }
    await client.disconnect()


async def test_event_forwarding_subscriber_receives_utterance_and_version_not_audio(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    fake_stt.default_stream_text = "shared utterance"
    service = make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    owner, _ = await open_ws(app, doc_id)
    subscriber, _ = await open_ws(app, doc_id)
    await start_recording(owner)

    await send_audio(owner, tone_pcm(1.0))
    await owner.send_json({"type": "pause"})
    utterance = await subscriber.receive_until(
        lambda ev: ev["type"] == "utterance" and ev["status"] == "pending"
    )
    assert utterance["text"] == "shared utterance"

    service.hub.publish(doc_id, {"type": "audio", "pcm": "never"})
    version_payload = {
        "type": "version",
        "id": 77,
        "seq": 4,
        "utterance_id": utterance["id"],
    }
    service.hub.publish(doc_id, version_payload)
    seen: list[dict[str, Any]] = []
    version = await subscriber.receive_until(
        lambda ev: ev["type"] == "version", seen=seen
    )
    assert version == version_payload
    assert all(
        event["type"] in {"utterance", "version", "document_state"}
        for event in seen
    )

    await subscriber.disconnect()
    await owner.disconnect()


async def test_document_state_broadcast_does_not_grant_foreign_owner_pcm(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    owner, _ = await open_ws(app, doc_id)
    subscriber, _ = await open_ws(app, doc_id)
    await start_recording(owner)

    seen: list[dict[str, Any]] = []
    state = await subscriber.receive_until(
        lambda event: event["type"] == "document_state",
        seen=seen,
    )
    assert state == {
        "type": "document_state",
        "recording": True,
        "paused": False,
        "active_sessions": 1,
        "paused_sessions": 0,
    }
    assert all(event["type"] != "state" for event in seen)

    await subscriber.send_bytes(b"\x00\x00" * 160)
    error = await subscriber.receive_until(lambda event: event["type"] == "error")
    assert error["code"] == "not_recording"

    second_state = await start_recording(subscriber)
    assert second_state["recording"] is True
    assert second_state["session_id"] != 1

    await subscriber.disconnect()
    await owner.disconnect()


async def test_document_state_broadcast_tracks_pause_resume_stop(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    owner, _ = await open_ws(app, doc_id)
    subscriber, _ = await open_ws(app, doc_id)
    await start_recording(owner)

    started = await subscriber.receive_until(
        lambda event: event["type"] == "document_state"
    )
    assert started == {
        "type": "document_state",
        "recording": True,
        "paused": False,
        "active_sessions": 1,
        "paused_sessions": 0,
    }

    await owner.send_json({"type": "pause"})
    await owner.receive_until(
        lambda event: event["type"] == "state" and event["paused"] is True
    )
    paused = await subscriber.receive_until(
        lambda event: event["type"] == "document_state"
    )
    assert paused == {
        "type": "document_state",
        "recording": True,
        "paused": True,
        "active_sessions": 1,
        "paused_sessions": 1,
    }

    await owner.send_json({"type": "resume"})
    await owner.receive_until(
        lambda event: event["type"] == "state"
        and event["recording"] is True
        and event["paused"] is False
    )
    resumed = await subscriber.receive_until(
        lambda event: event["type"] == "document_state"
    )
    assert resumed == {
        "type": "document_state",
        "recording": True,
        "paused": False,
        "active_sessions": 1,
        "paused_sessions": 0,
    }

    await owner.send_json({"type": "stop"})
    await owner.receive_until(
        lambda event: event["type"] == "state"
        and event["recording"] is False
    )
    stopped = await subscriber.receive_until(
        lambda event: event["type"] == "document_state"
    )
    assert stopped == {
        "type": "document_state",
        "recording": False,
        "paused": False,
        "active_sessions": 0,
        "paused_sessions": 0,
    }

    await subscriber.disconnect()
    await owner.disconnect()


async def test_owner_disconnect_broadcasts_document_state_false(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    owner, _ = await open_ws(app, doc_id)
    subscriber, _ = await open_ws(app, doc_id)
    await start_recording(owner)
    await subscriber.receive_until(
        lambda event: event["type"] == "document_state"
    )

    await owner.disconnect()
    stopped = await subscriber.receive_until(
        lambda event: event["type"] == "document_state"
    )
    assert stopped == {
        "type": "document_state",
        "recording": False,
        "paused": False,
        "active_sessions": 0,
        "paused_sessions": 0,
    }

    observer, ready = await open_ws(app, doc_id)
    assert ready["recording"] is False
    await observer.disconnect()
    await subscriber.disconnect()


async def test_close_document_broadcasts_document_state_false(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    service = make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    owner, _ = await open_ws(app, doc_id)
    await start_recording(owner)
    watcher = service.hub.subscribe(doc_id)
    try:
        await service.close_document(doc_id)
        event = await asyncio.wait_for(watcher.get(), timeout=1.0)
        while event.get("type") != "document_state":
            event = await asyncio.wait_for(watcher.get(), timeout=1.0)
        assert event == {
            "type": "document_state",
            "recording": False,
            "paused": False,
            "active_sessions": 0,
            "paused_sessions": 0,
        }
    finally:
        watcher.close()
    assert await owner.expect_close() == 4410
    await owner.finish()


async def test_slow_subscriber_isolation_remains_bounded(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    hub = Hub(max_queue_size=2)
    service = make_service(fake_stt, hub=hub)
    app = create_app()
    doc_id = await create_document()
    slow, _ = await open_ws(app, doc_id)
    fast, _ = await open_ws(app, doc_id)

    gate = asyncio.Event()
    slow.send_gate = gate
    service.hub.publish(
        doc_id, {"type": "version", "id": 0, "seq": 0, "utterance_id": None}
    )
    for _ in range(5):
        await asyncio.sleep(0)
    for index in range(1, 12):
        service.hub.publish(
            doc_id,
            {"type": "version", "id": index, "seq": index, "utterance_id": None},
        )
        await asyncio.sleep(0)

    subscriptions = [
        connection.subscription for connection in service._connections[doc_id]
    ]
    assert all(sub.size <= hub.max_queue_size for sub in subscriptions)
    assert any(sub.dropped > 0 for sub in subscriptions)

    latest = await fast.receive_until(
        lambda ev: ev["type"] == "version" and ev["id"] == 11
    )
    assert latest["id"] == 11

    gate.set()
    await slow.receive_until(lambda ev: ev["type"] == "version")
    await fast.disconnect()
    await slow.disconnect()


async def test_document_delete_closes_socket_4410_and_contains_finalization(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    gate = asyncio.Event()
    fake_stt.default_stream_text = "will be deleted"
    fake_stt.stream_gates = [gate]
    service = make_service(fake_stt)
    app = create_app()
    user_id = await seed_auth_user(db.get_sessionmaker())
    doc_id = await create_document(owner_id=user_id)
    client, _ = await open_ws(app, doc_id)
    await start_recording(client)
    await send_audio(client, tone_pcm(1.0) + silence_pcm(0.8))
    await asyncio.wait_for(fake_stt.finish_started_event.wait(), timeout=2.0)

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
    assert await client.expect_close() == 4410
    await client.finish()
    await asyncio.sleep(0.02)
    assert doc_id not in service._sessions
    assert await load_utterances(doc_id) == []
    assert wake_spy == []


async def test_malformed_unknown_and_oversized_control_frames(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)

    await client.send_text("{")
    first = await client.receive_json()
    assert first == {
        "type": "error",
        "code": "bad_message",
        "detail": "invalid_json",
    }

    await client.send_json({"type": "mystery"})
    second = await client.receive_until(lambda ev: ev["type"] == "error")
    assert second["code"] == "bad_message"

    await client.send_text("[]")
    third = await client.receive_until(lambda ev: ev["type"] == "error")
    assert third["code"] == "bad_message"

    await client.send_json({"type": "ping"})
    assert await client.receive_until(lambda ev: ev["type"] == "pong") == {
        "type": "pong"
    }

    await client.send_text("x" * 4097)
    assert await client.expect_close() == 1009
    await client.finish()


async def test_wall_clock_no_audio_backstop_flushes_with_injected_time(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    await set_vad_pause(1.0)
    clock = FakeClock()
    fake_stt.default_stream_text = "backstop text"
    make_service(
        fake_stt,
        monotonic_clock=clock.monotonic,
        sleep=clock.sleep,
    )
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)
    await start_recording(client)

    await send_audio(client, tone_pcm(1.0))
    pending = await client.receive_until(
        lambda ev: ev["type"] == "utterance" and ev["status"] == "pending",
        timeout=3.0,
    )
    assert pending["text"] == "backstop text"
    rows = await wait_for_utterances(doc_id, status="pending")
    assert rows[0]["text"] == "backstop text"
    assert wake_spy == [doc_id]
    await client.disconnect()


async def test_utterance_character_cap_flushes_and_preserves_later_speech(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    first = "a" * 10_000
    second = "b" * 10_000
    fake_stt.stream_transcripts = [first, second]
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)
    await start_recording(client)

    pcm = tone_pcm(1.0) + silence_pcm(0.8) + tone_pcm(1.0)
    await send_audio(client, pcm)
    await client.send_json({"type": "pause"})
    await client.receive_until(
        lambda ev: ev["type"] == "state" and ev["paused"] is True
    )
    await wait_for_utterances(doc_id, status="pending", count=2, timeout=3.0)
    rows = await load_utterances(doc_id)
    assert all(len(row["text"]) <= scribing.MAX_UTTERANCE_CHARS for row in rows)
    assert rows[0]["status"] == "pending"
    assert len(rows[0]["text"]) == scribing.MAX_UTTERANCE_CHARS
    assert rows[1]["text"] == "b"
    assert wake_spy.count(doc_id) >= 1
    await client.disconnect()


def test_origin_helper_matches_host_port_and_vite_rules() -> None:
    assert scribing.origin_allowed(None, "127.0.0.1:8765") is True
    assert scribing.origin_allowed("https://scribe.test:9443", "scribe.test:9443") is True
    assert scribing.origin_allowed("http://scribe.test:9443", "scribe.test:9443") is True
    assert scribing.origin_allowed("https://scribe.test", "scribe.test:443") is True
    assert scribing.origin_allowed("http://127.0.0.1:5173", "scribe.test:9443") is True
    assert scribing.origin_allowed("https://localhost:5173", "scribe.test:9443") is True
    assert scribing.origin_allowed("http://[::1]:5173", "scribe.test:9443") is True
    assert scribing.origin_allowed("http://evil.com", "scribe.test:9443") is False
    assert scribing.origin_allowed("https://scribe.test:9444", "scribe.test:9443") is False


async def test_file_upload_emits_upload_complete_with_pending_utterance_ids(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    fake_stt.default_stream_text = "uploaded file text"
    clock = FakeClock()
    make_service(fake_stt, monotonic_clock=clock.monotonic)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)
    pcm = tone_pcm(1.0) + silence_pcm(5.0)

    await client.send_json(
        {
            "type": "start",
            "encoding": "pcm_s16le",
            "sample_rate": 16000,
            "source": "file",
            "expected_bytes": len(pcm),
        }
    )
    state = await client.receive_until(lambda ev: ev["type"] == "state")
    assert state == {
        "type": "state",
        "recording": True,
        "paused": False,
        "session_id": 1,
    }

    await send_audio_timed(client, pcm, clock)
    await client.send_json({"type": "stop"})
    seen: list[dict[str, Any]] = []
    complete = await client.receive_until(
        lambda ev: ev["type"] == "upload_complete",
        timeout=3.0,
        seen=seen,
    )
    assert any(
        event["type"] == "state" and event["recording"] is False for event in seen
    )
    assert complete["utterance_ids"]
    assert complete["session_id"] == 1

    rows = await wait_for_utterances(doc_id, status="pending", timeout=3.0)
    assert [row["id"] for row in rows] == complete["utterance_ids"]
    assert rows[0]["text"] == "uploaded file text"
    assert rows[0]["status"] == "pending"
    assert wake_spy == [doc_id]
    await client.disconnect()


async def test_file_upload_rejects_invalid_expected_bytes(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)

    await client.send_json(
        {
            "type": "start",
            "encoding": "pcm_s16le",
            "sample_rate": 16000,
            "source": "file",
            "expected_bytes": scribing.MAX_UPLOAD_AUDIO_BYTES + 2,
        }
    )
    error = await client.receive_until(lambda ev: ev["type"] == "error")
    assert error["code"] == "upload_too_large"

    await client.send_json(
        {
            "type": "start",
            "encoding": "pcm_s16le",
            "sample_rate": 16000,
            "expected_bytes": 3200,
        }
    )
    error = await client.receive_until(lambda ev: ev["type"] == "error")
    assert error["code"] == "invalid_start"
    await client.disconnect()
    assert await load_utterances(doc_id) == []


async def test_file_upload_closes_when_expected_size_is_exceeded(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)

    await client.send_json(
        {
            "type": "start",
            "encoding": "pcm_s16le",
            "sample_rate": 16000,
            "source": "file",
            "expected_bytes": 3200,
        }
    )
    await client.receive_until(
        lambda ev: ev["type"] == "state" and ev["recording"] is True
    )
    await client.send_bytes(b"\x00\x00" * 1601)
    seen: list[dict[str, Any]] = []
    close_code = await client.expect_close(seen=seen)
    assert close_code == 1008
    assert any(event.get("code") == "invalid_audio" for event in seen)
    await client.finish()


class _RaisingSessionmaker:
    """Session factory whose every use raises, simulating an auth DB outage."""

    def __call__(self) -> Any:
        raise RuntimeError("db unavailable")


async def test_bad_origin_precedence_closes_4403_without_cookie_or_document(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    make_service(fake_stt)
    app = create_app()
    client = WSClient(
        app,
        "/api/documents/999999/ws",
        headers={"origin": "http://evil.com"},
        cookie=None,
    )
    assert await client.expect_close() == 4403
    await client.finish()


async def test_missing_unknown_expired_and_revoked_cookies_close_4401(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    make_service(fake_stt)
    app = create_app()
    doc_id = await create_document()
    sessionmaker = db.get_sessionmaker()
    expired_user = await seed_auth_user(
        sessionmaker,
        username="expired-ws-user",
        token="expired-ws-token",
        ttl=timedelta(seconds=-1),
    )
    revoked_user = await seed_auth_user(
        sessionmaker,
        username="revoked-ws-user",
        token="revoked-ws-token",
    )
    async with sessionmaker() as session:
        assert await revoke_session(session, "revoked-ws-token")
    _ = expired_user, revoked_user

    missing = WSClient(app, f"/api/documents/{doc_id}/ws", cookie=None)
    assert await missing.expect_close() == 4401
    await missing.finish()

    unknown = WSClient(app, f"/api/documents/{doc_id}/ws", cookie="no-such-token")
    assert await unknown.expect_close() == 4401
    await unknown.finish()

    expired = WSClient(app, f"/api/documents/{doc_id}/ws", cookie="expired-ws-token")
    assert await expired.expect_close() == 4401
    await expired.finish()

    revoked = WSClient(app, f"/api/documents/{doc_id}/ws", cookie="revoked-ws-token")
    assert await revoked.expect_close() == 4401
    await revoked.finish()


async def test_foreign_null_and_missing_documents_close_identically_4404(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    make_service(fake_stt)
    app = create_app()
    await ensure_ws_auth_user()
    other = await seed_auth_user(
        db.get_sessionmaker(),
        username=TEST_USER_USERNAME,
        token=TEST_USER_SESSION_TOKEN,
    )
    foreign_doc = await create_document(owner_id=other)
    null_doc = await create_document(owner_id=None)

    codes: list[int] = []
    for doc_id in (foreign_doc, null_doc, 999999):
        client = WSClient(app, f"/api/documents/{doc_id}/ws")
        codes.append(await client.expect_close())
        await client.finish()
    assert codes == [4404, 4404, 4404]


async def test_session_revoked_after_accept_closes_4401(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    make_service(fake_stt, session_revalidation_interval=0.05)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)
    async with db.get_sessionmaker()() as session:
        assert await revoke_session(session, TEST_SESSION_TOKEN)
    assert await client.expect_close(timeout=3.0) == 4401
    await client.finish()


async def test_session_expiry_after_accept_closes_4401(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    make_service(fake_stt, session_revalidation_interval=0.05)
    app = create_app()
    expiring_user = await seed_auth_user(
        db.get_sessionmaker(),
        username="expiring-ws-user",
        token="expiring-ws-token",
        ttl=timedelta(milliseconds=400),
    )
    doc_id = await create_document(owner_id=expiring_user)
    client = WSClient(app, f"/api/documents/{doc_id}/ws", cookie="expiring-ws-token")
    assert (await client.connect())["type"] == "accept"
    assert (await client.receive_json())["type"] == "ready"
    assert await client.expect_close(timeout=3.0) == 4401
    await client.finish()


async def test_revalidation_db_error_closes_1011_without_logging_token(
    fake_stt: FakeSttServer,
    make_service: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    service = make_service(fake_stt, session_revalidation_interval=0.05)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)
    service._sessionmaker = _RaisingSessionmaker()
    assert await client.expect_close(timeout=3.0) == 1011
    await client.finish()
    assert TEST_SESSION_TOKEN not in caplog.text


async def test_two_users_keep_independent_sockets_without_cross_events(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    fake_stt.default_stream_text = "private text"
    make_service(fake_stt)
    app = create_app()
    user_a = await ensure_ws_auth_user()
    user_b = await seed_auth_user(
        db.get_sessionmaker(),
        username=TEST_USER_USERNAME,
        token=TEST_USER_SESSION_TOKEN,
    )
    doc_a = await create_document(owner_id=user_a)
    doc_b = await create_document(owner_id=user_b)
    client_a, _ = await open_ws(app, doc_a)
    client_b, _ = await open_ws(app, doc_b, cookie=TEST_USER_SESSION_TOKEN)
    await start_recording(client_a)
    await send_audio(client_a, tone_pcm(1.0))
    await client_a.send_json({"type": "pause"})
    await client_a.receive_until(
        lambda ev: ev["type"] == "utterance" and ev["status"] == "pending"
    )
    with pytest.raises(AssertionError):
        await client_b.receive_until(lambda ev: True, timeout=0.3)
    await client_a.disconnect()
    await client_b.disconnect()


async def seed_accepted_share(
    *,
    doc_id: int,
    owner_id: int,
    recipient_username: str,
    permission: str,
) -> int:
    """Invite + accept a share via committed service operations; return id."""
    async with db.get_sessionmaker()() as session:
        share = await sharing_service.invite(
            session,
            document_id=doc_id,
            owner_id=owner_id,
            recipient_username=recipient_username,
            permission=permission,
        )
        share_id = int(share.id)
        recipient_id = int(share.recipient_user_id)
        await sharing_service.accept_share(
            session, share_id=share_id, recipient_id=recipient_id
        )
    return share_id


async def test_viewer_receives_forwarded_events_and_start_is_rejected(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    fake_stt.default_stream_text = "viewer sees this"
    service = make_service(fake_stt)
    app = create_app()
    owner_id = await ensure_ws_auth_user()
    await seed_auth_user(
        db.get_sessionmaker(),
        username="ws-viewer",
        token="ws-viewer-token",
    )
    doc_id = await create_document(owner_id=owner_id)
    await seed_accepted_share(
        doc_id=doc_id,
        owner_id=owner_id,
        recipient_username="ws-viewer",
        permission="view",
    )

    owner, _ = await open_ws(app, doc_id)
    viewer, _ = await open_ws(app, doc_id, cookie="ws-viewer-token")
    await start_recording(owner)

    state = await viewer.receive_until(lambda ev: ev["type"] == "document_state")
    assert state["recording"] is True

    await send_audio(owner, tone_pcm(1.0))
    await owner.send_json({"type": "pause"})
    utterance = await viewer.receive_until(
        lambda ev: ev["type"] == "utterance" and ev["status"] == "pending",
        timeout=3.0,
    )
    assert utterance["text"] == "viewer sees this"

    factory_calls_before = len(fake_stt.factory_calls)
    session_ids_before = set(service._sessions.get(doc_id, {}))
    await viewer.send_json({"type": "start", "encoding": "bogus", "sample_rate": 1})
    error = await viewer.receive_until(lambda ev: ev["type"] == "error")
    assert error == {
        "type": "error",
        "code": "edit_access_required",
        "detail": "edit_access_required",
    }
    await viewer.send_json(
        {"type": "start", "encoding": "pcm_s16le", "sample_rate": 16000}
    )
    error = await viewer.receive_until(lambda ev: ev["type"] == "error")
    assert error == {
        "type": "error",
        "code": "edit_access_required",
        "detail": "edit_access_required",
    }
    await viewer.send_json(
        {
            "type": "start",
            "encoding": "pcm_s16le",
            "sample_rate": 16000,
            "source": "file",
            "expected_bytes": 3200,
        }
    )
    error = await viewer.receive_until(lambda ev: ev["type"] == "error")
    assert error == {
        "type": "error",
        "code": "edit_access_required",
        "detail": "edit_access_required",
    }
    assert len(fake_stt.factory_calls) == factory_calls_before
    assert set(service._sessions.get(doc_id, {})) == session_ids_before
    await viewer.send_json({"type": "ping"})
    assert await viewer.receive_until(lambda ev: ev["type"] == "pong") == {
        "type": "pong"
    }
    await viewer.disconnect()
    await owner.disconnect()


async def test_viewer_binary_audio_is_rejected_before_audio_side_effects(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    make_service(fake_stt)
    app = create_app()
    owner_id = await ensure_ws_auth_user()
    await seed_auth_user(
        db.get_sessionmaker(),
        username="ws-viewer",
        token="ws-viewer-token",
    )
    doc_id = await create_document(owner_id=owner_id)
    await seed_accepted_share(
        doc_id=doc_id,
        owner_id=owner_id,
        recipient_username="ws-viewer",
        permission="view",
    )

    owner, _ = await open_ws(app, doc_id)
    await start_recording(owner)
    viewer, _ = await open_ws(app, doc_id, cookie="ws-viewer-token")

    await viewer.send_bytes(b"\x00\x00" * 160)
    error = await viewer.receive_until(lambda ev: ev["type"] == "error")
    assert error == {
        "type": "error",
        "code": "edit_access_required",
        "detail": "edit_access_required",
    }
    assert fake_stt.streams == []
    assert await load_utterances(doc_id) == []
    await viewer.send_json({"type": "ping"})
    assert await viewer.receive_until(lambda ev: ev["type"] == "pong") == {
        "type": "pong"
    }
    await viewer.disconnect()
    await owner.disconnect()


async def test_editor_connects_and_records_successfully(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    fake_stt.default_stream_text = "editor speech"
    make_service(fake_stt)
    app = create_app()
    owner_id = await ensure_ws_auth_user()
    await seed_auth_user(
        db.get_sessionmaker(),
        username="ws-editor",
        token="ws-editor-token",
    )
    doc_id = await create_document(owner_id=owner_id)
    await seed_accepted_share(
        doc_id=doc_id,
        owner_id=owner_id,
        recipient_username="ws-editor",
        permission="edit",
    )

    editor, _ = await open_ws(app, doc_id, cookie="ws-editor-token")
    state = await start_recording(editor)
    assert state["recording"] is True
    await send_audio(editor, tone_pcm(1.0))
    await editor.send_json({"type": "pause"})
    utterance = await editor.receive_until(
        lambda ev: ev["type"] == "utterance" and ev["status"] == "pending",
        timeout=3.0,
    )
    assert utterance["text"] == "editor speech"
    rows = await wait_for_utterances(doc_id, status="pending")
    assert len(rows) == 1
    await editor.disconnect()


async def test_owner_permission_downgrade_publishes_sharing_access_document_changed(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    """An idle open editor receives sharing_access without waiting for
    the revalidation interval; the REST commit publishes it immediately."""
    make_service(fake_stt)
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

    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport, base_url="http://127.0.0.1"
    ) as http:
        response = await http.patch(
            f"/api/documents/{doc_id}/shares/{share_id}",
            headers={
                "X-Scribe": "1",
                "Content-Type": "application/json",
                "Cookie": f"{AUTH_COOKIE_NAME}={TEST_SESSION_TOKEN}",
            },
            json={"permission": "view"},
        )
    assert response.status_code == 200, response.text

    event = await editor.receive_until(
        lambda ev: ev["type"] == "document_changed", timeout=3.0
    )
    assert event == {
        "type": "document_changed",
        "document_id": doc_id,
        "reason": "sharing_access",
    }
    await editor.disconnect()


async def test_revoked_share_gets_invalidation_then_closes_4404_within_bound(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    """REST revoke both invalidates the open client and preserves the bounded close."""
    make_service(fake_stt, session_revalidation_interval=0.05)
    app = create_app()
    owner_id = await ensure_ws_auth_user()
    await seed_auth_user(
        db.get_sessionmaker(),
        username="ws-viewer",
        token="ws-viewer-token",
    )
    doc_id = await create_document(owner_id=owner_id)
    share_id = await seed_accepted_share(
        doc_id=doc_id,
        owner_id=owner_id,
        recipient_username="ws-viewer",
        permission="view",
    )
    viewer, _ = await open_ws(app, doc_id, cookie="ws-viewer-token")

    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport, base_url="http://127.0.0.1"
    ) as http:
        response = await http.delete(
            f"/api/documents/{doc_id}/shares/{share_id}",
            headers={
                "X-Scribe": "1",
                "Cookie": f"{AUTH_COOKIE_NAME}={TEST_SESSION_TOKEN}",
            },
        )
    assert response.status_code == 204, response.text

    seen: list[dict[str, Any]] = []
    assert await viewer.expect_close(timeout=3.0, seen=seen) == 4404
    invalidations = [
        event for event in seen if event["type"] == "document_changed"
    ]
    assert invalidations == [
        {
            "type": "document_changed",
            "document_id": doc_id,
            "reason": "sharing_access",
        }
    ]
    await viewer.finish()


async def test_downgrade_edit_to_view_finalizes_recording_and_keeps_socket(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    fake_stt.default_stream_text = "downgraded speech"
    service = make_service(fake_stt, session_revalidation_interval=0.05)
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
    state = await start_recording(editor)
    await send_audio(editor, tone_pcm(1.0))

    async with db.get_sessionmaker()() as session:
        await sharing_service.update_share_permission(
            session, share_id=share_id, owner_id=owner_id, permission="view"
        )

    stopped = await editor.receive_until(
        lambda ev: ev["type"] == "state" and ev["recording"] is False,
        timeout=3.0,
    )
    assert stopped["session_id"] == state["session_id"]
    await wait_until(lambda: doc_id not in service._sessions, timeout=3.0)
    rows = await wait_for_utterances(doc_id, status="pending", timeout=3.0)
    assert len(rows) == 1

    await editor.send_json(
        {"type": "start", "encoding": "pcm_s16le", "sample_rate": 16000}
    )
    error = await editor.receive_until(lambda ev: ev["type"] == "error")
    assert error["code"] == "edit_access_required"
    await editor.send_bytes(b"\x00\x00" * 160)
    error = await editor.receive_until(lambda ev: ev["type"] == "error")
    assert error["code"] == "edit_access_required"
    # Residual post-downgrade control frames are gated centrally too.
    for control_type in ("pause", "resume", "stop"):
        await editor.send_json({"type": control_type})
        error = await editor.receive_until(lambda ev: ev["type"] == "error")
        assert error == {
            "type": "error",
            "code": "edit_access_required",
            "detail": "edit_access_required",
        }
    await editor.send_json({"type": "ping"})
    assert await editor.receive_until(lambda ev: ev["type"] == "pong") == {
        "type": "pong"
    }
    await editor.disconnect()


async def test_post_downgrade_residual_session_control_frames_are_inert(
    fake_stt: FakeSttServer,
    make_service: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failure-inject finalization as a no-op: even with a residual paused
    session, post-downgrade control frames are rejected before mutation."""
    service = make_service(fake_stt, session_revalidation_interval=0.05)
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
    state = await start_recording(editor)
    session_id = int(state["session_id"])
    await editor.send_json({"type": "pause"})
    paused = await editor.receive_until(
        lambda ev: ev["type"] == "state" and ev["paused"] is True
    )
    assert paused["session_id"] == session_id

    async def skip_finalize(_connection: Any) -> None:
        return None

    monkeypatch.setattr(
        service, "finalize_connection_recording", skip_finalize
    )
    connection = next(iter(service._connections[doc_id]))
    async with db.get_sessionmaker()() as session:
        await sharing_service.update_share_permission(
            session, share_id=share_id, owner_id=owner_id, permission="view"
        )
    await wait_until(lambda: not connection.can_edit, timeout=3.0)

    sessions = service._sessions[doc_id]
    assert sessions[session_id].active is True
    assert sessions[session_id].paused is True
    for control_type in ("resume", "pause", "stop"):
        await editor.send_json({"type": control_type, "session_id": session_id})
        error = await editor.receive_until(lambda ev: ev["type"] == "error")
        assert error == {
            "type": "error",
            "code": "edit_access_required",
            "detail": "edit_access_required",
        }
        assert sessions[session_id].active is True
        assert sessions[session_id].paused is True
    await editor.disconnect()


async def test_upgrade_view_to_edit_allows_recording_without_reconnect(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    fake_stt.default_stream_text = "upgraded speech"
    service = make_service(fake_stt, session_revalidation_interval=0.05)
    app = create_app()
    owner_id = await ensure_ws_auth_user()
    await seed_auth_user(
        db.get_sessionmaker(),
        username="ws-viewer",
        token="ws-viewer-token",
    )
    doc_id = await create_document(owner_id=owner_id)
    share_id = await seed_accepted_share(
        doc_id=doc_id,
        owner_id=owner_id,
        recipient_username="ws-viewer",
        permission="view",
    )

    viewer, _ = await open_ws(app, doc_id, cookie="ws-viewer-token")
    connection = next(iter(service._connections[doc_id]))
    assert connection.can_edit is False

    async with db.get_sessionmaker()() as session:
        await sharing_service.update_share_permission(
            session, share_id=share_id, owner_id=owner_id, permission="edit"
        )
    await wait_until(lambda: connection.can_edit, timeout=3.0)

    state = await start_recording(viewer)
    assert state["recording"] is True
    await send_audio(viewer, tone_pcm(1.0))
    await viewer.send_json({"type": "pause"})
    utterance = await viewer.receive_until(
        lambda ev: ev["type"] == "utterance" and ev["status"] == "pending",
        timeout=3.0,
    )
    assert utterance["text"] == "upgraded speech"
    await viewer.disconnect()


async def test_viewer_cannot_control_other_connection_session_by_id(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    service = make_service(fake_stt)
    app = create_app()
    owner_id = await ensure_ws_auth_user()
    await seed_auth_user(
        db.get_sessionmaker(),
        username="ws-viewer",
        token="ws-viewer-token",
    )
    doc_id = await create_document(owner_id=owner_id)
    await seed_accepted_share(
        doc_id=doc_id,
        owner_id=owner_id,
        recipient_username="ws-viewer",
        permission="view",
    )

    owner, _ = await open_ws(app, doc_id)
    state = await start_recording(owner)
    session_id = state["session_id"]
    viewer, _ = await open_ws(app, doc_id, cookie="ws-viewer-token")

    # The central edit gate rejects viewer control frames before session
    # resolution, so the owner's session is never touched.
    for control_type in ("pause", "resume", "stop"):
        await viewer.send_json({"type": control_type, "session_id": session_id})
        error = await viewer.receive_until(lambda ev: ev["type"] == "error")
        assert error == {
            "type": "error",
            "code": "edit_access_required",
            "detail": "edit_access_required",
        }
    sessions = service._sessions[doc_id]
    assert sessions[session_id].active is True
    assert sessions[session_id].paused is False
    # Unknown/malformed frames and ping keep their existing behavior.
    await viewer.send_json({"type": "mystery"})
    error = await viewer.receive_until(lambda ev: ev["type"] == "error")
    assert error == {
        "type": "error",
        "code": "bad_message",
        "detail": "unknown_type",
    }
    await viewer.send_text("{")
    error = await viewer.receive_until(lambda ev: ev["type"] == "error")
    assert error == {
        "type": "error",
        "code": "bad_message",
        "detail": "invalid_json",
    }
    await viewer.send_json({"type": "ping"})
    assert await viewer.receive_until(lambda ev: ev["type"] == "pong") == {
        "type": "pong"
    }
    await viewer.disconnect()
    await owner.disconnect()


async def test_owner_and_editor_record_independently(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    fake_stt.default_stream_text = "shared speech"
    make_service(fake_stt)
    app = create_app()
    owner_id = await ensure_ws_auth_user()
    await seed_auth_user(
        db.get_sessionmaker(),
        username="ws-editor",
        token="ws-editor-token",
    )
    doc_id = await create_document(owner_id=owner_id)
    await seed_accepted_share(
        doc_id=doc_id,
        owner_id=owner_id,
        recipient_username="ws-editor",
        permission="edit",
    )

    owner, _ = await open_ws(app, doc_id)
    editor, _ = await open_ws(app, doc_id, cookie="ws-editor-token")
    owner_state = await start_recording(owner)
    editor_state = await start_recording(editor)
    assert owner_state["session_id"] != editor_state["session_id"]

    await send_audio(owner, tone_pcm(1.0))
    await send_audio(editor, tone_pcm(1.0))
    await owner.send_json({"type": "pause"})
    await editor.send_json({"type": "pause"})
    rows = await wait_for_utterances(
        doc_id, status="pending", count=2, timeout=3.0
    )
    assert len({row["seq"] for row in rows}) == 2

    await editor.send_json(
        {"type": "stop", "session_id": owner_state["session_id"]}
    )
    error = await editor.receive_until(lambda ev: ev["type"] == "error")
    assert error["code"] == "not_recording"
    await owner.disconnect()
    await editor.disconnect()


async def test_revalidation_task_does_not_survive_disconnect(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    make_service(fake_stt, session_revalidation_interval=0.05)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)
    await client.disconnect()
    await client.finish()
    await asyncio.sleep(0.05)
    remaining = [
        task
        for task in asyncio.all_tasks()
        if task.get_name().startswith("scribe-ws-revalidate-")
    ]
    assert remaining == []


async def test_revalidation_does_not_update_last_seen_at(
    fake_stt: FakeSttServer,
    make_service: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Periodic websocket revalidation does not update last_seen_at.

    This test is sensitive: it sets last_seen_at to just older than the touch
    interval, so if revalidation incorrectly used touching validate_session,
    it would update last_seen_at. It also proves revalidation ran by spying
    on validate_session_no_touch calls.
    """
    from scribe.api import scribe_ws
    from scribe.models import AuthSession
    from scribe.services.auth import SESSION_TOUCH_INTERVAL, token_digest

    # Spy on validate_session_no_touch to count calls.
    call_count = 0
    original_no_touch = scribe_ws.validate_session_no_touch

    async def counting_no_touch(*args: Any, **kwargs: Any) -> Any:
        nonlocal call_count
        call_count += 1
        return await original_no_touch(*args, **kwargs)

    monkeypatch.setattr(scribe_ws, "validate_session_no_touch", counting_no_touch)

    make_service(fake_stt, session_revalidation_interval=0.05)
    app = create_app()
    doc_id = await create_document()
    client, _ = await open_ws(app, doc_id)

    # Set last_seen_at to just older than touch interval (61s ago).
    # This makes the test sensitive: if revalidation used touching validate_session,
    # it would update last_seen_at because the elapsed time exceeds the touch interval.
    artificial_old = utcnow() - SESSION_TOUCH_INTERVAL - timedelta(seconds=1)
    async with db.get_sessionmaker()() as session:
        result = await session.execute(
            select(AuthSession).where(
                AuthSession.token_digest == token_digest(TEST_SESSION_TOKEN)
            )
        )
        auth_session = result.scalar_one()
        auth_session.last_seen_at = artificial_old
        await session.commit()

    # Record spy count, then wait for at least two more revalidation calls.
    initial_count = call_count
    deadline = asyncio.get_running_loop().time() + 2.0
    while call_count < initial_count + 2 and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.02)

    # Verify at least two revalidations occurred.
    assert call_count >= initial_count + 2, (
        f"Only {call_count - initial_count} revalidations occurred"
    )

    # Verify last_seen_at remains exactly the artificially old value.
    # Normalize timezone for comparison (SQLite returns naive datetimes).
    from scribe.services.auth import _ensure_utc
    async with db.get_sessionmaker()() as session:
        result = await session.execute(
            select(AuthSession).where(
                AuthSession.token_digest == token_digest(TEST_SESSION_TOKEN)
            )
        )
        auth_session = result.scalar_one()
        assert _ensure_utc(auth_session.last_seen_at) == artificial_old

    await client.disconnect()
    await client.finish()


async def test_stt_quota_exact_frame_boundary_rejects_next_frame_and_finalizes(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    """Exact-fitting silence is counted; the next even frame is rejected whole."""
    fake_stt.default_stream_text = "quota finalizes prior speech"
    clock = FakeClock()
    limiter = CostLimiter(clock=clock.monotonic)
    make_service(fake_stt, monotonic_clock=clock.monotonic, cost_limiter=limiter)
    app = create_app()
    owner_id = await ensure_ws_auth_user()
    doc_id = await create_document(owner_id=owner_id)
    client, _ = await open_ws(app, doc_id)
    await start_recording(client)

    tone = tone_pcm(0.2)
    silence = silence_pcm(0.2)
    await client.send_bytes(tone)
    await wait_until(lambda: bool(fake_stt.streams), timeout=2.0)
    stream = fake_stt.streams[0]
    await wait_until(lambda: len(stream.pcm) == len(tone), timeout=2.0)

    prefill = STT_QUOTA_BYTES_PER_USER_PER_DAY - len(tone) - len(silence)
    assert limiter.try_admit_stt_bytes(owner_id, prefill)
    await client.send_bytes(silence)
    await wait_until(
        lambda: len(stream.pcm) == len(tone) + len(silence), timeout=2.0
    )
    pcm_before_reject = bytes(stream.pcm)

    await client.send_bytes(tone_pcm(0.2))
    seen: list[dict[str, Any]] = []
    close_code = await client.expect_close(seen=seen)
    assert close_code == 1008
    assert {
        "type": "error",
        "code": "stt_quota_exceeded",
        "detail": "stt_quota_exceeded",
    } in seen
    assert len(fake_stt.streams) == 1
    assert bytes(stream.pcm) == pcm_before_reject

    await client.finish()
    rows = await wait_for_utterances(doc_id, status="pending", timeout=3.0)
    assert len(rows) == 1
    assert rows[0]["text"] == "quota finalizes prior speech"
    assert wake_spy == [doc_id]


async def test_stt_quota_file_upload_rejection_leaves_accounting_unchanged(
    fake_stt: FakeSttServer,
    make_service: Any,
) -> None:
    """Exact-fitting file-upload silence counts; rejection has no accounting."""
    clock = FakeClock()
    limiter = CostLimiter(clock=clock.monotonic)
    service = make_service(
        fake_stt, monotonic_clock=clock.monotonic, cost_limiter=limiter
    )
    app = create_app()
    owner_id = await ensure_ws_auth_user()
    doc_id = await create_document(owner_id=owner_id)
    client, _ = await open_ws(app, doc_id)
    await client.send_json(
        {
            "type": "start",
            "encoding": "pcm_s16le",
            "sample_rate": 16000,
            "source": "file",
            "expected_bytes": 100,
        }
    )
    state = await client.receive_until(lambda ev: ev["type"] == "state")
    assert state["recording"] is True
    connection = next(iter(service._connections[doc_id]))
    session = service._session_for_connection(connection)
    assert session is not None

    accepted = b"\x00\x00" * 50
    prefill = STT_QUOTA_BYTES_PER_USER_PER_DAY - len(accepted)
    assert limiter.try_admit_stt_bytes(owner_id, prefill)
    result = await service.handle_binary(connection, accepted)
    assert result is None
    assert session.upload_received_bytes == len(accepted)
    assert session.rate_bytes == len(accepted)
    last_audio_at = session.last_audio_at

    result = await service.handle_binary(connection, b"\x00\x00")
    assert result == 1008
    assert session.upload_received_bytes == len(accepted)
    assert session.rate_bytes == len(accepted)
    assert session.last_audio_at == last_audio_at
    assert fake_stt.streams == []
    error = await client.receive_until(lambda ev: ev["type"] == "error")
    assert error == {
        "type": "error",
        "code": "stt_quota_exceeded",
        "detail": "stt_quota_exceeded",
    }

    await client.disconnect()


async def test_speech_flush_llm_quota_exhaustion_marks_failed_without_wake(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    """A shared editor's exhausted LLM window fails the speech row terminally."""
    fake_stt.default_stream_text = "quota exhausted speech"
    clock = FakeClock()
    limiter = CostLimiter(clock=clock.monotonic)
    service = make_service(
        fake_stt, monotonic_clock=clock.monotonic, cost_limiter=limiter
    )
    app = create_app()
    owner_id = await ensure_ws_auth_user()
    editor_id = await seed_auth_user(
        db.get_sessionmaker(),
        username=TEST_USER_USERNAME,
        token=TEST_USER_SESSION_TOKEN,
    )
    doc_id = await create_document(owner_id=owner_id)
    await seed_accepted_share(
        doc_id=doc_id,
        owner_id=owner_id,
        recipient_username=TEST_USER_USERNAME,
        permission="edit",
    )
    limiter.admit_llm(editor_id, LLM_QUOTA_UNITS_PER_USER_PER_HOUR)

    editor, _ = await open_ws(app, doc_id, cookie=TEST_USER_SESSION_TOKEN)
    await start_recording(editor)
    await send_audio_timed(
        editor, tone_pcm(1.0) + silence_pcm(5.0), clock
    )
    event = await editor.receive_until(
        lambda ev: ev["type"] == "utterance" and ev["status"] == "failed",
        timeout=3.0,
    )
    assert event["kind"] == "speech"
    assert event["error_code"] == "quota_exceeded"
    assert event["error_detail"] is None
    assert event["ended_at"] is not None

    rows = await wait_for_utterances(doc_id, status="failed", timeout=2.0)
    assert len(rows) == 1
    assert rows[0]["kind"] == "speech"
    async with db.get_sessionmaker()() as db_session:
        row = await db_session.get(Utterance, event["id"])
    assert row is not None
    assert row.error_code == "quota_exceeded"
    assert row.error_detail is None
    assert wake_spy == []
    assert service._auto_proofread_tasks == {}
    assert len(await load_utterances(doc_id)) == 1
    assert not limiter.try_admit_llm(editor_id)
    assert limiter.try_admit_llm(owner_id)

    await editor.disconnect()


async def test_speech_flush_llm_quota_available_pending_and_wakes(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    """The final available LLM unit preserves normal pending flush behavior."""
    fake_stt.default_stream_text = "quota available speech"
    clock = FakeClock()
    limiter = CostLimiter(clock=clock.monotonic)
    make_service(fake_stt, monotonic_clock=clock.monotonic, cost_limiter=limiter)
    app = create_app()
    owner_id = await ensure_ws_auth_user()
    doc_id = await create_document(owner_id=owner_id)
    limiter.admit_llm(owner_id, LLM_QUOTA_UNITS_PER_USER_PER_HOUR - 1)

    client, _ = await open_ws(app, doc_id)
    await start_recording(client)
    await send_audio_timed(
        client, tone_pcm(1.0) + silence_pcm(5.0), clock
    )
    event = await client.receive_until(
        lambda ev: ev["type"] == "utterance" and ev["status"] == "pending",
        timeout=3.0,
    )
    assert event["text"] == "quota available speech"
    rows = await wait_for_utterances(doc_id, status="pending", timeout=2.0)
    assert len(rows) == 1
    assert wake_spy == [doc_id]
    assert not limiter.try_admit_llm(owner_id)

    await client.disconnect()
