"""Stage 019 automatic proofread pause trigger (matrix T)."""

from __future__ import annotations

import asyncio
import json
import logging
import math
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import (
    AUTH_COOKIE_NAME,
    TEST_ADMIN_USERNAME,
    TEST_SESSION_TOKEN,
    seed_auth_user,
    seeded_user_id,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from scribe import db
from scribe.app import create_app
from scribe.db import Base, utcnow
from scribe.llm.proofread import PROOFREAD_AUTO_TEXT, PROOFREAD_TEXT
from scribe.models import Utterance
from scribe.services import documents as documents_service
from scribe.services import scribing
from scribe.services import settings as settings_service
from scribe.services import worker as worker_service
from scribe.services.scribing import ScribingService, UtteranceGeneration
from scribe.services.settings import (
    LlmUpdate,
    ProofreadUpdate,
    SettingsUpdate,
    SttSettings,
    VadSettings,
    set_llm_key,
)


def tone_pcm(duration_s: float, amplitude: int = 8000, freq: float = 440.0) -> bytes:
    count = round(duration_s * 16000)
    times = np.arange(count, dtype=np.float64) / 16000
    samples = np.round(amplitude * np.sin(2.0 * math.pi * freq * times)).astype("<i2")
    return samples.tobytes()


def silence_pcm(duration_s: float) -> bytes:
    return b"\x00\x00" * round(duration_s * 16000)


@dataclass
class FakeStream:
    server: FakeSttServer
    index: int
    aborted: bool = False
    pcm: bytearray = field(default_factory=bytearray)

    async def send_pcm(self, data: bytes) -> None:
        self.pcm.extend(data)

    async def finish(self) -> str:
        self.server.finished_event.set()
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
        self.server.streams.append(stream)
        return stream

    async def transcribe_batch(self, wav: bytes) -> str:
        self.server.batch_calls.append(wav)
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
        f"sqlite+aiosqlite:///{tmp_path / 'auto-proofread.sqlite'}",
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


@pytest.fixture
def wake_spy(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    woke: list[int] = []

    def _wake(doc_id: int) -> None:
        woke.append(doc_id)

    monkeypatch.setattr(worker_service, "wake_document", _wake)
    return woke


class WSClient:
    """Narrow in-process ASGI WebSocket client copied from test_scribe_ws."""

    def __init__(self, app: Any, path: str) -> None:
        self._app = app
        self._to_app: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._from_app: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._task = asyncio.create_task(self._run(path))

    async def _run(self, path: str) -> None:
        raw_headers = [
            (b"host", b"127.0.0.1:8765"),
            (b"cookie", f"{AUTH_COOKIE_NAME}={TEST_SESSION_TOKEN}".encode("latin1")),
        ]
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
            await self._from_app.put(message)

        try:
            await self._app(scope, receive, send)
        except Exception as exc:  # pragma: no cover - surfaced in test
            await self._from_app.put({"type": "client.error", "error": exc})

    async def connect(self, timeout: float = 2.0) -> dict[str, Any]:
        await self._to_app.put({"type": "websocket.connect"})
        return await self.receive_message(timeout)

    async def send_text(self, text: str) -> None:
        await self._to_app.put({"type": "websocket.receive", "text": text})

    async def send_json(self, data: dict[str, Any]) -> None:
        await self.send_text(json.dumps(data))

    async def send_bytes(self, data: bytes) -> None:
        await self._to_app.put({"type": "websocket.receive", "bytes": data})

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

    async def disconnect(self, code: int = 1000, timeout: float = 3.0) -> None:
        if self._task.done():
            return
        await self._to_app.put({"type": "websocket.disconnect", "code": code})
        await asyncio.wait_for(self._task, timeout=timeout)

    async def finish(self, timeout: float = 3.0) -> None:
        await asyncio.wait_for(self._task, timeout=timeout)


async def open_ws(app: Any, doc_id: int) -> tuple[WSClient, dict[str, Any]]:
    client = WSClient(app, f"/api/documents/{doc_id}/ws")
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


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def monotonic(self) -> float:
        return self.now


class ControlledAutoSleep:
    """Gate each auto-proofread sleep so tests control deadlines explicitly."""

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.calls: list[tuple[float, asyncio.Event]] = []

    async def sleep(self, delay: float) -> None:
        gate = asyncio.Event()
        self.calls.append((delay, gate))
        await gate.wait()
        self.clock.now += delay

    async def wait_for_calls(self, count: int, *, timeout: float = 2.0) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while len(self.calls) < count:
            if loop.time() >= deadline:
                raise AssertionError(
                    f"timed out waiting for {count} auto sleeps; got {len(self.calls)}"
                )
            await asyncio.sleep(0.002)

    def release(self, index: int) -> None:
        self.calls[index][1].set()


async def ensure_auth_user() -> int:
    """Ensure the default fixed test auth user/session exists exactly once."""
    sessionmaker = db.get_sessionmaker()
    existing = await seeded_user_id(sessionmaker, TEST_ADMIN_USERNAME)
    if existing is not None:
        return existing
    return await seed_auth_user(sessionmaker)


async def create_document(title: str = "Auto proofread") -> int:
    owner_id = await ensure_auth_user()
    async with db.get_sessionmaker()() as session:
        doc = await documents_service.create_document(session, title, owner_id=owner_id)
        return int(doc.id)


async def import_document(
    markdown: str = "Alpha\n\nBeta\n", title: str = "Auto proofread"
) -> int:
    owner_id = await ensure_auth_user()
    async with db.get_sessionmaker()() as session:
        doc = await documents_service.import_document(
            session, filename="doc.md", content=markdown, title=title, owner_id=owner_id
        )
        return int(doc.id)


async def configure_key() -> None:
    async with db.get_sessionmaker()() as session:
        await set_llm_key(session, "sk-auto-proofread-test-key")


async def set_proofread(
    *, auto_pause_s: int | None = None, max_doc_chars: int | None = None
) -> None:
    kwargs: dict[str, int] = {}
    if auto_pause_s is not None:
        kwargs["auto_pause_s"] = auto_pause_s
    if max_doc_chars is not None:
        kwargs["max_doc_chars"] = max_doc_chars
    async with db.get_sessionmaker()() as session:
        await settings_service.update_settings(
            session, SettingsUpdate(proofread=ProofreadUpdate(**kwargs))
        )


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
            }
            for row in rows
        ]


async def wait_for_rows(
    doc_id: int,
    predicate: Callable[[list[dict[str, Any]]], bool],
    *,
    timeout: float = 2.0,
    label: str = "rows",
) -> list[dict[str, Any]]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        rows = await load_utterances(doc_id)
        if predicate(rows):
            return rows
        if loop.time() >= deadline:
            raise AssertionError(f"timed out waiting for {label}: {rows}")
        await asyncio.sleep(0.005)


async def wait_until(
    predicate: Callable[[], bool], *, timeout: float = 2.0, label: str = "condition"
) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError(f"timed out waiting for {label}")
        await asyncio.sleep(0.005)


def _kind_count(rows: list[dict[str, Any]], kind: str) -> int:
    return sum(1 for row in rows if row["kind"] == kind)


async def say_replica(
    client: WSClient,
    clock: FakeClock,
    control: ControlledAutoSleep,
    doc_id: int,
    *,
    speech_rows: int,
    sleep_calls: int,
) -> None:
    await send_audio_timed(client, tone_pcm(1.0) + silence_pcm(5.0), clock)
    await wait_for_rows(
        doc_id,
        lambda rows: len(
            [
                row
                for row in rows
                if row["kind"] == "speech" and row["status"] == "pending"
            ]
        )
        >= speech_rows,
        label=f"{speech_rows} pending speech rows",
    )
    await control.wait_for_calls(sleep_calls)


async def setup_clocked(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
    *,
    key: bool = True,
    empty: bool = False,
    markdown: str = "Alpha\n\nBeta\n",
    auto_pause_s: int | None = None,
    max_doc_chars: int | None = None,
) -> tuple[FakeClock, ControlledAutoSleep, ScribingService, Any, int, WSClient]:
    _ = wake_spy
    if auto_pause_s is not None or max_doc_chars is not None:
        await set_proofread(
            auto_pause_s=auto_pause_s, max_doc_chars=max_doc_chars
        )
    if key:
        await configure_key()
    doc_id = (
        await create_document() if empty else await import_document(markdown)
    )
    clock = FakeClock()
    control = ControlledAutoSleep(clock)
    service = make_service(
        fake_stt,
        monotonic_clock=clock.monotonic,
        auto_proofread_sleep=control.sleep,
    )
    app = create_app()
    client, _ = await open_ws(app, doc_id)
    await start_recording(client)
    return clock, control, service, app, doc_id, client


async def assert_no_error_events(client: WSClient) -> None:
    await client.send_json({"type": "ping"})
    seen: list[dict[str, Any]] = []
    await client.receive_until(
        lambda event: event["type"] == "pong", seen=seen, timeout=2.0
    )
    errors = [event for event in seen if event["type"] == "error"]
    assert errors == [], errors


async def insert_utterance(
    doc_id: int, text: str, *, kind: str, status: str
) -> None:
    async with db.get_sessionmaker()() as session:
        seq = await documents_service.allocate_utterance_seq(session, doc_id)
        row = Utterance(
            document_id=doc_id,
            seq=seq,
            kind=kind,
            status=status,
            text=text,
            started_at=utcnow(),
        )
        session.add(row)
        await session.commit()


async def wait_fired(service: ScribingService, doc_id: int) -> list[dict[str, Any]]:
    rows = await wait_for_rows(
        doc_id,
        lambda items: _kind_count(items, "proofread") >= 1
        and doc_id not in service._auto_proofread_tasks
        and service._tails.get(doc_id) is None,
        label="auto proofread row and task removal",
    )
    await asyncio.sleep(0.02)
    return rows


async def wait_skip_done(service: ScribingService, doc_id: int) -> None:
    await wait_until(
        lambda: doc_id not in service._auto_proofread_tasks
        and service._tails.get(doc_id) is None,
        label="timer removal and fire completion",
    )
    await asyncio.sleep(0.02)


# --- Matrix T ---


async def test_t1_replica_then_silence_enqueues_one_row_and_one_wake(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    clock, control, service, _app, doc_id, client = await setup_clocked(
        fake_stt, make_service, wake_spy
    )
    await say_replica(
        client, clock, control, doc_id, speech_rows=1, sleep_calls=1
    )
    assert control.calls[0][0] == pytest.approx(60.0)
    wake_spy.clear()
    control.release(0)
    rows = await wait_fired(service, doc_id)
    proofreads = [row for row in rows if row["kind"] == "proofread"]
    assert len(proofreads) == 1
    assert proofreads[0]["status"] == "pending"
    assert proofreads[0]["text"] == PROOFREAD_AUTO_TEXT
    assert wake_spy == [doc_id]
    await asyncio.sleep(0.02)
    rows = await load_utterances(doc_id)
    assert _kind_count(rows, "proofread") == 1
    await client.disconnect()


async def test_t2_new_replica_before_deadline_cancels_and_rearms_once(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    fake_stt.stream_transcripts = ["first replica", "second replica"]
    clock, control, service, _app, doc_id, client = await setup_clocked(
        fake_stt, make_service, wake_spy
    )
    await say_replica(
        client, clock, control, doc_id, speech_rows=1, sleep_calls=1
    )
    old_task = service._auto_proofread_tasks[doc_id]
    await say_replica(
        client, clock, control, doc_id, speech_rows=2, sleep_calls=2
    )
    assert old_task.done()
    assert old_task.cancelled()
    new_task = service._auto_proofread_tasks[doc_id]
    assert new_task is not old_task
    rows = await load_utterances(doc_id)
    assert _kind_count(rows, "proofread") == 0
    wake_spy.clear()
    control.release(1)
    rows = await wait_fired(service, doc_id)
    assert _kind_count(rows, "proofread") == 1
    assert wake_spy == [doc_id]
    await client.disconnect()


async def test_t3_silence_ten_times_threshold_still_one_row(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    clock, control, service, _app, doc_id, client = await setup_clocked(
        fake_stt, make_service, wake_spy
    )
    await say_replica(
        client, clock, control, doc_id, speech_rows=1, sleep_calls=1
    )
    control.release(0)
    rows = await wait_fired(service, doc_id)
    assert _kind_count(rows, "proofread") == 1
    clock.now += 600.0
    await asyncio.sleep(0.05)
    rows = await load_utterances(doc_id)
    assert _kind_count(rows, "proofread") == 1
    assert doc_id not in service._auto_proofread_tasks
    assert len(control.calls) == 1
    await client.disconnect()


async def test_t4_zero_threshold_at_start_creates_no_task(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    clock, control, service, _app, doc_id, client = await setup_clocked(
        fake_stt,
        make_service,
        wake_spy,
        auto_pause_s=0,
    )
    assert service._sessions[doc_id].auto_pause_s == 0
    await send_audio_timed(client, tone_pcm(1.0) + silence_pcm(5.0), clock)
    await wait_for_rows(
        doc_id,
        lambda rows: len(
            [r for r in rows if r["kind"] == "speech" and r["status"] == "pending"]
        )
        == 1,
        label="speech row",
    )
    await wait_until(
        lambda: service._tails.get(doc_id) is None, label="flush completion"
    )
    await asyncio.sleep(0.02)
    assert doc_id not in service._auto_proofread_tasks
    assert control.calls == []
    assert _kind_count(await load_utterances(doc_id), "proofread") == 0
    await client.disconnect()


async def test_t5_disable_after_arm_skips_without_row(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    clock, control, service, _app, doc_id, client = await setup_clocked(
        fake_stt, make_service, wake_spy
    )
    await say_replica(
        client, clock, control, doc_id, speech_rows=1, sleep_calls=1
    )
    await set_proofread(auto_pause_s=0)
    wake_spy.clear()
    control.release(0)
    await wait_skip_done(service, doc_id)
    assert _kind_count(await load_utterances(doc_id), "proofread") == 0
    assert wake_spy == []
    assert "proofread_auto_skipped" in caplog.text
    assert "reason=disabled" in caplog.text
    await client.disconnect()


async def test_t6_active_speech_at_deadline_waits_and_replica_rearms(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    fake_stt.stream_transcripts = ["first replica", "second replica"]
    clock, control, service, _app, doc_id, client = await setup_clocked(
        fake_stt, make_service, wake_spy
    )
    await say_replica(
        client, clock, control, doc_id, speech_rows=1, sleep_calls=1
    )
    old_task = service._auto_proofread_tasks[doc_id]
    await send_audio_timed(client, tone_pcm(1.0), clock)
    await wait_until(
        lambda: service._sessions[doc_id].generation is not None,
        label="second speech active",
    )
    control.release(0)
    await control.wait_for_calls(2)
    assert control.calls[1][0] == pytest.approx(1.0)
    assert _kind_count(await load_utterances(doc_id), "proofread") == 0
    await send_audio_timed(client, silence_pcm(5.0), clock)
    await wait_for_rows(
        doc_id,
        lambda rows: len(
            [r for r in rows if r["kind"] == "speech" and r["status"] == "pending"]
        )
        >= 2,
        label="second speech row",
    )
    await control.wait_for_calls(3)
    assert old_task.done()
    assert old_task.cancelled()
    wake_spy.clear()
    assert _kind_count(await load_utterances(doc_id), "proofread") == 0
    control.release(2)
    rows = await wait_fired(service, doc_id)
    assert _kind_count(rows, "proofread") == 1
    assert wake_spy == [doc_id]
    await client.disconnect()


async def test_t7_noise_without_text_clears_generation_and_fires_once(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    fake_stt.stream_transcripts = ["first replica", ""]
    clock, control, service, _app, doc_id, client = await setup_clocked(
        fake_stt, make_service, wake_spy
    )
    await say_replica(
        client, clock, control, doc_id, speech_rows=1, sleep_calls=1
    )
    await send_audio_timed(client, tone_pcm(1.0), clock)
    await wait_until(
        lambda: service._sessions[doc_id].generation is not None,
        label="noise generation active",
    )
    control.release(0)
    await control.wait_for_calls(2)
    await send_audio_timed(client, silence_pcm(5.0), clock)

    def _noise_cleared() -> bool:
        session = service._sessions.get(doc_id)
        return bool(
            session is not None
            and session.generation is None
            and not session.active_jobs
            and service._tails.get(doc_id) is None
        )

    await wait_until(_noise_cleared, label="noise generation cleared")
    rows = await load_utterances(doc_id)
    assert _kind_count(rows, "speech") == 1
    assert _kind_count(rows, "proofread") == 0
    control.release(1)
    rows = await wait_fired(service, doc_id)
    assert _kind_count(rows, "proofread") == 1
    await client.disconnect()


async def test_t8_queued_fire_behind_row_create_is_skipped_by_epoch(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock, control, service, _app, doc_id, client = await setup_clocked(
        fake_stt, make_service, wake_spy
    )
    await say_replica(
        client, clock, control, doc_id, speech_rows=1, sleep_calls=1
    )
    session = service._sessions[doc_id]
    generation = UtteranceGeneration(onset_at=utcnow())
    gate = asyncio.Event()

    async def row_creating_step() -> None:
        await gate.wait()
        await service._write_generation_text(
            session, generation, "late new replica", utcnow()
        )

    slow_task = service._enqueue_ordered(doc_id, row_creating_step)
    forbidden_called = False

    async def forbidden_enqueue(*args: Any, **kwargs: Any) -> str:
        nonlocal forbidden_called
        forbidden_called = True
        return "enqueued"

    monkeypatch.setattr(
        worker_service, "enqueue_auto_proofread", forbidden_enqueue
    )
    wake_spy.clear()
    control.release(0)
    await wait_until(
        lambda: service._tails.get(doc_id) is not slow_task,
        label="fire step queued behind row-creating step",
    )
    gate.set()
    await wait_until(
        lambda: service._tails.get(doc_id) is None,
        label="queued finalize/fire completion",
    )
    rows = await load_utterances(doc_id)
    assert _kind_count(rows, "proofread") == 0
    assert _kind_count(rows, "speech") == 2
    assert not forbidden_called
    assert wake_spy == []
    await client.disconnect()


@pytest.mark.parametrize("status", ["pending", "processing"])
async def test_t9_manual_proofread_in_progress_skips_without_row(
    status: str,
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    clock, control, service, _app, doc_id, client = await setup_clocked(
        fake_stt, make_service, wake_spy
    )
    await say_replica(
        client, clock, control, doc_id, speech_rows=1, sleep_calls=1
    )
    await insert_utterance(doc_id, PROOFREAD_TEXT, kind="proofread", status=status)
    wake_spy.clear()
    control.release(0)
    await wait_skip_done(service, doc_id)
    rows = await load_utterances(doc_id)
    proofreads = [row for row in rows if row["kind"] == "proofread"]
    assert len(proofreads) == 1
    assert proofreads[0]["status"] == status
    assert proofreads[0]["text"] == PROOFREAD_TEXT
    assert wake_spy == []
    assert "reason=in_progress" in caplog.text
    await client.disconnect()


async def test_t10_manual_proofread_applied_after_speech_is_up_to_date(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    clock, control, service, _app, doc_id, client = await setup_clocked(
        fake_stt, make_service, wake_spy
    )
    await say_replica(
        client, clock, control, doc_id, speech_rows=1, sleep_calls=1
    )
    await insert_utterance(
        doc_id, PROOFREAD_TEXT, kind="proofread", status="applied"
    )
    wake_spy.clear()
    control.release(0)
    await wait_skip_done(service, doc_id)
    rows = await load_utterances(doc_id)
    assert _kind_count(rows, "proofread") == 1
    assert wake_spy == []
    assert "reason=up_to_date" in caplog.text
    await client.disconnect()


async def test_t11_over_cap_document_skips_without_error_event(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    clock, control, service, _app, doc_id, client = await setup_clocked(
        fake_stt,
        make_service,
        wake_spy,
        markdown="a" * 1001,
        max_doc_chars=1000,
    )
    await say_replica(
        client, clock, control, doc_id, speech_rows=1, sleep_calls=1
    )
    wake_spy.clear()
    control.release(0)
    await wait_skip_done(service, doc_id)
    await assert_no_error_events(client)
    assert _kind_count(await load_utterances(doc_id), "proofread") == 0
    assert wake_spy == []
    assert "reason=doc_too_large" in caplog.text
    await client.disconnect()


async def test_t12_empty_document_skips_without_error_event(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    clock, control, service, _app, doc_id, client = await setup_clocked(
        fake_stt, make_service, wake_spy, empty=True
    )
    await say_replica(
        client, clock, control, doc_id, speech_rows=1, sleep_calls=1
    )
    wake_spy.clear()
    control.release(0)
    await wait_skip_done(service, doc_id)
    await assert_no_error_events(client)
    assert _kind_count(await load_utterances(doc_id), "proofread") == 0
    assert wake_spy == []
    assert "reason=document_empty" in caplog.text
    await client.disconnect()


@pytest.mark.parametrize("mode", ["missing_key", "origin_mismatch"])
async def test_t13_missing_key_or_origin_mismatch_skips_without_failed_row(
    mode: str,
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    if mode == "origin_mismatch":
        await configure_key()
        async with db.get_sessionmaker()() as session:
            await settings_service.update_settings(
                session,
                SettingsUpdate(llm=LlmUpdate(base_url="https://other.example")),
            )
    clock, control, service, _app, doc_id, client = await setup_clocked(
        fake_stt, make_service, wake_spy, key=False
    )
    await say_replica(
        client, clock, control, doc_id, speech_rows=1, sleep_calls=1
    )
    wake_spy.clear()
    control.release(0)
    await wait_skip_done(service, doc_id)
    await assert_no_error_events(client)
    rows = await load_utterances(doc_id)
    assert _kind_count(rows, "proofread") == 0
    assert all(row["status"] != "failed" for row in rows)
    assert wake_spy == []
    assert "reason=llm_key_missing" in caplog.text
    await client.disconnect()


async def test_t14_user_pause_still_fires_timer(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    clock, control, service, _app, doc_id, client = await setup_clocked(
        fake_stt, make_service, wake_spy
    )
    await say_replica(
        client, clock, control, doc_id, speech_rows=1, sleep_calls=1
    )
    await client.send_json({"type": "pause"})
    await client.receive_until(
        lambda event: event["type"] == "state" and event["paused"] is True
    )
    assert service._sessions[doc_id].paused is True
    wake_spy.clear()
    control.release(0)
    rows = await wait_fired(service, doc_id)
    assert _kind_count(rows, "proofread") == 1
    assert wake_spy == [doc_id]
    await client.disconnect()


async def test_t15_stop_after_replica_fires_once(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    clock, control, service, _app, doc_id, client = await setup_clocked(
        fake_stt, make_service, wake_spy
    )
    await say_replica(
        client, clock, control, doc_id, speech_rows=1, sleep_calls=1
    )
    task = service._auto_proofread_tasks[doc_id]
    await client.send_json({"type": "stop"})
    await client.receive_until(
        lambda event: event["type"] == "state" and event["recording"] is False
    )
    assert service._auto_proofread_tasks[doc_id] is task
    wake_spy.clear()
    control.release(0)
    rows = await wait_fired(service, doc_id)
    assert _kind_count(rows, "proofread") == 1
    assert wake_spy == [doc_id]
    await client.disconnect()


async def test_t16_disconnect_after_replica_fires_once(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    clock, control, service, _app, doc_id, client = await setup_clocked(
        fake_stt, make_service, wake_spy
    )
    await say_replica(
        client, clock, control, doc_id, speech_rows=1, sleep_calls=1
    )
    task = service._auto_proofread_tasks[doc_id]
    wake_spy.clear()
    await client.disconnect()
    assert service._auto_proofread_tasks[doc_id] is task
    assert not task.done()
    control.release(0)
    rows = await wait_fired(service, doc_id)
    assert _kind_count(rows, "proofread") == 1
    assert wake_spy == [doc_id]


@pytest.mark.parametrize("phase", ["armed", "polling"])
async def test_t17_close_document_cancels_timer_cleanly(
    phase: str,
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    fake_stt.stream_transcripts = ["first replica", "second replica"]
    clock, control, service, _app, doc_id, client = await setup_clocked(
        fake_stt, make_service, wake_spy
    )
    await say_replica(
        client, clock, control, doc_id, speech_rows=1, sleep_calls=1
    )
    if phase == "polling":
        await send_audio_timed(client, tone_pcm(1.0), clock)
        await wait_until(
            lambda: service._sessions[doc_id].generation is not None,
            label="active speech",
        )
        control.release(0)
        await control.wait_for_calls(2)
    task = service._auto_proofread_tasks[doc_id]
    wake_spy.clear()
    await service.close_document(doc_id)
    assert task.done()
    assert doc_id not in service._auto_proofread_tasks
    await asyncio.sleep(0.02)
    assert _kind_count(await load_utterances(doc_id), "proofread") == 0
    assert wake_spy == []
    await client.finish()


async def test_t18_shutdown_cancels_all_timers_without_pending_tasks(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    await configure_key()
    doc1 = await import_document(title="Doc 1")
    doc2 = await import_document(title="Doc 2")
    clock = FakeClock()
    control = ControlledAutoSleep(clock)
    service = make_service(
        fake_stt,
        monotonic_clock=clock.monotonic,
        auto_proofread_sleep=control.sleep,
    )
    app = create_app()
    clients: list[WSClient] = []
    for index, doc_id in enumerate((doc1, doc2), start=1):
        client, _ = await open_ws(app, doc_id)
        await start_recording(client)
        clients.append(client)
        await say_replica(
            client, clock, control, doc_id, speech_rows=1, sleep_calls=index
        )
    saved = dict(service._auto_proofread_tasks)
    assert set(saved) == {doc1, doc2}
    await service.shutdown()
    assert service._auto_proofread_tasks == {}
    assert all(task.done() for task in saved.values())
    for index in range(len(control.calls)):
        control.release(index)
    await asyncio.sleep(0.02)
    for doc_id in (doc1, doc2):
        rows = await load_utterances(doc_id)
        assert _kind_count(rows, "proofread") == 0
    for client in clients:
        await client.finish()


async def test_t19_restart_recording_before_deadline_keeps_timer(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    clock, control, service, app, doc_id, client = await setup_clocked(
        fake_stt, make_service, wake_spy
    )
    await say_replica(
        client, clock, control, doc_id, speech_rows=1, sleep_calls=1
    )
    task = service._auto_proofread_tasks[doc_id]
    await client.send_json({"type": "stop"})
    await client.receive_until(
        lambda event: event["type"] == "state" and event["recording"] is False
    )
    client2, _ = await open_ws(app, doc_id)
    await start_recording(client2)
    assert service._auto_proofread_tasks[doc_id] is task
    assert not task.done()
    assert len(control.calls) == 1
    wake_spy.clear()
    control.release(0)
    rows = await wait_fired(service, doc_id)
    assert _kind_count(rows, "proofread") == 1
    assert wake_spy == [doc_id]
    await client2.disconnect()
    await client.disconnect()


async def test_t20_enqueue_exception_is_logged_and_recording_unaffected(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    clock, control, service, _app, doc_id, client = await setup_clocked(
        fake_stt, make_service, wake_spy
    )
    await say_replica(
        client, clock, control, doc_id, speech_rows=1, sleep_calls=1
    )

    async def raising_enqueue(*args: Any, **kwargs: Any) -> str:
        raise RuntimeError("boom")

    monkeypatch.setattr(
        worker_service, "enqueue_auto_proofread", raising_enqueue
    )
    wake_spy.clear()
    control.release(0)
    await wait_until(
        lambda: "auto_proofread_error" in caplog.text
        and doc_id not in service._auto_proofread_tasks,
        label="auto proofread error contained",
    )
    assert f"auto_proofread_error doc_id={doc_id} code=RuntimeError" in caplog.text
    assert _kind_count(await load_utterances(doc_id), "proofread") == 0
    assert wake_spy == []
    assert service._sessions[doc_id].active is True
    await assert_no_error_events(client)
    await say_replica(
        client, clock, control, doc_id, speech_rows=2, sleep_calls=2
    )
    assert service._sessions[doc_id].active is True
    await client.disconnect()


async def test_t21_logs_contain_no_transcript_or_document_text(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    transcript_secret = "SECRET_TRANSCRIPT_TEXT_123"
    document_secret = "SECRET_DOCUMENT_CONTENT_456"
    fake_stt.default_stream_text = transcript_secret
    clock, control, service, _app, doc_id, client = await setup_clocked(
        fake_stt,
        make_service,
        wake_spy,
        markdown=f"# Title\n\n{document_secret}\n",
    )
    await say_replica(
        client, clock, control, doc_id, speech_rows=1, sleep_calls=1
    )
    control.release(0)
    rows = await wait_fired(service, doc_id)
    assert _kind_count(rows, "proofread") == 1
    assert "proofread_auto_armed" in caplog.text
    assert "proofread_enqueued" in caplog.text
    assert transcript_secret not in caplog.text
    assert document_secret not in caplog.text
    await client.disconnect()


async def test_t23_two_documents_have_independent_timers(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    await configure_key()
    doc1 = await import_document(title="Doc 1")
    doc2 = await import_document(title="Doc 2")
    clock = FakeClock()
    control = ControlledAutoSleep(clock)
    service = make_service(
        fake_stt,
        monotonic_clock=clock.monotonic,
        auto_proofread_sleep=control.sleep,
    )
    app = create_app()
    client1, _ = await open_ws(app, doc1)
    await start_recording(client1)
    await say_replica(
        client1, clock, control, doc1, speech_rows=1, sleep_calls=1
    )
    client2, _ = await open_ws(app, doc2)
    await start_recording(client2)
    await say_replica(
        client2, clock, control, doc2, speech_rows=1, sleep_calls=2
    )
    task1 = service._auto_proofread_tasks[doc1]
    task2 = service._auto_proofread_tasks[doc2]
    assert task1 is not task2
    wake_spy.clear()
    control.release(0)
    rows1 = await wait_fired(service, doc1)
    assert _kind_count(rows1, "proofread") == 1
    assert _kind_count(await load_utterances(doc2), "proofread") == 0
    assert service._auto_proofread_tasks[doc2] is task2
    assert wake_spy == [doc1]
    control.release(1)
    rows2 = await wait_fired(service, doc2)
    assert _kind_count(rows2, "proofread") == 1
    assert _kind_count(await load_utterances(doc1), "proofread") == 1
    assert wake_spy == [doc1, doc2]
    await client1.disconnect()
    await client2.disconnect()


async def test_resume_refreshes_auto_pause_threshold_snapshot(
    fake_stt: FakeSttServer,
    make_service: Any,
    wake_spy: list[int],
) -> None:
    await set_proofread(auto_pause_s=10)
    clock, control, service, _app, doc_id, client = await setup_clocked(
        fake_stt, make_service, wake_spy
    )
    assert service._sessions[doc_id].auto_pause_s == 10
    await client.send_json({"type": "pause"})
    await client.receive_until(
        lambda event: event["type"] == "state" and event["paused"] is True
    )
    await set_proofread(auto_pause_s=20)
    await client.send_json({"type": "resume"})
    await client.receive_until(
        lambda event: event["type"] == "state" and event["paused"] is False
    )
    assert service._sessions[doc_id].auto_pause_s == 20
    await say_replica(
        client, clock, control, doc_id, speech_rows=1, sleep_calls=1
    )
    assert control.calls[0][0] == pytest.approx(20.0)
    control.release(0)
    rows = await wait_fired(service, doc_id)
    assert _kind_count(rows, "proofread") == 1
    await client.disconnect()
