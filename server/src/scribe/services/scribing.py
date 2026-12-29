"""Per-document recording sessions, live audio pipeline, and utterance collection.

Audio is held transiently in memory only and is never logged or persisted.
All timing for VAD comes from the sample-count based Segmenter; wall-clock
timing is used only for the no-audio backstop, the audio rate guard, and
utterance timestamp estimates.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from typing import Any, Protocol, cast

from sqlalchemy import CursorResult, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from scribe.config import get_settings
from scribe.db import get_sessionmaker, utcnow
from scribe.models import Document, User, Utterance
from scribe.origin import origin_allowed
from scribe.services import auth as auth_service
from scribe.services import documents as documents_service
from scribe.services import events as events_service
from scribe.services import settings as settings_service
from scribe.services import sharing as sharing_service
from scribe.services import worker as worker_service
from scribe.services.costs import CostLimiter
from scribe.services.costs import cost_limiter as _default_cost_limiter
from scribe.services.documents import DocumentNotFoundError
from scribe.services.events import (
    Event,
    Hub,
    Subscription,
    document_state_event,
    utterance_event,
)
from scribe.services.settings import SttSettings, VadSettings
from scribe.stt.client import (
    BYTES_PER_SAMPLE,
    SAMPLE_RATE,
    SttAuthError,
    SttClient,
    SttError,
    SttStreamError,
    wav_wrap,
)
from scribe.stt.segmenter import Segmenter, SegmenterEvent

logger = logging.getLogger(__name__)

PCM_BYTES_PER_SECOND = SAMPLE_RATE * BYTES_PER_SAMPLE
MAX_UTTERANCE_CHARS = documents_service.MAX_UTTERANCE_CHARS
MAX_BINARY_FRAME_BYTES = 32 * 1024
MAX_TEXT_FRAME_BYTES = 4 * 1024
MAX_RECORDING_SESSIONS_PER_DOC = 8
MAX_RECORDING_SESSIONS_PER_USER = 8
MAX_RECORDING_SESSIONS_GLOBAL = 12
RATE_LIMIT_FACTOR = 1.5
RATE_LIMIT_GRACE_S = 5.0
UPLOAD_RATE_LIMIT_FACTOR = 8.0
UPLOAD_RATE_LIMIT_GRACE_S = 10.0
MAX_UPLOAD_AUDIO_BYTES = PCM_BYTES_PER_SECOND * 2 * 60 * 60
BACKSTOP_EXTRA_S = 2.0
_RECORDING_MUTATION_TYPES = frozenset({"start", "pause", "resume", "stop"})
class SocketLike(Protocol):
    async def send_json(self, data: Any) -> None: ...

    async def close(
        self, code: int = 1000, reason: str | None = None
    ) -> None: ...


class SttStreamLike(Protocol):
    async def send_pcm(self, data: bytes) -> None: ...

    async def finish(self) -> str: ...

    async def abort(self) -> None: ...


class SttClientLike(Protocol):
    async def probe_stream(self) -> bool: ...

    def open_stream(self) -> SttStreamLike: ...

    async def transcribe_batch(self, wav: bytes) -> str: ...


SttClientFactory = Callable[
    [SttSettings, VadSettings, str | None, float],
    SttClientLike,
]
WakeFn = Callable[[int], None]
SleepFn = Callable[[float], Awaitable[Any]]


class ScribingError(Exception):
    """Safe error carrying a client-facing error code and detail."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail


def _error_event(code: str, detail: str) -> Event:
    return {"type": "error", "code": code, "detail": detail}


def _state_event(recording: bool, paused: bool, session_id: int) -> Event:
    return {
        "type": "state",
        "recording": recording,
        "paused": paused,
        "session_id": session_id,
    }


_MISSING = object()


async def _asyncio_sleep(delay: float) -> None:
    await asyncio.sleep(delay)


def _default_wake(doc_id: int) -> None:
    worker_service.wake_document(doc_id)


def _default_stt_client_factory(
    stt: SttSettings,
    vad: VadSettings,
    api_key: str | None,
    timeout_s: float,
) -> SttClientLike:
    return SttClient(
        stt.base_url,
        model=stt.model,
        language=stt.language,
        chunk_ms=stt.chunk_ms,
        streaming=stt.streaming,
        api_key=api_key,
        timeout_s=timeout_s,
        max_segment_s=vad.max_segment_s,
    )


def _is_auth_error(exc: BaseException) -> bool:
    if isinstance(exc, SttAuthError):
        return True
    if getattr(exc, "status_code", None) in {401, 403}:
        return True
    return getattr(exc, "code", None) == "stt_auth"


@dataclass(eq=False, slots=True)
class ConnectionState:
    id: int
    doc_id: int
    socket: SocketLike
    subscription: Subscription
    user_id: int
    can_edit: bool = True
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    forward_task: asyncio.Task[None] | None = None
    session_id: int | None = None
    closed: bool = False
    closing: bool = False
    closed_event: asyncio.Event = field(default_factory=asyncio.Event)

    async def send_event(self, event: Event) -> bool:
        if self.closed or self.closing:
            return False
        async with self.send_lock:
            if self.closed or self.closing:
                return False
            try:
                await self.socket.send_json(event)
                return True
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.info(
                    "ws_send_failed connection_id=%s code=%s",
                    self.id,
                    type(exc).__name__,
                )
                self.closed = True
                self.closed_event.set()
                with contextlib.suppress(Exception):
                    self.subscription.close()
                return False

    async def forward_events(self) -> None:
        try:
            async for event in self.subscription:
                if event.get("type") not in {
                    "utterance",
                    "version",
                    "document_state",
                    "document_changed",
                }:
                    continue
                if not await self.send_event(event):
                    break
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.info(
                "ws_forward_error connection_id=%s code=%s",
                self.id,
                type(exc).__name__,
            )

    async def close(
        self,
        code: int | None = None,
        *,
        timeout: float = 1.0,
    ) -> None:
        if self.closed:
            return
        if not self.closing:
            self.closing = True
            forward_task = self.forward_task
            self.forward_task = None
            if forward_task is not None and forward_task is not asyncio.current_task():
                forward_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await forward_task
            with contextlib.suppress(Exception):
                self.subscription.close()
        if code is not None and not self.closed:
            try:
                async with self.send_lock:
                    if not self.closed:
                        await asyncio.wait_for(self.socket.close(code=code), timeout=timeout)
            except (TimeoutError, asyncio.CancelledError):
                pass
            except Exception as exc:
                logger.info(
                    "ws_close_failed connection_id=%s code=%s",
                    self.id,
                    type(exc).__name__,
                )
        self.closed = True
        self.closing = False
        self.closed_event.set()


@dataclass(slots=True)
class UtteranceGeneration:
    onset_at: datetime
    utterance_id: int | None = None
    text: str = ""
    started_once: bool = False


@dataclass(frozen=True, slots=True)
class SegmentResult:
    text: str | None


@dataclass(slots=True)
class SegmentJob:
    segment_id: int
    session: RecordingSession
    connection: ConnectionState
    generation: UtteranceGeneration
    onset_at: datetime
    client: SttClientLike
    pcm: bytearray = field(default_factory=bytearray)
    stream: SttStreamLike | None = None
    stream_error: BaseException | None = None
    transcription_task: asyncio.Task[SegmentResult | None] | None = None


@dataclass(slots=True)
class SessionConfig:
    segmenter: Segmenter
    stt_client: SttClientLike
    stt_settings: SttSettings
    vad_settings: VadSettings
    streaming_supported: bool
    auto_pause_s: int


class RecordingSession:
    def __init__(
        self,
        *,
        session_id: int,
        doc_id: int,
        owner: ConnectionState,
        config: SessionConfig,
        now: float,
        input_source: str = "microphone",
        upload_expected_bytes: int | None = None,
    ) -> None:
        self.session_id = session_id
        self.doc_id = doc_id
        self.owner = owner
        self.segmenter = config.segmenter
        self.stt_client = config.stt_client
        self.stt_settings = config.stt_settings
        self.vad_settings = config.vad_settings
        self.streaming_supported = config.streaming_supported
        self.pause_s = config.vad_settings.pause_s
        self.auto_pause_s = config.auto_pause_s
        self.input_source = input_source
        self.upload_expected_bytes = upload_expected_bytes
        self.upload_received_bytes = 0
        self.upload_utterance_ids: list[int] = []
        self.paused = False
        self.active = True
        self.deleted = False
        self.generation: UtteranceGeneration | None = None
        self.active_jobs: dict[int, SegmentJob] = {}
        self.job_tasks: set[asyncio.Task[SegmentResult | None]] = set()
        self.backstop_task: asyncio.Task[None] | None = None
        self.op_lock = asyncio.Lock()
        self.last_audio_at = now
        self.rate_bytes = 0
        self.rate_started_at = now


class _DocumentSessions(dict[int, RecordingSession]):
    """Per-document recording sessions keyed by monotonic session id.

    Attribute access delegates to the document's solo active session so
    single-session introspection/tests remain backwards compatible; all
    service logic addresses sessions explicitly by id.
    """

    def _compat_session(self) -> RecordingSession:
        active = [s for s in self.values() if s.active and not s.deleted]
        if len(active) == 1:
            return active[0]
        if len(self) == 1:
            return next(iter(self.values()))
        if active:
            return active[0]
        if self:
            return next(iter(self.values()))
        raise AttributeError("no session")

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        try:
            session = self._compat_session()
        except AttributeError:
            raise AttributeError(name) from None
        return getattr(session, name)


class ScribingService:
    """In-memory registry plus recording/finalization orchestration."""

    def __init__(
        self,
        *,
        sessionmaker: async_sessionmaker[AsyncSession] | None = None,
        hub: Hub | None = None,
        stt_client_factory: SttClientFactory | None = None,
        wake: WakeFn | None = None,
        wall_clock: Callable[[], datetime] | None = None,
        monotonic_clock: Callable[[], float] | None = None,
        sleep: SleepFn | None = None,
        auto_proofread_sleep: SleepFn | None = None,
        cost_limiter: CostLimiter | None = None,
        disconnect_drain_timeout: float = 70.0,
        session_revalidation_interval: float = 5.0,
    ) -> None:
        self._sessionmaker = sessionmaker
        self.session_revalidation_interval = session_revalidation_interval
        self.hub = hub if hub is not None else events_service.hub
        self._stt_client_factory = (
            stt_client_factory
            if stt_client_factory is not None
            else _default_stt_client_factory
        )
        self._wake = wake
        self._wall_clock = wall_clock if wall_clock is not None else utcnow
        self._monotonic = monotonic_clock if monotonic_clock is not None else time.monotonic
        self._sleep = sleep if sleep is not None else _asyncio_sleep
        self._auto_proofread_sleep = (
            auto_proofread_sleep
            if auto_proofread_sleep is not None
            else _asyncio_sleep
        )
        self._cost_limiter = (
            cost_limiter if cost_limiter is not None else _default_cost_limiter
        )
        self.disconnect_drain_timeout = disconnect_drain_timeout
        self._sessions: dict[int, _DocumentSessions] = {}
        self._connections: dict[int, set[ConnectionState]] = {}
        self._doc_locks: dict[int, asyncio.Lock] = {}
        self._tails: dict[int, asyncio.Task[None]] = {}
        self._auto_proofread_tasks: dict[int, asyncio.Task[None]] = {}
        self._replica_epoch: dict[int, int] = {}
        self._next_connection_id = 1
        self._next_session_id = 1
        self._shutting_down = False
        self._shutdown_done = False

    def _sessions_factory(self) -> async_sessionmaker[AsyncSession]:
        if self._sessionmaker is not None:
            return self._sessionmaker
        return get_sessionmaker()

    def _doc_lock(self, doc_id: int) -> asyncio.Lock:
        lock = self._doc_locks.get(doc_id)
        if lock is None:
            lock = asyncio.Lock()
            self._doc_locks[doc_id] = lock
        return lock

    def _wake_worker(self, doc_id: int) -> None:
        try:
            (self._wake if self._wake is not None else _default_wake)(doc_id)
        except Exception as exc:
            logger.warning(
                "scribing_wake_error doc_id=%s code=%s",
                doc_id,
                type(exc).__name__,
            )

    async def document_access(self, doc_id: int, user_id: int) -> str | None:
        """Return ``owner``/``edit``/``view`` or None for a document/user pair.

        Delegates to ``sharing.resolve_access`` as the single source of truth.
        Missing, foreign-owned, NULL-owned, pending, and declined documents
        are indistinguishable (None).
        """
        async with self._sessions_factory()() as session:
            return await sharing_service.resolve_access(session, user_id, doc_id)

    async def validate_session_token(self, token: str) -> User | None:
        """Return the user for a valid, unexpired session token, else None."""
        async with self._sessions_factory()() as session:
            return await auth_service.validate_session(session, token)

    def _active_sessions(self, doc_id: int) -> list[RecordingSession]:
        sessions = self._sessions.get(doc_id)
        if not sessions:
            return []
        return [
            session
            for session in sessions.values()
            if session.active and not session.deleted
        ]

    def _is_recording(self, doc_id: int) -> bool:
        return bool(self._active_sessions(doc_id))

    def _is_paused(self, doc_id: int) -> bool:
        active = self._active_sessions(doc_id)
        return bool(active) and all(session.paused for session in active)

    def _session_counts(self, doc_id: int) -> tuple[int, int]:
        active = self._active_sessions(doc_id)
        paused = sum(1 for session in active if session.paused)
        return len(active), paused

    def _recording_start_limit_error(
        self, doc_id: int, user_id: int
    ) -> tuple[str, str] | None:
        active_count, _ = self._session_counts(doc_id)
        if active_count >= MAX_RECORDING_SESSIONS_PER_DOC:
            return (
                "recording_session_limit_reached",
                "recording_session_limit_reached",
            )
        user_count = 0
        global_count = 0
        for document_sessions in self._sessions.values():
            for session in document_sessions.values():
                if not session.active or session.deleted:
                    continue
                global_count += 1
                if session.owner.user_id == user_id:
                    user_count += 1
        if user_count >= MAX_RECORDING_SESSIONS_PER_USER:
            return (
                "recording_user_session_limit_reached",
                "recording_user_session_limit_reached",
            )
        if global_count >= MAX_RECORDING_SESSIONS_GLOBAL:
            return (
                "recording_global_session_limit_reached",
                "recording_global_session_limit_reached",
            )
        return None

    def _document_state_event(self, doc_id: int) -> Event:
        active_count, paused_count = self._session_counts(doc_id)
        recording = active_count > 0
        paused = recording and paused_count == active_count
        return document_state_event(
            recording,
            paused,
            active_sessions=active_count,
            paused_sessions=paused_count,
        )

    def _session_for_connection(
        self, connection: ConnectionState
    ) -> RecordingSession | None:
        sessions = self._sessions.get(connection.doc_id)
        session_id = connection.session_id
        if sessions is None or session_id is None:
            return None
        session = sessions.get(session_id)
        if (
            session is None
            or session.owner is not connection
            or not session.active
            or session.deleted
        ):
            return None
        return session

    async def _resolve_control_session(
        self, connection: ConnectionState, payload: dict[str, Any]
    ) -> RecordingSession | None:
        raw = payload.get("session_id", _MISSING)
        if raw is _MISSING:
            session = self._session_for_connection(connection)
            if session is None:
                await connection.send_event(
                    _error_event("not_recording", "recording_not_active")
                )
            return session
        if not isinstance(raw, int) or isinstance(raw, bool):
            await connection.send_event(
                _error_event("bad_message", "invalid_session_id")
            )
            return None
        sessions = self._sessions.get(connection.doc_id)
        session = sessions.get(raw) if sessions is not None else None
        if (
            session is None
            or session.owner is not connection
            or connection.session_id != raw
            or not session.active
            or session.deleted
        ):
            await connection.send_event(
                _error_event("not_recording", "invalid_session")
            )
            return None
        return session

    def _remove_session(self, session: RecordingSession) -> None:
        sessions = self._sessions.get(session.doc_id)
        if sessions is None:
            return
        if sessions.get(session.session_id) is session:
            sessions.pop(session.session_id, None)
        if not sessions:
            self._sessions.pop(session.doc_id, None)
        if session.owner.session_id == session.session_id:
            session.owner.session_id = None

    async def register_connection(
        self,
        doc_id: int,
        socket: SocketLike,
        user_id: int,
        can_edit: bool,
    ) -> ConnectionState:
        subscription = self.hub.subscribe(doc_id)
        connection = ConnectionState(
            id=self._next_connection_id,
            doc_id=doc_id,
            socket=socket,
            subscription=subscription,
            user_id=user_id,
            can_edit=can_edit,
        )
        self._next_connection_id += 1
        self._connections.setdefault(doc_id, set()).add(connection)
        active_count, paused_count = self._session_counts(doc_id)
        recording = active_count > 0
        ready: Event = {
            "type": "ready",
            "recording": recording,
            "active_sessions": active_count,
            "paused_sessions": paused_count,
        }
        if recording:
            ready["paused"] = paused_count == active_count
        sent = await connection.send_event(ready)
        if not sent:
            await self._remove_connection(connection)
            await connection.close(None)
            return connection
        connection.forward_task = asyncio.create_task(
            connection.forward_events(),
            name=f"scribe-ws-forward-{doc_id}-{connection.id}",
        )
        return connection

    async def _remove_connection(self, connection: ConnectionState) -> None:
        connections = self._connections.get(connection.doc_id)
        if connections is None:
            return
        connections.discard(connection)
        if not connections:
            self._connections.pop(connection.doc_id, None)

    async def handle_text_frame(self, connection: ConnectionState, raw_text: str) -> None:
        if connection.closed or connection.closing:
            return
        try:
            payload = json.loads(raw_text)
        except (json.JSONDecodeError, ValueError):
            await connection.send_event(_error_event("bad_message", "invalid_json"))
            return
        if not isinstance(payload, dict):
            await connection.send_event(_error_event("bad_message", "invalid_frame"))
            return
        message_type = payload.get("type")
        if not isinstance(message_type, str):
            await connection.send_event(_error_event("bad_message", "missing_type"))
            return
        if message_type == "ping":
            await connection.send_event({"type": "pong"})
            return
        if message_type in _RECORDING_MUTATION_TYPES and not connection.can_edit:
            await connection.send_event(
                _error_event("edit_access_required", "edit_access_required")
            )
            return
        if message_type == "start":
            await self._handle_start(connection, payload)
            return
        if message_type == "pause":
            await self._handle_pause(connection, payload)
            return
        if message_type == "resume":
            await self._handle_resume(connection, payload)
            return
        if message_type == "stop":
            await self._handle_stop(connection, payload)
            return
        await connection.send_event(_error_event("bad_message", "unknown_type"))

    async def _load_config(self, doc_id: int) -> SessionConfig:
        try:
            async with self._sessions_factory()() as session:
                exists = await session.scalar(
                    select(Document.id).where(Document.id == doc_id)
                )
                if exists is None:
                    raise DocumentNotFoundError(doc_id)
                effective = await settings_service.get_effective_settings(session)
        except DocumentNotFoundError:
            raise
        except Exception as exc:
            raise ScribingError("recording_unavailable", "settings_unavailable") from exc

        app_settings = get_settings()
        api_key = app_settings.stt_api_key.strip() or None
        timeout_s = float(app_settings.stt_timeout_s)
        try:
            client = self._stt_client_factory(
                effective.stt,
                effective.vad,
                api_key,
                timeout_s,
            )
        except Exception as exc:
            raise ScribingError(
                "recording_unavailable", "stt_configuration_invalid"
            ) from exc

        streaming_mode = effective.stt.streaming
        if streaming_mode == "off":
            streaming_supported = False
        elif streaming_mode == "on":
            streaming_supported = True
        else:
            try:
                streaming_supported = await client.probe_stream()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "stt_probe_failed doc_id=%s code=%s",
                    doc_id,
                    type(exc).__name__,
                )
                streaming_supported = False

        vad = effective.vad
        segmenter = Segmenter(
            pause_s=vad.pause_s,
            segment_silence_ms=vad.segment_silence_ms,
            max_segment_s=vad.max_segment_s,
            max_utterance_s=vad.max_utterance_s,
        )
        return SessionConfig(
            segmenter=segmenter,
            stt_client=client,
            stt_settings=effective.stt,
            vad_settings=vad,
            streaming_supported=streaming_supported,
            auto_pause_s=effective.proofread.auto_pause_s,
        )

    async def _handle_start(
        self, connection: ConnectionState, payload: dict[str, Any]
    ) -> None:
        if not connection.can_edit:
            await connection.send_event(
                _error_event("edit_access_required", "edit_access_required")
            )
            return
        encoding = payload.get("encoding")
        sample_rate = payload.get("sample_rate")
        if (
            encoding != "pcm_s16le"
            or not isinstance(sample_rate, int)
            or isinstance(sample_rate, bool)
            or sample_rate != SAMPLE_RATE
        ):
            await connection.send_event(
                _error_event("invalid_start", "pcm_s16le_16000_required")
            )
            return

        input_source = payload.get("source", "microphone")
        expected_bytes_raw = payload.get("expected_bytes")
        upload_expected_bytes: int | None = None
        if (
            not isinstance(input_source, str)
            or input_source not in {"microphone", "file"}
        ):
            await connection.send_event(
                _error_event("invalid_start", "invalid_input_source")
            )
            return
        if expected_bytes_raw is not None:
            if (
                not isinstance(expected_bytes_raw, int)
                or isinstance(expected_bytes_raw, bool)
                or expected_bytes_raw <= 0
            ):
                await connection.send_event(
                    _error_event("invalid_start", "invalid_expected_bytes")
                )
                return
            upload_expected_bytes = expected_bytes_raw
        if input_source == "file":
            if (
                upload_expected_bytes is not None
                and upload_expected_bytes > MAX_UPLOAD_AUDIO_BYTES
            ):
                await connection.send_event(
                    _error_event("upload_too_large", "upload_audio_too_large")
                )
                return
        elif upload_expected_bytes is not None:
            await connection.send_event(
                _error_event("invalid_start", "expected_bytes_requires_file_source")
            )
            return

        doc_id = connection.doc_id
        async with self._doc_lock(doc_id):
            if connection.closed or connection.closing or self._shutting_down:
                return
            own = self._session_for_connection(connection)
            if own is not None:
                await connection.send_event(
                    _error_event("already_recording", "recording_already_active")
                )
                return
            if connection.session_id is not None:
                connection.session_id = None
            limit_error = self._recording_start_limit_error(
                doc_id, connection.user_id
            )
            if limit_error is not None:
                code, detail = limit_error
                await connection.send_event(_error_event(code, detail))
                return
        try:
            config = await self._load_config(doc_id)
        except DocumentNotFoundError:
            await connection.send_event(
                _error_event("document_not_found", "document_not_found")
            )
            return
        except ScribingError as exc:
            logger.info(
                "session_start_failed doc_id=%s code=%s", doc_id, exc.code
            )
            await connection.send_event(_error_event(exc.code, exc.detail))
            return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "session_start_error doc_id=%s code=%s",
                doc_id,
                type(exc).__name__,
            )
            await connection.send_event(
                _error_event("recording_unavailable", "settings_unavailable")
            )
            return

        async with self._doc_lock(doc_id):
            if (
                connection.closed
                or connection.closing
                or self._shutting_down
                or connection not in self._connections.get(doc_id, ())
            ):
                return
            if not connection.can_edit:
                await connection.send_event(
                    _error_event("edit_access_required", "edit_access_required")
                )
                return
            own = self._session_for_connection(connection)
            if own is not None:
                await connection.send_event(
                    _error_event("already_recording", "recording_already_active")
                )
                return
            if connection.session_id is not None:
                connection.session_id = None
            limit_error = self._recording_start_limit_error(
                doc_id, connection.user_id
            )
            if limit_error is not None:
                code, detail = limit_error
                await connection.send_event(_error_event(code, detail))
                return
            now = self._monotonic()
            session_id = self._next_session_id
            self._next_session_id += 1
            session = RecordingSession(
                session_id=session_id,
                doc_id=doc_id,
                owner=connection,
                config=config,
                now=now,
                input_source=input_source,
                upload_expected_bytes=upload_expected_bytes,
            )
            sessions = self._sessions.get(doc_id)
            if sessions is None:
                sessions = _DocumentSessions()
                self._sessions[doc_id] = sessions
            sessions[session_id] = session
            connection.session_id = session_id
            session.backstop_task = asyncio.create_task(
                self._backstop_loop(session),
                name=f"scribe-backstop-{doc_id}-{session_id}",
            )
            self.hub.publish(doc_id, self._document_state_event(doc_id))
            await connection.send_event(_state_event(True, False, session_id))
            logger.info(
                "recording_started doc_id=%s session_id=%s", doc_id, session_id
            )

    async def _handle_pause(
        self, connection: ConnectionState, payload: dict[str, Any]
    ) -> None:
        doc_id = connection.doc_id
        async with self._doc_lock(doc_id):
            session = await self._resolve_control_session(connection, payload)
            if session is None:
                return
            async with session.op_lock:
                if session.paused:
                    await connection.send_event(
                        _state_event(True, True, session.session_id)
                    )
                    return
                await self._cancel_task(session.backstop_task)
                session.backstop_task = None
                session.paused = True
                events = session.segmenter.pause()
                await self._process_events(session, events)
            self.hub.publish(doc_id, self._document_state_event(doc_id))
            await connection.send_event(
                _state_event(True, True, session.session_id)
            )
            logger.info(
                "recording_paused doc_id=%s session_id=%s",
                doc_id,
                session.session_id,
            )

    async def _handle_resume(
        self, connection: ConnectionState, payload: dict[str, Any]
    ) -> None:
        doc_id = connection.doc_id
        async with self._doc_lock(doc_id):
            session = await self._resolve_control_session(connection, payload)
            if session is None:
                return
            pinned_session_id = session.session_id
            if not session.paused:
                await connection.send_event(
                    _state_event(True, False, session.session_id)
                )
                return
        try:
            config = await self._load_config(doc_id)
        except DocumentNotFoundError:
            await connection.send_event(
                _error_event("document_not_found", "document_not_found")
            )
            return
        except ScribingError as exc:
            await connection.send_event(_error_event(exc.code, exc.detail))
            return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "session_resume_error doc_id=%s code=%s",
                doc_id,
                type(exc).__name__,
            )
            await connection.send_event(
                _error_event("recording_unavailable", "settings_unavailable")
            )
            return

        async with self._doc_lock(doc_id):
            if (
                connection.closed
                or connection.closing
                or self._shutting_down
                or connection not in self._connections.get(doc_id, ())
            ):
                return
            session = await self._resolve_control_session(connection, payload)
            if session is None:
                return
            if session.session_id != pinned_session_id:
                await connection.send_event(
                    _error_event("not_recording", "recording_not_active")
                )
                return
            if not session.paused:
                await connection.send_event(
                    _state_event(True, False, session.session_id)
                )
                return
            async with session.op_lock:
                session.segmenter = config.segmenter
                session.stt_client = config.stt_client
                session.stt_settings = config.stt_settings
                session.vad_settings = config.vad_settings
                session.streaming_supported = config.streaming_supported
                session.pause_s = config.vad_settings.pause_s
                session.auto_pause_s = config.auto_pause_s
                session.generation = None
                now = self._monotonic()
                session.last_audio_at = now
                session.rate_bytes = 0
                session.rate_started_at = now
                session.paused = False
                await self._cancel_task(session.backstop_task)
                session.backstop_task = asyncio.create_task(
                    self._backstop_loop(session),
                    name=f"scribe-backstop-{doc_id}-{session.session_id}",
                )
            self.hub.publish(doc_id, self._document_state_event(doc_id))
            await connection.send_event(
                _state_event(True, False, session.session_id)
            )
            logger.info(
                "recording_resumed doc_id=%s session_id=%s",
                doc_id,
                session.session_id,
            )

    async def finalize_connection_recording(
        self, connection: ConnectionState
    ) -> None:
        """Finalize the connection's own active recording, if any.

        Used when an editor is downgraded to view; reuses the existing stop
        path so hub/state/finalization semantics are unchanged and the socket
        stays open.
        """
        if connection.session_id is None:
            return
        if self._session_for_connection(connection) is None:
            return
        await self._handle_stop(connection, {})

    async def _handle_stop(
        self, connection: ConnectionState, payload: dict[str, Any]
    ) -> None:
        doc_id = connection.doc_id
        async with self._doc_lock(doc_id):
            session = await self._resolve_control_session(connection, payload)
            if session is None:
                return
            session_id = session.session_id
            async with session.op_lock:
                await self._cancel_task(session.backstop_task)
                session.backstop_task = None
                events = session.segmenter.stop()
                await self._process_events(session, events)
                if session.input_source == "file":
                    self._enqueue_ordered(
                        doc_id,
                        partial(self._finish_file_upload, session),
                    )
                session.active = False
                session.paused = False
                self._remove_session(session)
            self.hub.publish(doc_id, self._document_state_event(doc_id))
            await connection.send_event(_state_event(False, False, session_id))
            logger.info(
                "recording_stopped doc_id=%s session_id=%s",
                doc_id,
                session_id,
            )

    async def handle_binary(
        self, connection: ConnectionState, data: bytes
    ) -> int | None:
        if connection.closed or connection.closing:
            return None
        if not connection.can_edit:
            await connection.send_event(
                _error_event("edit_access_required", "edit_access_required")
            )
            return None
        doc_id = connection.doc_id
        session = self._session_for_connection(connection)
        if session is None or session.paused:
            await connection.send_event(
                _error_event("not_recording", "recording_not_active")
            )
            return None
        async with session.op_lock:
            current = self._session_for_connection(connection)
            if (
                connection.closed
                or connection.closing
                or session.deleted
                or session.paused
                or not session.active
                or current is not session
            ):
                await connection.send_event(
                    _error_event("not_recording", "recording_not_active")
                )
                return None
            if data and not self._cost_limiter.try_admit_stt_bytes(
                connection.user_id, len(data)
            ):
                await connection.send_event(
                    _error_event("stt_quota_exceeded", "stt_quota_exceeded")
                )
                return 1008
            now = self._monotonic()
            is_file_upload = session.input_source == "file"
            if is_file_upload:
                session.upload_received_bytes += len(data)
                if (
                    session.upload_expected_bytes is not None
                    and session.upload_received_bytes > session.upload_expected_bytes
                ):
                    await connection.send_event(
                        _error_event("invalid_audio", "upload_size_mismatch")
                    )
                    return 1008
                if session.upload_received_bytes > MAX_UPLOAD_AUDIO_BYTES:
                    await connection.send_event(
                        _error_event("upload_too_large", "upload_audio_too_large")
                    )
                    return 1008
            session.rate_bytes += len(data)
            elapsed = max(0.0, now - session.rate_started_at)
            rate_factor = (
                UPLOAD_RATE_LIMIT_FACTOR if is_file_upload else RATE_LIMIT_FACTOR
            )
            grace_s = (
                UPLOAD_RATE_LIMIT_GRACE_S if is_file_upload else RATE_LIMIT_GRACE_S
            )
            allowed_bytes = (elapsed * rate_factor + grace_s) * PCM_BYTES_PER_SECOND
            if session.rate_bytes > allowed_bytes:
                logger.warning(
                    "audio_rate_limit doc_id=%s source=%s",
                    doc_id,
                    session.input_source,
                )
                return 1008
            session.last_audio_at = now
            try:
                events = session.segmenter.feed(data)
                await self._process_events(session, events)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "audio_pipeline_error doc_id=%s code=%s",
                    doc_id,
                    type(exc).__name__,
                )
        return None

    async def _process_events(
        self,
        session: RecordingSession,
        events: list[SegmenterEvent],
    ) -> asyncio.Task[None] | None:
        last_task: asyncio.Task[None] | None = None
        for event in events:
            if session.deleted or self._shutting_down:
                break
            if event.type == "speech_start":
                if event.segment_id is None:
                    continue
                if session.generation is None:
                    session.generation = UtteranceGeneration(
                        onset_at=self._wall_clock()
                    )
                job_onset = self._wall_clock()
                new_job = SegmentJob(
                    segment_id=event.segment_id,
                    session=session,
                    connection=session.owner,
                    generation=session.generation,
                    onset_at=job_onset,
                    client=session.stt_client,
                )
                if session.streaming_supported:
                    try:
                        new_job.stream = session.stt_client.open_stream()
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        new_job.stream_error = exc
                        logger.warning(
                            "stream_open_failed doc_id=%s segment_id=%s code=%s",
                            session.doc_id,
                            new_job.segment_id,
                            type(exc).__name__,
                        )
                session.active_jobs[new_job.segment_id] = new_job
                await session.owner.send_event(
                    {
                        "type": "vad",
                        "speech": True,
                        "session_id": session.session_id,
                    }
                )
            elif event.type == "audio":
                if event.segment_id is None:
                    continue
                audio_job = session.active_jobs.get(event.segment_id)
                if audio_job is None:
                    continue
                pcm = event.pcm or b""
                if not pcm:
                    continue
                audio_job.pcm.extend(pcm)
                if audio_job.stream is not None and audio_job.stream_error is None:
                    try:
                        await audio_job.stream.send_pcm(pcm)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        audio_job.stream_error = exc
                        stream = audio_job.stream
                        audio_job.stream = None
                        await self._abort_stream_quiet(stream)
                        logger.info(
                            "stream_send_failed doc_id=%s segment_id=%s code=%s",
                            session.doc_id,
                            audio_job.segment_id,
                            type(exc).__name__,
                        )
            elif event.type == "segment_end":
                ended_job = (
                    session.active_jobs.pop(event.segment_id, None)
                    if event.segment_id is not None
                    else None
                )
                await session.owner.send_event(
                    {
                        "type": "vad",
                        "speech": False,
                        "session_id": session.session_id,
                    }
                )
                if ended_job is not None:
                    task = asyncio.create_task(
                        self._transcribe_job(ended_job),
                        name=f"scribe-stt-{session.doc_id}-{ended_job.segment_id}",
                    )
                    ended_job.transcription_task = task
                    session.job_tasks.add(task)

                    def _discard(
                        done: asyncio.Task[SegmentResult | None],
                        owner: RecordingSession = session,
                    ) -> None:
                        owner.job_tasks.discard(done)

                    task.add_done_callback(_discard)
                    last_task = self._enqueue_ordered(
                        session.doc_id,
                        partial(self._finalize_segment, ended_job),
                    )
            elif event.type == "flush":
                generation = session.generation
                session.generation = None
                if generation is not None:
                    logger.info(
                        "utterance_flush_trigger doc_id=%s reason=%s",
                        session.doc_id,
                        event.reason or "unknown",
                    )
                    last_task = self._enqueue_ordered(
                        session.doc_id,
                        partial(self._flush_generation, session, generation),
                    )
        return last_task

    async def _backstop_loop(self, session: RecordingSession) -> None:
        try:
            while (
                session.active
                and not session.paused
                and not session.deleted
                and not self._shutting_down
            ):
                deadline = session.last_audio_at + session.pause_s + BACKSTOP_EXTRA_S
                delay = deadline - self._monotonic()
                if delay > 0:
                    await self._sleep(delay)
                    continue
                async with session.op_lock:
                    if (
                        not session.active
                        or session.paused
                        or session.deleted
                        or self._shutting_down
                    ):
                        break
                    events = session.segmenter.flush("backstop")
                    if events:
                        await self._process_events(session, events)
                    session.last_audio_at = self._monotonic()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "backstop_error doc_id=%s code=%s",
                session.doc_id,
                type(exc).__name__,
            )

    async def _handle_disconnect(self, connection: ConnectionState) -> None:
        doc_id = connection.doc_id
        drain_task: asyncio.Task[None] | None = None
        async with self._doc_lock(doc_id):
            await self._remove_connection(connection)
            await connection.close(None)
            session = self._session_for_connection(connection)
            if session is not None and session.active and not session.deleted:
                session_id = session.session_id
                async with session.op_lock:
                    await self._cancel_task(session.backstop_task)
                    session.backstop_task = None
                    events = session.segmenter.disconnect()
                    last_task = await self._process_events(session, events)
                    session.active = False
                    session.paused = False
                    self._remove_session(session)
                    drain_task = last_task or self._tails.get(doc_id)
                self.hub.publish(doc_id, self._document_state_event(doc_id))
                logger.info(
                    "recording_disconnected doc_id=%s session_id=%s",
                    doc_id,
                    session_id,
                )
            else:
                if connection.session_id is not None:
                    connection.session_id = None
                drain_task = self._tails.get(doc_id)
        if (
            drain_task is not None
            and not self._shutting_down
            and self.disconnect_drain_timeout > 0
        ):
            try:
                await asyncio.wait_for(
                    asyncio.shield(drain_task),
                    timeout=self.disconnect_drain_timeout,
                )
            except (TimeoutError, asyncio.CancelledError):
                pass
            except Exception:
                pass

    async def handle_disconnect(self, connection: ConnectionState) -> None:
        try:
            await self._handle_disconnect(connection)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "disconnect_error doc_id=%s connection_id=%s code=%s",
                connection.doc_id,
                connection.id,
                type(exc).__name__,
            )

    async def close_document(self, doc_id: int) -> None:
        """Close sockets 4410, stop recording, and contain in-flight work."""
        try:
            async with self._doc_lock(doc_id):
                sessions_map = self._sessions.pop(doc_id, None)
                sessions = list(sessions_map.values()) if sessions_map else []
                connections = list(self._connections.pop(doc_id, set()))
                self._replica_epoch[doc_id] = (
                    self._replica_epoch.get(doc_id, 0) + 1
                )
                auto_task = self._auto_proofread_tasks.pop(doc_id, None)
                was_recording = any(
                    session.active and not session.deleted
                    for session in sessions
                )
                streams: list[SttStreamLike] = []
                tasks: list[asyncio.Task[SegmentResult | None]] = []
                for session in sessions:
                    session.deleted = True
                    session.active = False
                    session.paused = False
                    if session.owner.session_id == session.session_id:
                        session.owner.session_id = None
                    await self._cancel_task(session.backstop_task)
                    session.backstop_task = None
                    for job in list(session.active_jobs.values()):
                        if job.stream is not None:
                            streams.append(job.stream)
                            job.stream = None
                        job.pcm.clear()
                    session.active_jobs.clear()
                    session_tasks = list(session.job_tasks)
                    for task in session_tasks:
                        task.cancel()
                    tasks.extend(session_tasks)
                if was_recording:
                    self.hub.publish(
                        doc_id,
                        document_state_event(
                            False,
                            False,
                            active_sessions=0,
                            paused_sessions=0,
                        ),
                    )
            await self._cancel_task(auto_task)
            if streams:
                with contextlib.suppress(TimeoutError, asyncio.CancelledError):
                    await asyncio.wait_for(
                        asyncio.gather(
                            *(self._abort_stream_quiet(stream) for stream in streams),
                            return_exceptions=True,
                        ),
                        timeout=1.0,
                    )
            if tasks:
                with contextlib.suppress(TimeoutError, asyncio.CancelledError):
                    await asyncio.wait_for(
                        asyncio.gather(*tasks, return_exceptions=True),
                        timeout=1.0,
                    )
            if connections:
                await asyncio.gather(
                    *(
                        connection.close(4410, timeout=1.0)
                        for connection in connections
                    ),
                    return_exceptions=True,
                )
            logger.info(
                "document_scribing_closed doc_id=%s sockets=%s sessions=%s",
                doc_id,
                len(connections),
                len(sessions),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "document_scribing_close_error doc_id=%s code=%s",
                doc_id,
                type(exc).__name__,
            )

    async def shutdown(self) -> None:
        """Stop all recordings/sockets and cancel in-flight tasks safely."""
        if self._shutdown_done:
            return
        self._shutting_down = True
        self._shutdown_done = True
        connections = [
            connection
            for items in self._connections.values()
            for connection in items
        ]
        sessions = [
            session
            for doc_sessions in self._sessions.values()
            for session in doc_sessions.values()
        ]
        active_docs = sorted(
            {
                session.doc_id
                for session in sessions
                if session.active and not session.deleted
            }
        )
        self._connections.clear()
        self._sessions.clear()
        job_tasks: list[asyncio.Task[SegmentResult | None]] = []
        streams: list[SttStreamLike] = []
        for doc_id in active_docs:
            self.hub.publish(
                doc_id,
                document_state_event(
                    False,
                    False,
                    active_sessions=0,
                    paused_sessions=0,
                ),
            )
        for connection in connections:
            connection.session_id = None
        for session in sessions:
            session.deleted = True
            session.active = False
            session.paused = False
            await self._cancel_task(session.backstop_task)
            session.backstop_task = None
            for job in list(session.active_jobs.values()):
                if job.stream is not None:
                    streams.append(job.stream)
                    job.stream = None
                job.pcm.clear()
            session.active_jobs.clear()
            for task in list(session.job_tasks):
                task.cancel()
                job_tasks.append(task)
        tails = list(self._tails.values())
        self._tails.clear()
        for task in tails:
            task.cancel()
        auto_tasks = list(self._auto_proofread_tasks.values())
        self._auto_proofread_tasks.clear()
        for task in auto_tasks:
            task.cancel()

        async def _cleanup() -> None:
            tasks: list[Awaitable[Any]] = [
                connection.close(1001, timeout=1.0) for connection in connections
            ]
            tasks.extend(self._abort_stream_quiet(stream) for stream in streams)
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

        with contextlib.suppress(TimeoutError, asyncio.CancelledError):
            await asyncio.wait_for(_cleanup(), timeout=2.0)
        pending = [*tails, *job_tasks, *auto_tasks]
        if pending:
            with contextlib.suppress(TimeoutError, asyncio.CancelledError):
                await asyncio.wait_for(
                    asyncio.gather(*pending, return_exceptions=True),
                    timeout=2.0,
                )
        self._doc_locks.clear()
        logger.info(
            "scribing_shutdown sockets=%s sessions=%s",
            len(connections),
            len(sessions),
        )

    def _enqueue_ordered(
        self,
        doc_id: int,
        step: Callable[[], Awaitable[None]],
    ) -> asyncio.Task[None]:
        previous = self._tails.get(doc_id)

        async def _run() -> None:
            if previous is not None:
                try:
                    await previous
                except asyncio.CancelledError:
                    pass
                except Exception:
                    pass
            try:
                await step()
            except asyncio.CancelledError:
                logger.info("finalize_cancelled doc_id=%s", doc_id)
            except Exception as exc:
                logger.warning(
                    "finalize_error doc_id=%s code=%s",
                    doc_id,
                    type(exc).__name__,
                )

        task = asyncio.create_task(_run(), name=f"scribe-finalize-{doc_id}")

        def _done(done: asyncio.Task[None]) -> None:
            if self._tails.get(doc_id) is done:
                self._tails.pop(doc_id, None)

        task.add_done_callback(_done)
        self._tails[doc_id] = task
        return task

    async def _finish_file_upload(self, session: RecordingSession) -> None:
        if session.deleted or self._shutting_down:
            return
        await session.owner.send_event(
            {
                "type": "upload_complete",
                "utterance_ids": list(session.upload_utterance_ids),
                "session_id": session.session_id,
            }
        )

    async def _finalize_segment(self, job: SegmentJob) -> None:
        session = job.session
        if session.deleted or self._shutting_down:
            return
        task = job.transcription_task
        result: SegmentResult | None = None
        if task is not None:
            try:
                result = await task
            except asyncio.CancelledError:
                if session.deleted or self._shutting_down:
                    return
                result = None
            except Exception:
                result = None
        if session.deleted or self._shutting_down or result is None:
            return
        text = (result.text or "").strip()
        if not text:
            return
        await self._append_generation(
            session,
            job.generation,
            text,
            job.onset_at,
        )

    async def _transcribe_job(
        self, job: SegmentJob
    ) -> SegmentResult | None:
        session = job.session
        stream = job.stream
        job.stream = None
        stream_error = job.stream_error
        try:
            if session.deleted or self._shutting_down:
                await self._abort_stream_quiet(stream)
                return None
            if stream_error is not None:
                await self._abort_stream_quiet(stream)
                if session.deleted or self._shutting_down:
                    return None
                return await self._stream_failure_result(job, stream_error)
            if stream is not None:
                try:
                    text = await stream.finish()
                    return SegmentResult(text=text)
                except asyncio.CancelledError:
                    await self._abort_stream_quiet(stream)
                    return None
                except Exception as exc:
                    await self._abort_stream_quiet(stream)
                    if session.deleted or self._shutting_down:
                        return None
                    return await self._stream_failure_result(job, exc)
            return await self._batch_result(job)
        except asyncio.CancelledError:
            await self._abort_stream_quiet(stream)
            return None
        except Exception as exc:
            await self._abort_stream_quiet(stream)
            logger.warning(
                "transcribe_unexpected doc_id=%s segment_id=%s code=%s",
                session.doc_id,
                job.segment_id,
                type(exc).__name__,
            )
            if not session.deleted and not self._shutting_down:
                await self._emit_stt_error(
                    job.connection, "stt_failed", "transcription_failed"
                )
            return None

    async def _stream_failure_result(
        self, job: SegmentJob, exc: BaseException
    ) -> SegmentResult | None:
        session = job.session
        if session.deleted or self._shutting_down:
            return None
        if _is_auth_error(exc):
            await self._emit_stt_error(
                job.connection, "stt_auth", "stt_authentication_failed"
            )
            return None
        if isinstance(exc, SttStreamError) and not exc.fallback:
            logger.info(
                "stream_failed_no_fallback doc_id=%s segment_id=%s code=%s",
                session.doc_id,
                job.segment_id,
                exc.code,
            )
            await self._emit_stt_error(
                job.connection, "stt_failed", "transcription_failed"
            )
            return None
        logger.info(
            "stream_fallback_to_batch doc_id=%s segment_id=%s code=%s",
            session.doc_id,
            job.segment_id,
            type(exc).__name__,
        )
        return await self._batch_result(job)

    async def _batch_result(self, job: SegmentJob) -> SegmentResult | None:
        session = job.session
        if session.deleted or self._shutting_down:
            return None
        pcm = bytes(job.pcm)
        if not pcm:
            return SegmentResult(text="")
        try:
            text = await job.client.transcribe_batch(wav_wrap(pcm))
            return SegmentResult(text=text)
        except asyncio.CancelledError:
            return None
        except SttAuthError:
            if not session.deleted and not self._shutting_down:
                await self._emit_stt_error(
                    job.connection, "stt_auth", "stt_authentication_failed"
                )
            return None
        except SttError as exc:
            code = "stt_auth" if exc.code == "stt_auth" else "stt_failed"
            detail = (
                "stt_authentication_failed"
                if code == "stt_auth"
                else "transcription_failed"
            )
            if not session.deleted and not self._shutting_down:
                await self._emit_stt_error(job.connection, code, detail)
            return None
        except Exception as exc:
            logger.warning(
                "stt_batch_failed doc_id=%s segment_id=%s code=%s",
                session.doc_id,
                job.segment_id,
                type(exc).__name__,
            )
            if not session.deleted and not self._shutting_down:
                await self._emit_stt_error(
                    job.connection, "stt_failed", "transcription_failed"
                )
            return None

    async def _emit_stt_error(
        self, connection: ConnectionState, code: str, detail: str
    ) -> None:
        await connection.send_event(_error_event(code, detail))

    async def _append_generation(
        self,
        session: RecordingSession,
        generation: UtteranceGeneration,
        text: str,
        segment_onset_at: datetime,
    ) -> None:
        if session.deleted or self._shutting_down:
            return
        piece = text.strip()
        if not piece:
            return
        existing = generation.text.strip()
        separator = " " if existing and piece else ""
        combined = f"{existing}{separator}{piece}".strip()
        if not combined:
            return
        if len(combined) <= MAX_UTTERANCE_CHARS:
            await self._write_generation_text(
                session,
                generation,
                combined,
                segment_onset_at,
            )
            return

        remaining = combined
        while remaining:
            if len(remaining) <= MAX_UTTERANCE_CHARS:
                await self._write_generation_text(
                    session,
                    generation,
                    remaining,
                    segment_onset_at,
                )
                return
            head = remaining[:MAX_UTTERANCE_CHARS].rstrip()
            remainder = remaining[MAX_UTTERANCE_CHARS:].lstrip()
            if head:
                wrote = await self._write_generation_text(
                    session,
                    generation,
                    head,
                    segment_onset_at,
                )
                if not wrote:
                    return
            if session.deleted or self._shutting_down:
                return
            if generation.utterance_id is not None:
                utterance_id = generation.utterance_id
                generation.utterance_id = None
                generation.text = ""
                await self._flush_utterance_by_id(session, utterance_id)
            if session.deleted or self._shutting_down:
                return
            remaining = remainder

    async def _write_generation_text(
        self,
        session: RecordingSession,
        generation: UtteranceGeneration,
        new_text: str,
        segment_onset_at: datetime,
    ) -> bool:
        if session.deleted or self._shutting_down:
            return False
        sessions = self._sessions_factory()
        if generation.utterance_id is None:
            started_at = (
                segment_onset_at
                if generation.started_once
                else generation.onset_at
            )
            try:
                async with sessions() as db_session:
                    seq = await documents_service.allocate_utterance_seq(
                        db_session, session.doc_id
                    )
                    utterance = Utterance(
                        document_id=session.doc_id,
                        seq=seq,
                        kind="speech",
                        status="collecting",
                        text=new_text,
                        started_at=started_at,
                        ended_at=None,
                    )
                    db_session.add(utterance)
                    await db_session.flush()
                    await db_session.commit()
                    utterance_id = int(utterance.id)
                    event = utterance_event(utterance, [])
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "utterance_create_error doc_id=%s code=%s",
                    session.doc_id,
                    type(exc).__name__,
                )
                return False
            generation.utterance_id = utterance_id
            generation.text = new_text
            generation.started_once = True
            if (
                session.input_source == "file"
                and utterance_id not in session.upload_utterance_ids
            ):
                session.upload_utterance_ids.append(utterance_id)
            self.hub.publish(session.doc_id, event)
            logger.info(
                "utterance_created doc_id=%s utterance_id=%s seq=%s chars=%s",
                session.doc_id,
                utterance_id,
                utterance.seq,
                len(new_text),
            )
            self._replica_epoch[session.doc_id] = (
                self._replica_epoch.get(session.doc_id, 0) + 1
            )
            await self._cancel_auto_proofread(session.doc_id)
            return True

        utterance_id = generation.utterance_id
        try:
            async with sessions() as db_session:
                existing_utterance = await db_session.get(Utterance, utterance_id)
                if (
                    existing_utterance is None
                    or existing_utterance.document_id != session.doc_id
                    or existing_utterance.status != "collecting"
                ):
                    await db_session.rollback()
                    return False
                existing_utterance.text = new_text
                await db_session.commit()
                event = utterance_event(existing_utterance, [])
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "utterance_append_error doc_id=%s utterance_id=%s code=%s",
                session.doc_id,
                utterance_id,
                type(exc).__name__,
            )
            return False
        generation.text = new_text
        self.hub.publish(session.doc_id, event)
        logger.info(
            "utterance_appended doc_id=%s utterance_id=%s chars=%s",
            session.doc_id,
            utterance_id,
            len(new_text),
        )
        return True

    async def _flush_generation(
        self,
        session: RecordingSession,
        generation: UtteranceGeneration,
    ) -> None:
        if session.deleted or self._shutting_down:
            return
        utterance_id = generation.utterance_id
        generation.utterance_id = None
        generation.text = ""
        if utterance_id is None:
            return
        await self._flush_utterance_by_id(session, utterance_id)

    async def _flush_utterance_by_id(
        self, session: RecordingSession, utterance_id: int
    ) -> bool:
        if session.deleted or self._shutting_down:
            return False
        admitted = self._cost_limiter.try_admit_llm(session.owner.user_id, 1)
        update_values: dict[str, Any] = {
            "status": "pending" if admitted else "failed",
            "ended_at": self._wall_clock(),
        }
        if not admitted:
            update_values["error_code"] = "quota_exceeded"
            update_values["error_detail"] = None
        sessions = self._sessions_factory()
        updated: Utterance | None = None
        try:
            async with sessions() as db_session:
                result = await db_session.execute(
                    update(Utterance)
                    .where(
                        Utterance.id == utterance_id,
                        Utterance.document_id == session.doc_id,
                        Utterance.status == "collecting",
                    )
                    .values(**update_values)
                    .execution_options(synchronize_session=False)
                )
                rowcount = cast(CursorResult[Any], result).rowcount
                if rowcount != 1:
                    await db_session.rollback()
                    return False
                updated = await db_session.get(
                    Utterance, utterance_id, populate_existing=True
                )
                if updated is None:
                    await db_session.rollback()
                    return False
                await db_session.commit()
                event = utterance_event(updated, [])
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "utterance_flush_error doc_id=%s utterance_id=%s code=%s",
                session.doc_id,
                utterance_id,
                type(exc).__name__,
            )
            return False
        self.hub.publish(session.doc_id, event)
        if not admitted:
            logger.info(
                "utterance_flush_quota_exceeded doc_id=%s utterance_id=%s",
                session.doc_id,
                utterance_id,
            )
            return True
        self._wake_worker(session.doc_id)
        logger.info(
            "utterance_flushed doc_id=%s utterance_id=%s",
            session.doc_id,
            utterance_id,
        )
        await self._arm_auto_proofread(session)
        return True

    async def _abort_stream_quiet(self, stream: SttStreamLike | None) -> None:
        if stream is None:
            return
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await stream.abort()

    async def _cancel_auto_proofread(self, doc_id: int) -> None:
        task = self._auto_proofread_tasks.pop(doc_id, None)
        await self._cancel_task(task)

    async def _arm_auto_proofread(self, session: RecordingSession) -> None:
        doc_id = session.doc_id
        await self._cancel_auto_proofread(doc_id)
        if (
            session.auto_pause_s == 0
            or session.deleted
            or self._shutting_down
        ):
            return
        epoch = self._replica_epoch.get(doc_id, 0)
        deadline = self._monotonic() + session.auto_pause_s
        logger.info(
            "proofread_auto_armed doc_id=%s pause_s=%s",
            doc_id,
            session.auto_pause_s,
        )
        self._auto_proofread_tasks[doc_id] = asyncio.create_task(
            self._run_auto_proofread(session, epoch, deadline),
            name=f"scribe-autoproof-{doc_id}",
        )

    def _speech_active(self, doc_id: int) -> bool:
        for session in self._active_sessions(doc_id):
            if session.active_jobs or session.generation is not None:
                return True
        return False

    async def _run_auto_proofread(
        self, session: RecordingSession, epoch: int, deadline: float
    ) -> None:
        doc_id = session.doc_id
        try:
            while True:
                remaining = deadline - self._monotonic()
                if remaining > 0:
                    await self._auto_proofread_sleep(remaining)
                    continue
                if self._speech_active(doc_id):
                    await self._auto_proofread_sleep(1.0)
                    continue
                break
            self._enqueue_ordered(
                doc_id,
                partial(self._fire_auto_proofread, doc_id, epoch),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "auto_proofread_error doc_id=%s code=%s",
                doc_id,
                type(exc).__name__,
            )
        finally:
            current = asyncio.current_task()
            if self._auto_proofread_tasks.get(doc_id) is current:
                self._auto_proofread_tasks.pop(doc_id, None)

    async def _fire_auto_proofread(self, doc_id: int, epoch: int) -> None:
        try:
            if (
                self._shutting_down
                or self._replica_epoch.get(doc_id, 0) != epoch
            ):
                return
            sessions = self._sessions_factory()
            async with sessions() as db_session:
                result = await worker_service.enqueue_auto_proofread(
                    db_session, doc_id, hub=self.hub
                )
            if result == "enqueued":
                self._wake_worker(doc_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "auto_proofread_error doc_id=%s code=%s",
                doc_id,
                type(exc).__name__,
            )

    async def _cancel_task(self, task: asyncio.Task[Any] | None) -> None:
        if task is None:
            return
        if not task.done():
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task


scribing_service = ScribingService()


async def close_document(doc_id: int) -> None:
    await scribing_service.close_document(doc_id)


async def shutdown() -> None:
    await scribing_service.shutdown()


__all__ = [
    "BACKSTOP_EXTRA_S",
    "MAX_BINARY_FRAME_BYTES",
    "MAX_TEXT_FRAME_BYTES",
    "MAX_UTTERANCE_CHARS",
    "PCM_BYTES_PER_SECOND",
    "ScribingError",
    "ScribingService",
    "close_document",
    "origin_allowed",
    "scribing_service",
    "shutdown",
]
