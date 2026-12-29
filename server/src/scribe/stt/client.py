"""OpenAI-compatible GigaAM STT client with streaming PCM and batch WAV fallback."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import time
from collections.abc import AsyncIterator
from typing import Literal, NoReturn
from urllib.parse import urlsplit, urlunsplit

import httpx

from scribe.egress import EGRESS_BLOCKED_CODE, EgressBlockedError, assert_egress_allowed
from scribe.text import contains_surrogate

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
CHANNELS = 1
BYTES_PER_SAMPLE = 2
PCM_BYTES_PER_MS = SAMPLE_RATE * BYTES_PER_SAMPLE // 1000
STREAM_PATH = "/audio/transcriptions/stream"
BATCH_PATH = "/audio/transcriptions"
PROBE_TTL_S = 30.0
MAX_RESPONSE_BYTES = 1024 * 1024
MAX_TRANSCRIPT_CHARS = 10_000
DEFAULT_STREAM_CHUNK_MS = 320
DEFAULT_MAX_SEGMENT_S = 25
STREAM_PROBE_TIMEOUT = httpx.Timeout(5.0, connect=3.0)
BASE_URL_SUFFIXES = (
    "/v1/audio/transcriptions/stream",
    "/v1/audio/transcriptions",
    "/audio/transcriptions",
)

_PROBE_CACHE: dict[tuple[str, str], tuple[float, bool]] = {}


class SttError(Exception):
    """Base error carrying the stable API error code."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(detail or code)
        self.code = code
        self.detail = detail


class SttAuthError(SttError):
    def __init__(self, detail: str = "stt_auth") -> None:
        super().__init__("stt_auth", detail)


class SttFailedError(SttError):
    def __init__(self, detail: str = "stt_failed") -> None:
        super().__init__("stt_failed", detail)


class SttStreamError(SttError):
    def __init__(
        self,
        detail: str = "stream_failed",
        *,
        status_code: int | None = None,
        fallback: bool = True,
        code_override: str | None = None,
    ) -> None:
        is_auth = status_code in {401, 403}
        code = code_override if code_override is not None else (
            "stt_auth" if is_auth else "stt_stream_failed"
        )
        super().__init__(code, detail)
        self.status_code = status_code
        self.fallback = fallback and not is_auth


def clear_probe_cache() -> None:
    _PROBE_CACHE.clear()


def normalize_stt_base_url(base_url: str) -> str:
    """Normalize an STT base URL to the OpenAI-style /v1 API root."""
    if contains_surrogate(base_url):
        raise ValueError("base_url_invalid")
    raw = base_url.strip().rstrip("/")
    if not raw:
        raise ValueError("base_url_required")
    try:
        parts = urlsplit(raw)
        port = parts.port
        host = parts.hostname
    except ValueError as exc:
        raise ValueError("base_url_invalid") from exc
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"} or not host:
        raise ValueError("base_url_invalid")
    if parts.username is not None or parts.password is not None:
        raise ValueError("base_url_invalid")
    if parts.query or parts.fragment:
        raise ValueError("base_url_invalid")

    host_lower = host.lower()
    host_repr = f"[{host_lower}]" if ":" in host_lower else host_lower
    default_port = 443 if scheme == "https" else 80
    netloc = host_repr if port in (None, default_port) else f"{host_repr}:{port}"

    path = parts.path.rstrip("/")
    for suffix in BASE_URL_SUFFIXES:
        if path.endswith(suffix):
            path = path[: -len(suffix)].rstrip("/")
            break
    while path.endswith("/v1/v1"):
        path = path[:-3].rstrip("/")
    if not path:
        path = "/v1"
    elif path != "/v1" and not path.endswith("/v1"):
        path = f"{path}/v1"
    return urlunsplit((scheme, netloc, path, "", ""))


def wav_wrap(pcm: bytes) -> bytes:
    """Wrap canonical 16 kHz mono s16le PCM in a RIFF/WAVE container."""
    data_len = len(pcm)
    return b"".join(
        (
            b"RIFF",
            (36 + data_len).to_bytes(4, "little"),
            b"WAVEfmt ",
            (16).to_bytes(4, "little"),
            (1).to_bytes(2, "little"),
            CHANNELS.to_bytes(2, "little"),
            SAMPLE_RATE.to_bytes(4, "little"),
            (SAMPLE_RATE * CHANNELS * BYTES_PER_SAMPLE).to_bytes(4, "little"),
            (CHANNELS * BYTES_PER_SAMPLE).to_bytes(2, "little"),
            (8 * BYTES_PER_SAMPLE).to_bytes(2, "little"),
            b"data",
            data_len.to_bytes(4, "little"),
            pcm,
        )
    )


def _clean_transcript(text: str) -> str:
    return text.strip()[:MAX_TRANSCRIPT_CHARS]


def _headers(api_key: str | None, *, content_type: str | None = None) -> dict[str, str]:
    headers: dict[str, str] = {}
    if content_type is not None:
        headers["Content-Type"] = content_type
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _decode_text_payload(raw: bytes, error: type[SttError]) -> str:
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise error("protocol") from exc
    if not isinstance(payload, dict):
        raise error("protocol")
    text = payload.get("text", "")
    if text is None:
        return ""
    if not isinstance(text, str):
        raise error("protocol")
    if contains_surrogate(text):
        raise error("protocol")
    return _clean_transcript(text)


class SttStream:
    """One streaming transcription request with a bounded PCM queue."""

    def __init__(
        self,
        base_url: str,
        *,
        model: str = "gigaam-v4",
        language: str = "ru",
        chunk_ms: int = DEFAULT_STREAM_CHUNK_MS,
        api_key: str | None = None,
        timeout_s: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
        max_queue_chunks: int | None = None,
    ) -> None:
        if chunk_ms <= 0:
            raise ValueError("chunk_ms must be positive")
        self._base_url = normalize_stt_base_url(base_url)
        self._model = model
        self._language = language
        self._api_key = api_key
        self._chunk_ms = chunk_ms
        self._timeout = httpx.Timeout(timeout_s, connect=min(10.0, timeout_s))
        self._transport = transport
        self._chunk_bytes = max(1, PCM_BYTES_PER_MS * chunk_ms)
        if max_queue_chunks is None:
            max_queue_chunks = max(1, math.ceil(DEFAULT_MAX_SEGMENT_S * 1000 / chunk_ms))
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=max_queue_chunks + 2)
        self._pending = bytearray()
        self._finished = False
        self._result: str | None = None
        self._error: SttStreamError | None = None
        self._task = asyncio.create_task(self._run())

    async def send_pcm(self, data: bytes) -> None:
        if self._finished:
            raise SttStreamError("stream_finished", fallback=False)
        if not data:
            return
        self._pending.extend(data)
        while len(self._pending) >= self._chunk_bytes:
            chunk = bytes(self._pending[: self._chunk_bytes])
            del self._pending[: self._chunk_bytes]
            await self._put(chunk)

    def _raise_task_failure(self) -> NoReturn:
        if self._task.cancelled():
            raise SttStreamError("stream_cancelled")
        exc = self._task.exception()
        if isinstance(exc, SttStreamError):
            raise exc
        if exc is not None:
            raise SttStreamError("transport") from exc
        raise SttStreamError("stream_closed_early")

    async def _put(self, item: bytes | None) -> None:
        if self._task.done():
            self._raise_task_failure()
        put_task = asyncio.create_task(self._queue.put(item))
        try:
            done, _ = await asyncio.wait(
                {put_task, self._task},
                return_when=asyncio.FIRST_COMPLETED,
            )
        except asyncio.CancelledError:
            put_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await put_task
            raise
        if put_task in done:
            put_task.result()
            if self._task.done():
                if (
                    item is None
                    and not self._task.cancelled()
                    and self._task.exception() is None
                ):
                    return
                self._raise_task_failure()
            return
        put_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await put_task
        self._raise_task_failure()

    async def finish(self) -> str:
        if self._finished:
            if self._error is not None:
                raise self._error
            return self._result or ""
        self._finished = True
        try:
            if self._pending:
                tail = bytes(self._pending)
                self._pending.clear()
                await self._put(tail)
            await self._put(None)
            result = await self._task
        except SttStreamError as exc:
            self._error = exc
            raise
        except asyncio.CancelledError:
            if self._task.cancelled():
                error = SttStreamError("stream_cancelled")
                self._error = error
                raise error from None
            raise
        except Exception as exc:
            error = SttStreamError("transport")
            self._error = error
            raise error from exc
        self._result = result
        return result

    async def abort(self) -> None:
        self._finished = True
        self._pending.clear()
        if not self._task.done():
            self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await self._task
        while not self._queue.empty():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._queue.get_nowait()

    async def _run(self) -> str:
        async def body() -> AsyncIterator[bytes]:
            while True:
                chunk = await self._queue.get()
                if chunk is None:
                    return
                yield chunk

        params = {"model": self._model, "chunk_ms": str(self._chunk_ms)}
        if self._language:
            params["language"] = self._language
        headers = _headers(
            self._api_key,
            content_type="audio/L16; rate=16000; channels=1",
        )
        url = f"{self._base_url}{STREAM_PATH}"
        try:
            await assert_egress_allowed(url)
        except EgressBlockedError as exc:
            raise SttStreamError(
                EGRESS_BLOCKED_CODE, fallback=False, code_override=EGRESS_BLOCKED_CODE
            ) from exc
        try:
            async with (
                httpx.AsyncClient(
                    timeout=self._timeout,
                    transport=self._transport,
                    follow_redirects=False,
                ) as client,
                client.stream(
                    "POST", url, params=params, headers=headers, content=body()
                ) as response,
            ):
                status = response.status_code
                if status in {401, 403}:
                    raise SttStreamError(
                        f"http_{status}", status_code=status, fallback=False
                    )
                if not 200 <= status < 300:
                    raise SttStreamError(f"http_{status}", status_code=status)
                raw = bytearray()
                async for chunk in response.aiter_bytes():
                    raw.extend(chunk)
                    if len(raw) > MAX_RESPONSE_BYTES:
                        raise SttStreamError("response_too_large", status_code=status)
        except SttStreamError:
            raise
        except (httpx.HTTPError, OSError) as exc:
            raise SttStreamError("transport") from exc
        return _decode_text_payload(bytes(raw), SttStreamError)


class SttClient:
    """STT facade: capability probe, streaming attempt, one batch fallback."""

    def __init__(
        self,
        base_url: str,
        *,
        model: str = "gigaam-v4",
        language: str = "ru",
        chunk_ms: int = DEFAULT_STREAM_CHUNK_MS,
        streaming: Literal["auto", "on", "off"] = "auto",
        api_key: str | None = None,
        timeout_s: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
        max_segment_s: int = DEFAULT_MAX_SEGMENT_S,
    ) -> None:
        if chunk_ms <= 0:
            raise ValueError("chunk_ms must be positive")
        self._base_url = normalize_stt_base_url(base_url)
        self._model = model
        self._language = language
        self._chunk_ms = chunk_ms
        self._streaming = streaming
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._timeout = httpx.Timeout(timeout_s, connect=min(10.0, timeout_s))
        self._transport = transport
        self._max_segment_s = max_segment_s

    async def probe_stream(self) -> bool:
        key = (self._base_url, self._model)
        now = time.monotonic()
        cached = _PROBE_CACHE.get(key)
        if cached is not None and now - cached[0] < PROBE_TTL_S:
            return cached[1]
        url = f"{self._base_url}{STREAM_PATH}"
        headers = _headers(self._api_key)
        try:
            await assert_egress_allowed(url)
        except EgressBlockedError:
            return False
        try:
            async with (
                httpx.AsyncClient(
                    timeout=STREAM_PROBE_TIMEOUT,
                    transport=self._transport,
                    follow_redirects=False,
                ) as client,
                client.stream("GET", url, headers=headers) as response,
            ):
                status = response.status_code
        except (httpx.HTTPError, OSError):
            return False
        if status == 405:
            supported = True
        elif status == 404:
            supported = False
        elif 200 <= status < 300 or status in {400, 401, 403, 411, 415}:
            supported = True
        else:
            supported = False
        _PROBE_CACHE[key] = (now, supported)
        return supported

    def open_stream(self) -> SttStream:
        max_queue_chunks = max(
            1,
            math.ceil(self._max_segment_s * 1000 / self._chunk_ms),
        )
        return SttStream(
            self._base_url,
            model=self._model,
            language=self._language,
            chunk_ms=self._chunk_ms,
            api_key=self._api_key,
            timeout_s=self._timeout_s,
            transport=self._transport,
            max_queue_chunks=max_queue_chunks,
        )

    async def transcribe_batch(self, wav: bytes) -> str:
        data = {"model": self._model}
        if self._language:
            data["language"] = self._language
        headers = _headers(self._api_key)
        url = f"{self._base_url}{BATCH_PATH}"
        try:
            await assert_egress_allowed(url)
        except EgressBlockedError as exc:
            raise SttError(EGRESS_BLOCKED_CODE) from exc
        try:
            async with (
                httpx.AsyncClient(
                    timeout=self._timeout,
                    transport=self._transport,
                    follow_redirects=False,
                ) as client,
                client.stream(
                    "POST",
                    url,
                    data=data,
                    files={"file": ("segment.wav", wav, "audio/wav")},
                    headers=headers,
                ) as response,
            ):
                status = response.status_code
                if status in {401, 403}:
                    raise SttAuthError(f"http_{status}")
                if not 200 <= status < 300:
                    raise SttFailedError(f"http_{status}")
                raw = bytearray()
                async for chunk in response.aiter_bytes():
                    raw.extend(chunk)
                    if len(raw) > MAX_RESPONSE_BYTES:
                        raise SttFailedError("response_too_large")
        except SttError:
            raise
        except (httpx.HTTPError, OSError) as exc:
            raise SttFailedError("transport") from exc
        return _decode_text_payload(bytes(raw), SttFailedError)

    async def _transcribe_batch_pcm(self, pcm: bytes) -> str:
        return await self.transcribe_batch(wav_wrap(pcm))

    async def transcribe(self, pcm: bytes) -> str:
        if not pcm:
            return ""
        if self._streaming == "off":
            return await self._transcribe_batch_pcm(pcm)
        if self._streaming == "auto" and not await self.probe_stream():
            return await self._transcribe_batch_pcm(pcm)

        stream = self.open_stream()
        try:
            await stream.send_pcm(pcm)
            return await stream.finish()
        except SttAuthError:
            await stream.abort()
            raise
        except SttStreamError as exc:
            await stream.abort()
            if exc.code == EGRESS_BLOCKED_CODE:
                raise SttError(EGRESS_BLOCKED_CODE) from exc
            if exc.status_code in {401, 403} or not exc.fallback:
                raise SttAuthError(exc.detail) from exc
        except asyncio.CancelledError:
            await stream.abort()
            raise
        return await self._transcribe_batch_pcm(pcm)
