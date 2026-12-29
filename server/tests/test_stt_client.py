import asyncio
import json
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs

import httpx
import pytest

from scribe.stt import client as client_module
from scribe.stt.client import (
    BYTES_PER_SAMPLE,
    CHANNELS,
    MAX_RESPONSE_BYTES,
    MAX_TRANSCRIPT_CHARS,
    SAMPLE_RATE,
    SttAuthError,
    SttClient,
    SttError,
    SttFailedError,
    SttStream,
    SttStreamError,
    clear_probe_cache,
    normalize_stt_base_url,
    wav_wrap,
)


@pytest.fixture(autouse=True)
def _clear_probe_cache() -> Any:
    clear_probe_cache()
    yield
    clear_probe_cache()


class FakeSidecar:
    """In-process ASGI fake gigaamstt sidecar."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.probe_status = 405
        self.stream_status = 200
        self.stream_body = b'{"text": "remote streamed transcript"}'
        self.stream_content_type = "application/json"
        self.batch_status = 200
        self.batch_body = b'{"text": "batch transcript"}'
        self.batch_content_type = "application/json"

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        assert scope["type"] == "http"
        method = str(scope["method"])
        path = str(scope["path"])
        headers = {
            key.decode("latin1").lower(): value.decode("latin1")
            for key, value in scope["headers"]
        }
        record: dict[str, Any] = {
            "method": method,
            "path": path,
            "query": str(scope["query_string"].decode("latin1")),
            "headers": headers,
        }
        self.requests.append(record)

        if method == "GET":
            await self._respond(send, self.probe_status, b"{}", "application/json")
            return

        if path == "/v1/audio/transcriptions/stream":
            record["content_type"] = headers.get("content-type", "")
            chunks: list[bytes] = []
            while True:
                message = await receive()
                if message["type"] != "http.request":
                    continue
                chunk = message.get("body", b"")
                if chunk:
                    chunks.append(bytes(chunk))
                if not message.get("more_body", False):
                    break
            record["chunks"] = chunks
            await self._respond(
                send,
                self.stream_status,
                self.stream_body,
                self.stream_content_type,
            )
            return

        if path == "/v1/audio/transcriptions":
            body_parts: list[bytes] = []
            while True:
                message = await receive()
                if message["type"] != "http.request":
                    continue
                if message.get("body"):
                    body_parts.append(bytes(message["body"]))
                if not message.get("more_body", False):
                    break
            record["body"] = b"".join(body_parts)
            await self._respond(
                send,
                self.batch_status,
                self.batch_body,
                self.batch_content_type,
            )
            return

        await self._respond(send, 404, b"{}", "application/json")

    @staticmethod
    async def _respond(
        send: Any,
        status: int,
        body: bytes,
        content_type: str,
    ) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", content_type.encode("latin1")),
                    (b"content-length", str(len(body)).encode("latin1")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def _client(
    sidecar: FakeSidecar,
    *,
    base_url: str = "http://sidecar",
    streaming: str = "auto",
    chunk_ms: int = 320,
    api_key: str | None = None,
) -> SttClient:
    return SttClient(
        base_url,
        model="gigaam-v4",
        language="ru",
        chunk_ms=chunk_ms,
        streaming=streaming,  # type: ignore[arg-type]
        api_key=api_key,
        transport=httpx.ASGITransport(app=sidecar),
    )


def _posts(sidecar: FakeSidecar, path: str) -> list[dict[str, Any]]:
    return [
        request
        for request in sidecar.requests
        if request["method"] == "POST" and request["path"] == path
    ]


def _gets(sidecar: FakeSidecar) -> list[dict[str, Any]]:
    return [request for request in sidecar.requests if request["method"] == "GET"]


class GatedTransport(httpx.AsyncBaseTransport):
    """Request hangs until released, then fails like a dead sidecar connection."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.started.set()
        await self.release.wait()
        raise httpx.ConnectError("sidecar closed", request=request)


def test_wav_wrap_has_canonical_header_and_payload() -> None:
    pcm = b"\x01\x02\x03\x04"
    wav = wav_wrap(pcm)
    assert wav[:4] == b"RIFF"
    assert int.from_bytes(wav[4:8], "little") == 36 + len(pcm)
    assert wav[8:16] == b"WAVEfmt "
    assert int.from_bytes(wav[16:20], "little") == 16
    assert int.from_bytes(wav[20:22], "little") == 1
    assert int.from_bytes(wav[22:24], "little") == CHANNELS
    assert int.from_bytes(wav[24:28], "little") == SAMPLE_RATE
    assert int.from_bytes(wav[28:32], "little") == (
        SAMPLE_RATE * CHANNELS * BYTES_PER_SAMPLE
    )
    assert int.from_bytes(wav[32:34], "little") == CHANNELS * BYTES_PER_SAMPLE
    assert int.from_bytes(wav[34:36], "little") == 8 * BYTES_PER_SAMPLE
    assert wav[36:40] == b"data"
    assert int.from_bytes(wav[40:44], "little") == len(pcm)
    assert wav[44:] == pcm


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("http://127.0.0.1:8300", "http://127.0.0.1:8300/v1"),
        ("http://127.0.0.1:8300/", "http://127.0.0.1:8300/v1"),
        ("http://127.0.0.1:8300/v1", "http://127.0.0.1:8300/v1"),
        ("http://127.0.0.1:8300/v1/", "http://127.0.0.1:8300/v1"),
        (
            "http://127.0.0.1:8300/v1/audio/transcriptions/stream/",
            "http://127.0.0.1:8300/v1",
        ),
        ("http://127.0.0.1:8300/v1/audio/transcriptions", "http://127.0.0.1:8300/v1"),
        ("http://127.0.0.1:8300/v1/v1", "http://127.0.0.1:8300/v1"),
        ("http://host/stt", "http://host/stt/v1"),
        ("https://API.Example.com:443/v1", "https://api.example.com/v1"),
    ],
)
def test_normalize_stt_base_url(raw: str, expected: str) -> None:
    assert normalize_stt_base_url(raw) == expected


async def test_stream_chunk_sizing_query_and_content_type() -> None:
    sidecar = FakeSidecar()
    sidecar.stream_body = b'{"text": "  remote streamed transcript  "}'
    client = _client(sidecar, base_url="http://sidecar/v1", chunk_ms=160)
    text = await client.transcribe(b"\x00" * 3000 + b"\x01" * 3000)

    assert text == "remote streamed transcript"
    stream_posts = _posts(sidecar, "/v1/audio/transcriptions/stream")
    assert len(stream_posts) == 1
    request = stream_posts[0]
    assert request["content_type"].startswith("audio/L16")
    assert "rate=16000" in request["content_type"]
    assert "channels=1" in request["content_type"]
    query = parse_qs(request["query"])
    assert query["model"] == ["gigaam-v4"]
    assert query["language"] == ["ru"]
    assert query["chunk_ms"] == ["160"]
    assert [len(chunk) for chunk in request["chunks"]] == [5120, 880]
    assert len(_gets(sidecar)) == 1


@pytest.mark.parametrize(
    "base_url",
    [
        "http://sidecar",
        "http://sidecar/v1",
        "http://sidecar/v1/",
        "http://sidecar/v1/audio/transcriptions/stream/",
    ],
)
async def test_requests_never_duplicate_or_drop_v1(base_url: str) -> None:
    sidecar = FakeSidecar()
    client = _client(sidecar, base_url=base_url, streaming="on")
    await client.transcribe(b"\x00" * 640)
    stream_posts = _posts(sidecar, "/v1/audio/transcriptions/stream")
    assert len(stream_posts) == 1
    assert len(_posts(sidecar, "/v1/v1/audio/transcriptions/stream")) == 0


async def test_probe_405_is_cached_for_30_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sidecar = FakeSidecar()
    sidecar.probe_status = 405
    client = _client(sidecar)
    now = [1000.0]
    monkeypatch.setattr(
        client_module,
        "time",
        SimpleNamespace(monotonic=lambda: now[0]),
    )

    assert await client.probe_stream() is True
    assert await client.probe_stream() is True
    assert len(_gets(sidecar)) == 1

    now[0] += 29.9
    assert await client.probe_stream() is True
    assert len(_gets(sidecar)) == 1

    now[0] += 0.2
    assert await client.probe_stream() is True
    assert len(_gets(sidecar)) == 2


async def test_probe_404_means_unsupported_and_uses_batch() -> None:
    sidecar = FakeSidecar()
    sidecar.probe_status = 404
    sidecar.batch_body = b'{"text": "batch only"}'
    client = _client(sidecar, streaming="auto")

    text = await client.transcribe(b"\x00" * 640)

    assert text == "batch only"
    assert len(_gets(sidecar)) == 1
    assert _posts(sidecar, "/v1/audio/transcriptions/stream") == []
    batch_posts = _posts(sidecar, "/v1/audio/transcriptions")
    assert len(batch_posts) == 1
    assert batch_posts[0]["headers"]["content-type"].startswith("multipart/form-data")
    body = batch_posts[0]["body"]
    assert b"RIFF" in body
    assert b'name="model"' in body
    assert b"gigaam-v4" in body
    assert b'name="language"' in body
    assert b'filename="segment.wav"' in body


async def test_transcribe_batch_sends_multipart_wav() -> None:
    sidecar = FakeSidecar()
    sidecar.batch_body = b'{"text": "batch reply"}'
    wav = wav_wrap(b"\x00" * 640)
    client = _client(sidecar, streaming="off")

    text = await client.transcribe_batch(wav)

    assert text == "batch reply"
    posts = _posts(sidecar, "/v1/audio/transcriptions")
    assert len(posts) == 1
    assert posts[0]["headers"]["content-type"].startswith("multipart/form-data")
    assert wav in posts[0]["body"]


@pytest.mark.parametrize("stream_status", [400, 415, 500, 503])
async def test_stream_http_failure_falls_back_once_to_batch(
    stream_status: int,
) -> None:
    sidecar = FakeSidecar()
    sidecar.stream_status = stream_status
    sidecar.batch_body = b'{"text": "fallback text"}'
    client = _client(sidecar, streaming="on")

    text = await client.transcribe(b"\x00" * 640)

    assert text == "fallback text"
    assert len(_posts(sidecar, "/v1/audio/transcriptions/stream")) == 1
    batch_posts = _posts(sidecar, "/v1/audio/transcriptions")
    assert len(batch_posts) == 1
    assert b"RIFF" in batch_posts[0]["body"]


async def test_stream_finish_protocol_error_falls_back_once() -> None:
    sidecar = FakeSidecar()
    sidecar.stream_body = b"not-json"
    sidecar.batch_body = b'{"text": "recovered"}'
    client = _client(sidecar, streaming="on")

    text = await client.transcribe(b"\x00" * 640)

    assert text == "recovered"
    assert len(_posts(sidecar, "/v1/audio/transcriptions/stream")) == 1
    assert len(_posts(sidecar, "/v1/audio/transcriptions")) == 1


async def test_stream_oversized_response_falls_back_once() -> None:
    sidecar = FakeSidecar()
    sidecar.stream_body = (
        b'{"text":"' + b"a" * (MAX_RESPONSE_BYTES + 10) + b'"}'
    )
    sidecar.batch_body = b'{"text": "capped fallback"}'
    client = _client(sidecar, streaming="on")

    text = await client.transcribe(b"\x00" * 640)

    assert text == "capped fallback"
    assert len(_posts(sidecar, "/v1/audio/transcriptions/stream")) == 1
    assert len(_posts(sidecar, "/v1/audio/transcriptions")) == 1


async def test_batch_surrogate_transcript_raises_stt_failed_protocol() -> None:
    sidecar = FakeSidecar()
    sidecar.batch_body = b'{"text":"bad\\ud800"}'
    client = _client(sidecar, streaming="off")

    with pytest.raises(SttFailedError) as exc_info:
        await client.transcribe(b"\x00" * 640)

    assert exc_info.value.code == "stt_failed"
    assert exc_info.value.detail == "protocol"


async def test_stream_surrogate_falls_back_to_valid_batch() -> None:
    sidecar = FakeSidecar()
    sidecar.stream_body = b'{"text":"bad\\ud800"}'
    sidecar.batch_body = json.dumps({"text": "Recovered 😀"}).encode()
    client = _client(sidecar, streaming="on")

    text = await client.transcribe(b"\x00" * 640)

    assert text == "Recovered 😀"
    assert len(_posts(sidecar, "/v1/audio/transcriptions/stream")) == 1
    assert len(_posts(sidecar, "/v1/audio/transcriptions")) == 1


async def test_stream_and_batch_surrogate_raises_stt_failed_protocol() -> None:
    sidecar = FakeSidecar()
    sidecar.stream_body = b'{"text":"bad\\ud800"}'
    sidecar.batch_body = b'{"text":"also\\udfff"}'
    client = _client(sidecar, streaming="on")

    with pytest.raises(SttFailedError) as exc_info:
        await client.transcribe(b"\x00" * 640)

    assert exc_info.value.code == "stt_failed"
    assert exc_info.value.detail == "protocol"
    assert len(_posts(sidecar, "/v1/audio/transcriptions/stream")) == 1
    assert len(_posts(sidecar, "/v1/audio/transcriptions")) == 1


def test_normalize_stt_base_url_rejects_surrogate() -> None:
    with pytest.raises(ValueError, match="base_url_invalid"):
        normalize_stt_base_url("http://sidecar/" + chr(0xD800))


async def test_stream_and_batch_failure_raises_stt_failed() -> None:
    sidecar = FakeSidecar()
    sidecar.stream_status = 500
    sidecar.batch_status = 500
    client = _client(sidecar, streaming="on")

    with pytest.raises(SttFailedError) as exc_info:
        await client.transcribe(b"\x00" * 640)

    assert exc_info.value.code == "stt_failed"
    assert len(_posts(sidecar, "/v1/audio/transcriptions/stream")) == 1
    assert len(_posts(sidecar, "/v1/audio/transcriptions")) == 1


async def test_batch_only_failure_raises_stt_failed() -> None:
    sidecar = FakeSidecar()
    sidecar.batch_status = 502
    client = _client(sidecar, streaming="off")

    with pytest.raises(SttFailedError) as exc_info:
        await client.transcribe(b"\x00" * 640)

    assert exc_info.value.code == "stt_failed"
    assert _posts(sidecar, "/v1/audio/transcriptions/stream") == []
    assert len(_posts(sidecar, "/v1/audio/transcriptions")) == 1


@pytest.mark.parametrize("auth_status", [401, 403])
async def test_stream_auth_errors_do_not_fall_back(
    auth_status: int,
) -> None:
    sidecar = FakeSidecar()
    sidecar.stream_status = auth_status
    sidecar.batch_body = b'{"text": "should not be used"}'
    client = _client(sidecar, streaming="on", api_key="super-secret-key")

    with pytest.raises(SttAuthError) as exc_info:
        await client.transcribe(b"\x00" * 640)

    assert exc_info.value.code == "stt_auth"
    assert len(_posts(sidecar, "/v1/audio/transcriptions/stream")) == 1
    assert _posts(sidecar, "/v1/audio/transcriptions") == []
    assert "super-secret-key" not in str(exc_info.value)


@pytest.mark.parametrize("auth_status", [401, 403])
async def test_batch_auth_errors_map_to_stt_auth_without_secret_leak(
    auth_status: int,
) -> None:
    sidecar = FakeSidecar()
    sidecar.batch_status = auth_status
    client = _client(sidecar, streaming="off", api_key="super-secret-key")

    with pytest.raises(SttAuthError) as exc_info:
        await client.transcribe(b"\x00" * 640)

    assert exc_info.value.code == "stt_auth"
    assert _posts(sidecar, "/v1/audio/transcriptions/stream") == []
    assert len(_posts(sidecar, "/v1/audio/transcriptions")) == 1
    assert "super-secret-key" not in str(exc_info.value)
    assert (
        _posts(sidecar, "/v1/audio/transcriptions")[0]["headers"]["authorization"]
        == "Bearer super-secret-key"
    )


async def test_transcript_is_stripped_capped_and_empty_means_noise() -> None:
    sidecar = FakeSidecar()
    sidecar.batch_body = json.dumps(
        {"text": "  " + ("я" * (MAX_TRANSCRIPT_CHARS + 500)) + "  "}
    ).encode()
    client = _client(sidecar, streaming="off")

    text = await client.transcribe(b"\x00" * 640)

    assert len(text) == MAX_TRANSCRIPT_CHARS
    assert text == "я" * MAX_TRANSCRIPT_CHARS

    sidecar.batch_body = b'{"text": "   \\n  "}'
    assert await client.transcribe(b"\x00" * 640) == ""


async def test_batch_response_over_cap_raises_stt_failed() -> None:
    sidecar = FakeSidecar()
    sidecar.batch_body = (
        b'{"text":"' + b"a" * (MAX_RESPONSE_BYTES + 10) + b'"}'
    )
    client = _client(sidecar, streaming="off")

    with pytest.raises(SttFailedError) as exc_info:
        await client.transcribe(b"\x00" * 640)

    assert exc_info.value.code == "stt_failed"
    assert exc_info.value.detail == "response_too_large"


async def test_stream_finish_surfaces_stream_error_and_abort_is_safe() -> None:
    sidecar = FakeSidecar()
    sidecar.stream_status = 500
    client = _client(sidecar, streaming="on")
    stream = client.open_stream()
    await stream.send_pcm(b"\x00" * 640)
    with pytest.raises(SttStreamError) as exc_info:
        await stream.finish()
    assert exc_info.value.status_code == 500
    await stream.abort()
    await stream.abort()


async def test_blocked_sender_wakes_when_stream_task_fails() -> None:
    transport = GatedTransport()
    stream = SttStream(
        "http://sidecar",
        chunk_ms=20,
        transport=transport,
        max_queue_chunks=1,
    )
    try:
        await asyncio.wait_for(transport.started.wait(), timeout=0.5)
        await stream.send_pcm(b"\x00" * 640 * 3)
        sender = asyncio.create_task(stream.send_pcm(b"\x00" * 640))
        for _ in range(10):
            await asyncio.sleep(0)
        assert not sender.done()

        transport.release.set()
        with pytest.raises(SttStreamError) as exc_info:
            await asyncio.wait_for(sender, timeout=0.5)
        assert exc_info.value.detail == "transport"
    finally:
        transport.release.set()
        await stream.abort()


async def test_blocked_finish_wakes_when_stream_task_fails() -> None:
    transport = GatedTransport()
    stream = SttStream(
        "http://sidecar",
        chunk_ms=20,
        transport=transport,
        max_queue_chunks=1,
    )
    try:
        await asyncio.wait_for(transport.started.wait(), timeout=0.5)
        await stream.send_pcm(b"\x00" * 640 * 3)
        finisher = asyncio.create_task(stream.finish())
        for _ in range(10):
            await asyncio.sleep(0)
        assert not finisher.done()

        transport.release.set()
        with pytest.raises(SttStreamError) as exc_info:
            await asyncio.wait_for(finisher, timeout=0.5)
        assert exc_info.value.detail == "transport"
    finally:
        transport.release.set()
        await stream.abort()


async def test_cancelled_stream_task_maps_to_stream_error_for_blocked_sender() -> None:
    transport = GatedTransport()
    stream = SttStream(
        "http://sidecar",
        chunk_ms=20,
        transport=transport,
        max_queue_chunks=1,
    )
    try:
        await asyncio.wait_for(transport.started.wait(), timeout=0.5)
        await stream.send_pcm(b"\x00" * 640 * 3)
        sender = asyncio.create_task(stream.send_pcm(b"\x00" * 640))
        for _ in range(10):
            await asyncio.sleep(0)
        assert not sender.done()

        stream._task.cancel()
        with pytest.raises(SttStreamError) as exc_info:
            await asyncio.wait_for(sender, timeout=0.5)
        assert exc_info.value.detail == "stream_cancelled"
    finally:
        transport.release.set()
        await stream.abort()


async def test_stt_batch_egress_private_literal_zero_transport() -> None:
    """Private non-approved literal IP is blocked before any transport call."""
    sidecar = FakeSidecar()
    client = _client(sidecar, base_url="http://192.168.2.1/v1", streaming="off")

    with pytest.raises(SttError) as exc_info:
        await client.transcribe_batch(b"dummy wav")

    error = exc_info.value
    assert error.code == "base_url_egress_blocked"
    assert len(sidecar.requests) == 0


async def test_stt_stream_egress_private_literal_zero_transport() -> None:
    """Private non-approved literal IP is blocked before any transport call."""
    sidecar = FakeSidecar()
    client = _client(sidecar, base_url="http://192.168.2.1/v1", streaming="on")

    stream = client.open_stream()
    with pytest.raises(SttStreamError) as exc_info:
        await stream.finish()

    error = exc_info.value
    assert error.code == "base_url_egress_blocked"
    assert error.fallback is False
    assert len(sidecar.requests) == 0


async def test_stt_probe_egress_private_literal_zero_transport() -> None:
    """Private non-approved literal IP is blocked before any transport call."""
    sidecar = FakeSidecar()
    client = _client(sidecar, base_url="http://192.168.2.1/v1")

    result = await client.probe_stream()

    assert result is False
    assert len(sidecar.requests) == 0


async def test_stt_transcribe_egress_not_misclassified_auth() -> None:
    """Egress blocked error is not misclassified as auth error."""
    sidecar = FakeSidecar()
    client = _client(sidecar, base_url="http://192.168.2.1/v1", streaming="on")

    with pytest.raises(SttError) as exc_info:
        await client.transcribe(b"\x00" * 640)

    error = exc_info.value
    assert error.code == "base_url_egress_blocked"
    assert not isinstance(error, SttAuthError)
    assert len(sidecar.requests) == 0


async def test_stt_batch_redirect_not_followed() -> None:
    """Redirect responses are not followed; exactly one batch POST is made."""
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(302, headers={"Location": "http://192.168.1.100/v1/audio/transcriptions"})

    client = SttClient(
        "http://127.0.0.1/v1",
        model="gigaam-v4",
        language="ru",
        chunk_ms=320,
        streaming="off",  # type: ignore[arg-type]
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(SttFailedError) as exc_info:
        await client.transcribe_batch(b"dummy wav")

    error = exc_info.value
    assert error.code == "stt_failed"
    assert error.detail == "http_302"
    assert len(requests) == 1


async def test_stt_stream_redirect_not_followed() -> None:
    """Redirect responses are not followed; exactly one stream request is made."""
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(302, headers={"Location": "http://192.168.1.100/v1/audio/transcriptions/stream"})

    client = SttClient(
        "http://127.0.0.1/v1",
        model="gigaam-v4",
        language="ru",
        chunk_ms=320,
        streaming="on",  # type: ignore[arg-type]
        transport=httpx.MockTransport(handler),
    )

    stream = client.open_stream()
    with pytest.raises(SttStreamError) as exc_info:
        await stream.finish()

    error = exc_info.value
    assert error.code == "stt_stream_failed"
    assert error.status_code == 302
    assert len(requests) == 1


async def test_stt_egress_loopback_allowed_preserves_auth_classification() -> None:
    """Approved loopback URL preserves auth error classification, not egress."""
    sidecar = FakeSidecar()
    sidecar.batch_status = 401
    client = _client(
        sidecar,
        base_url="http://127.0.0.1/v1",
        streaming="off",
        api_key="super-secret-key",
    )

    with pytest.raises(SttAuthError) as exc_info:
        await client.transcribe_batch(b"dummy wav")

    error = exc_info.value
    assert error.code == "stt_auth"
    assert "super-secret-key" not in str(error)
    batch_posts = _posts(sidecar, "/v1/audio/transcriptions")
    assert len(batch_posts) == 1


async def test_stt_batch_egress_resolver_failure_zero_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hostname resolution failure blocks batch STT before transport."""
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise AssertionError("transport should not be called")

    async def fail_resolve(host: str, port: int) -> list[tuple[object, ...]]:
        raise OSError("resolution failed")

    monkeypatch.setattr("scribe.egress._resolve_host", fail_resolve)
    client = SttClient(
        "http://blocked-resolver.test/v1",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(SttError) as exc_info:
        await client.transcribe_batch(b"dummy wav")

    assert exc_info.value.code == "base_url_egress_blocked"
    assert calls == 0


async def test_stt_probe_redirect_not_followed() -> None:
    """Probe redirect responses are not followed; exactly one GET is made."""
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            302,
            headers={"Location": "http://192.168.1.100/v1/audio/transcriptions/stream"},
        )

    client = SttClient(
        "http://127.0.0.1/v1",
        transport=httpx.MockTransport(handler),
    )
    result = await client.probe_stream()

    assert result is False
    assert len(requests) == 1
    assert requests[0].method == "GET"
