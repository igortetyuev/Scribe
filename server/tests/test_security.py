import asyncio
from typing import Any

import pytest
from conftest import AUTH_COOKIE_NAME, TEST_SESSION_TOKEN
from httpx import ASGITransport, AsyncClient

from scribe.app import create_app
from scribe.config import get_settings
from scribe.security import MAX_BODY_BYTES

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}


def _key_body(total_length: int) -> bytes:
    prefix = b'{"api_key":"'
    suffix = b'"}'
    padding = total_length - len(prefix) - len(suffix)
    assert padding >= 0
    return prefix + b"a" * padding + suffix


def _chunks(body: bytes, chunk_size: int = 256 * 1024) -> list[bytes]:
    return [body[i : i + chunk_size] for i in range(0, len(body), chunk_size)]


async def _call_asgi(
    app: Any,
    method: str,
    path: str,
    headers: dict[str, str],
    chunks: list[bytes],
) -> tuple[int, bytes]:
    raw_headers = [
        (key.lower().encode("latin-1"), value.encode("latin-1"))
        for key, value in headers.items()
    ]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "root_path": "",
        "headers": raw_headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8765),
    }
    index = 0

    async def receive() -> dict[str, Any]:
        nonlocal index
        if index < len(chunks):
            body = chunks[index]
            more = index < len(chunks) - 1
            index += 1
            return {"type": "http.request", "body": body, "more_body": more}
        return {"type": "http.disconnect"}

    status_code = 0
    body_parts: list[bytes] = []

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
        elif message["type"] == "http.response.body":
            body_parts.append(message.get("body", b""))

    await app(scope, receive, send)
    return status_code, b"".join(body_parts)


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
async def test_missing_csrf_header_rejected(client: AsyncClient, method: str) -> None:
    response = await client.request(
        method,
        "/api/settings",
        headers={"Content-Type": "application/json"},
        content=b"{}",
    )
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "csrf_required"


async def test_wrong_csrf_header_rejected(client: AsyncClient) -> None:
    response = await client.put(
        "/api/settings",
        headers={"X-Scribe": "0", "Content-Type": "application/json"},
        content=b"{}",
    )
    assert response.status_code == 403


async def test_get_is_unaffected_by_csrf(client: AsyncClient) -> None:
    response = await client.get("/api/settings")
    assert response.status_code == 200
    health = await client.get("/api/healthz")
    assert health.status_code == 200


async def test_json_content_type_enforced(client: AsyncClient) -> None:
    wrong = await client.put(
        "/api/settings",
        headers={"X-Scribe": "1", "Content-Type": "text/plain"},
        content=b"{}",
    )
    assert wrong.status_code == 415
    missing = await client.put(
        "/api/settings",
        headers={"X-Scribe": "1", "Content-Type": ""},
        content=b"{}",
    )
    assert missing.status_code == 415
    accepted = await client.put(
        "/api/settings",
        headers={"X-Scribe": "1", "Content-Type": "application/json; charset=utf-8"},
        content=b"{}",
    )
    assert accepted.status_code == 200
    deleted = await client.delete(
        "/api/settings/llm-key",
        headers={"X-Scribe": "1"},
    )
    assert deleted.status_code == 200


async def test_unknown_route_passes_security_after_valid_headers(client: AsyncClient) -> None:
    response = await client.post(
        "/api/does-not-exist",
        headers=JSON_HEADERS,
        content=b"{}",
    )
    assert response.status_code == 404


async def test_bad_host_rejected(client: AsyncClient) -> None:
    bad = await client.get("/api/healthz", headers={"Host": "evil.com"})
    assert bad.status_code == 400
    assert bad.json()["detail"]["code"] == "invalid_host"
    for good_host in ("127.0.0.1:8765", "localhost:8765", "[::1]:8765"):
        response = await client.get("/api/healthz", headers={"Host": good_host})
        assert response.status_code == 200


async def test_allowed_hosts_configurable(
    monkeypatch: pytest.MonkeyPatch, engine: Any
) -> None:
    monkeypatch.setenv("SCRIBE_ALLOWED_HOSTS", "scribe.test,127.0.0.1")
    get_settings.cache_clear()
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        allowed = await client.get("/api/healthz", headers={"Host": "scribe.test"})
        assert allowed.status_code == 200
        denied = await client.get("/api/healthz", headers={"Host": "localhost"})
        assert denied.status_code == 400


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        (MAX_BODY_BYTES - 1, 422),
        (MAX_BODY_BYTES, 422),
        (MAX_BODY_BYTES + 1, 413),
    ],
)
async def test_declared_body_limit_boundaries(
    client: AsyncClient, size: int, expected: int
) -> None:
    response = await client.put(
        "/api/settings/llm-key",
        headers=JSON_HEADERS,
        content=_key_body(size),
    )
    assert response.status_code == expected


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        (MAX_BODY_BYTES, 422),
        (MAX_BODY_BYTES + 1, 413),
    ],
)
async def test_chunked_body_limit_boundaries(
    client: AsyncClient, size: int, expected: int
) -> None:
    app = create_app()
    headers = {
        "Host": "127.0.0.1",
        "X-Scribe": "1",
        "Content-Type": "application/json",
        "Transfer-Encoding": "chunked",
        "Cookie": f"{AUTH_COOKIE_NAME}={TEST_SESSION_TOKEN}",
    }
    status_code, body = await asyncio.wait_for(
        _call_asgi(
            app,
            "PUT",
            "/api/settings/llm-key",
            headers,
            _chunks(_key_body(size)),
        ),
        timeout=10,
    )
    assert status_code == expected
    if expected == 413:
        assert b"body_too_large" in body


# --- Origin validation tests (stage 069 subtask A) ---


async def test_cross_origin_non_get_rejected(client: AsyncClient) -> None:
    """Cross-origin non-GET with valid X-Scribe => 403 origin_rejected."""
    response = await client.put(
        "/api/settings",
        headers={
            "X-Scribe": "1",
            "Content-Type": "application/json",
            "Origin": "http://evil.com",
        },
        content=b"{}",
    )
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "origin_rejected"


async def test_matching_origin_non_get_passes(client: AsyncClient) -> None:
    """Matching Origin/Host non-GET with valid X-Scribe passes origin check."""
    response = await client.put(
        "/api/settings",
        headers={
            "X-Scribe": "1",
            "Content-Type": "application/json",
            "Origin": "http://127.0.0.1",
        },
        content=b"{}",
    )
    assert response.status_code == 200


async def test_missing_origin_non_get_accepted(client: AsyncClient) -> None:
    """Missing Origin + valid X-Scribe remains accepted."""
    response = await client.put(
        "/api/settings",
        headers={
            "X-Scribe": "1",
            "Content-Type": "application/json",
        },
        content=b"{}",
    )
    assert response.status_code == 200


async def test_malformed_origin_rejected(client: AsyncClient) -> None:
    """Malformed Origin rejected."""
    response = await client.put(
        "/api/settings",
        headers={
            "X-Scribe": "1",
            "Content-Type": "application/json",
            "Origin": "not-a-valid-url",
        },
        content=b"{}",
    )
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "origin_rejected"


async def test_loopback_vite_origin_accepted(client: AsyncClient) -> None:
    """Loopback Vite Origin http://127.0.0.1:5173 accepted as existing policy allows."""
    response = await client.put(
        "/api/settings",
        headers={
            "X-Scribe": "1",
            "Content-Type": "application/json",
            "Origin": "http://127.0.0.1:5173",
        },
        content=b"{}",
    )
    assert response.status_code == 200


async def test_get_cross_origin_unaffected(client: AsyncClient) -> None:
    """GET with cross-origin remains unaffected."""
    response = await client.get(
        "/api/settings",
        headers={"Origin": "http://evil.com"},
    )
    assert response.status_code == 200
