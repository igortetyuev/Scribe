"""F-AUTH-REL-006: production uvicorn launch must never install proxy-header rewriting.

These tests capture the exact kwargs ``run_server()`` passes to ``uvicorn.run``,
build the real ``uvicorn.Config`` from them, and prove that even with a hostile
``FORWARDED_ALLOW_IPS="*"`` no ``ProxyHeadersMiddleware`` is installed. They then
exercise the loaded app in-process to prove a direct non-loopback client cannot
spoof throttle identity or secure-transport cookie behavior via ``X-Forwarded-*``.
"""

from __future__ import annotations

from typing import Any

import pytest
import uvicorn
from conftest import TEST_PASSWORD, TEST_PASSWORD_HASH, seed_auth_user
from httpx import ASGITransport, AsyncClient
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from scribe.cli import run_server
from scribe.config import get_settings
from scribe.db import get_sessionmaker

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}
DIRECT_PEER = ("203.0.113.5", 54321)
LOOPBACK_PEER = ("127.0.0.1", 123)
SECURE_USER = "secureuser"
THROTTLE_USER = "throttleuser"
WRONG_PASSWORD = "wrong-password-123"


def _capture_run_server_kwargs(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Any, dict[str, Any]]:
    """Run ``run_server()`` with ``uvicorn.run`` stubbed; return (app, kwargs)."""
    captured: dict[str, Any] = {}

    def fake_run(app: Any, **kwargs: Any) -> None:
        captured["app"] = app
        captured.update(kwargs)

    monkeypatch.setattr(uvicorn, "run", fake_run)
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "*")
    run_server()
    app = captured.pop("app")
    return app, captured


def _wrapper_chain(app: Any) -> list[Any]:
    chain = [app]
    current = app
    while True:
        inner = getattr(current, "app", None)
        if inner is None or inner is current:
            return chain
        chain.append(inner)
        current = inner


def _load_config(app: Any, kwargs: dict[str, Any]) -> uvicorn.Config:
    config = uvicorn.Config(app, **kwargs)
    config.load()
    return config


def test_run_server_passes_proxy_headers_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _app, kwargs = _capture_run_server_kwargs(monkeypatch)
    assert kwargs["proxy_headers"] is False


def test_loaded_app_has_no_proxy_headers_middleware(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, kwargs = _capture_run_server_kwargs(monkeypatch)
    config = _load_config(app, kwargs)
    chain = _wrapper_chain(config.loaded_app)
    assert not any(
        isinstance(item, ProxyHeadersMiddleware) for item in chain
    ), "ProxyHeadersMiddleware installed despite proxy_headers=False"


def test_control_proxy_headers_true_installs_middleware(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guard against a vacuous check: the same kwargs with proxy_headers=True
    must install ProxyHeadersMiddleware under FORWARDED_ALLOW_IPS='*'."""
    app, kwargs = _capture_run_server_kwargs(monkeypatch)
    kwargs["proxy_headers"] = True
    config = _load_config(app, kwargs)
    chain = _wrapper_chain(config.loaded_app)
    assert any(isinstance(item, ProxyHeadersMiddleware) for item in chain)


async def test_direct_non_loopback_client_cannot_spoof_transport_or_throttle(
    monkeypatch: pytest.MonkeyPatch,
    engine: Any,
) -> None:
    monkeypatch.setenv("SCRIBE_PROXY_TOKEN", "test-proxy-token")
    get_settings.cache_clear()
    app, kwargs = _capture_run_server_kwargs(monkeypatch)
    loaded_app = _load_config(app, kwargs).loaded_app

    sessionmaker = get_sessionmaker()
    await seed_auth_user(
        sessionmaker,
        username=SECURE_USER,
        password_hash=TEST_PASSWORD_HASH,
        token="secure-user-session-token-000000000000000000000000000",
    )
    await seed_auth_user(
        sessionmaker,
        username=THROTTLE_USER,
        password_hash=TEST_PASSWORD_HASH,
        token="throttle-user-session-token-00000000000000000000000000",
    )

    transport = ASGITransport(app=loaded_app, client=DIRECT_PEER)
    async with AsyncClient(
        transport=transport, base_url="http://127.0.0.1"
    ) as client:
        # X-Forwarded-Proto: https from a direct non-loopback peer must be
        # ignored: the session cookie must not be marked Secure.
        response = await client.post(
            "/api/auth/login",
            json={"username": SECURE_USER, "password": TEST_PASSWORD},
            headers={**JSON_HEADERS, "X-Forwarded-Proto": "https"},
        )
        assert response.status_code == 200
        set_cookie = response.headers["set-cookie"]
        assert "scribe_session=" in set_cookie
        assert "secure" not in set_cookie.lower()

        # Loopback without proxy token: forwarding headers must be ignored.
        loopback_transport = ASGITransport(app=loaded_app, client=LOOPBACK_PEER)
        async with AsyncClient(
            transport=loopback_transport, base_url="http://127.0.0.1"
        ) as loopback_client:
            response = await loopback_client.post(
                "/api/auth/login",
                json={"username": SECURE_USER, "password": TEST_PASSWORD},
                headers={**JSON_HEADERS, "X-Forwarded-Proto": "https"},
            )
            assert response.status_code == 200
            assert "secure" not in response.headers["set-cookie"].lower()

        # Loopback with correct proxy token: forwarding headers honored.
        async with AsyncClient(
            transport=loopback_transport, base_url="http://127.0.0.1"
        ) as loopback_client:
            response = await loopback_client.post(
                "/api/auth/login",
                json={"username": SECURE_USER, "password": TEST_PASSWORD},
                headers={
                    **JSON_HEADERS,
                    "X-Scribe-Proxy-Token": "test-proxy-token",
                    "X-Forwarded-Proto": "https",
                },
            )
            assert response.status_code == 200
            assert "secure" in response.headers["set-cookie"].lower()

        # Varying X-Forwarded-For per failed attempt must not bypass the
        # pair throttle: the raw direct peer IP is the only identity.
        for attempt in range(5):
            response = await client.post(
                "/api/auth/login",
                json={"username": THROTTLE_USER, "password": WRONG_PASSWORD},
                headers={
                    **JSON_HEADERS,
                    "X-Forwarded-For": f"198.51.100.{attempt + 1}",
                },
            )
            assert response.status_code == 401

        response = await client.post(
            "/api/auth/login",
            json={"username": THROTTLE_USER, "password": WRONG_PASSWORD},
            headers={**JSON_HEADERS, "X-Forwarded-For": "198.51.100.99"},
        )
        assert response.status_code == 429

        # The throttle recorded failures only under the raw direct peer IP.
        from sqlalchemy import select

        from scribe.models import AuthLoginFailure

        async with sessionmaker() as session:
            failures = (
                await session.execute(
                    select(AuthLoginFailure.ip).where(
                        AuthLoginFailure.username == THROTTLE_USER
                    )
                )
            ).all()
            assert len(failures) == 5
            assert all(row[0] == DIRECT_PEER[0] for row in failures)