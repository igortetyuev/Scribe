"""Stage 044: HTTP auth, cookie sessions, throttling, admin policy tests."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from conftest import (
    AUTH_COOKIE_NAME,
    TEST_ADMIN_USERNAME,
    TEST_PASSWORD,
    TEST_PASSWORD_HASH,
    TEST_SESSION_TOKEN,
    TEST_USER_USERNAME,
    auth_cookie,
    seed_auth_user,
)
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, select

from scribe import db
from scribe.app import create_app
from scribe.config import get_settings
from scribe.models import AuthSession, User
from scribe.security import MAX_BODY_BYTES
from scribe.services import auth as auth_module
from scribe.services.auth import (
    LoginThrottle,
    create_session,
    forwarded_context,
    token_digest,
)

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}
COOKIE_MAX_AGE = "604800"
MALFORMED_CANARY = "canary-7f3a9c"
MALFORMED_JSON_BODY = b'{"' + MALFORMED_CANARY.encode() + b'": oops-not-json}'


def _scope(
    *,
    client: tuple[str, int] | None = ("127.0.0.1", 1234),
    scheme: str = "http",
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    raw_headers = [
        (key.lower().encode("latin-1"), value.encode("latin-1"))
        for key, value in (headers or {}).items()
    ]
    scope: dict[str, Any] = {
        "type": "http",
        "scheme": scheme,
        "headers": raw_headers,
    }
    if client is not None:
        scope["client"] = client
    return scope


# --- forwarded_context -------------------------------------------------------


def test_forwarded_context_loopback_rightmost_valid_ip() -> None:
    scope = _scope(
        headers={
            "X-Forwarded-For": "203.0.113.9, 198.51.100.7",
            "X-Forwarded-Proto": "https",
        }
    )
    assert forwarded_context(scope) == ("198.51.100.7", True)


def test_forwarded_context_skips_invalid_entries_right_to_left() -> None:
    scope = _scope(headers={"X-Forwarded-For": "garbage, 10.0.0.1, not-an-ip"})
    assert forwarded_context(scope) == ("10.0.0.1", False)


def test_forwarded_context_no_valid_entry_uses_peer() -> None:
    scope = _scope(headers={"X-Forwarded-For": "garbage, ???"})
    assert forwarded_context(scope) == ("127.0.0.1", False)


def test_forwarded_context_non_loopback_ignores_forwarding_headers() -> None:
    scope = _scope(
        client=("203.0.113.5", 999),
        headers={
            "X-Forwarded-For": "198.51.100.7",
            "X-Forwarded-Proto": "https",
        },
    )
    assert forwarded_context(scope) == ("203.0.113.5", False)


def test_forwarded_context_missing_peer_uses_unknown_key() -> None:
    assert forwarded_context(_scope(client=None)) == ("unknown", False)


def test_forwarded_context_auto_scheme_follows_scope() -> None:
    assert forwarded_context(_scope(scheme="https"))[1] is True
    scope = _scope(headers={"X-Forwarded-Proto": "http"})
    assert forwarded_context(scope)[1] is False


# --- LoginThrottle -----------------------------------------------------------


def test_throttle_pair_blocks_sixth_failure() -> None:
    throttle = LoginThrottle()
    for _ in range(LoginThrottle.MAX_PAIR_FAILURES):
        throttle.record_failure("1.2.3.4", "alice", now=100.0)
    assert throttle.is_blocked("1.2.3.4", "alice", now=100.0)
    assert not throttle.is_blocked("1.2.3.4", "bob", now=100.0)


def test_throttle_window_slides() -> None:
    throttle = LoginThrottle()
    for _ in range(LoginThrottle.MAX_PAIR_FAILURES):
        throttle.record_failure("1.2.3.4", "alice", now=100.0)
    assert throttle.is_blocked("1.2.3.4", "alice", now=100.0 + 299.0)
    assert not throttle.is_blocked("1.2.3.4", "alice", now=100.0 + 301.0)


def test_throttle_ip_window_across_usernames() -> None:
    throttle = LoginThrottle()
    for index in range(LoginThrottle.MAX_IP_FAILURES):
        throttle.record_failure("1.2.3.4", f"user{index}", now=100.0)
    assert throttle.is_blocked("1.2.3.4", "fresh", now=100.0)
    assert not throttle.is_blocked("5.6.7.8", "fresh", now=100.0)


def test_throttle_success_clears_only_exact_pair() -> None:
    throttle = LoginThrottle()
    for _ in range(LoginThrottle.MAX_PAIR_FAILURES):
        throttle.record_failure("1.2.3.4", "alice", now=100.0)
    for _ in range(LoginThrottle.MAX_PAIR_FAILURES):
        throttle.record_failure("1.2.3.4", "bob", now=100.0)
    throttle.clear_pair("1.2.3.4", "alice")
    # alice's pair counter is gone; bob's pair counter is untouched.
    assert not throttle.is_blocked("1.2.3.4", "alice", now=100.0)
    assert throttle.is_blocked("1.2.3.4", "bob", now=100.0)
    # the shared IP counter still holds all 10 failures.
    assert len(throttle._ip_failures["1.2.3.4"]) == 10


# --- anonymous access --------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/api/documents"),
        ("GET", "/api/folders"),
        ("GET", "/api/settings"),
        ("GET", "/api/semantic/status"),
        ("GET", "/api/auth/me"),
    ],
)
async def test_anonymous_protected_requests_401(
    anonymous_client: AsyncClient, method: str, path: str
) -> None:
    response = await anonymous_client.request(method, path)
    assert response.status_code == 401
    assert response.json() == {"detail": {"code": "authentication_required"}}


async def test_anonymous_semantic_check_401(anonymous_client: AsyncClient) -> None:
    response = await anonymous_client.post(
        "/api/semantic/check", headers=JSON_HEADERS, json={}
    )
    assert response.status_code == 401
    assert response.json() == {"detail": {"code": "authentication_required"}}


async def test_healthz_public(anonymous_client: AsyncClient) -> None:
    response = await anonymous_client.get("/api/healthz")
    assert response.status_code == 200


async def test_logout_public_without_session(anonymous_client: AsyncClient) -> None:
    response = await anonymous_client.post("/api/auth/logout", headers=JSON_HEADERS)
    assert response.status_code == 204
    assert AUTH_COOKIE_NAME in response.headers.get("set-cookie", "").lower()


# --- login -------------------------------------------------------------------


async def test_login_happy_path_sets_cookie(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    await seed_auth_user(
        db.get_sessionmaker(),
        username=TEST_ADMIN_USERNAME,
        password_hash=TEST_PASSWORD_HASH,
        token="unused-login-token",
    )
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        response = await client.post(
            "/api/auth/login",
            headers=JSON_HEADERS,
            json={"username": TEST_ADMIN_USERNAME, "password": TEST_PASSWORD},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["username"] == TEST_ADMIN_USERNAME
    assert body["is_admin"] is True
    assert isinstance(body["id"], int)
    set_cookie = response.headers["set-cookie"]
    assert set_cookie.startswith(f"{AUTH_COOKIE_NAME}=")
    assert "Path=/" in set_cookie
    assert "HttpOnly" in set_cookie
    assert "SameSite=lax" in set_cookie
    assert f"Max-Age={COOKIE_MAX_AGE}" in set_cookie
    assert "Domain=" not in set_cookie
    assert "Secure" not in set_cookie


@pytest.mark.parametrize(
    ("mode", "base_url", "forwarded", "expect_secure"),
    [
        ("auto", "http://127.0.0.1", None, False),
        ("auto", "https://127.0.0.1", None, True),
        ("auto", "http://127.0.0.1", "https", True),
        ("always", "http://127.0.0.1", None, True),
        ("never", "http://127.0.0.1", None, False),
        ("never", "https://127.0.0.1", None, False),
        ("never", "http://127.0.0.1", "https", False),
    ],
)
async def test_cookie_secure_matrix(
    engine: Any,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    base_url: str,
    forwarded: str | None,
    expect_secure: bool,
) -> None:
    monkeypatch.setenv("SCRIBE_COOKIE_SECURE", mode)
    get_settings.cache_clear()
    await seed_auth_user(
        db.get_sessionmaker(),
        username=TEST_ADMIN_USERNAME,
        password_hash=TEST_PASSWORD_HASH,
        token="unused-login-token",
    )
    app = create_app()
    transport = ASGITransport(app=app)
    headers = dict(JSON_HEADERS)
    if forwarded is not None:
        headers["X-Forwarded-Proto"] = forwarded
    async with AsyncClient(transport=transport, base_url=base_url) as client:
        response = await client.post(
            "/api/auth/login",
            headers=headers,
            json={"username": TEST_ADMIN_USERNAME, "password": TEST_PASSWORD},
        )
    assert response.status_code == 200
    set_cookie = response.headers["set-cookie"]
    assert ("Secure" in set_cookie) is expect_secure


async def test_login_unknown_vs_wrong_vs_passwordless_identical(
    engine: Any, session: Any
) -> None:
    # The wrong-password row must use a real existing user.
    await seed_auth_user(
        db.get_sessionmaker(),
        username=TEST_ADMIN_USERNAME,
        password_hash=TEST_PASSWORD_HASH,
        token="unused-login-token",
    )
    session.add(User(username="passwordless", password_hash=None))
    await session.commit()
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        unknown = await client.post(
            "/api/auth/login",
            headers=JSON_HEADERS,
            json={"username": "ghost", "password": TEST_PASSWORD},
        )
        wrong = await client.post(
            "/api/auth/login",
            headers=JSON_HEADERS,
            json={"username": TEST_ADMIN_USERNAME, "password": "wrong-password"},
        )
        passwordless = await client.post(
            "/api/auth/login",
            headers=JSON_HEADERS,
            json={"username": "passwordless", "password": TEST_PASSWORD},
        )
    assert unknown.status_code == 401
    assert wrong.status_code == 401
    assert passwordless.status_code == 401
    assert unknown.json() == wrong.json() == passwordless.json()
    assert unknown.json() == {"detail": {"code": "invalid_credentials"}}


async def test_login_always_runs_one_verification_attempt(
    engine: Any, session: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unknown/passwordless users must hit the dummy-hash verification path;
    existing users must verify against their stored hash. Proven by spying on
    the hasher's verify calls, not by wall-clock timing."""
    # Pre-warm the lazily cached dummy hash before installing the spy.
    dummy_hash = auth_module._dummy_hash()
    await seed_auth_user(
        db.get_sessionmaker(),
        username=TEST_ADMIN_USERNAME,
        password_hash=TEST_PASSWORD_HASH,
        token="unused-login-token",
    )
    session.add(User(username="passwordless", password_hash=None))
    await session.commit()

    verified_hashes: list[str] = []
    real_hasher = auth_module.ARGON2_HASHER

    class _SpyHasher:
        def verify(self, password_hash: str, password: str) -> bool:
            verified_hashes.append(password_hash)
            return real_hasher.verify(password_hash, password)

    monkeypatch.setattr(auth_module, "ARGON2_HASHER", _SpyHasher())

    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        unknown = await client.post(
            "/api/auth/login",
            headers=JSON_HEADERS,
            json={"username": "ghost", "password": TEST_PASSWORD},
        )
        wrong = await client.post(
            "/api/auth/login",
            headers=JSON_HEADERS,
            json={"username": TEST_ADMIN_USERNAME, "password": "wrong-password"},
        )
        passwordless = await client.post(
            "/api/auth/login",
            headers=JSON_HEADERS,
            json={"username": "passwordless", "password": TEST_PASSWORD},
        )

    # Exactly one verification attempt per login, in request order.
    assert verified_hashes == [dummy_hash, TEST_PASSWORD_HASH, dummy_hash]
    # Response shapes remain identical.
    assert unknown.status_code == wrong.status_code == passwordless.status_code == 401
    assert unknown.json() == wrong.json() == passwordless.json()
    assert unknown.json() == {"detail": {"code": "invalid_credentials"}}


@pytest.mark.parametrize(
    "payload",
    [
        b"{not json",
        b'{"username": "x", "password": "y", "extra": 1}',
        b'{"username": 1, "password": "y"}',
        b'{"username": "x", "password": 2}',
        b'{"username": "x"}',
        b'{"username": "short7", "password": "abc1234"}',
        b'{"username": "ctrl", "password": "bad\\u0001password"}',
    ],
)
async def test_login_invalid_payloads_sanitized_422(
    anonymous_client: AsyncClient, payload: bytes
) -> None:
    response = await anonymous_client.post(
        "/api/auth/login",
        headers=JSON_HEADERS,
        content=payload,
    )
    assert response.status_code == 422
    assert "abc1234" not in response.text
    assert "bad" not in response.text


# --- cookie validation -------------------------------------------------------


async def test_invalid_cookies_indistinguishable_401(
    engine: Any, session: Any
) -> None:
    await seed_auth_user(
        db.get_sessionmaker(),
        username=TEST_ADMIN_USERNAME,
        password_hash=TEST_PASSWORD_HASH,
        token=TEST_SESSION_TOKEN,
    )
    # expired session
    await seed_auth_user(
        db.get_sessionmaker(),
        username="expired-user",
        token="expired-token",
        ttl=timedelta(days=-1),
    )
    # revoked session
    await seed_auth_user(
        db.get_sessionmaker(),
        username="revoked-user",
        token="revoked-token",
    )
    await session.execute(
        delete(AuthSession).where(
            AuthSession.token_digest == token_digest("revoked-token")
        )
    )
    await session.commit()

    app = create_app()
    transport = ASGITransport(app=app)
    bodies = []
    for token in (
        "expired-token",
        "revoked-token",
        "unknown-token",
        "malformed!!",
        "",
    ):
        async with AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1",
            headers=auth_cookie(token),
        ) as client:
            me = await client.get("/api/auth/me")
            docs = await client.get("/api/documents")
        assert me.status_code == 401
        assert docs.status_code == 401
        bodies.append(me.json())
    assert all(body == {"detail": {"code": "authentication_required"}} for body in bodies)


async def test_logout_revokes_presented_session(client: AsyncClient) -> None:
    response = await client.post("/api/auth/logout", headers=JSON_HEADERS)
    assert response.status_code == 204
    me = await client.get("/api/auth/me")
    assert me.status_code == 401


# --- throttling over HTTP ----------------------------------------------------


async def test_login_throttle_pair_and_ip_windows(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        # 5 failures for one pair, 6th blocked even for unknown user.
        for _ in range(5):
            response = await client.post(
                "/api/auth/login",
                headers=JSON_HEADERS,
                json={"username": "alice", "password": "wrong-password"},
            )
            assert response.status_code == 401
        blocked = await client.post(
            "/api/auth/login",
            headers=JSON_HEADERS,
            json={"username": "alice", "password": TEST_PASSWORD},
        )
        assert blocked.status_code == 429
        assert blocked.json() == {"detail": {"code": "too_many_attempts"}}
        # other username on same IP still allowed until IP window.
        other = await client.post(
            "/api/auth/login",
            headers=JSON_HEADERS,
            json={"username": "bob", "password": "wrong-password"},
        )
        assert other.status_code == 401
        # IP window: exactly 20 recorded failures per IP (5 alice + 1 bob +
        # 14 below); every recorded failure is still a 401.
        for index in range(14):
            response = await client.post(
                "/api/auth/login",
                headers=JSON_HEADERS,
                json={"username": f"user{index}", "password": "wrong-password"},
            )
            assert response.status_code == 401
        ip_blocked = await client.post(
            "/api/auth/login",
            headers=JSON_HEADERS,
            json={"username": "carol", "password": "wrong-password"},
        )
        assert ip_blocked.status_code == 429
        assert ip_blocked.json() == {"detail": {"code": "too_many_attempts"}}


async def test_login_success_clears_exact_pair(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    await seed_auth_user(
        db.get_sessionmaker(),
        username=TEST_ADMIN_USERNAME,
        password_hash=TEST_PASSWORD_HASH,
        token="unused-login-token",
    )
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        for _ in range(4):
            await client.post(
                "/api/auth/login",
                headers=JSON_HEADERS,
                json={"username": TEST_ADMIN_USERNAME, "password": "wrong-password"},
            )
        success = await client.post(
            "/api/auth/login",
            headers=JSON_HEADERS,
            json={"username": TEST_ADMIN_USERNAME, "password": TEST_PASSWORD},
        )
        assert success.status_code == 200
        # pair counter cleared: one more failure is not blocked.
        after = await client.post(
            "/api/auth/login",
            headers=JSON_HEADERS,
            json={"username": TEST_ADMIN_USERNAME, "password": "wrong-password"},
        )
        assert after.status_code == 401


async def test_login_throttle_uses_rightmost_xff(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        for _ in range(5):
            await client.post(
                "/api/auth/login",
                headers={**JSON_HEADERS, "X-Forwarded-For": "203.0.113.9, 198.51.100.7"},
                json={"username": "alice", "password": "wrong-password"},
            )
        blocked = await client.post(
            "/api/auth/login",
            headers={**JSON_HEADERS, "X-Forwarded-For": "203.0.113.9, 198.51.100.7"},
            json={"username": "alice", "password": "wrong-password"},
        )
        assert blocked.status_code == 429
        # different rightmost IP is a different bucket.
        other = await client.post(
            "/api/auth/login",
            headers={**JSON_HEADERS, "X-Forwarded-For": "203.0.113.9, 198.51.100.8"},
            json={"username": "alice", "password": "wrong-password"},
        )
        assert other.status_code == 401


# --- password change ---------------------------------------------------------


async def test_password_change_retains_current_revokes_others(
    client: AsyncClient, session: Any
) -> None:
    # extra sessions for the admin user
    admin = await session.scalar(
        select(User).where(User.username == TEST_ADMIN_USERNAME)
    )
    assert admin is not None
    for _ in range(2):
        await create_session(session, admin.id)
    await session.commit()

    response = await client.post(
        "/api/auth/password",
        headers=JSON_HEADERS,
        json={"current_password": TEST_PASSWORD, "new_password": "new-password-456"},
    )
    assert response.status_code == 204

    # current session still valid
    me = await client.get("/api/auth/me")
    assert me.status_code == 200
    # hash changed, other sessions gone
    await session.refresh(admin)
    assert admin.password_hash != TEST_PASSWORD_HASH
    remaining = (
        await session.execute(
            select(AuthSession).where(AuthSession.user_id == admin.id)
        )
    ).scalars().all()
    assert len(remaining) == 1


async def test_password_change_wrong_current_no_write(
    client: AsyncClient, session: Any
) -> None:
    admin = await session.scalar(
        select(User).where(User.username == TEST_ADMIN_USERNAME)
    )
    assert admin is not None
    response = await client.post(
        "/api/auth/password",
        headers=JSON_HEADERS,
        json={"current_password": "wrong-current", "new_password": "new-password-456"},
    )
    assert response.status_code == 401
    assert response.json() == {"detail": {"code": "invalid_current_password"}}
    await session.refresh(admin)
    assert admin.password_hash == TEST_PASSWORD_HASH
    sessions = (
        await session.execute(
            select(AuthSession).where(AuthSession.user_id == admin.id)
        )
    ).scalars().all()
    assert len(sessions) == 1


@pytest.mark.parametrize(
    "new_password",
    ["short7", "bad\u0001password", "x" * 257],
)
async def test_password_change_invalid_new_password_422(
    client: AsyncClient, new_password: str
) -> None:
    response = await client.post(
        "/api/auth/password",
        headers=JSON_HEADERS,
        json={"current_password": TEST_PASSWORD, "new_password": new_password},
    )
    assert response.status_code == 422
    assert "short7" not in response.text
    assert "bad" not in response.text


async def test_password_change_requires_auth(anonymous_client: AsyncClient) -> None:
    response = await anonymous_client.post(
        "/api/auth/password",
        headers=JSON_HEADERS,
        json={"current_password": TEST_PASSWORD, "new_password": "new-password-456"},
    )
    assert response.status_code == 401


# --- admin policy ------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "path", "payload"),
    [
        ("GET", "/api/settings", None),
        ("PUT", "/api/settings", {"vad": {"pause_s": 1}}),
        ("PUT", "/api/settings/llm-key", {"api_key": "sk-test"}),
        ("DELETE", "/api/settings/llm-key", None),
        ("POST", "/api/semantic/check", {}),
        ("GET", "/api/semantic/status", None),
    ],
)
async def test_non_admin_403_on_settings_and_semantic(
    non_admin_client: AsyncClient, method: str, path: str, payload: Any
) -> None:
    headers = dict(JSON_HEADERS)
    response = await non_admin_client.request(
        method, path, headers=headers, json=payload
    )
    assert response.status_code == 403
    assert response.json() == {"detail": {"code": "admin_required"}}


async def test_non_admin_403_precedes_422(non_admin_client: AsyncClient) -> None:
    # Valid JSON that violates the schema: router dependency (403) must run
    # before body validation (422).
    response = await non_admin_client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"vad": {"pause_s": "abc"}},
    )
    assert response.status_code == 403
    assert response.json() == {"detail": {"code": "admin_required"}}


async def test_admin_retains_access(client: AsyncClient) -> None:
    response = await client.get("/api/settings")
    assert response.status_code == 200


async def test_unset_admin_fails_closed(
    engine: Any,
    monkeypatch: pytest.MonkeyPatch,
    client_factory: Any,
) -> None:
    monkeypatch.setenv("SCRIBE_ADMIN_USERNAME", "")
    get_settings.cache_clear()
    client = await client_factory(username=TEST_USER_USERNAME)
    response = await client.get("/api/settings")
    assert response.status_code == 403
    assert response.json() == {"detail": {"code": "admin_required"}}


async def test_invalid_admin_warns_without_value_and_fails_closed(
    engine: Any,
    monkeypatch: pytest.MonkeyPatch,
    client_factory: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("SCRIBE_ADMIN_USERNAME", "INVALID NAME!")
    get_settings.cache_clear()
    caplog.clear()
    create_app()
    assert "invalid_admin_username" in caplog.text
    assert "INVALID NAME!" not in caplog.text
    client = await client_factory(username=TEST_USER_USERNAME)
    response = await client.get("/api/settings")
    assert response.status_code == 403


async def test_nonexistent_admin_user_fails_closed(
    engine: Any,
    monkeypatch: pytest.MonkeyPatch,
    client_factory: Any,
) -> None:
    monkeypatch.setenv("SCRIBE_ADMIN_USERNAME", "ghostadmin")
    get_settings.cache_clear()
    client = await client_factory(username=TEST_USER_USERNAME)
    response = await client.get("/api/settings")
    assert response.status_code == 403


async def test_is_admin_reflects_configured_username(
    engine: Any,
    monkeypatch: pytest.MonkeyPatch,
    client_factory: Any,
) -> None:
    monkeypatch.setenv("SCRIBE_ADMIN_USERNAME", "  TestAdmin  ")
    get_settings.cache_clear()
    client = await client_factory(username=TEST_USER_USERNAME)
    response = await client.get("/api/auth/me")
    assert response.status_code == 200
    assert response.json()["is_admin"] is False


# --- middleware precedence ---------------------------------------------------


async def test_invalid_host_precedes_auth(anonymous_client: AsyncClient) -> None:
    response = await anonymous_client.get(
        "/api/settings", headers={"Host": "evil.com"}
    )
    assert response.status_code == 400
    assert response.json() == {"detail": {"code": "invalid_host"}}


async def test_csrf_precedes_auth(anonymous_client: AsyncClient) -> None:
    response = await anonymous_client.post(
        "/api/auth/login", json={"username": "x", "password": "y"}
    )
    assert response.status_code == 403
    assert response.json() == {"detail": {"code": "csrf_required"}}


async def test_body_size_precedes_auth(anonymous_client: AsyncClient) -> None:
    response = await anonymous_client.put(
        "/api/settings/llm-key",
        headers=JSON_HEADERS,
        content=b"a" * (MAX_BODY_BYTES + 1),
    )
    assert response.status_code == 413
    assert response.json() == {"detail": {"code": "body_too_large"}}


# --- malformed-JSON decode-layer precedence (R-032) --------------------------


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("PUT", "/api/settings"),
        ("POST", "/api/semantic/check"),
    ],
)
async def test_malformed_json_uniform_across_roles(
    engine: Any,
    anonymous_client: AsyncClient,
    non_admin_client: AsyncClient,
    client: AsyncClient,
    method: str,
    path: str,
) -> None:
    """Malformed JSON fails at the decode layer identically for anonymous,
    non-admin, and admin callers: same status, same sanitized body, no canary
    echo (planner-accepted stock-FastAPI behavior, R-032)."""
    bodies = []
    for http_client in (anonymous_client, non_admin_client, client):
        response = await http_client.request(
            method, path, headers=JSON_HEADERS, content=MALFORMED_JSON_BODY
        )
        assert response.status_code == 422
        assert MALFORMED_CANARY not in response.text
        bodies.append(response.json())
    assert bodies[0] == bodies[1] == bodies[2]


async def test_malformed_settings_update_leaves_settings_unchanged(
    client: AsyncClient,
) -> None:
    before = await client.get("/api/settings")
    assert before.status_code == 200
    put = await client.put(
        "/api/settings", headers=JSON_HEADERS, content=MALFORMED_JSON_BODY
    )
    assert put.status_code == 422
    assert MALFORMED_CANARY not in put.text
    after = await client.get("/api/settings")
    assert after.status_code == 200
    assert after.json() == before.json()


async def test_anonymous_parseable_schema_violation_401_before_validation(
    anonymous_client: AsyncClient,
) -> None:
    """Parseable JSON that violates the schema still reaches auth first: the
    anonymous caller gets 401, not 422."""
    response = await anonymous_client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"vad": {"pause_s": "abc"}},
    )
    assert response.status_code == 401
    assert response.json() == {"detail": {"code": "authentication_required"}}


async def test_admin_parseable_schema_violation_422(client: AsyncClient) -> None:
    """After admin authorization passes, schema validation still runs: the
    admin caller gets 422. (Non-admin 403-before-422 is covered by
    test_non_admin_403_precedes_422.)"""
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"vad": {"pause_s": "abc"}},
    )
    assert response.status_code == 422
