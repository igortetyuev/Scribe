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
from sqlalchemy import delete, func, select

from scribe import db
from scribe.app import create_app
from scribe.config import get_settings
from scribe.models import AuthLoginFailure, AuthSession, User
from scribe.security import MAX_BODY_BYTES
from scribe.services import auth as auth_module
from scribe.services.auth import (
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


def test_forwarded_context_no_token_ignored() -> None:
    """Without a proxy token, forwarding headers are ignored entirely."""
    scope = _scope(
        headers={
            "X-Forwarded-For": "203.0.113.9, 198.51.100.7",
            "X-Forwarded-Proto": "https",
        }
    )
    assert forwarded_context(scope) == ("127.0.0.1", False)


def test_forwarded_context_wrong_token_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wrong proxy token means forwarding headers are ignored."""
    monkeypatch.setenv("SCRIBE_PROXY_TOKEN", "correct-token")
    get_settings.cache_clear()
    scope = _scope(
        headers={
            "X-Scribe-Proxy-Token": "wrong-token",
            "X-Forwarded-For": "203.0.113.9, 198.51.100.7",
            "X-Forwarded-Proto": "https",
        }
    )
    assert forwarded_context(scope) == ("127.0.0.1", False)


def test_forwarded_context_untrusted_peer_ignored_even_with_correct_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-trusted peer with correct token still ignores forwarding."""
    monkeypatch.setenv("SCRIBE_PROXY_TOKEN", "test-proxy-token")
    get_settings.cache_clear()
    scope = _scope(
        client=("203.0.113.5", 999),
        headers={
            "X-Scribe-Proxy-Token": "test-proxy-token",
            "X-Forwarded-For": "198.51.100.7",
            "X-Forwarded-Proto": "https",
        },
    )
    assert forwarded_context(scope) == ("203.0.113.5", False)


def test_forwarded_context_trusted_peer_with_correct_token_honored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Trusted peer + correct token: rightmost valid XFF and XFP honored."""
    monkeypatch.setenv("SCRIBE_PROXY_TOKEN", "test-proxy-token")
    get_settings.cache_clear()
    scope = _scope(
        headers={
            "X-Scribe-Proxy-Token": "test-proxy-token",
            "X-Forwarded-For": "203.0.113.9, 198.51.100.7",
            "X-Forwarded-Proto": "https",
        }
    )
    assert forwarded_context(scope) == ("198.51.100.7", True)


def test_forwarded_context_malformed_xff_skipped_right_to_left(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Malformed XFF entries are skipped; direct peer used if none valid."""
    monkeypatch.setenv("SCRIBE_PROXY_TOKEN", "test-proxy-token")
    get_settings.cache_clear()
    scope = _scope(
        headers={
            "X-Scribe-Proxy-Token": "test-proxy-token",
            "X-Forwarded-For": "garbage, 10.0.0.1, not-an-ip",
        }
    )
    assert forwarded_context(scope) == ("10.0.0.1", False)


def test_forwarded_context_malformed_xff_only_uses_direct_peer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When XFF contains only malformed entries, direct peer IP is used."""
    monkeypatch.setenv("SCRIBE_PROXY_TOKEN", "test-proxy-token")
    get_settings.cache_clear()
    scope = _scope(
        headers={
            "X-Scribe-Proxy-Token": "test-proxy-token",
            "X-Forwarded-For": "garbage, not-an-ip, also-bad",
        }
    )
    assert forwarded_context(scope) == ("127.0.0.1", False)


def test_forwarded_context_canonicalizes_accepted_ip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Accepted IPs are canonicalized via ipaddress."""
    monkeypatch.setenv("SCRIBE_PROXY_TOKEN", "test-proxy-token")
    get_settings.cache_clear()
    scope = _scope(
        headers={
            "X-Scribe-Proxy-Token": "test-proxy-token",
            "X-Forwarded-For": "2001:db8:0:0:0:0:0:1",
        }
    )
    # ipaddress canonicalizes 2001:db8:0:0:0:0:0:1 to 2001:db8::1
    result_ip, _ = forwarded_context(scope)
    assert result_ip == "2001:db8::1"


def test_forwarded_context_missing_peer_uses_unknown_key() -> None:
    assert forwarded_context(_scope(client=None)) == ("unknown", False)


def test_forwarded_context_auto_scheme_follows_scope() -> None:
    assert forwarded_context(_scope(scheme="https"))[1] is True
    scope = _scope(headers={"X-Forwarded-Proto": "http"})
    assert forwarded_context(scope)[1] is False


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
    assert response.json() == {"status": "ok"}


async def test_healthz_static_no_database_access(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Health is a static public liveness oracle: it must not open a database
    session or expose DB status, so it stays 200 even if the DB layer fails."""
    def _exploding_sessionmaker() -> Any:
        raise AssertionError("healthz must not open a database session")

    monkeypatch.setattr("scribe.app.get_sessionmaker", _exploding_sessionmaker)
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        response = await client.get("/api/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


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


async def test_argon2_rehash_on_login_endpoint(
    engine: Any, session: Any
) -> None:
    """Real POST /api/auth/login with low-cost TEST_PASSWORD_HASH rehashes to current parameters."""
    from scribe.services.auth import needs_rehash

    # Seed user with the low-cost test hash (t=1, m=8192).
    await seed_auth_user(
        db.get_sessionmaker(),
        username=TEST_ADMIN_USERNAME,
        password_hash=TEST_PASSWORD_HASH,
        token="unused-login-token",
    )

    # Verify the test hash needs rehash.
    assert needs_rehash(TEST_PASSWORD_HASH)

    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        response = await client.post(
            "/api/auth/login",
            headers=JSON_HEADERS,
            json={"username": TEST_ADMIN_USERNAME, "password": TEST_PASSWORD},
        )
    assert response.status_code == 200

    # Verify the persisted hash changed and no longer needs rehash.
    user = await session.scalar(
        select(User).where(User.username == TEST_ADMIN_USERNAME)
    )
    assert user is not None
    assert user.password_hash != TEST_PASSWORD_HASH
    assert not needs_rehash(user.password_hash)


async def test_legacy_weak_password_rehash_on_login(
    engine: Any, session: Any
) -> None:
    """Legacy weak password (valid under old rules, invalid under new) still logs in;
    transparent rehash does not retroactively enforce new policy."""
    from scribe.services.auth import ARGON2_HASHER, needs_rehash, verify_password

    # Legacy weak password: 8 chars, one class (lowercase only).
    # Valid under old rules, invalid under new rules (requires 12+ chars, 2+ classes).
    legacy_weak_password = "abcd1234"

    # Create old-parameter hash (t=2, m=19456) of the weak password.
    old_hasher = ARGON2_HASHER.__class__(time_cost=2, memory_cost=19456, parallelism=1)
    old_hash = old_hasher.hash(legacy_weak_password)

    # Seed user with old-parameter hash of weak password.
    await seed_auth_user(
        db.get_sessionmaker(),
        username=TEST_ADMIN_USERNAME,
        password_hash=old_hash,
        token="unused-login-token",
    )

    # Verify the old hash needs rehash.
    assert needs_rehash(old_hash)

    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        response = await client.post(
            "/api/auth/login",
            headers=JSON_HEADERS,
            json={"username": TEST_ADMIN_USERNAME, "password": legacy_weak_password},
        )
    assert response.status_code == 200

    # Verify the persisted hash changed, no longer needs rehash, and still verifies.
    user = await session.scalar(
        select(User).where(User.username == TEST_ADMIN_USERNAME)
    )
    assert user is not None
    assert user.password_hash != old_hash
    assert not needs_rehash(user.password_hash)
    assert verify_password(user.password_hash, legacy_weak_password)


@pytest.mark.parametrize(
    ("mode", "base_url", "forwarded", "expect_secure"),
    [
        ("auto", "http://127.0.0.1", None, False),
        ("auto", "https://127.0.0.1", None, True),
        ("auto", "http://127.0.0.1", "https", False),  # no token: XFP ignored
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


@pytest.mark.parametrize(
    ("mode", "base_url", "forwarded", "expect_secure"),
    [
        ("auto", "http://127.0.0.1", None, False),
        ("auto", "https://127.0.0.1", None, True),
        ("always", "http://127.0.0.1", None, True),
        ("never", "http://127.0.0.1", None, False),
    ],
)
async def test_cookie_deletion_secure_matrix(
    engine: Any,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    base_url: str,
    forwarded: str | None,
    expect_secure: bool,
) -> None:
    """Logout cookie deletion mirrors the computed secure attribute."""
    monkeypatch.setenv("SCRIBE_COOKIE_SECURE", mode)
    get_settings.cache_clear()
    await seed_auth_user(
        db.get_sessionmaker(),
        username=TEST_ADMIN_USERNAME,
        password_hash=TEST_PASSWORD_HASH,
        token=TEST_SESSION_TOKEN,
    )
    app = create_app()
    transport = ASGITransport(app=app)
    headers = dict(JSON_HEADERS)
    if forwarded is not None:
        headers["X-Forwarded-Proto"] = forwarded
    cookie_header = {"Cookie": f"{AUTH_COOKIE_NAME}={TEST_SESSION_TOKEN}"}
    async with AsyncClient(
        transport=transport, base_url=base_url, headers=cookie_header
    ) as client:
        response = await client.post("/api/auth/logout", headers=headers)
    assert response.status_code == 204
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
    await seed_auth_user(
        db.get_sessionmaker(),
        username="alice",
        password_hash=TEST_PASSWORD_HASH,
        token="unused-login-token",
    )
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        # 5 failures for one pair, 6th blocked before verification.
        for _ in range(5):
            response = await client.post(
                "/api/auth/login",
                headers=JSON_HEADERS,
                json={"username": "alice", "password": "wrong-password"},
            )
            assert response.status_code == 401
        # 6th attempt with CORRECT password is blocked, proving throttle before verify.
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
    monkeypatch.setenv("SCRIBE_PROXY_TOKEN", "test-proxy-token")
    get_settings.cache_clear()
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        for _ in range(5):
            await client.post(
                "/api/auth/login",
                headers={
                    **JSON_HEADERS,
                    "X-Scribe-Proxy-Token": "test-proxy-token",
                    "X-Forwarded-For": "203.0.113.9, 198.51.100.7",
                },
                json={"username": "alice", "password": "wrong-password"},
            )
        blocked = await client.post(
            "/api/auth/login",
            headers={
                **JSON_HEADERS,
                "X-Scribe-Proxy-Token": "test-proxy-token",
                "X-Forwarded-For": "203.0.113.9, 198.51.100.7",
            },
            json={"username": "alice", "password": "wrong-password"},
        )
        assert blocked.status_code == 429
        # different rightmost IP is a different bucket.
        other = await client.post(
            "/api/auth/login",
            headers={
                **JSON_HEADERS,
                "X-Scribe-Proxy-Token": "test-proxy-token",
                "X-Forwarded-For": "203.0.113.9, 198.51.100.8",
            },
            json={"username": "alice", "password": "wrong-password"},
        )
        assert other.status_code == 401


async def test_login_throttle_persistence_across_app_recreation(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After 5 same-pair failures through one app/client, a NEW create_app()
    against the same engine/DB must still block the next same-pair attempt."""
    app1 = create_app()
    transport1 = ASGITransport(app=app1)
    async with AsyncClient(transport=transport1, base_url="http://127.0.0.1") as client1:
        for _ in range(5):
            response = await client1.post(
                "/api/auth/login",
                headers=JSON_HEADERS,
                json={"username": "alice", "password": "wrong-password"},
            )
            assert response.status_code == 401

    # New app instance against the same engine/DB.
    app2 = create_app()
    transport2 = ASGITransport(app=app2)
    async with AsyncClient(transport=transport2, base_url="http://127.0.0.1") as client2:
        blocked = await client2.post(
            "/api/auth/login",
            headers=JSON_HEADERS,
            json={"username": "alice", "password": "wrong-password"},
        )
        assert blocked.status_code == 429
        assert blocked.json() == {"detail": {"code": "too_many_attempts"}}


async def test_login_success_clears_pair_rows_not_deleted(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After failures then success, exact pair rows still exist but have
    pair_cleared_at non-null. Then another failure for the pair is 401."""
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

    # Direct DB query: exact pair rows still exist but pair_cleared_at is non-null.
    async with db.get_sessionmaker()() as session:
        rows = (
            await session.execute(
                select(AuthLoginFailure).where(
                    AuthLoginFailure.ip == "127.0.0.1",
                    AuthLoginFailure.username == TEST_ADMIN_USERNAME,
                )
            )
        ).scalars().all()
        assert len(rows) == 4
        assert all(row.pair_cleared_at is not None for row in rows)

    # Two subsequent failures for the pair are both 401 (not 429), proving logical clear.
    # Without logical clear, the second subsequent attempt would be blocked 429.
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        after1 = await client.post(
            "/api/auth/login",
            headers=JSON_HEADERS,
            json={"username": TEST_ADMIN_USERNAME, "password": "wrong-password"},
        )
        assert after1.status_code == 401
        after2 = await client.post(
            "/api/auth/login",
            headers=JSON_HEADERS,
            json={"username": TEST_ADMIN_USERNAME, "password": "wrong-password"},
        )
        assert after2.status_code == 401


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
    ["short7", "bad\u0001password", "x" * 257, "abcd1234"],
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


async def test_password_change_unauthenticated_no_failure_row(
    anonymous_client: AsyncClient, session: Any
) -> None:
    """Unauthenticated /api/auth/password does not create an auth_login_failures row."""
    await anonymous_client.post(
        "/api/auth/password",
        headers=JSON_HEADERS,
        json={"current_password": TEST_PASSWORD, "new_password": "new-password-456"},
    )
    count = await session.scalar(
        select(func.count()).select_from(AuthLoginFailure)
    )
    assert count == 0


async def test_password_change_invalid_new_no_failure_row(
    client: AsyncClient, session: Any
) -> None:
    """Invalid NEW password response is 422 and does not create a failure row."""
    response = await client.post(
        "/api/auth/password",
        headers=JSON_HEADERS,
        json={"current_password": TEST_PASSWORD, "new_password": "short"},
    )
    assert response.status_code == 422
    count = await session.scalar(
        select(func.count()).select_from(AuthLoginFailure)
    )
    assert count == 0


async def test_password_change_wrong_current_creates_durable_row(
    client: AsyncClient, session: Any
) -> None:
    """Each wrong CURRENT password creates a durable row and returns fixed 401."""
    response = await client.post(
        "/api/auth/password",
        headers=JSON_HEADERS,
        json={"current_password": "wrong-current", "new_password": "new-password-456"},
    )
    assert response.status_code == 401
    assert response.json() == {"detail": {"code": "invalid_current_password"}}
    count = await session.scalar(
        select(func.count()).select_from(AuthLoginFailure)
    )
    assert count == 1


async def test_password_change_throttle_blocks_sixth(
    client: AsyncClient, session: Any
) -> None:
    """After 5 wrong-current rows, the 6th attempt is fixed 429 before verification.
    The 6th attempt uses the CORRECT current password; a 429 proves throttling
    happens before password verification."""
    for _ in range(5):
        response = await client.post(
            "/api/auth/password",
            headers=JSON_HEADERS,
            json={"current_password": "wrong-current", "new_password": "new-password-456"},
        )
        assert response.status_code == 401
    # 6th attempt with CORRECT current password is blocked.
    blocked = await client.post(
        "/api/auth/password",
        headers=JSON_HEADERS,
        json={"current_password": TEST_PASSWORD, "new_password": "new-password-456"},
    )
    assert blocked.status_code == 429
    assert blocked.json() == {"detail": {"code": "too_many_attempts"}}
    # Password hash did not change and no success occurred.
    admin = await session.scalar(
        select(User).where(User.username == TEST_ADMIN_USERNAME)
    )
    assert admin is not None
    assert admin.password_hash == TEST_PASSWORD_HASH


async def test_password_change_success_clears_pair_allows_one_more(
    client: AsyncClient, session: Any
) -> None:
    """After 4 wrong-current failures, a successful password change logically
    clears exact pair rows, so two subsequent wrong-current attempts are both
    401 rather than 429. Without logical clear, the second attempt starts at
    count 5 and would be blocked 429."""
    # 4 wrong-current failures.
    for _ in range(4):
        await client.post(
            "/api/auth/password",
            headers=JSON_HEADERS,
            json={"current_password": "wrong-current", "new_password": "new-password-456"},
        )
    # Successful change.
    success = await client.post(
        "/api/auth/password",
        headers=JSON_HEADERS,
        json={"current_password": TEST_PASSWORD, "new_password": "new-password-789"},
    )
    assert success.status_code == 204
    # Two subsequent wrong-current attempts are both 401, not 429.
    # Without logical clear, the second would hit count 5 and be blocked 429.
    after1 = await client.post(
        "/api/auth/password",
        headers=JSON_HEADERS,
        json={"current_password": "wrong-current", "new_password": "new-password-456"},
    )
    assert after1.status_code == 401
    after2 = await client.post(
        "/api/auth/password",
        headers=JSON_HEADERS,
        json={"current_password": "wrong-current", "new_password": "new-password-456"},
    )
    assert after2.status_code == 401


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


async def test_cookie_deletion_mirrors_creation_attributes(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Logout deletion Set-Cookie mirrors path/httponly/samesite and secure semantics."""
    await seed_auth_user(
        db.get_sessionmaker(),
        username=TEST_ADMIN_USERNAME,
        password_hash=TEST_PASSWORD_HASH,
        token="unused-login-token",
    )
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        # Login to get a session cookie.
        login_response = await client.post(
            "/api/auth/login",
            headers=JSON_HEADERS,
            json={"username": TEST_ADMIN_USERNAME, "password": TEST_PASSWORD},
        )
        assert login_response.status_code == 200
        login_set_cookie = login_response.headers["set-cookie"]

        # Logout to get deletion cookie.
        logout_response = await client.post("/api/auth/logout", headers=JSON_HEADERS)
        assert logout_response.status_code == 204
        logout_set_cookie = logout_response.headers["set-cookie"]

    # Verify deletion cookie mirrors creation attributes.
    assert "Path=/" in logout_set_cookie
    assert "HttpOnly" in logout_set_cookie
    assert "SameSite=lax" in logout_set_cookie
    # Secure attribute should match (both should have it or neither).
    assert ("Secure" in login_set_cookie) == ("Secure" in logout_set_cookie)
