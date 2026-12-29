import asyncio
import socket
from collections.abc import AsyncIterator, Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from cryptography.fernet import Fernet
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.pool import StaticPool

from scribe import db, models  # noqa: F401  (register tables)
from scribe.app import create_app
from scribe.config import get_settings
from scribe.db import Base, utcnow
from scribe.llm.client import reset_structured_output_capability_cache
from scribe.models import AuthSession, User
from scribe.services.auth import DEFAULT_SESSION_TTL, token_digest
from scribe.services.costs import cost_limiter

# Fixed low-cost test auth material. TEST_PASSWORD_HASH is an Argon2id hash of
# TEST_PASSWORD generated with time_cost=1/memory_cost=8192 so tests avoid the
# full production Argon2 cost; the production hasher still verifies it.
TEST_ADMIN_USERNAME = "testadmin"
TEST_USER_USERNAME = "regular"
TEST_PASSWORD = "test-password-123"
TEST_PASSWORD_HASH = (
    "$argon2id$v=19$m=8192,t=1,p=1$jqEtX7ZqlOkE+6CWJrefqw"
    "$35e60KozBYnqJEWDGPp+D7mlFgC8gWeRKXVtWIpDkoI"
)
TEST_SESSION_TOKEN = "test-session-token-00000000000000000000000000"
TEST_USER_SESSION_TOKEN = "test-user-session-token-0000000000000000000000"
AUTH_COOKIE_NAME = "scribe_session"


def auth_cookie(token: str = TEST_SESSION_TOKEN) -> dict[str, str]:
    """Cookie header carrying a fixed test session token."""
    return {"Cookie": f"{AUTH_COOKIE_NAME}={token}"}


async def seed_auth_user(
    sessionmaker: Any,
    *,
    username: str = TEST_ADMIN_USERNAME,
    password_hash: str | None = TEST_PASSWORD_HASH,
    token: str = TEST_SESSION_TOKEN,
    ttl: timedelta = DEFAULT_SESSION_TTL,
) -> int:
    """Insert a user row plus a valid session row; return the user id."""
    moment = utcnow()
    async with sessionmaker() as session:
        user = User(username=username, password_hash=password_hash)
        session.add(user)
        await session.flush()
        session.add(
            AuthSession(
                user_id=user.id,
                token_digest=token_digest(token),
                created_at=moment,
                expires_at=moment + ttl,
            )
        )
        await session.commit()
        return int(user.id)


async def seeded_user_id(sessionmaker: Any, username: str) -> int | None:
    """Return the id of a seeded user, or None when no such user exists."""
    async with sessionmaker() as session:
        return await session.scalar(select(User.id).where(User.username == username))


@pytest.fixture(autouse=True)
def reset_llm_capability_cache() -> Iterator[None]:
    reset_structured_output_capability_cache()
    yield
    reset_structured_output_capability_cache()


@pytest.fixture(autouse=True)
def reset_cost_limiter_quota() -> Iterator[None]:
    """Isolate process-global in-memory quota state between tests.

    Clears only the rolling per-user quota entries of the module-global
    cost limiter; the concurrency semaphore is deliberately left alone.
    """
    cost_limiter._quota_entries.clear()
    yield
    cost_limiter._quota_entries.clear()


@pytest.fixture(autouse=True)
def test_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setenv("SCRIBE_DATABASE_URL", "sqlite+aiosqlite:///:memory:")
    monkeypatch.setenv("SCRIBE_SECRET_KEY", Fernet.generate_key().decode())
    monkeypatch.setenv("SCRIBE_ALLOWED_HOSTS", "127.0.0.1,localhost,::1")
    monkeypatch.setenv("SCRIBE_LLM_API_KEY", "")
    monkeypatch.setenv("SCRIBE_STT_API_KEY", "")
    monkeypatch.setenv("SCRIBE_LLM_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("SCRIBE_LLM_MODEL", "deepseek-v4-pro")
    monkeypatch.setenv("SCRIBE_LLM_TIMEOUT_S", "60")
    monkeypatch.setenv("SCRIBE_STT_BASE_URL", "http://127.0.0.1:8300")
    monkeypatch.setenv("SCRIBE_STT_MODEL", "gigaam-v4")
    monkeypatch.setenv("SCRIBE_STT_TIMEOUT_S", "60")
    monkeypatch.setenv("SCRIBE_WEB_DIST", str(tmp_path / "missing-web-dist"))
    monkeypatch.setenv("SCRIBE_ADMIN_USERNAME", TEST_ADMIN_USERNAME)
    monkeypatch.setenv("SCRIBE_COOKIE_SECURE", "auto")
    monkeypatch.setenv("SCRIBE_PROXY_TOKEN", "")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
async def engine() -> AsyncIterator[AsyncEngine]:
    eng = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    db.set_engine(eng)
    try:
        yield eng
    finally:
        await db.dispose_engine()


@pytest.fixture
async def session(engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    async with db.get_sessionmaker()() as db_session:
        yield db_session


@pytest.fixture
def scratch_db(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> str:
    """Scratch SQLite file DB with all tables created; returns its URL."""
    db_path = f"sqlite+aiosqlite:///{tmp_path}/cli-users.db"
    monkeypatch.setenv("SCRIBE_DATABASE_URL", db_path)
    get_settings.cache_clear()

    async def prepare() -> None:
        eng = create_async_engine(db_path)
        async with eng.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        await eng.dispose()

    asyncio.run(prepare())
    return db_path


@pytest.fixture
async def client(engine: AsyncEngine) -> AsyncIterator[AsyncClient]:
    """Default client authenticated as the configured admin via a fixed cookie."""
    await seed_auth_user(
        db.get_sessionmaker(),
        username=TEST_ADMIN_USERNAME,
        token=TEST_SESSION_TOKEN,
    )
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport, base_url="http://127.0.0.1", headers=auth_cookie()
    ) as http_client:
        yield http_client


@pytest.fixture
async def anonymous_client(engine: AsyncEngine) -> AsyncIterator[AsyncClient]:
    """Client with no session cookie."""
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as http_client:
        yield http_client


@pytest.fixture
async def non_admin_client(engine: AsyncEngine) -> AsyncIterator[AsyncClient]:
    """Client authenticated as a non-admin user via a fixed cookie."""
    await seed_auth_user(
        db.get_sessionmaker(),
        username=TEST_USER_USERNAME,
        token=TEST_USER_SESSION_TOKEN,
    )
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport,
        base_url="http://127.0.0.1",
        headers=auth_cookie(TEST_USER_SESSION_TOKEN),
    ) as http_client:
        yield http_client


@pytest.fixture
async def client_factory(engine: AsyncEngine):
    """Factory creating an authenticated client for a seeded user/session."""

    async def _make(
        *,
        username: str = TEST_USER_USERNAME,
        token: str = TEST_SESSION_TOKEN,
        password_hash: str | None = TEST_PASSWORD_HASH,
    ) -> AsyncClient:
        await seed_auth_user(
            db.get_sessionmaker(),
            username=username,
            password_hash=password_hash,
            token=token,
        )
        app = create_app()
        transport = ASGITransport(app=app)
        return AsyncClient(
            transport=transport, base_url="http://127.0.0.1", headers=auth_cookie(token)
        )

    return _make


@pytest.fixture(autouse=True)
def isolate_egress_dns(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Prevent .example unit-test hostnames from depending on real DNS.

    Egress-specific tests may monkeypatch _resolve_host again later and must win.
    """

    async def fake_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
        if host == "localhost":
            return [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", port, 0, 0))]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("9.9.9.9", port))]

    monkeypatch.setattr("scribe.egress._resolve_host", fake_resolve)
    yield
