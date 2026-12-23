from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest
from cryptography.fernet import Fernet
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.pool import StaticPool

from scribe import db, models  # noqa: F401  (register tables)
from scribe.app import create_app
from scribe.config import get_settings
from scribe.db import Base
from scribe.llm.client import reset_structured_output_capability_cache


@pytest.fixture(autouse=True)
def reset_llm_capability_cache() -> Iterator[None]:
    reset_structured_output_capability_cache()
    yield
    reset_structured_output_capability_cache()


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
async def client(engine: AsyncEngine) -> AsyncIterator[AsyncClient]:
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as http_client:
        yield http_client
