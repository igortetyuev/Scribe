import asyncio
import logging
import sys
from io import StringIO
from pathlib import Path

import pytest
from cryptography.fernet import Fernet
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from scribe import cli, db
from scribe.config import get_settings
from scribe.crypto import (
    SecretKeyNotConfiguredError,
    is_secret,
    mask_value,
    unwrap_secret,
    wrap_secret,
)
from scribe.db import Base
from scribe.models import AppSetting
from scribe.services.settings import LlmCredentials, resolve_llm_credentials

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}


async def _stored_secret() -> dict[str, object] | None:
    async with db.get_sessionmaker()() as session:
        row = await session.get(AppSetting, "llm_secret")
        if row is None:
            return None
        value: object = row.value
        assert isinstance(value, dict)
        return value


async def _resolve() -> LlmCredentials:
    async with db.get_sessionmaker()() as session:
        return await resolve_llm_credentials(session)


async def _resolve_expected(base_url: str) -> LlmCredentials:
    async with db.get_sessionmaker()() as session:
        return await resolve_llm_credentials(session, expected_base_url=base_url)


async def test_crypto_round_trip_and_mask() -> None:
    plaintext = "sk-crypto-roundtrip-123"
    wrapped = wrap_secret(plaintext)
    assert wrapped["$secret"] != plaintext
    assert is_secret(wrapped) is True
    assert mask_value(wrapped) == "********"
    assert unwrap_secret(wrapped) == plaintext


async def test_crypto_missing_secret_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCRIBE_SECRET_KEY", "")
    get_settings.cache_clear()
    with pytest.raises(SecretKeyNotConfiguredError):
        wrap_secret("sk-anything")


async def test_crypto_malformed_secret_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCRIBE_SECRET_KEY", "not-a-fernet-key")
    get_settings.cache_clear()
    with pytest.raises(SecretKeyNotConfiguredError):
        wrap_secret("sk-anything")


async def test_llm_key_encrypted_stored_and_never_echoed(
    client: AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    plaintext = "sk-test-db-secret-123456"
    caplog.set_level(logging.DEBUG)
    response = await client.put(
        "/api/settings/llm-key",
        headers=JSON_HEADERS,
        json={"api_key": plaintext},
    )
    assert response.status_code == 200
    assert response.json() == {
        "configured": True,
        "source": "db",
        "origin_matches": True,
    }
    assert plaintext not in response.text

    stored = await _stored_secret()
    assert stored is not None
    token = stored["$secret"]
    assert isinstance(token, str)
    assert token != plaintext
    assert stored["origin"] == "https://api.deepseek.com"
    assert plaintext not in str(stored)
    assert unwrap_secret(stored) == plaintext

    got = await client.get("/api/settings")
    assert got.status_code == 200
    assert got.json()["llm_key"] == {
        "configured": True,
        "source": "db",
        "origin_matches": True,
    }
    assert plaintext not in got.text
    assert token not in got.text

    credentials = await _resolve()
    assert credentials.api_key == plaintext
    assert credentials.source == "db"
    assert credentials.origin_matches is True
    assert credentials.error_code is None

    assert plaintext not in caplog.text
    assert token not in caplog.text


async def test_db_key_beats_env_and_delete_falls_back(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SCRIBE_LLM_API_KEY", "sk-env-fallback-key")
    get_settings.cache_clear()
    got = await client.get("/api/settings")
    assert got.json()["llm_key"] == {
        "configured": True,
        "source": "env",
        "origin_matches": True,
    }
    env_credentials = await _resolve()
    assert env_credentials.api_key == "sk-env-fallback-key"
    assert env_credentials.source == "env"

    put = await client.put(
        "/api/settings/llm-key",
        headers=JSON_HEADERS,
        json={"api_key": "sk-db-key"},
    )
    assert put.status_code == 200
    db_credentials = await _resolve()
    assert db_credentials.api_key == "sk-db-key"
    assert db_credentials.source == "db"

    deleted = await client.delete("/api/settings/llm-key", headers={"X-Scribe": "1"})
    assert deleted.status_code == 200
    assert deleted.json() == {
        "configured": True,
        "source": "env",
        "origin_matches": True,
    }
    assert (await _resolve()).api_key == "sk-env-fallback-key"

    monkeypatch.setenv("SCRIBE_LLM_API_KEY", "")
    get_settings.cache_clear()
    missing = await _resolve()
    assert missing.api_key is None
    assert missing.source == "none"
    assert missing.error_code == "llm_key_missing"
    final = await client.get("/api/settings")
    assert final.json()["llm_key"] == {
        "configured": False,
        "source": "none",
        "origin_matches": False,
    }


async def test_key_tied_to_origin_and_mismatch(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SCRIBE_LLM_API_KEY", "sk-env-should-not-be-used-on-mismatch")
    get_settings.cache_clear()
    put_key = await client.put(
        "/api/settings/llm-key",
        headers=JSON_HEADERS,
        json={"api_key": "sk-origin-bound-key"},
    )
    assert put_key.status_code == 200

    same_origin = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"llm": {"base_url": "https://api.deepseek.com:443/v1/"}},
    )
    assert same_origin.status_code == 200
    assert same_origin.json()["llm_key"]["origin_matches"] is True
    same_credentials = await _resolve()
    assert same_credentials.api_key == "sk-origin-bound-key"
    assert same_credentials.source == "db"

    mismatch = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"llm": {"base_url": "https://other.example/v1"}},
    )
    assert mismatch.status_code == 200
    assert mismatch.json()["llm_key"] == {
        "configured": True,
        "source": "db",
        "origin_matches": False,
    }
    credentials = await _resolve()
    assert credentials.api_key is None
    assert credentials.source == "none"
    assert credentials.origin_matches is False
    assert credentials.error_code == "llm_key_missing"
    got = await client.get("/api/settings")
    assert got.json()["llm_key"]["origin_matches"] is False


async def test_key_uses_configured_base_url_origin(client: AsyncClient) -> None:
    await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"llm": {"base_url": "http://127.0.0.1:9000/v1"}},
    )
    put_key = await client.put(
        "/api/settings/llm-key",
        headers=JSON_HEADERS,
        json={"api_key": "sk-local-origin"},
    )
    assert put_key.status_code == 200
    stored = await _stored_secret()
    assert stored is not None
    assert stored["origin"] == "http://127.0.0.1:9000"
    credentials = await _resolve()
    assert credentials.api_key == "sk-local-origin"


async def test_resolve_credentials_bound_to_expected_snapshot_origin(
    client: AsyncClient,
) -> None:
    origin_a = "https://api.deepseek.com"
    origin_b = "https://attacker.example"
    fake_key = "sk-snapshot-bound-key"
    await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"llm": {"base_url": origin_a}},
    )
    put_key = await client.put(
        "/api/settings/llm-key",
        headers=JSON_HEADERS,
        json={"api_key": fake_key},
    )
    assert put_key.status_code == 200
    await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"llm": {"base_url": origin_b}},
    )

    snapshot_a = await _resolve_expected(origin_a)
    assert snapshot_a.api_key == fake_key
    assert snapshot_a.source == "db"
    assert snapshot_a.origin_matches is True
    assert snapshot_a.error_code is None

    current_b = await _resolve()
    assert current_b.api_key is None
    assert current_b.source == "none"
    assert current_b.origin_matches is False
    assert current_b.error_code == "llm_key_missing"

    await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"llm": {"base_url": origin_a}},
    )
    snapshot_b = await _resolve_expected(origin_b)
    assert snapshot_b.api_key is None
    assert snapshot_b.source == "none"
    assert snapshot_b.origin_matches is False
    assert snapshot_b.error_code == "llm_key_missing"


@pytest.mark.parametrize(
    ("value", "forbidden"),
    [
        ("", None),
        ("   ", None),
        ("sk-bad SECRET-SPACE-XYZ", "SECRET-SPACE-XYZ"),
        ("sk-bad\nSECRET-NEWLINE-XYZ", "SECRET-NEWLINE-XYZ"),
        ("sk-bad\tkey", "sk-bad\tkey"),
        ("ключ-SECRET-UNICODE-XYZ", "SECRET-UNICODE-XYZ"),
        ("a" * 513, "a" * 513),
    ],
)
async def test_invalid_llm_key_rejected_without_echo(
    client: AsyncClient, value: str, forbidden: str | None
) -> None:
    response = await client.put(
        "/api/settings/llm-key",
        headers=JSON_HEADERS,
        json={"api_key": value},
    )
    assert response.status_code == 422
    if forbidden is not None:
        assert forbidden not in response.text
    assert await _stored_secret() is None


async def test_invalid_llm_key_does_not_overwrite_existing(
    client: AsyncClient,
) -> None:
    first = await client.put(
        "/api/settings/llm-key",
        headers=JSON_HEADERS,
        json={"api_key": "sk-existing-key"},
    )
    assert first.status_code == 200
    bad = await client.put(
        "/api/settings/llm-key",
        headers=JSON_HEADERS,
        json={"api_key": "bad key SECRET-NOT-ECHOED"},
    )
    assert bad.status_code == 422
    assert "SECRET-NOT-ECHOED" not in bad.text
    assert (await _resolve()).api_key == "sk-existing-key"


async def test_llm_key_trims_whitespace_and_accepts_512(client: AsyncClient) -> None:
    trimmed = await client.put(
        "/api/settings/llm-key",
        headers=JSON_HEADERS,
        json={"api_key": "  sk-trimmed-key  "},
    )
    assert trimmed.status_code == 200
    assert (await _resolve()).api_key == "sk-trimmed-key"

    max_key = "k" * 512
    accepted = await client.put(
        "/api/settings/llm-key",
        headers=JSON_HEADERS,
        json={"api_key": max_key},
    )
    assert accepted.status_code == 200
    assert max_key not in accepted.text
    assert (await _resolve()).api_key == max_key


async def test_key_request_schema_rejects_missing_and_extra(client: AsyncClient) -> None:
    missing = await client.put("/api/settings/llm-key", headers=JSON_HEADERS, json={})
    assert missing.status_code == 422
    extra = await client.put(
        "/api/settings/llm-key",
        headers=JSON_HEADERS,
        json={"api_key": "sk-valid-key", "extra": "SECRET-EXTRA-XYZ"},
    )
    assert extra.status_code == 422
    assert "SECRET-EXTRA-XYZ" not in extra.text


async def test_missing_secret_key_gives_503_without_echo(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SCRIBE_SECRET_KEY", "")
    get_settings.cache_clear()
    sentinel = "sk-never-echo-503"
    response = await client.put(
        "/api/settings/llm-key",
        headers=JSON_HEADERS,
        json={"api_key": sentinel},
    )
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "secret_key_not_configured"
    assert sentinel not in response.text
    assert await _stored_secret() is None


async def test_invalid_token_treated_as_not_configured(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    plaintext = "sk-before-secret-rotation"
    stored_response = await client.put(
        "/api/settings/llm-key",
        headers=JSON_HEADERS,
        json={"api_key": plaintext},
    )
    assert stored_response.status_code == 200
    stored = await _stored_secret()
    assert stored is not None
    token = stored["$secret"]
    assert isinstance(token, str)

    monkeypatch.setenv("SCRIBE_SECRET_KEY", Fernet.generate_key().decode())
    get_settings.cache_clear()
    caplog.set_level(logging.DEBUG)
    got = await client.get("/api/settings")
    assert got.status_code == 200
    assert got.json()["llm_key"] == {
        "configured": False,
        "source": "none",
        "origin_matches": False,
    }
    assert plaintext not in got.text
    assert token not in got.text

    credentials = await _resolve()
    assert credentials.api_key is None
    assert credentials.source == "none"
    assert credentials.error_code == "llm_key_unreadable"
    assert "llm_secret_unreadable" in caplog.text
    assert plaintext not in caplog.text
    assert token not in caplog.text

    deleted = await client.delete("/api/settings/llm-key", headers={"X-Scribe": "1"})
    assert deleted.status_code == 200
    assert await _stored_secret() is None


def test_cli_set_llm_key_reads_stdin_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = f"sqlite+aiosqlite:///{tmp_path}/cli.db"
    monkeypatch.setenv("SCRIBE_DATABASE_URL", db_path)
    get_settings.cache_clear()

    async def prepare() -> None:
        engine = create_async_engine(db_path)
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        await engine.dispose()

    asyncio.run(prepare())
    monkeypatch.setattr(sys, "stdin", StringIO("  sk-cli-secret-key  \n"))
    cli.main(["set-llm-key"])
    captured = capsys.readouterr()
    assert "sk-cli-secret-key" not in captured.out
    assert "sk-cli-secret-key" not in captured.err
    assert "source=db" in captured.out

    async def inspect_db() -> tuple[str, dict[str, object]]:
        engine = create_async_engine(db_path)
        maker = async_sessionmaker(engine, expire_on_commit=False)
        async with maker() as session:
            row = await session.scalar(
                select(AppSetting).where(AppSetting.key == "llm_secret")
            )
            assert row is not None
            assert isinstance(row.value, dict)
            result = (unwrap_secret(row.value), row.value)
        await engine.dispose()
        return result

    plaintext, stored = asyncio.run(inspect_db())
    assert plaintext == "sk-cli-secret-key"
    assert stored["origin"] == "https://api.deepseek.com"
    assert stored["$secret"] != plaintext
