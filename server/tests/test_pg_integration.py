"""Opt-in PostgreSQL integration tests against the scratch database ``scribe_test``."""

from __future__ import annotations

import asyncio
import contextlib
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from sqlalchemy import select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    async_sessionmaker,
    create_async_engine,
)

from scribe.db import acquire_advisory_lock, release_advisory_lock
from scribe.models import Document, Utterance, Version
from scribe.services import documents as documents_service
from scribe.services.documents import HeadMovedError

SCRATCH_DB_NAME = "scribe_test"
PG_URL = os.environ.get("SCRIBE_TEST_PG_URL", "").strip()
SERVER_DIR = Path(__file__).resolve().parents[1]
APP_TABLES = frozenset(
    {
        "documents",
        "utterances",
        "versions",
        "edits",
        "app_settings",
        "semantic_index_state",
        "folders",
        "users",
        "auth_sessions",
        "auth_login_failures",
        "document_shares",
        "document_share_blocks",
    }
)

pytestmark = [
    pytest.mark.pg,
    pytest.mark.skipif(not PG_URL, reason="SCRIBE_TEST_PG_URL is not set"),
]


def _validate_scratch_url(url: str) -> str:
    """Reject malformed, non-PostgreSQL, or non-scratch database URLs."""
    try:
        parsed = make_url(url)
    except Exception:
        raise ValueError("SCRIBE_TEST_PG_URL is not a valid database URL") from None
    if parsed.get_backend_name() != "postgresql":
        raise ValueError("SCRIBE_TEST_PG_URL must be a PostgreSQL URL")
    if parsed.drivername != "postgresql+asyncpg":
        raise ValueError("SCRIBE_TEST_PG_URL must use the postgresql+asyncpg driver")
    if parsed.database != SCRATCH_DB_NAME:
        raise ValueError(
            "Refusing SCRIBE_TEST_PG_URL: database name must be exactly "
            f"{SCRATCH_DB_NAME!r}"
        )
    return url


def _sanitize_output(output: str, url: str) -> str:
    sanitized = output.replace(url, "<redacted-url>")
    try:
        parsed = make_url(url)
    except Exception:
        return sanitized
    if parsed.password:
        sanitized = sanitized.replace(str(parsed.password), "<redacted-password>")
    return sanitized


def _run_alembic(url: str, *args: str) -> subprocess.CompletedProcess[str]:
    _validate_scratch_url(url)
    env = os.environ.copy()
    env["SCRIBE_DATABASE_URL"] = url
    command = [sys.executable, "-m", "alembic", *args]
    result = subprocess.run(
        command,
        cwd=SERVER_DIR,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        combined = _sanitize_output(
            f"{result.stdout}\n{result.stderr}".strip(), url
        )
        raise AssertionError(
            f"alembic {' '.join(args)} failed with exit code {result.returncode}:\n"
            f"{combined}"
        )
    return result


async def _public_tables(url: str) -> set[str]:
    engine = create_async_engine(url)
    try:
        async with engine.connect() as connection:
            result = await connection.execute(
                text(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = 'public'"
                )
            )
            return {str(name) for name in result.scalars().all()}
    finally:
        await engine.dispose()


@pytest.fixture(scope="module")
def scratch_url() -> str:
    if not PG_URL:
        pytest.skip("SCRIBE_TEST_PG_URL is not set")
    return _validate_scratch_url(PG_URL)


def test_rejects_non_scratch_database_before_migration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_run(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"subprocess.run must not be called: {args!r} {kwargs!r}")

    monkeypatch.setattr(subprocess, "run", fail_run)
    cases = [
        (
            "postgresql+asyncpg://scribe:secret@127.0.0.1:5432/scribe",
            "exactly 'scribe_test'",
        ),
        (
            "postgresql+asyncpg://scribe:secret@127.0.0.1:5432/postgres",
            "exactly 'scribe_test'",
        ),
        (
            "postgresql+asyncpg://scribe:secret@127.0.0.1:5432/scribe_prod",
            "exactly 'scribe_test'",
        ),
        (
            "postgresql+asyncpg://scribe:secret@127.0.0.1:5432/scribe_test_backup",
            "exactly 'scribe_test'",
        ),
        (
            "sqlite+aiosqlite:///scribe_test.db",
            "must be a PostgreSQL URL",
        ),
        (
            "not-a-url",
            "not a valid database URL",
        ),
    ]
    for bad_url, expected_message in cases:
        with pytest.raises(ValueError) as exc_info:
            _run_alembic(bad_url, "downgrade", "base")
        message = str(exc_info.value)
        assert expected_message in message
        assert "secret" not in message


async def test_alembic_upgrade_downgrade_upgrade_and_check(scratch_url: str) -> None:
    _run_alembic(scratch_url, "upgrade", "head")
    assert await _public_tables(scratch_url) >= APP_TABLES

    _run_alembic(scratch_url, "downgrade", "base")
    assert not (await _public_tables(scratch_url) & APP_TABLES)

    _run_alembic(scratch_url, "upgrade", "head")
    assert await _public_tables(scratch_url) >= APP_TABLES

    # Fails (nonzero exit) if model metadata and migrated schema differ.
    _run_alembic(scratch_url, "check")


async def _insert_utterance_row(
    engine: AsyncEngine, seq: int, kind: str, status: str
) -> bool:
    """Insert one utterance row; return False if the database rejects it."""
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "INSERT INTO utterances "
                    "(document_id, seq, kind, status, text, created_at) "
                    "VALUES (900001, :seq, :kind, :status, '', now())"
                ),
                {"seq": seq, "kind": kind, "status": status},
            )
    except IntegrityError:
        return False
    return True


async def test_proofread_kind_migration_on_scratch_database(scratch_url: str) -> None:
    _run_alembic(scratch_url, "upgrade", "head")
    engine = create_async_engine(scratch_url)
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "INSERT INTO documents "
                    "(id, title, next_seq, created_at, updated_at) "
                    "VALUES (900001, 'proofread-migration', 0, now(), now())"
                )
            )
        assert await _insert_utterance_row(engine, 1, "proofread", "pending")
        assert not await _insert_utterance_row(engine, 2, "bogus", "pending")
        assert not await _insert_utterance_row(engine, 3, "speech", "bogus")
    finally:
        await engine.dispose()

    _run_alembic(scratch_url, "downgrade", "0001")
    engine = create_async_engine(scratch_url)
    try:
        async with engine.connect() as conn:
            row = (
                await conn.execute(
                    text(
                        "SELECT kind, status, error_code FROM utterances "
                        "WHERE document_id = 900001"
                    )
                )
            ).one()
        assert tuple(row) == ("manual", "failed", "proofread_unsupported")
        assert not await _insert_utterance_row(engine, 4, "proofread", "pending")
    finally:
        await engine.dispose()

    _run_alembic(scratch_url, "upgrade", "head")
    engine = create_async_engine(scratch_url)
    try:
        assert await _insert_utterance_row(engine, 4, "proofread", "pending")
    finally:
        async with engine.begin() as conn:
            await conn.execute(
                text("DELETE FROM utterances WHERE document_id = 900001")
            )
            await conn.execute(text("DELETE FROM documents WHERE id = 900001"))
        await engine.dispose()


async def test_shared_root_unique_index_on_scratch_database(scratch_url: str) -> None:
    _run_alembic(scratch_url, "upgrade", "head")
    engine = create_async_engine(scratch_url)
    username = f"pg-shared-{uuid.uuid4().hex}"
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "INSERT INTO users (username, created_at, updated_at) "
                    "VALUES (:username, now(), now())"
                ),
                {"username": username},
            )
            user_id = (
                await conn.execute(
                    text("SELECT id FROM users WHERE username = :username"),
                    {"username": username},
                )
            ).scalar_one()
            await conn.execute(
                text(
                    "INSERT INTO folders (name, parent_id, owner_id, kind, "
                    "created_at, updated_at) "
                    "VALUES ('Общие', NULL, :user_id, 'shared', now(), now())"
                ),
                {"user_id": user_id},
            )
            with pytest.raises(IntegrityError):
                await conn.execute(
                    text(
                        "INSERT INTO folders (name, parent_id, owner_id, kind, "
                        "created_at, updated_at) "
                        "VALUES ('Общие', NULL, :user_id, 'shared', now(), now())"
                    ),
                    {"user_id": user_id},
                )
    finally:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "DELETE FROM folders WHERE owner_id IN "
                    "(SELECT id FROM users WHERE username = :username)"
                ),
                {"username": username},
            )
            await conn.execute(
                text("DELETE FROM users WHERE username = :username"),
                {"username": username},
            )
        await engine.dispose()


async def test_concurrent_commit_version_has_one_cas_winner(scratch_url: str) -> None:
    engine = create_async_engine(scratch_url)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    doc_id: int | None = None
    try:
        async with sessions() as session:
            doc = await documents_service.create_document(
                session, f"pg-integration-{uuid.uuid4().hex}"
            )
            doc_id = int(doc.id)
            head_id = doc.head_version_id
            assert head_id is not None
            utterance_ids: list[int] = []
            for _ in range(2):
                seq = await documents_service.allocate_utterance_seq(session, doc_id)
                utterance = Utterance(
                    document_id=doc_id,
                    seq=seq,
                    kind="manual",
                    status="pending",
                    text="pg integration concurrency",
                )
                session.add(utterance)
                await session.flush()
                utterance_ids.append(int(utterance.id))
            await session.commit()

        async def attempt(utterance_id: int) -> Version:
            async with sessions() as session:
                return await documents_service.commit_version(
                    session,
                    doc_id,
                    head_id,
                    documents_service.serialize_blocks([]),
                    utterance_id,
                    [],
                )

        results = await asyncio.gather(
            attempt(utterance_ids[0]),
            attempt(utterance_ids[1]),
            return_exceptions=True,
        )
        unexpected = [
            type(item).__name__
            for item in results
            if not isinstance(item, (Version, HeadMovedError))
        ]
        assert not unexpected, f"unexpected commit results: {unexpected}"
        winners = [item for item in results if isinstance(item, Version)]
        losers = [item for item in results if isinstance(item, HeadMovedError)]
        assert len(winners) == 1
        assert len(losers) == 1
        winner = winners[0]

        async with sessions() as session:
            current_doc = await session.get(Document, doc_id)
            assert current_doc is not None
            assert current_doc.head_version_id == winner.id
            version_rows = await session.execute(
                select(Version)
                .where(Version.document_id == doc_id)
                .order_by(Version.seq.asc())
            )
            versions = list(version_rows.scalars().all())
            assert [version.id for version in versions] == [head_id, winner.id]
            assert winner.parent_id == head_id
            assert winner.seq == 1
            assert winner.utterance_id in utterance_ids
            assert sum(
                1 for version in versions if version.utterance_id in utterance_ids
            ) == 1
    finally:
        if doc_id is not None:
            with contextlib.suppress(Exception):
                async with sessions() as session:
                    await documents_service.delete_document(session, doc_id)
        await engine.dispose()


async def test_advisory_lock_refuses_second_holder_and_recovers(
    scratch_url: str,
) -> None:
    engine = create_async_engine(scratch_url)
    first = None
    second = None
    try:
        first = await acquire_advisory_lock(engine)
        assert first is not None

        with pytest.raises(RuntimeError, match="advisory_lock_unavailable"):
            await acquire_advisory_lock(engine)

        await release_advisory_lock(first)
        first = None

        second = await acquire_advisory_lock(engine)
        assert second is not None
        await release_advisory_lock(second)
        second = None
    finally:
        if first is not None:
            await release_advisory_lock(first)
        if second is not None:
            await release_advisory_lock(second)
        await engine.dispose()
