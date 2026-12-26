"""Unit tests for auth primitives: usernames, passwords, Argon2id, sessions."""

from __future__ import annotations

import asyncio
import re
from datetime import timedelta
from typing import Any

import pytest
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import StaticPool

import scribe.services.auth as auth_module
from scribe.db import Base, utcnow
from scribe.models import AuthSession, User
from scribe.services.auth import (
    DEFAULT_SESSION_TTL,
    AuthValidationError,
    canonicalize_username,
    change_password,
    create_session,
    create_user,
    generate_session_token,
    get_user_by_username,
    hash_password,
    revoke_all_sessions,
    revoke_session,
    token_digest,
    validate_password,
    validate_session,
    verify_password,
)

ASTRAL_PASSWORD = "пароль\U0001f525\U0001f525\U0001f525\U0001f525"


def test_canonicalize_username_collapses_case_and_whitespace() -> None:
    assert canonicalize_username("Alice") == "alice"
    assert canonicalize_username("alice") == "alice"
    assert canonicalize_username("  alice  ") == "alice"
    assert canonicalize_username("\tALICE\n") == "alice"
    assert canonicalize_username("a.b_c-d1") == "a.b_c-d1"
    assert canonicalize_username("1abc") == "1abc"
    assert canonicalize_username("a" * 64) == "a" * 64


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "-abc",
        "_abc",
        ".abc",
        "a b",
        "a" * 65,
        "иван",
        "üsér",
        "alice\nbob",
        "a\x00b",
    ],
)
def test_canonicalize_username_rejects_invalid(raw: str) -> None:
    with pytest.raises(AuthValidationError) as exc_info:
        canonicalize_username(raw)
    assert exc_info.value.code == "invalid_username"


def test_username_duplicate_canonical_identity() -> None:
    # Canonical duplicates collapse to the same identity; the second is taken.
    assert canonicalize_username("Alice") == canonicalize_username(" alice ")


async def test_create_user_duplicate_canonical_username_rejected(session) -> None:
    await create_user(session, username="Alice", password="password123")
    with pytest.raises(AuthValidationError) as exc_info:
        await create_user(session, username="  alice ", password="password456")
    assert exc_info.value.code == "username_taken"
    users = (await session.execute(select(User))).scalars().all()
    assert [user.username for user in users] == ["alice"]


async def test_get_user_by_username_canonicalizes(session) -> None:
    await create_user(session, username="Alice", password="password123")
    user = await get_user_by_username(session, "  ALICE ")
    assert user is not None
    assert user.username == "alice"
    assert await get_user_by_username(session, "bob") is None


def test_password_length_boundaries() -> None:
    with pytest.raises(AuthValidationError) as exc_info:
        validate_password("a" * 7)
    assert exc_info.value.code == "invalid_password"
    validate_password("a" * 8)
    validate_password("a" * 256)
    with pytest.raises(AuthValidationError):
        validate_password("a" * 257)


def test_password_byte_limit_accepts_exactly_1024_utf8_bytes() -> None:
    # 256 astral chars = exactly 1024 UTF-8 bytes: accepted.
    validate_password("\U0001f525" * 256)


@pytest.mark.parametrize(
    "password",
    [
        "pass\x00word123",
        "pass\x1fword123",
        "pass\x80word123",
        "pass\x9fword123",
    ],
)
def test_password_rejects_control_characters(password: str) -> None:
    with pytest.raises(AuthValidationError) as exc_info:
        validate_password(password)
    assert exc_info.value.code == "invalid_password"


def test_hash_and_verify_password_byte_exact() -> None:
    password_hash = hash_password(ASTRAL_PASSWORD)
    assert verify_password(password_hash, ASTRAL_PASSWORD)
    assert not verify_password(password_hash, ASTRAL_PASSWORD[:-1])
    # Case/byte differences are never folded: a visually similar variant fails.
    assert not verify_password(password_hash, "Пароль\U0001f525\U0001f525\U0001f525\U0001f525")


def test_verify_password_unknown_and_passwordless_fail_indistinguishably() -> None:
    assert not verify_password(None, "password123")
    assert not verify_password(None, ASTRAL_PASSWORD)
    assert not verify_password("not-a-valid-hash", "password123")


def test_hash_password_enforces_policy() -> None:
    with pytest.raises(AuthValidationError):
        hash_password("short")


def test_session_token_digest_is_lowercase_hex_sha256() -> None:
    token = generate_session_token()
    digest = token_digest(token)
    assert re.fullmatch(r"[0-9a-f]{64}", digest)
    assert digest == token_digest(token)


async def test_create_and_validate_session(session) -> None:
    user = await create_user(session, username="alice", password="password123")
    auth_session, token = await create_session(session, user.id)
    assert auth_session.token_digest == token_digest(token)
    validated = await validate_session(session, token)
    assert validated is not None
    assert validated.id == user.id


async def test_expired_session_is_invalid(session) -> None:
    user = await create_user(session, username="alice", password="password123")
    past = utcnow() - timedelta(days=2)
    _, token = await create_session(session, user.id, now=past, ttl=timedelta(days=1))
    assert await validate_session(session, token) is None


async def test_default_ttl_is_exactly_seven_days(session) -> None:
    user = await create_user(session, username="alice", password="password123")
    created = utcnow()
    auth_session, token = await create_session(session, user.id, now=created)
    assert timedelta(days=7) == DEFAULT_SESSION_TTL
    assert auth_session.expires_at - auth_session.created_at == timedelta(days=7)
    # Valid just before the boundary, invalid exactly at and after it.
    boundary = created + timedelta(days=7)
    just_before = boundary - timedelta(seconds=1)
    just_after = boundary + timedelta(seconds=1)
    assert await validate_session(session, token, now=just_before) is not None
    assert await validate_session(session, token, now=boundary) is None
    assert await validate_session(session, token, now=just_after) is None


async def test_revoked_session_is_invalid(session) -> None:
    user = await create_user(session, username="alice", password="password123")
    _, token = await create_session(session, user.id)
    assert await revoke_session(session, token) is True
    assert await validate_session(session, token) is None
    assert await revoke_session(session, token) is False


async def test_unknown_session_token_is_invalid(session) -> None:
    await create_user(session, username="alice", password="password123")
    assert await validate_session(session, generate_session_token()) is None
    assert await validate_session(session, "deadbeef") is None


async def test_revoke_all_sessions(session) -> None:
    user = await create_user(session, username="alice", password="password123")
    tokens = []
    for _ in range(3):
        _, token = await create_session(session, user.id)
        tokens.append(token)
    assert await revoke_all_sessions(session, user.id) == 3
    for token in tokens:
        assert await validate_session(session, token) is None
    assert await revoke_all_sessions(session, user.id) == 0


async def test_user_deletion_cascades_sessions() -> None:
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_sqlite_fks(dbapi_connection: Any, _record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    try:
        async with engine.connect() as conn:
            session_factory = async_sessionmaker(conn, expire_on_commit=False)
            async with session_factory() as session:
                user = await create_user(
                    session, username="alice", password="password123"
                )
                _, token = await create_session(session, user.id)
                await session.commit()
            async with session_factory() as session:
                assert await validate_session(session, token) is not None
                stored_user = await session.get(User, user.id)
                assert stored_user is not None
                await session.delete(stored_user)
                await session.commit()
            async with session_factory() as session:
                assert await validate_session(session, token) is None
                assert (
                    await session.execute(select(AuthSession))
                ).scalars().all() == []
    finally:
        await engine.dispose()


async def test_session_stores_only_digest_not_token(session) -> None:
    user = await create_user(session, username="alice", password="password123")
    _, token = await create_session(session, user.id)
    stored = (await session.execute(select(AuthSession))).scalars().all()
    assert len(stored) == 1
    assert stored[0].token_digest == token_digest(token)
    assert token not in stored[0].token_digest


async def test_change_password_commit_failure_preserves_hash_and_sessions(
    session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failure-injection: a mid-transaction commit failure after the hash
    update and the session DELETE are staged must roll back atomically —
    the persisted hash still verifies only the old password and every
    original session row survives, valid and unrevoked."""
    user = await create_user(session, username="alice", password="old-password-123")
    # Captured upfront: after the rollback below every ORM object is expired,
    # and attribute access cannot perform IO outside the async bridge.
    user_id = int(user.id)
    tokens: list[str] = []
    for _ in range(3):
        _, token = await create_session(session, user_id)
        tokens.append(token)
    stored_hash_before = (
        await session.execute(select(User.password_hash).where(User.id == user_id))
    ).scalar_one()
    digests_before = set(
        (
            await session.execute(
                select(AuthSession.token_digest).where(AuthSession.user_id == user_id)
            )
        )
        .scalars()
        .all()
    )
    assert len(digests_before) == 3

    real_commit = AsyncSession.commit
    armed = {"fail": False}

    async def commit_with_injected_failure(self: AsyncSession) -> None:
        if armed["fail"]:
            # Flush first so both the hash UPDATE and the revoking DELETE are
            # staged inside the transaction, then fail before the COMMIT —
            # the classic mid-commit crash window.
            await self.flush()
            raise RuntimeError("injected commit failure")
        return await real_commit(self)

    monkeypatch.setattr(AsyncSession, "commit", commit_with_injected_failure)
    armed["fail"] = True
    with pytest.raises(RuntimeError, match="injected commit failure"):
        await change_password(
            session,
            user,
            current_password="old-password-123",
            new_password="new-password-456",
            current_token=tokens[0],
        )
    armed["fail"] = False
    # The caller-visible failure path: roll back the broken transaction,
    # exactly as the session lifecycle does on error.
    await session.rollback()

    stored_hash_after = (
        await session.execute(select(User.password_hash).where(User.id == user_id))
    ).scalar_one()
    assert stored_hash_after == stored_hash_before
    assert verify_password(stored_hash_after, "old-password-123")
    assert not verify_password(stored_hash_after, "new-password-456")

    rows = (
        (
            await session.execute(
                select(AuthSession).where(AuthSession.user_id == user_id)
            )
        )
        .scalars()
        .all()
    )
    assert len(rows) == 3
    assert {row.token_digest for row in rows} == digests_before
    # No partial revocation: every original token still validates.
    for token in tokens:
        validated = await validate_session(session, token)
        assert validated is not None
        assert int(validated.id) == user_id


async def test_concurrent_create_user_duplicate_exactly_one_winner(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Constraint-level race: two simultaneous create_user attempts for the
    same canonical username against a file-backed SQLite database produce
    exactly one persisted user, exactly one username_taken loser, and no
    partial duplicate rows."""
    db_url = f"sqlite+aiosqlite:///{tmp_path}/race.db"
    engine = create_async_engine(
        db_url,
        connect_args={"check_same_thread": False, "timeout": 10},
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    maker = async_sessionmaker(engine, expire_on_commit=False)
    try:
        # Cheap deterministic hashing keeps the race fast and tags the
        # winner's password in the stored value.
        monkeypatch.setattr(
            auth_module,
            "hash_password",
            lambda password: f"test-hash:{password}",
        )
        barrier = asyncio.Barrier(2)
        real_flush = AsyncSession.flush

        async def coordinated_flush(self: AsyncSession) -> None:
            # Both racing flushes enter the database simultaneously; SQLite
            # lock/busy-timeout ordering then serializes them so one insert
            # hits the UNIQUE constraint after the winner commits.
            await barrier.wait()
            return await real_flush(self)

        monkeypatch.setattr(AsyncSession, "flush", coordinated_flush)

        session_a = maker()
        session_b = maker()
        try:
            results = await asyncio.gather(
                create_user(session_a, username="Alice", password="password-aaa"),
                create_user(session_b, username=" alice ", password="password-bbb"),
                return_exceptions=True,
            )
        finally:
            await session_a.close()
            await session_b.close()

        unexpected = [
            item
            for item in results
            if not isinstance(item, (User, AuthValidationError))
        ]
        assert not unexpected, f"unexpected outcomes: {unexpected!r}"
        winners = [item for item in results if isinstance(item, User)]
        losers = [item for item in results if isinstance(item, AuthValidationError)]
        assert len(winners) == 1
        assert len(losers) == 1
        assert losers[0].code == "username_taken"

        async with maker() as verify:
            users = (await verify.execute(select(User))).scalars().all()
        assert len(users) == 1
        assert users[0].username == "alice"
        # The persisted row is exactly the winner's insert — no partial rows.
        assert users[0].password_hash in {
            "test-hash:password-aaa",
            "test-hash:password-bbb",
        }
        assert int(users[0].id) == int(winners[0].id)
    finally:
        await engine.dispose()