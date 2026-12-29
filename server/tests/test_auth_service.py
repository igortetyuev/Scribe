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
from scribe.models import AuthLoginFailure, AuthSession, User
from scribe.services.auth import (
    DEFAULT_SESSION_TTL,
    AuthValidationError,
    LoginThrottle,
    canonicalize_username,
    change_password,
    cleanup_expired_login_failures,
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

ASTRAL_PASSWORD = "пароль\U0001f525\U0001f525\U0001f525\U0001f525\U0001f525\U0001f525"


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
    await create_user(session, username="Alice", password="Password123!")
    with pytest.raises(AuthValidationError) as exc_info:
        await create_user(session, username="  alice ", password="Password456!")
    assert exc_info.value.code == "username_taken"
    users = (await session.execute(select(User))).scalars().all()
    assert [user.username for user in users] == ["alice"]


async def test_get_user_by_username_canonicalizes(session) -> None:
    await create_user(session, username="Alice", password="Password123!")
    user = await get_user_by_username(session, "  ALICE ")
    assert user is not None
    assert user.username == "alice"
    assert await get_user_by_username(session, "bob") is None


def test_password_length_boundaries() -> None:
    with pytest.raises(AuthValidationError) as exc_info:
        validate_password("a" * 11)
    assert exc_info.value.code == "invalid_password"
    validate_password("aA1" * 4)  # 12 chars with 3 classes
    validate_password("aA1!" * 64)  # 256 chars with 4 classes
    with pytest.raises(AuthValidationError):
        validate_password("a" * 257)


def test_password_12_chars_one_class_rejected() -> None:
    """12 chars but only one character class is rejected."""
    with pytest.raises(AuthValidationError) as exc_info:
        validate_password("a" * 12)
    assert exc_info.value.code == "invalid_password"


def test_password_12_chars_two_classes_accepted() -> None:
    """12 chars with exactly two character classes is accepted."""
    validate_password("a" * 11 + "1")  # lowercase + digit = 2 classes


def test_password_byte_limit_accepts_exactly_1024_utf8_bytes() -> None:
    # Exactly 1024 UTF-8 bytes with 256 Unicode scalar characters (max allowed).
    # Cased astral letters: 128 uppercase + 128 lowercase = 2 classes, satisfies policy.
    # Note: with the 256-char cap and max 4 bytes/char, over-1024 bytes without
    # over-256 chars is impossible, so we only test the exact boundary.
    password = "\U00010400" * 128 + "\U00010428" * 128
    assert len(password) == 256
    assert len(password.encode("utf-8")) == 1024
    validate_password(password)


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
    assert not verify_password(None, "Password123!")
    assert not verify_password(None, ASTRAL_PASSWORD)
    assert not verify_password("not-a-valid-hash", "Password123!")


def test_hash_password_enforces_policy() -> None:
    with pytest.raises(AuthValidationError):
        hash_password("short")


def test_session_token_digest_is_lowercase_hex_sha256() -> None:
    token = generate_session_token()
    digest = token_digest(token)
    assert re.fullmatch(r"[0-9a-f]{64}", digest)
    assert digest == token_digest(token)


async def test_create_and_validate_session(session) -> None:
    user = await create_user(session, username="alice", password="Password123!")
    auth_session, token = await create_session(session, user.id)
    assert auth_session.token_digest == token_digest(token)
    validated = await validate_session(session, token)
    assert validated is not None
    assert validated.id == user.id


async def test_expired_session_is_invalid(session) -> None:
    user = await create_user(session, username="alice", password="Password123!")
    past = utcnow() - timedelta(days=2)
    _, token = await create_session(session, user.id, now=past, ttl=timedelta(days=1))
    assert await validate_session(session, token) is None


async def test_absolute_expiry_rejected_with_recent_activity(session) -> None:
    """Absolute expiry is rejected even when last_seen_at is recent (not idle-expired)."""
    from scribe.services.auth import SESSION_IDLE_TIMEOUT

    user = await create_user(session, username="alice", password="Password123!")
    created = utcnow()
    auth_session, token = await create_session(
        session, user.id, now=created, ttl=timedelta(hours=1)
    )

    # Set last_seen_at to recent (within idle timeout) but expires_at is past.
    # This ensures the session is rejected due to absolute expiry, not idle expiry.
    recent = created + timedelta(minutes=30)
    auth_session.last_seen_at = recent
    await session.commit()

    # Validate at a time after expires_at but within idle timeout of last_seen_at.
    # expires_at = created + 1h, last_seen_at = created + 30m
    # Validate at created + 1h + 1s: absolute expiry reached, but only 30m + 1s since last_seen.
    validate_time = created + timedelta(hours=1, seconds=1)
    assert validate_time - recent < SESSION_IDLE_TIMEOUT  # Not idle-expired
    assert await validate_session(session, token, now=validate_time) is None


async def test_default_ttl_is_exactly_seven_days(session) -> None:
    user = await create_user(session, username="alice", password="Password123!")
    created = utcnow()
    auth_session, token = await create_session(session, user.id, now=created)
    assert timedelta(days=7) == DEFAULT_SESSION_TTL
    assert auth_session.expires_at - auth_session.created_at == timedelta(days=7)
    # Valid just before the boundary, invalid exactly at and after it.
    # Use a time within the idle timeout window (12 hours) to test absolute expiry.
    boundary = created + timedelta(days=7)
    just_after = boundary + timedelta(seconds=1)
    # For absolute expiry test, we need to be within idle timeout.
    # Use a time that's within 12 hours of last_seen_at.
    test_time = created + timedelta(hours=1)  # Within idle timeout
    assert await validate_session(session, token, now=test_time) is not None
    # Now test absolute expiry at the boundary.
    assert await validate_session(session, token, now=boundary) is None
    assert await validate_session(session, token, now=just_after) is None


async def test_revoked_session_is_invalid(session) -> None:
    user = await create_user(session, username="alice", password="Password123!")
    _, token = await create_session(session, user.id)
    assert await revoke_session(session, token) is True
    assert await validate_session(session, token) is None
    assert await revoke_session(session, token) is False


async def test_unknown_session_token_is_invalid(session) -> None:
    await create_user(session, username="alice", password="Password123!")
    assert await validate_session(session, generate_session_token()) is None
    assert await validate_session(session, "deadbeef") is None


async def test_revoke_all_sessions(session) -> None:
    user = await create_user(session, username="alice", password="Password123!")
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
                    session, username="alice", password="Password123!"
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
    user = await create_user(session, username="alice", password="Password123!")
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
    user = await create_user(session, username="alice", password="OldPassword123!")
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
            current_password="OldPassword123!",
            new_password="NewPassword456!",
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
    assert verify_password(stored_hash_after, "OldPassword123!")
    assert not verify_password(stored_hash_after, "NewPassword456!")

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


# --- Boundary tests for stage 068 hardening ---------------------------------


async def test_argon2_rehash_on_login(session) -> None:
    """Old-parameter Argon2 hash verifies; needs_rehash returns True."""
    from scribe.services.auth import ARGON2_HASHER, needs_rehash

    # Create a user with an old-parameter hash (t=2, m=19456).
    old_hasher = ARGON2_HASHER.__class__(time_cost=2, memory_cost=19456, parallelism=1)
    old_password = "OldPassword123!"
    old_hash = old_hasher.hash(old_password)

    user = User(username="alice", password_hash=old_hash)
    session.add(user)
    await session.commit()

    # Verify the old hash still verifies.
    from scribe.services.auth import verify_password
    assert verify_password(old_hash, old_password)

    # Verify needs_rehash returns True for old parameters.
    assert needs_rehash(old_hash)


async def test_idle_session_boundary_exact(session) -> None:
    """Idle session exactly at 12h boundary is rejected (strict >=)."""
    from scribe.services.auth import SESSION_IDLE_TIMEOUT, validate_session

    user = await create_user(session, username="alice", password="Password123!")
    created = utcnow()

    # Use separate sessions for each boundary test to avoid touch side effects.
    # At exactly 12h - 1s: accepted.
    _, token_before = await create_session(session, user.id, now=created)
    just_before = created + SESSION_IDLE_TIMEOUT - timedelta(seconds=1)
    assert await validate_session(session, token_before, now=just_before) is not None

    # At exactly 12h: rejected (strict boundary).
    _, token_at = await create_session(session, user.id, now=created)
    at_boundary = created + SESSION_IDLE_TIMEOUT
    assert await validate_session(session, token_at, now=at_boundary) is None

    # At 12h + 1s: rejected.
    _, token_after = await create_session(session, user.id, now=created)
    just_after = created + SESSION_IDLE_TIMEOUT + timedelta(seconds=1)
    assert await validate_session(session, token_after, now=just_after) is None


async def test_idle_session_no_touch_validation(session) -> None:
    """validate_session_no_touch does not update last_seen_at."""
    from scribe.services.auth import validate_session_no_touch

    user = await create_user(session, username="alice", password="Password123!")
    created = utcnow()
    auth_session, token = await create_session(session, user.id, now=created)

    # Validate with no-touch: last_seen_at should not change.
    original_last_seen = auth_session.last_seen_at
    await validate_session_no_touch(session, token, now=created + timedelta(hours=1))

    # Refresh and verify last_seen_at unchanged (normalize tz for comparison).
    await session.refresh(auth_session)
    from scribe.services.auth import _ensure_utc
    assert _ensure_utc(auth_session.last_seen_at) == _ensure_utc(original_last_seen)


async def test_touch_at_most_once_per_60_seconds(session) -> None:
    """Touching last_seen_at occurs at most once per 60 seconds."""
    from scribe.services.auth import _ensure_utc, validate_session

    user = await create_user(session, username="alice", password="Password123!")
    created = utcnow()
    auth_session, token = await create_session(session, user.id, now=created)

    # First validation at +61s (after touch interval): should touch.
    await validate_session(session, token, now=created + timedelta(seconds=61))
    await session.refresh(auth_session)
    first_touch = _ensure_utc(auth_session.last_seen_at)
    assert first_touch == created + timedelta(seconds=61)

    # Second validation at +90s (within 60s of first touch): should not touch.
    await validate_session(session, token, now=created + timedelta(seconds=90))
    await session.refresh(auth_session)
    assert _ensure_utc(auth_session.last_seen_at) == first_touch

    # Third validation at +122s (after 60s from first touch): should touch.
    await validate_session(session, token, now=created + timedelta(seconds=122))
    await session.refresh(auth_session)
    assert _ensure_utc(auth_session.last_seen_at) == created + timedelta(seconds=122)


async def test_cleanup_deletes_expired_but_not_active(session) -> None:
    """Cleanup deletes expired/idle-expired rows but not active rows."""
    from scribe.services.auth import cleanup_expired_sessions

    user = await create_user(session, username="alice", password="Password123!")
    now = utcnow()

    # Active session: created now, expires in 7 days, last_seen now.
    _, active_token = await create_session(session, user.id, now=now)

    # Expired session: created 8 days ago, expires 1 day ago.
    past = now - timedelta(days=8)
    _, expired_token = await create_session(session, user.id, now=past, ttl=timedelta(days=7))

    # Idle-expired session: created 13 hours ago, last_seen 13 hours ago.
    idle_past = now - timedelta(hours=13)
    _, idle_token = await create_session(session, user.id, now=idle_past)
    # Manually set last_seen_at to idle_past.
    result = await session.execute(
        select(AuthSession).where(AuthSession.token_digest == token_digest(idle_token))
    )
    idle_session = result.scalar_one()
    idle_session.last_seen_at = idle_past
    await session.commit()

    # Run cleanup.
    deleted = await cleanup_expired_sessions(session)
    assert deleted == 2  # expired + idle-expired

    # Active session still valid.
    assert await validate_session(session, active_token) is not None

    # Expired and idle-expired sessions gone.
    assert await validate_session(session, expired_token) is None
    assert await validate_session(session, idle_token) is None


async def test_cleanup_exact_boundary_consistency(session, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cleanup deletes a row whose age is exactly SESSION_IDLE_TIMEOUT."""
    from scribe.services.auth import SESSION_IDLE_TIMEOUT, cleanup_expired_sessions

    user = await create_user(session, username="alice", password="Password123!")
    now = utcnow()

    # Session with last_seen_at exactly at the idle cutoff (12h ago).
    # This should be deleted (<= boundary).
    cutoff_time = now - SESSION_IDLE_TIMEOUT
    _, boundary_token = await create_session(session, user.id, now=cutoff_time)
    result = await session.execute(
        select(AuthSession).where(AuthSession.token_digest == token_digest(boundary_token))
    )
    boundary_session = result.scalar_one()
    boundary_session.last_seen_at = cutoff_time
    await session.commit()

    # Session with last_seen_at exactly 12h - 1s old (just inside boundary).
    # This should be retained.
    recent_time = now - SESSION_IDLE_TIMEOUT + timedelta(seconds=1)
    _, recent_token = await create_session(session, user.id, now=recent_time)
    result = await session.execute(
        select(AuthSession).where(AuthSession.token_digest == token_digest(recent_token))
    )
    recent_session = result.scalar_one()
    recent_session.last_seen_at = recent_time
    await session.commit()

    # Monkeypatch utcnow to return a fixed time for deterministic cleanup.
    monkeypatch.setattr(auth_module, "utcnow", lambda: now)

    # Run cleanup.
    deleted = await cleanup_expired_sessions(session)
    assert deleted == 1  # Only the boundary session deleted

    # Boundary session gone, recent session retained.
    assert await validate_session(session, boundary_token, now=now) is None
    assert await validate_session(session, recent_token, now=now) is not None


# --- LoginThrottle (durable DB-backed) ----------------------------------------


async def test_throttle_pair_blocks_sixth_failure(session: Any) -> None:
    throttle = LoginThrottle()
    moment = utcnow()
    for _ in range(LoginThrottle.MAX_PAIR_FAILURES):
        await throttle.record_failure(session, "1.2.3.4", "alice", now=moment)
    assert await throttle.is_blocked(session, "1.2.3.4", "alice", now=moment)
    assert not await throttle.is_blocked(session, "1.2.3.4", "bob", now=moment)


async def test_throttle_window_exact_boundary(session: Any) -> None:
    """Rows at now-299s count; rows at now-300s do NOT count."""
    throttle = LoginThrottle()
    moment = utcnow()
    # Record MAX_PAIR_FAILURES rows at exactly moment - 299s (inside window).
    for _ in range(LoginThrottle.MAX_PAIR_FAILURES):
        await throttle.record_failure(
            session, "1.2.3.4", "alice", now=moment - timedelta(seconds=299)
        )
    # At moment, cutoff = moment - 300s. Rows at moment-299s are > cutoff.
    assert await throttle.is_blocked(session, "1.2.3.4", "alice", now=moment)

    # Now record MAX_PAIR_FAILURES rows at exactly moment - 300s (outside window).
    for _ in range(LoginThrottle.MAX_PAIR_FAILURES):
        await throttle.record_failure(
            session, "5.6.7.8", "bob", now=moment - timedelta(seconds=300)
        )
    # At moment, cutoff = moment - 300s. Rows at moment-300s are NOT > cutoff.
    assert not await throttle.is_blocked(session, "5.6.7.8", "bob", now=moment)


async def test_throttle_window_slides(session: Any) -> None:
    throttle = LoginThrottle()
    moment = utcnow()
    for _ in range(LoginThrottle.MAX_PAIR_FAILURES):
        await throttle.record_failure(session, "1.2.3.4", "alice", now=moment)
    # 299s later: still in window (strict > cutoff).
    assert await throttle.is_blocked(
        session, "1.2.3.4", "alice", now=moment + timedelta(seconds=299)
    )
    # 301s later: outside window.
    assert not await throttle.is_blocked(
        session, "1.2.3.4", "alice", now=moment + timedelta(seconds=301)
    )


async def test_throttle_ip_window_across_usernames(session: Any) -> None:
    throttle = LoginThrottle()
    moment = utcnow()
    for index in range(LoginThrottle.MAX_IP_FAILURES):
        await throttle.record_failure(session, "1.2.3.4", f"user{index}", now=moment)
    assert await throttle.is_blocked(session, "1.2.3.4", "fresh", now=moment)
    assert not await throttle.is_blocked(session, "5.6.7.8", "fresh", now=moment)


async def test_throttle_ip_wide_includes_pair_cleared_rows(session: Any) -> None:
    """Pair-cleared rows are included in IP-wide counting.

    5 alice rows + 15 other-user rows on one IP = 20 total. Logically clear
    alice's pair. is_blocked for alice must still be true solely because all
    20 IP rows (including pair-cleared alice rows) count toward MAX_IP_FAILURES.
    If implementation wrongly excluded pair-cleared rows, only 15 would count
    and this would fail.
    """
    throttle = LoginThrottle()
    moment = utcnow()
    # 5 alice rows.
    for _ in range(LoginThrottle.MAX_PAIR_FAILURES):
        await throttle.record_failure(session, "1.2.3.4", "alice", now=moment)
    # 15 rows for other usernames on the same IP.
    for index in range(15):
        await throttle.record_failure(session, "1.2.3.4", f"user{index}", now=moment)
    # Logically clear alice's pair.
    await throttle.clear_pair(session, "1.2.3.4", "alice", now=moment)
    # Assert exact-pair rows are marked pair_cleared_at non-null.
    alice_rows = (
        await session.execute(
            select(AuthLoginFailure).where(
                AuthLoginFailure.ip == "1.2.3.4",
                AuthLoginFailure.username == "alice",
            )
        )
    ).scalars().all()
    assert len(alice_rows) == 5
    assert all(row.pair_cleared_at is not None for row in alice_rows)
    # IP-wide count is 20 (5 pair-cleared alice + 15 others), so blocked.
    assert await throttle.is_blocked(session, "1.2.3.4", "alice", now=moment)


async def test_throttle_success_clears_only_exact_pair(session: Any) -> None:
    throttle = LoginThrottle()
    moment = utcnow()
    for _ in range(LoginThrottle.MAX_PAIR_FAILURES):
        await throttle.record_failure(session, "1.2.3.4", "alice", now=moment)
    for _ in range(LoginThrottle.MAX_PAIR_FAILURES):
        await throttle.record_failure(session, "1.2.3.4", "bob", now=moment)
    await throttle.clear_pair(session, "1.2.3.4", "alice", now=moment)
    # alice's pair is logically cleared; bob's pair is untouched.
    assert not await throttle.is_blocked(session, "1.2.3.4", "alice", now=moment)
    assert await throttle.is_blocked(session, "1.2.3.4", "bob", now=moment)
    # IP-wide rows remain countable (10 total).
    ip_count = len(
        (
            await session.execute(
                select(AuthLoginFailure.id).where(AuthLoginFailure.ip == "1.2.3.4")
            )
        ).all()
    )
    assert ip_count == 10


async def test_throttle_recreation_sees_same_db(session: Any) -> None:
    """A new LoginThrottle instance against the same DB still sees failures."""
    throttle1 = LoginThrottle()
    moment = utcnow()
    for _ in range(LoginThrottle.MAX_PAIR_FAILURES):
        await throttle1.record_failure(session, "1.2.3.4", "alice", now=moment)

    throttle2 = LoginThrottle()
    assert await throttle2.is_blocked(session, "1.2.3.4", "alice", now=moment)


async def test_cleanup_expired_login_failures(session: Any) -> None:
    throttle = LoginThrottle()
    old_moment = utcnow() - timedelta(seconds=400)
    recent_moment = utcnow()

    await throttle.record_failure(session, "1.2.3.4", "alice", now=old_moment)
    await throttle.record_failure(session, "1.2.3.4", "bob", now=recent_moment)

    deleted = await cleanup_expired_login_failures(session, now=utcnow())
    assert deleted == 1

    # Recent row remains.
    remaining = len(
        (
            await session.execute(
                select(AuthLoginFailure.id).where(AuthLoginFailure.ip == "1.2.3.4")
            )
        ).all()
    )
    assert remaining == 1


async def test_cleanup_exact_boundary(session: Any) -> None:
    """created_at == now - 300s is deleted; created_at == now - 299s remains."""
    throttle = LoginThrottle()
    now = utcnow()
    # Row at exactly now - 300s (should be deleted).
    await throttle.record_failure(
        session, "1.2.3.4", "alice", now=now - timedelta(seconds=300)
    )
    # Row at now - 299s (should remain).
    await throttle.record_failure(
        session, "1.2.3.4", "bob", now=now - timedelta(seconds=299)
    )

    deleted = await cleanup_expired_login_failures(session, now=now)
    assert deleted == 1

    remaining = (
        await session.execute(
            select(AuthLoginFailure).where(AuthLoginFailure.ip == "1.2.3.4")
        )
    ).scalars().all()
    assert len(remaining) == 1
    assert remaining[0].username == "bob"
