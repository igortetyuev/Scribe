"""Auth primitives: username canonicalization, password policy, Argon2id hashing, sessions.

Never log or print password material, password hashes, or session tokens.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import ipaddress
import logging
import re
import secrets
from collections.abc import Mapping, MutableMapping
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from sqlalchemy import CursorResult, delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.datastructures import Headers

from scribe.db import utcnow
from scribe.models import AuthLoginFailure, AuthSession, User

logger = logging.getLogger(__name__)

# Argon2id parameters, centralized per the auth security policy.
ARGON2_TIME_COST = 3
ARGON2_MEMORY_COST = 47104
ARGON2_PARALLELISM = 1
ARGON2_HASHER = PasswordHasher(
    time_cost=ARGON2_TIME_COST,
    memory_cost=ARGON2_MEMORY_COST,
    parallelism=ARGON2_PARALLELISM,
)

USERNAME_MAX_LENGTH = 64
USERNAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")

PASSWORD_MIN_CHARS = 12
PASSWORD_MAX_CHARS = 256
PASSWORD_MAX_BYTES = 1024
PASSWORD_MIN_CLASSES = 2

SESSION_TOKEN_BYTES = 32
DEFAULT_SESSION_TTL = timedelta(days=7)

_DUMMY_HASH: str | None = None


class AuthValidationError(ValueError):
    """Validation failure carrying a safe, client-facing error code."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


def canonicalize_username(raw: str) -> str:
    """Strip outer whitespace, ASCII-lowercase, and enforce the canonical form."""
    candidate = raw.strip().lower()
    if not candidate.isascii() or not USERNAME_PATTERN.fullmatch(candidate):
        raise AuthValidationError("invalid_username")
    return candidate


def validate_password(password: str) -> None:
    """Enforce the password policy; byte-exact UTF-8, no normalization or folding."""
    if len(password) < PASSWORD_MIN_CHARS or len(password) > PASSWORD_MAX_CHARS:
        raise AuthValidationError("invalid_password")
    if len(password.encode("utf-8")) > PASSWORD_MAX_BYTES:
        raise AuthValidationError("invalid_password")
    for char in password:
        char_code = ord(char)
        if char_code < 0x20 or 0x80 <= char_code <= 0x9F:
            raise AuthValidationError("invalid_password")
    # Character class check: at least PASSWORD_MIN_CLASSES of 4 classes.
    classes = 0
    if any(c.islower() for c in password):
        classes += 1
    if any(c.isupper() for c in password):
        classes += 1
    if any(c.isdigit() for c in password):
        classes += 1
    if any(not c.isalnum() for c in password):
        classes += 1
    if classes < PASSWORD_MIN_CLASSES:
        raise AuthValidationError("invalid_password")


def _hash_password_raw(password: str) -> str:
    """Hash password with current Argon2 parameters; no policy enforcement.

    Used for transparent rehash-on-login where the password has already been
    verified and policy must not be retroactively enforced.
    """
    return ARGON2_HASHER.hash(password)


def hash_password(password: str) -> str:
    validate_password(password)
    return _hash_password_raw(password)


def _dummy_hash() -> str:
    global _DUMMY_HASH
    if _DUMMY_HASH is None:
        _DUMMY_HASH = ARGON2_HASHER.hash("dummy-password-for-timing-equality")
    return _DUMMY_HASH


def verify_password(password_hash: str | None, password: str) -> bool:
    """Verify a password against a stored hash; unknown/passwordless users fail
    indistinguishably via dummy verification."""
    if password_hash is None:
        with contextlib.suppress(
            VerifyMismatchError, VerificationError, InvalidHashError
        ):
            ARGON2_HASHER.verify(_dummy_hash(), password)
        return False
    try:
        return bool(ARGON2_HASHER.verify(password_hash, password))
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def needs_rehash(password_hash: str) -> bool:
    """Return True when the stored hash uses parameters weaker than current."""
    try:
        return ARGON2_HASHER.check_needs_rehash(password_hash)
    except (InvalidHashError, VerificationError):
        return False


def generate_session_token() -> str:
    return secrets.token_urlsafe(SESSION_TOKEN_BYTES)


def token_digest(token: str) -> str:
    """Lowercase hex SHA-256 digest; only digests are ever stored."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _ensure_utc(value: datetime) -> datetime:
    """SQLite returns naive datetimes; normalize to UTC for comparison."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


async def get_user_by_username(session: AsyncSession, username: str) -> User | None:
    canonical = canonicalize_username(username)
    result = await session.execute(select(User).where(User.username == canonical))
    return result.scalar_one_or_none()


async def create_user(
    session: AsyncSession, *, username: str, password: str
) -> User:
    canonical = canonicalize_username(username)
    password_hash = hash_password(password)
    user = User(username=canonical, password_hash=password_hash)
    session.add(user)
    try:
        await session.flush()
    except IntegrityError:
        await session.rollback()
        raise AuthValidationError("username_taken") from None
    await session.commit()
    logger.info("user_created id=%s", user.id)
    return user


async def create_session(
    session: AsyncSession,
    user_id: int,
    *,
    now: datetime | None = None,
    ttl: timedelta = DEFAULT_SESSION_TTL,
) -> tuple[AuthSession, str]:
    """Create a session row and return it together with the plaintext token.

    The token is returned exactly once; only its digest is persisted.
    """
    moment = now if now is not None else utcnow()
    token = generate_session_token()
    auth_session = AuthSession(
        user_id=user_id,
        token_digest=token_digest(token),
        created_at=moment,
        expires_at=moment + ttl,
        last_seen_at=moment,
    )
    session.add(auth_session)
    await session.flush()
    await session.commit()
    return auth_session, token


SESSION_IDLE_TIMEOUT = timedelta(hours=12)
SESSION_TOUCH_INTERVAL = timedelta(seconds=60)


async def validate_session(
    session: AsyncSession, token: str, *, now: datetime | None = None
) -> User | None:
    """Return the user for a valid, unexpired session token, else None.

    Checks both absolute expiry and idle timeout. Touches last_seen_at at most
    once per SESSION_TOUCH_INTERVAL.
    """
    moment = now if now is not None else utcnow()
    result = await session.execute(
        select(AuthSession, User)
        .join(User, AuthSession.user_id == User.id)
        .where(AuthSession.token_digest == token_digest(token))
    )
    row = result.one_or_none()
    if row is None:
        return None
    auth_session, user = row
    if _ensure_utc(auth_session.expires_at) <= moment:
        return None
    # Idle timeout check: strict boundary, >= means expired.
    last_seen = _ensure_utc(auth_session.last_seen_at)
    if moment - last_seen >= SESSION_IDLE_TIMEOUT:
        return None
    # Touch last_seen_at at most once per interval.
    if moment - last_seen > SESSION_TOUCH_INTERVAL:
        auth_session.last_seen_at = moment
        await session.commit()
    return user


async def validate_session_no_touch(
    session: AsyncSession, token: str, *, now: datetime | None = None
) -> User | None:
    """Return the user for a valid session without touching last_seen_at.

    Used by periodic websocket revalidation to avoid keeping idle sessions alive.
    """
    moment = now if now is not None else utcnow()
    result = await session.execute(
        select(AuthSession, User)
        .join(User, AuthSession.user_id == User.id)
        .where(AuthSession.token_digest == token_digest(token))
    )
    row = result.one_or_none()
    if row is None:
        return None
    auth_session, user = row
    if _ensure_utc(auth_session.expires_at) <= moment:
        return None
    last_seen = _ensure_utc(auth_session.last_seen_at)
    if moment - last_seen >= SESSION_IDLE_TIMEOUT:
        return None
    return user


async def cleanup_expired_sessions(session: AsyncSession) -> int:
    """Delete sessions that are absolutely expired or idle-expired.

    Returns the number of rows deleted.
    """
    moment = utcnow()
    idle_cutoff = moment - SESSION_IDLE_TIMEOUT
    result = cast(
        "CursorResult[Any]",
        await session.execute(
            delete(AuthSession).where(
                (AuthSession.expires_at <= moment) |
                (AuthSession.last_seen_at <= idle_cutoff)
            )
        ),
    )
    await session.commit()
    return result.rowcount


async def revoke_session(session: AsyncSession, token: str) -> bool:
    """Revoke one session by token; return True if a row was removed."""
    result = cast(
        "CursorResult[Any]", await session.execute(delete(AuthSession).where(
            AuthSession.token_digest == token_digest(token)
        ))
    )
    await session.commit()
    return result.rowcount > 0


async def revoke_all_sessions(session: AsyncSession, user_id: int) -> int:
    """Revoke every session for a user; return the number of rows removed."""
    result = cast(
        "CursorResult[Any]",
        await session.execute(delete(AuthSession).where(AuthSession.user_id == user_id)),
    )
    await session.commit()
    return result.rowcount


async def change_password(
    session: AsyncSession,
    user: User,
    *,
    current_password: str,
    new_password: str,
    current_token: str,
) -> bool:
    """Verify the current password, update the hash, and revoke every other
    session in one transaction; return False when the current password is wrong.

    The session proving the current password (``current_token``) is retained.
    """
    if not verify_password(user.password_hash, current_password):
        return False
    validate_password(new_password)
    user.password_hash = hash_password(new_password)
    await session.execute(
        delete(AuthSession).where(
            AuthSession.user_id == user.id,
            AuthSession.token_digest != token_digest(current_token),
        )
    )
    await session.commit()
    return True


def forwarded_context(scope: Mapping[str, Any]) -> tuple[str, bool]:
    """Return ``(effective_ip, is_secure_transport)`` for an ASGI scope.

    Forwarding headers are honored only when:
    1. The direct ASGI TCP peer parses as an IP and exactly matches one
       configured trusted proxy IP, AND
    2. ``X-Scribe-Proxy-Token`` matches the configured ``proxy_token``
       using constant-time comparison.

    Empty configured token fails closed. Absent/wrong token or untrusted
    peer means XFF/XFP are ignored entirely. Malformed XFF entries are
    skipped right-to-left; direct peer is used if none valid. Accepted
    IPs are canonicalized. Valid XFP is exactly ``http``/``https``.
    """
    from scribe.config import get_settings

    settings = get_settings()
    client = scope.get("client")
    peer_ip: str | None = client[0] if client else None
    scheme = str(scope.get("scheme", "http")).lower()

    # Determine if the direct peer is a trusted proxy.
    is_trusted_proxy = False
    if peer_ip:
        try:
            peer_addr = ipaddress.ip_address(peer_ip)
            for trusted_str in settings.trusted_proxy_ip_list:
                try:
                    trusted_addr = ipaddress.ip_address(trusted_str)
                    if peer_addr == trusted_addr:
                        is_trusted_proxy = True
                        break
                except ValueError:
                    continue
        except ValueError:
            pass

    # Check proxy token (constant-time, fail closed on empty).
    token_ok = False
    if is_trusted_proxy and settings.proxy_token:
        headers = Headers(scope=cast("MutableMapping[str, Any]", scope))
        provided_token = headers.get("x-scribe-proxy-token", "")
        if provided_token:
            token_ok = hmac.compare_digest(
                provided_token.encode("utf-8"),
                settings.proxy_token.encode("utf-8"),
            )

    if is_trusted_proxy and token_ok:
        headers = Headers(scope=cast("MutableMapping[str, Any]", scope))
        proto = headers.get("x-forwarded-proto", "").strip().lower()
        if proto in {"http", "https"}:
            scheme = proto
        forwarded_for = headers.get("x-forwarded-for", "")
        entries = [
            part.strip() for part in forwarded_for.split(",") if part.strip()
        ]
        for entry in reversed(entries):
            try:
                addr = ipaddress.ip_address(entry)
                return str(addr), scheme == "https"
            except ValueError:
                continue

    effective_ip = peer_ip if peer_ip else "unknown"
    return effective_ip, scheme == "https"


class LoginThrottle:
    """Durable DB-backed sliding-window login failure throttle.

    Counts failures only; success logically clears the exact IP+username pair
    (sets pair_cleared_at) without deleting rows, so IP-wide history remains
    countable until window cleanup.
    """

    WINDOW_S = 300.0
    MAX_PAIR_FAILURES = 5
    MAX_IP_FAILURES = 20

    def __init__(self) -> None:
        self.attempt_lock = asyncio.Lock()

    async def is_blocked(
        self, session: AsyncSession, ip: str, username: str, *, now: datetime | None = None
    ) -> bool:
        """Return True when pair or IP-wide failure count reaches the limit.

        Window membership is strict: created_at > moment - 300s.
        Pair count filters exact (ip, username) and pair_cleared_at IS NULL.
        IP-wide count filters only ip and deliberately INCLUDES pair-cleared rows.
        """
        moment = now if now is not None else utcnow()
        cutoff = moment - timedelta(seconds=self.WINDOW_S)

        # Pair count: exact (ip, username), not pair-cleared, in window.
        pair_count = await session.scalar(
            select(func.count())
            .select_from(AuthLoginFailure)
            .where(
                AuthLoginFailure.ip == ip,
                AuthLoginFailure.username == username,
                AuthLoginFailure.pair_cleared_at.is_(None),
                AuthLoginFailure.created_at > cutoff,
            )
        )

        # IP-wide count: only ip, includes pair-cleared rows, in window.
        ip_count = await session.scalar(
            select(func.count())
            .select_from(AuthLoginFailure)
            .where(
                AuthLoginFailure.ip == ip,
                AuthLoginFailure.created_at > cutoff,
            )
        )

        return (
            (pair_count or 0) >= self.MAX_PAIR_FAILURES
            or (ip_count or 0) >= self.MAX_IP_FAILURES
        )

    async def record_failure(
        self, session: AsyncSession, ip: str, username: str, *, now: datetime | None = None
    ) -> None:
        """Insert one durable failure row and commit immediately."""
        moment = now if now is not None else utcnow()
        failure = AuthLoginFailure(ip=ip, username=username, created_at=moment)
        session.add(failure)
        await session.commit()

    async def clear_pair(
        self, session: AsyncSession, ip: str, username: str, *, now: datetime | None = None
    ) -> None:
        """Logically clear exact pair rows by setting pair_cleared_at.

        Does NOT physically delete rows because IP-wide history must remain
        countable until window cleanup.
        """
        moment = now if now is not None else utcnow()
        await session.execute(
            update(AuthLoginFailure)
            .where(
                AuthLoginFailure.ip == ip,
                AuthLoginFailure.username == username,
                AuthLoginFailure.pair_cleared_at.is_(None),
            )
            .values(pair_cleared_at=moment)
        )
        await session.commit()


async def cleanup_expired_login_failures(
    session: AsyncSession, *, now: datetime | None = None
) -> int:
    """Delete rows with created_at <= now - 300s and commit; return rowcount."""
    moment = now if now is not None else utcnow()
    cutoff = moment - timedelta(seconds=LoginThrottle.WINDOW_S)
    result = cast(
        "CursorResult[Any]",
        await session.execute(
            delete(AuthLoginFailure).where(AuthLoginFailure.created_at <= cutoff)
        ),
    )
    await session.commit()
    return result.rowcount


__all__ = [
    "ARGON2_HASHER",
    "ARGON2_MEMORY_COST",
    "ARGON2_PARALLELISM",
    "ARGON2_TIME_COST",
    "DEFAULT_SESSION_TTL",
    "PASSWORD_MAX_BYTES",
    "PASSWORD_MAX_CHARS",
    "PASSWORD_MIN_CHARS",
    "PASSWORD_MIN_CLASSES",
    "SESSION_IDLE_TIMEOUT",
    "SESSION_TOKEN_BYTES",
    "SESSION_TOUCH_INTERVAL",
    "USERNAME_MAX_LENGTH",
    "USERNAME_PATTERN",
    "AuthValidationError",
    "LoginThrottle",
    "canonicalize_username",
    "change_password",
    "cleanup_expired_login_failures",
    "cleanup_expired_sessions",
    "create_session",
    "create_user",
    "forwarded_context",
    "generate_session_token",
    "get_user_by_username",
    "hash_password",
    "needs_rehash",
    "revoke_all_sessions",
    "revoke_session",
    "token_digest",
    "validate_password",
    "validate_session",
    "validate_session_no_touch",
    "verify_password",
]