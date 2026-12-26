"""Auth primitives: username canonicalization, password policy, Argon2id hashing, sessions.

Never log or print password material, password hashes, or session tokens.
"""

from __future__ import annotations

import contextlib
import hashlib
import ipaddress
import logging
import re
import secrets
import time
from collections.abc import Mapping, MutableMapping
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from sqlalchemy import CursorResult, delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.datastructures import Headers

from scribe.db import utcnow
from scribe.models import AuthSession, User

logger = logging.getLogger(__name__)

# Argon2id parameters, centralized per the auth security policy.
ARGON2_TIME_COST = 2
ARGON2_MEMORY_COST = 19456
ARGON2_PARALLELISM = 1
ARGON2_HASHER = PasswordHasher(
    time_cost=ARGON2_TIME_COST,
    memory_cost=ARGON2_MEMORY_COST,
    parallelism=ARGON2_PARALLELISM,
)

USERNAME_MAX_LENGTH = 64
USERNAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")

PASSWORD_MIN_CHARS = 8
PASSWORD_MAX_CHARS = 256
PASSWORD_MAX_BYTES = 1024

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


def hash_password(password: str) -> str:
    validate_password(password)
    return ARGON2_HASHER.hash(password)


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
    )
    session.add(auth_session)
    await session.flush()
    await session.commit()
    return auth_session, token


async def validate_session(
    session: AsyncSession, token: str, *, now: datetime | None = None
) -> User | None:
    """Return the user for a valid, unexpired session token, else None."""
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
    return user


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


_LOOPBACK_ADDRESSES = frozenset({"127.0.0.1", "::1"})


def forwarded_context(scope: Mapping[str, Any]) -> tuple[str, bool]:
    """Return ``(effective_ip, is_secure_transport)`` for an ASGI scope.

    Forwarding headers are honored only when the direct ASGI TCP peer is
    loopback: ``x-forwarded-proto`` sets the scheme and the rightmost valid
    ``x-forwarded-for`` entry sets the IP. Otherwise the direct peer and
    scheme are used and forwarding headers are ignored entirely.
    """
    client = scope.get("client")
    peer_ip: str | None = client[0] if client else None
    scheme = str(scope.get("scheme", "http")).lower()

    is_loopback = False
    if peer_ip:
        try:
            is_loopback = ipaddress.ip_address(peer_ip).is_loopback
        except ValueError:
            is_loopback = peer_ip in _LOOPBACK_ADDRESSES

    if is_loopback:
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
                ipaddress.ip_address(entry)
            except ValueError:
                continue
            return entry, scheme == "https"

    effective_ip = peer_ip if peer_ip else "unknown"
    return effective_ip, scheme == "https"


class LoginThrottle:
    """In-memory sliding-window login failure throttle for one process.

    Counts failures only; success clears the exact IP+username pair counter.
    """

    WINDOW_S = 300.0
    MAX_PAIR_FAILURES = 5
    MAX_IP_FAILURES = 20

    def __init__(self) -> None:
        self._pair_failures: dict[tuple[str, str], list[float]] = {}
        self._ip_failures: dict[str, list[float]] = {}

    @staticmethod
    def _prune(timestamps: list[float], now: float) -> list[float]:
        cutoff = now - LoginThrottle.WINDOW_S
        return [moment for moment in timestamps if moment > cutoff]

    def is_blocked(self, ip: str, username: str, *, now: float | None = None) -> bool:
        moment = now if now is not None else time.monotonic()
        pair = self._prune(self._pair_failures.get((ip, username), []), moment)
        per_ip = self._prune(self._ip_failures.get(ip, []), moment)
        return (
            len(pair) >= self.MAX_PAIR_FAILURES
            or len(per_ip) >= self.MAX_IP_FAILURES
        )

    def record_failure(self, ip: str, username: str, *, now: float | None = None) -> None:
        moment = now if now is not None else time.monotonic()
        self._pair_failures.setdefault((ip, username), []).append(moment)
        self._ip_failures.setdefault(ip, []).append(moment)

    def clear_pair(self, ip: str, username: str) -> None:
        self._pair_failures.pop((ip, username), None)


__all__ = [
    "ARGON2_HASHER",
    "ARGON2_MEMORY_COST",
    "ARGON2_PARALLELISM",
    "ARGON2_TIME_COST",
    "DEFAULT_SESSION_TTL",
    "PASSWORD_MAX_BYTES",
    "PASSWORD_MAX_CHARS",
    "PASSWORD_MIN_CHARS",
    "SESSION_TOKEN_BYTES",
    "USERNAME_MAX_LENGTH",
    "USERNAME_PATTERN",
    "AuthValidationError",
    "LoginThrottle",
    "canonicalize_username",
    "change_password",
    "create_session",
    "create_user",
    "forwarded_context",
    "generate_session_token",
    "get_user_by_username",
    "hash_password",
    "revoke_all_sessions",
    "revoke_session",
    "token_digest",
    "validate_password",
    "validate_session",
    "verify_password",
]