"""HTTP auth endpoints: login, logout, me, password change, and auth deps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from scribe.config import get_settings
from scribe.db import get_session
from scribe.models import Document, DocumentShare, User
from scribe.services import documents as documents_service
from scribe.services.auth import (
    DEFAULT_SESSION_TTL,
    AuthValidationError,
    _hash_password_raw,
    canonicalize_username,
    change_password,
    create_session,
    forwarded_context,
    get_user_by_username,
    needs_rehash,
    revoke_session,
    validate_password,
    validate_session,
    verify_password,
)
from scribe.services.sharing import STATUS_ACCEPTED

router = APIRouter(prefix="/api/auth", tags=["auth"])

SessionDep = Annotated[AsyncSession, Depends(get_session)]

COOKIE_NAME = "scribe_session"
SESSION_MAX_AGE_S = int(DEFAULT_SESSION_TTL.total_seconds())


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(max_length=64)
    password: str = Field(max_length=256)


class PasswordChangeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    current_password: str = Field(max_length=256)
    new_password: str = Field(max_length=256)


class UserOut(BaseModel):
    id: int
    username: str
    is_admin: bool


def configured_admin_username() -> str | None:
    """Canonical configured admin username, or None when unset/invalid."""
    raw = get_settings().admin_username.strip()
    if not raw:
        return None
    try:
        return canonicalize_username(raw)
    except AuthValidationError:
        return None


def is_admin_user(user: User) -> bool:
    admin = configured_admin_username()
    return admin is not None and user.username == admin


async def get_current_user(request: Request, session: SessionDep) -> User | None:
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        return None
    return await validate_session(session, token)


async def require_auth(request: Request, session: SessionDep) -> User:
    user = await get_current_user(request, session)
    if user is None:
        raise HTTPException(status_code=401, detail={"code": "authentication_required"})
    return user


async def require_admin(request: Request, session: SessionDep) -> User:
    user = await require_auth(request, session)
    if not is_admin_user(user):
        raise HTTPException(status_code=403, detail={"code": "admin_required"})
    return user


@dataclass(slots=True)
class DocumentAccess:
    """Resolved caller access to one document.

    ``access`` is ``owner``, ``edit``, or ``view``. Share metadata is only
    populated for accepted shared rows; owner ids are never exposed.
    """

    access: str
    share_id: int | None = None
    folder_id: int | None = None
    owner_username: str | None = None


async def resolve_document_access(
    session: AsyncSession, user_id: int, doc_id: int
) -> DocumentAccess | None:
    """Return the caller's access to ``doc_id``, or None when invisible.

    Missing rows, rows owned by another user without an accepted share,
    pending/declined shares, and legacy rows with a NULL owner are all
    indistinguishable as None; no owner ids or share metadata leak.
    """
    owner_id = await session.scalar(
        select(Document.owner_id).where(Document.id == doc_id)
    )
    if owner_id is None:
        return None
    if owner_id == user_id:
        owner_username = await session.scalar(
            select(User.username).where(User.id == user_id)
        )
        return DocumentAccess(access="owner", owner_username=owner_username)
    row = (
        await session.execute(
            select(
                DocumentShare.id,
                DocumentShare.status,
                DocumentShare.permission,
                DocumentShare.folder_id,
            ).where(
                DocumentShare.document_id == doc_id,
                DocumentShare.recipient_user_id == user_id,
            )
        )
    ).one_or_none()
    if row is None or row.status != STATUS_ACCEPTED:
        return None
    owner_username = await session.scalar(
        select(User.username).where(User.id == owner_id)
    )
    return DocumentAccess(
        access=str(row.permission),
        share_id=int(row.id),
        folder_id=row.folder_id,
        owner_username=owner_username,
    )


async def require_document_owner(
    session: AsyncSession, doc_id: int, user: User
) -> None:
    """Raise 404 unless the document exists and is owned by the user.

    Missing rows, rows owned by another user, and legacy rows with a NULL
    owner are treated identically as invisible; owner ids are never exposed.
    A visible shared recipient attempting an owner-only action gets 403.
    """
    access = await resolve_document_access(session, user.id, doc_id)
    if access is None:
        raise HTTPException(
            status_code=404, detail={"code": "document_not_found"}
        )
    if access.access != "owner":
        raise HTTPException(
            status_code=403, detail={"code": "owner_access_required"}
        )


async def require_document_view(
    session: AsyncSession, doc_id: int, user: User
) -> DocumentAccess:
    """Return the caller's access; 404 when the document is invisible."""
    access = await resolve_document_access(session, user.id, doc_id)
    if access is None:
        raise HTTPException(
            status_code=404, detail={"code": "document_not_found"}
        )
    return access


async def require_document_edit(
    session: AsyncSession, doc_id: int, user: User
) -> DocumentAccess:
    """Lock the document row, then resolve access; 403 for viewers.

    The row lock is acquired before any authorization decision so a
    concurrent committed permission change cannot be bypassed by a stale
    pre-lock read. Missing rows are indistinguishable as 404.
    """
    locked = await documents_service.lock_document_row(session, doc_id)
    if not locked:
        raise HTTPException(
            status_code=404, detail={"code": "document_not_found"}
        )
    access = await resolve_document_access(session, user.id, doc_id)
    if access is None:
        raise HTTPException(
            status_code=404, detail={"code": "document_not_found"}
        )
    if access.access == "view":
        raise HTTPException(
            status_code=403, detail={"code": "edit_access_required"}
        )
    return access


def _cookie_secure(request: Request) -> bool:
    mode = get_settings().cookie_secure
    if mode == "always":
        return True
    if mode == "never":
        return False
    _, is_secure = forwarded_context(request.scope)
    return is_secure


def _set_session_cookie(response: Response, token: str, request: Request) -> None:
    response.set_cookie(
        COOKIE_NAME,
        token,
        max_age=SESSION_MAX_AGE_S,
        path="/",
        httponly=True,
        samesite="lax",
        secure=_cookie_secure(request),
    )


def _clear_session_cookie(response: Response, request: Request) -> None:
    response.delete_cookie(
        COOKIE_NAME,
        path="/",
        httponly=True,
        samesite="lax",
        secure=_cookie_secure(request),
    )


@router.post("/login")
async def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    session: SessionDep,
) -> UserOut:
    throttle = request.app.state.login_throttle
    effective_ip, _ = forwarded_context(request.scope)
    try:
        canonical = canonicalize_username(payload.username)
    except AuthValidationError:
        canonical = payload.username.strip().lower()

    async with throttle.attempt_lock:
        if await throttle.is_blocked(session, effective_ip, canonical):
            raise HTTPException(status_code=429, detail={"code": "too_many_attempts"})

        user: User | None = None
        try:
            user = await get_user_by_username(session, payload.username)
        except AuthValidationError:
            user = None
        # Always run exactly one verification attempt: unknown users go through
        # the dummy-hash path (None) so timing cannot enumerate usernames.
        password_ok = verify_password(
            user.password_hash if user is not None else None, payload.password
        )
        if user is None or not password_ok:
            await throttle.record_failure(session, effective_ip, canonical)
            raise HTTPException(status_code=401, detail={"code": "invalid_credentials"})

        await throttle.clear_pair(session, effective_ip, canonical)
        # Transparently rehash when the stored hash uses weaker parameters.
        # Use raw helper: password already verified, policy must not be retroactive.
        if user.password_hash is not None and needs_rehash(user.password_hash):
            user.password_hash = _hash_password_raw(payload.password)
            await session.commit()
        _, token = await create_session(session, user.id)
        _set_session_cookie(response, token, request)
        return UserOut(id=user.id, username=user.username, is_admin=is_admin_user(user))


@router.post("/logout", status_code=204)
async def logout(request: Request, session: SessionDep) -> Response:
    token = request.cookies.get(COOKIE_NAME)
    if token:
        await revoke_session(session, token)
    response = Response(status_code=204)
    _clear_session_cookie(response, request)
    return response


@router.get("/me")
async def me(user: Annotated[User, Depends(require_auth)]) -> UserOut:
    return UserOut(id=user.id, username=user.username, is_admin=is_admin_user(user))


@router.post("/password", status_code=204)
async def change_user_password(
    payload: PasswordChangeRequest,
    request: Request,
    user: Annotated[User, Depends(require_auth)],
    session: SessionDep,
) -> Response:
    try:
        validate_password(payload.new_password)
    except AuthValidationError:
        raise HTTPException(
            status_code=422, detail={"code": "invalid_password"}
        ) from None

    throttle = request.app.state.login_throttle
    effective_ip, _ = forwarded_context(request.scope)
    current_token = request.cookies.get(COOKIE_NAME) or ""

    async with throttle.attempt_lock:
        if await throttle.is_blocked(session, effective_ip, user.username):
            raise HTTPException(status_code=429, detail={"code": "too_many_attempts"})

        changed = await change_password(
            session,
            user,
            current_password=payload.current_password,
            new_password=payload.new_password,
            current_token=current_token,
        )
        if not changed:
            await throttle.record_failure(session, effective_ip, user.username)
            raise HTTPException(
                status_code=401, detail={"code": "invalid_current_password"}
            )
        await throttle.clear_pair(session, effective_ip, user.username)

    return Response(status_code=204)
