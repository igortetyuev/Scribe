"""Sharing REST API: owner share management and the recipient sharing center.

Owner endpoints live under ``/api/documents/{document_id}/shares``; recipient
endpoints live under ``/api/shares`` and ``/api/sharing``. Sharing errors use
the structured ``{detail: {code: ...}}`` style; unknown and blocked recipient
usernames are indistinguishable as ``share_recipient_unavailable``.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Annotated, NoReturn

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from scribe.api.auth import require_auth, require_document_owner
from scribe.db import get_session
from scribe.models import Document, DocumentShare, DocumentShareBlock, User
from scribe.services import scribing
from scribe.services import sharing as sharing_service
from scribe.services.events import document_changed_event
from scribe.services.sharing import (
    STATUS_ACCEPTED,
    STATUS_PENDING,
    SharingConflictError,
    SharingNotFoundError,
    SharingValidationError,
)

logger = logging.getLogger(__name__)

owner_shares_router = APIRouter(prefix="/api/documents", tags=["sharing"])
sharing_router = APIRouter(tags=["sharing"])
SessionDep = Annotated[AsyncSession, Depends(get_session)]
CurrentUser = Annotated[User, Depends(require_auth)]

# Unknown and blocked recipients share one neutral code to reduce enumeration.
_UNAVAILABLE_CODES = frozenset({"unknown_recipient", "recipient_blocked"})
_UNAVAILABLE_CODE = "share_recipient_unavailable"


class ShareOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    document_id: int
    recipient_username: str
    permission: str
    status: str
    folder_id: int | None
    created_at: datetime
    updated_at: datetime


class ShareCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    username: str
    permission: str


class SharePermissionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    permission: str


class InvitationOut(BaseModel):
    share_id: int
    document_id: int
    document_title: str | None
    owner_username: str
    permission: str
    created_at: datetime
    updated_at: datetime


class SharedDocumentOut(InvitationOut):
    folder_id: int | None


class BlockedSenderOut(BaseModel):
    block_id: int
    sender_username: str
    created_at: datetime


class SharingOverviewOut(BaseModel):
    invitations: list[InvitationOut]
    shared_documents: list[SharedDocumentOut]
    blocked_senders: list[BlockedSenderOut]


def _publish_document_changed(doc_id: int, reason: str) -> None:
    """Best-effort post-commit notification; failure never affects the response."""
    try:
        scribing.scribing_service.hub.publish(
            doc_id, document_changed_event(doc_id, reason)
        )
    except Exception as exc:
        logger.warning(
            "document_changed_publish_failed doc_id=%s reason=%s code=%s",
            doc_id,
            reason,
            type(exc).__name__,
        )


def _raise_sharing_http(exc: Exception) -> NoReturn:
    if isinstance(exc, (SharingValidationError, SharingConflictError)):
        # Unknown and blocked recipients are indistinguishable: one neutral
        # 422 regardless of which service error class carried the code.
        if exc.code in _UNAVAILABLE_CODES:
            logger.info("sharing_recipient_unavailable")
            raise HTTPException(
                status_code=422, detail={"code": _UNAVAILABLE_CODE}
            ) from exc
        if isinstance(exc, SharingValidationError):
            logger.info("sharing_validation_error code=%s", exc.code)
            raise HTTPException(status_code=422, detail={"code": exc.code}) from exc
        logger.info("sharing_conflict code=%s", exc.code)
        raise HTTPException(status_code=409, detail={"code": exc.code}) from exc
    if isinstance(exc, SharingNotFoundError):
        raise HTTPException(status_code=404, detail={"code": "share_not_found"}) from exc
    raise exc


async def _share_out(session: AsyncSession, share: DocumentShare) -> ShareOut:
    username = await session.scalar(
        select(User.username).where(User.id == share.recipient_user_id)
    )
    return ShareOut(
        id=share.id,
        document_id=share.document_id,
        recipient_username=username or "",
        permission=share.permission,
        status=share.status,
        folder_id=share.folder_id,
        created_at=share.created_at,
        updated_at=share.updated_at,
    )


async def _get_nested_share(
    session: AsyncSession, doc_id: int, share_id: int
) -> DocumentShare:
    """Fetch a share under its document; mismatched nested ids are 404."""
    share = await session.get(DocumentShare, share_id)
    if share is None or share.document_id != doc_id:
        raise HTTPException(status_code=404, detail={"code": "share_not_found"})
    return share


# --- owner share management ------------------------------------------------


@owner_shares_router.get("/{doc_id}/shares", response_model=list[ShareOut])
async def list_document_shares(
    doc_id: int, session: SessionDep, user: CurrentUser
) -> list[ShareOut]:
    await require_document_owner(session, doc_id, user)
    try:
        shares = await sharing_service.list_shares(
            session, owner_id=user.id, document_id=doc_id
        )
        return [await _share_out(session, share) for share in shares]
    except Exception as exc:
        _raise_sharing_http(exc)


@owner_shares_router.post("/{doc_id}/shares", response_model=ShareOut)
async def create_document_share(
    doc_id: int,
    payload: ShareCreateRequest,
    session: SessionDep,
    user: CurrentUser,
) -> ShareOut:
    await require_document_owner(session, doc_id, user)
    try:
        share = await sharing_service.invite(
            session,
            document_id=doc_id,
            owner_id=user.id,
            recipient_username=payload.username,
            permission=payload.permission,
        )
        return await _share_out(session, share)
    except Exception as exc:
        _raise_sharing_http(exc)


@owner_shares_router.patch(
    "/{doc_id}/shares/{share_id}", response_model=ShareOut
)
async def update_document_share(
    doc_id: int,
    share_id: int,
    payload: SharePermissionRequest,
    session: SessionDep,
    user: CurrentUser,
) -> ShareOut:
    await require_document_owner(session, doc_id, user)
    await _get_nested_share(session, doc_id, share_id)
    try:
        share = await sharing_service.update_share_permission(
            session, share_id=share_id, owner_id=user.id, permission=payload.permission
        )
    except Exception as exc:
        _raise_sharing_http(exc)
    _publish_document_changed(doc_id, "sharing_access")
    return await _share_out(session, share)


@owner_shares_router.delete("/{doc_id}/shares/{share_id}", status_code=204)
async def revoke_document_share(
    doc_id: int, share_id: int, session: SessionDep, user: CurrentUser
) -> Response:
    await require_document_owner(session, doc_id, user)
    await _get_nested_share(session, doc_id, share_id)
    try:
        await sharing_service.revoke_share(session, share_id=share_id, owner_id=user.id)
    except Exception as exc:
        _raise_sharing_http(exc)
    _publish_document_changed(doc_id, "sharing_access")
    return Response(status_code=204)


# --- recipient sharing center ----------------------------------------------


@sharing_router.get("/api/sharing/overview", response_model=SharingOverviewOut)
async def sharing_overview(
    session: SessionDep, user: CurrentUser
) -> SharingOverviewOut:
    invitation_rows = (
        await session.execute(
            select(DocumentShare, Document, User.username)
            .join(Document, Document.id == DocumentShare.document_id)
            .join(User, User.id == Document.owner_id)
            .where(
                DocumentShare.recipient_user_id == user.id,
                DocumentShare.status == STATUS_PENDING,
            )
            .order_by(DocumentShare.created_at.desc(), DocumentShare.id.desc())
        )
    ).all()
    shared_rows = (
        await session.execute(
            select(DocumentShare, Document, User.username)
            .join(Document, Document.id == DocumentShare.document_id)
            .join(User, User.id == Document.owner_id)
            .where(
                DocumentShare.recipient_user_id == user.id,
                DocumentShare.status == STATUS_ACCEPTED,
            )
            .order_by(DocumentShare.created_at.desc(), DocumentShare.id.desc())
        )
    ).all()
    block_rows = (
        await session.execute(
            select(DocumentShareBlock, User.username)
            .join(User, User.id == DocumentShareBlock.sender_user_id)
            .where(DocumentShareBlock.blocker_user_id == user.id)
            .order_by(DocumentShareBlock.created_at.desc(), DocumentShareBlock.id.desc())
        )
    ).all()
    return SharingOverviewOut(
        invitations=[
            InvitationOut(
                share_id=share.id,
                document_id=doc.id,
                document_title=doc.title,
                owner_username=owner_username,
                permission=share.permission,
                created_at=share.created_at,
                updated_at=share.updated_at,
            )
            for share, doc, owner_username in invitation_rows
        ],
        shared_documents=[
            SharedDocumentOut(
                share_id=share.id,
                document_id=doc.id,
                document_title=doc.title,
                owner_username=owner_username,
                permission=share.permission,
                created_at=share.created_at,
                updated_at=share.updated_at,
                folder_id=share.folder_id,
            )
            for share, doc, owner_username in shared_rows
        ],
        blocked_senders=[
            BlockedSenderOut(
                block_id=block.id,
                sender_username=sender_username,
                created_at=block.created_at,
            )
            for block, sender_username in block_rows
        ],
    )


@sharing_router.post("/api/shares/{share_id}/accept", response_model=ShareOut)
async def accept_share(
    share_id: int, session: SessionDep, user: CurrentUser
) -> ShareOut:
    try:
        share = await sharing_service.accept_share(
            session, share_id=share_id, recipient_id=user.id
        )
        return await _share_out(session, share)
    except Exception as exc:
        _raise_sharing_http(exc)


@sharing_router.post("/api/shares/{share_id}/decline", response_model=ShareOut)
async def decline_share(
    share_id: int, session: SessionDep, user: CurrentUser
) -> ShareOut:
    try:
        share = await sharing_service.decline_share(
            session, share_id=share_id, recipient_id=user.id
        )
        return await _share_out(session, share)
    except Exception as exc:
        _raise_sharing_http(exc)


@sharing_router.post("/api/shares/{share_id}/block", response_model=ShareOut)
async def block_share_sender(
    share_id: int, session: SessionDep, user: CurrentUser
) -> ShareOut:
    try:
        share = await sharing_service.block_sender(
            session, share_id=share_id, recipient_id=user.id
        )
        return await _share_out(session, share)
    except Exception as exc:
        _raise_sharing_http(exc)


@sharing_router.delete("/api/shares/{share_id}", status_code=204)
async def leave_share(
    share_id: int, session: SessionDep, user: CurrentUser
) -> Response:
    # Capture the immutable document id before the service deletes the share.
    document_id = await session.scalar(
        select(DocumentShare.document_id).where(DocumentShare.id == share_id)
    )
    try:
        await sharing_service.leave_share(
            session, share_id=share_id, recipient_id=user.id
        )
    except Exception as exc:
        _raise_sharing_http(exc)
    if document_id is not None:
        _publish_document_changed(document_id, "sharing_access")
    return Response(status_code=204)


@sharing_router.delete("/api/sharing/blocks/{block_id}", status_code=204)
async def unblock_sender(
    block_id: int, session: SessionDep, user: CurrentUser
) -> Response:
    sender_id = await session.scalar(
        select(DocumentShareBlock.sender_user_id).where(
            DocumentShareBlock.id == block_id,
            DocumentShareBlock.blocker_user_id == user.id,
        )
    )
    if sender_id is None:
        raise HTTPException(status_code=404, detail={"code": "block_not_found"})
    await sharing_service.unblock_sender(
        session, recipient_id=user.id, sender_id=sender_id
    )
    return Response(status_code=204)
