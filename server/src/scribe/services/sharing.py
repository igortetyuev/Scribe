"""Sharing schema support: the per-user system shared folder «Общие».

The shared root is a real recipient-owned root folder with ``kind='shared'``.
«Общие» is UTF-8 display text only; identity is ``kind='shared'``, never name
matching.
"""

from __future__ import annotations

import logging
from typing import Any, cast

from sqlalchemy import CursorResult, delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from scribe.models import Document, DocumentShare, DocumentShareBlock, Folder, User
from scribe.services.auth import AuthValidationError, canonicalize_username
from scribe.services.documents import lock_document_row

# Lock ordering for share lifecycle mutations: document row first, then the
# share row; user rows (sorted ascending) before the share row. Never take a
# share lock before a document or user lock.

logger = logging.getLogger(__name__)

SHARED_FOLDER_NAME = "Общие"
SHARED_FOLDER_KIND = "shared"

PERMISSION_VIEW = "view"
PERMISSION_EDIT = "edit"
PERMISSIONS = (PERMISSION_VIEW, PERMISSION_EDIT)

STATUS_PENDING = "pending"
STATUS_ACCEPTED = "accepted"
STATUS_DECLINED = "declined"

ACCESS_OWNER = "owner"


async def _select_shared_root(
    session: AsyncSession, owner_id: int
) -> Folder | None:
    return await session.scalar(
        select(Folder).where(
            Folder.owner_id == owner_id,
            Folder.kind == SHARED_FOLDER_KIND,
            Folder.parent_id.is_(None),
        )
    )


async def ensure_shared_folder(
    session: AsyncSession, owner_id: int, *, commit: bool = True
) -> Folder:
    """Return the user's shared root, creating it exactly once.

    Idempotent under repeated calls and duplicate concurrent requests: the
    partial unique index rejects a second root, and the conflict is resolved
    by re-selecting the winning row inside a savepoint.
    """
    existing = await _select_shared_root(session, owner_id)
    if existing is not None:
        return existing
    folder = Folder(
        name=SHARED_FOLDER_NAME,
        parent_id=None,
        owner_id=owner_id,
        kind=SHARED_FOLDER_KIND,
    )
    try:
        async with session.begin_nested():
            session.add(folder)
            await session.flush()
    except IntegrityError:
        existing = await _select_shared_root(session, owner_id)
        if existing is None:
            raise
        logger.info("shared_folder_conflict_resolved owner_id=%s", owner_id)
        return existing
    if commit:
        await session.commit()
    logger.info("shared_folder_created id=%s owner_id=%s", folder.id, owner_id)
    return folder


class SharingValidationError(ValueError):
    """Validation failure carrying a safe, client-facing error code."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class SharingConflictError(Exception):
    """State-machine conflict carrying a safe, client-facing error code."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class SharingNotFoundError(LookupError):
    """The requested share or document does not exist for this caller."""


async def _lock_users(session: AsyncSession, *user_ids: int) -> None:
    """Deterministically lock user rows to serialize invite/block races.

    Rows are locked in ascending id order. SQLite ignores ``FOR UPDATE``, so
    this is a no-op there; PostgreSQL serializes concurrent invite/block
    transactions on the same user pair.
    """
    ids = sorted(set(user_ids))
    if not ids:
        return
    await session.execute(
        select(User.id)
        .where(User.id.in_(ids))
        .order_by(User.id)
        .with_for_update()
    )


async def _is_blocked(session: AsyncSession, blocker_id: int, sender_id: int) -> bool:
    return (
        await session.scalar(
            select(DocumentShareBlock.id).where(
                DocumentShareBlock.blocker_user_id == blocker_id,
                DocumentShareBlock.sender_user_id == sender_id,
            )
        )
    ) is not None


async def _get_share(session: AsyncSession, share_id: int) -> DocumentShare:
    share = await session.get(DocumentShare, share_id)
    if share is None:
        raise SharingNotFoundError(share_id)
    return share


async def _get_share_for_update(
    session: AsyncSession, share_id: int
) -> DocumentShare:
    """SELECT the share row, locking it where the dialect supports FOR UPDATE.

    SQLite omits ``FOR UPDATE`` so this is a plain SELECT there; PostgreSQL
    serializes concurrent acceptors on the row. The SELECT also opens the
    transaction on PostgreSQL so the accept path never depends on the caller
    having pre-opened one.
    """
    result = await session.execute(
        select(DocumentShare)
        .where(DocumentShare.id == share_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    share = result.scalar_one_or_none()
    if share is None:
        raise SharingNotFoundError(share_id)
    return share


async def _get_owned_share(session: AsyncSession, share_id: int, owner_id: int) -> DocumentShare:
    share = await _get_share(session, share_id)
    doc_owner_id = await session.scalar(
        select(Document.owner_id).where(Document.id == share.document_id)
    )
    if doc_owner_id != owner_id:
        raise SharingNotFoundError(share_id)
    return share


async def _get_owned_share_for_update(
    session: AsyncSession, share_id: int, owner_id: int
) -> DocumentShare:
    """Re-fetch the share under the row lock and revalidate document ownership."""
    share = await _get_share_for_update(session, share_id)
    doc_owner_id = await session.scalar(
        select(Document.owner_id).where(Document.id == share.document_id)
    )
    if doc_owner_id != owner_id:
        raise SharingNotFoundError(share_id)
    return share


async def resolve_access(
    session: AsyncSession, user_id: int, document_id: int
) -> str | None:
    """Return ``owner``/``edit``/``view`` or None.

    Owner exact match wins; otherwise only an accepted share grants access.
    Pending/declined shares grant nothing, and NULL-owned legacy documents
    remain invisible to everyone.
    """
    owner_id = await session.scalar(
        select(Document.owner_id).where(Document.id == document_id)
    )
    if owner_id is None:
        return None
    if owner_id == user_id:
        return ACCESS_OWNER
    row = (
        await session.execute(
            select(DocumentShare.status, DocumentShare.permission).where(
                DocumentShare.document_id == document_id,
                DocumentShare.recipient_user_id == user_id,
            )
        )
    ).one_or_none()
    if row is not None and row.status == STATUS_ACCEPTED:
        return cast("str", row.permission)
    return None


async def invite(
    session: AsyncSession,
    *,
    document_id: int,
    owner_id: int,
    recipient_username: str,
    permission: str,
) -> DocumentShare:
    """Create (or idempotently return) a pending invitation.

    Exact canonical username matching only; no self-share; blocked recipients
    are rejected; a duplicate same-permission invite returns the existing row;
    a different-permission duplicate conflicts; a declined recipient may be
    re-invited to pending unless blocked.
    """
    if permission not in PERMISSIONS:
        raise SharingValidationError("invalid_permission")
    try:
        canonical = canonicalize_username(recipient_username)
    except AuthValidationError:
        raise SharingValidationError("invalid_username") from None
    recipient = await session.scalar(select(User).where(User.username == canonical))
    if recipient is None:
        raise SharingValidationError("unknown_recipient")
    if recipient.id == owner_id:
        raise SharingValidationError("self_share")
    doc = await session.get(Document, document_id)
    if doc is None or doc.owner_id != owner_id:
        raise SharingNotFoundError(document_id)
    await _lock_users(session, owner_id, recipient.id)
    if await _is_blocked(session, recipient.id, owner_id):
        raise SharingConflictError("recipient_blocked")
    existing = await session.scalar(
        select(DocumentShare).where(
            DocumentShare.document_id == document_id,
            DocumentShare.recipient_user_id == recipient.id,
        )
    )
    if existing is not None:
        # Re-fetch under the share row lock so concurrent re-invites and
        # status transitions cannot act on a stale row.
        existing = await _get_share_for_update(session, existing.id)
        if existing.permission != permission:
            raise SharingConflictError("permission_conflict")
        if existing.status == STATUS_DECLINED:
            existing.status = STATUS_PENDING
            await session.commit()
            logger.info(
                "share_reinvited share_id=%s document_id=%s",
                existing.id,
                document_id,
            )
            return existing
        return existing
    share = DocumentShare(
        document_id=document_id,
        recipient_user_id=recipient.id,
        permission=permission,
        status=STATUS_PENDING,
    )
    try:
        async with session.begin_nested():
            session.add(share)
            await session.flush()
    except IntegrityError:
        existing = await session.scalar(
            select(DocumentShare).where(
                DocumentShare.document_id == document_id,
                DocumentShare.recipient_user_id == recipient.id,
            )
        )
        if existing is None:
            raise
        existing = await _get_share_for_update(session, existing.id)
        if existing.permission != permission:
            raise SharingConflictError("permission_conflict") from None
        if existing.status == STATUS_DECLINED:
            existing.status = STATUS_PENDING
            await session.commit()
        return existing
    await session.commit()
    logger.info(
        "share_invited share_id=%s document_id=%s recipient_id=%s",
        share.id,
        document_id,
        recipient.id,
    )
    return share


async def accept_share(
    session: AsyncSession, *, share_id: int, recipient_id: int
) -> DocumentShare:
    """Accept a pending invitation in one atomic commit.

    The commit covers the accepted status, the recipient's shared root, and
    the initial placement inside that root. Repeated accepts are idempotent.
    """
    share = await _get_share_for_update(session, share_id)
    if share.recipient_user_id != recipient_id:
        raise SharingNotFoundError(share_id)
    if share.status == STATUS_ACCEPTED:
        return share
    if share.status != STATUS_PENDING:
        raise SharingConflictError("share_not_pending")
    share.status = STATUS_ACCEPTED
    # Flush the status transition before the shared-root savepoint: this DML
    # opens a real transaction on SQLite/pysqlite so the savepoint below is
    # never the outermost one, and a failed commit rolls back completely.
    await session.flush()
    root = await ensure_shared_folder(session, recipient_id, commit=False)
    share.folder_id = root.id
    try:
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    logger.info("share_accepted share_id=%s document_id=%s", share.id, share.document_id)
    return share


async def decline_share(
    session: AsyncSession, *, share_id: int, recipient_id: int
) -> DocumentShare:
    """Decline a pending invitation; repeated declines are idempotent."""
    share = await _get_share_for_update(session, share_id)
    if share.recipient_user_id != recipient_id:
        raise SharingNotFoundError(share_id)
    if share.status == STATUS_DECLINED:
        return share
    if share.status != STATUS_PENDING:
        raise SharingConflictError("share_not_pending")
    share.status = STATUS_DECLINED
    await session.commit()
    logger.info("share_declined share_id=%s", share.id)
    return share


async def block_sender(
    session: AsyncSession, *, share_id: int, recipient_id: int
) -> DocumentShare:
    """Block the sender of a pending invitation in one atomic commit.

    The commit covers the declined transition and the ``(recipient, sender)``
    block row. Blocking an accepted share conflicts; the recipient must leave
    first. The initial share row is used only for immutable identity
    discovery; all status logic runs on the fresh locked row after user locks
    (users before share, never share before users).
    """
    share = await _get_share(session, share_id)
    if share.recipient_user_id != recipient_id:
        raise SharingNotFoundError(share_id)
    document_id = share.document_id
    owner_id = await session.scalar(
        select(Document.owner_id).where(Document.id == document_id)
    )
    if owner_id is None:
        raise SharingNotFoundError(share_id)
    await _lock_users(session, recipient_id, owner_id)
    share = await _get_share_for_update(session, share_id)
    if share.status == STATUS_ACCEPTED:
        raise SharingConflictError("must_leave_first")
    if share.status == STATUS_PENDING:
        share.status = STATUS_DECLINED
        # Flush the transition before the block-row savepoint so the DML opens
        # a real transaction on SQLite/pysqlite; a failed commit then rolls
        # back both the transition and the block row completely.
        await session.flush()
    block = DocumentShareBlock(
        blocker_user_id=recipient_id, sender_user_id=owner_id
    )
    try:
        async with session.begin_nested():
            session.add(block)
            await session.flush()
    except IntegrityError:
        pass  # Block row already exists; the transition stays idempotent.
    try:
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    logger.info("share_blocked share_id=%s recipient_id=%s", share.id, recipient_id)
    return share


async def leave_share(
    session: AsyncSession, *, share_id: int, recipient_id: int
) -> None:
    """Leave an accepted share by deleting the share row in one commit.

    Document row is locked before the share row (document -> share ordering).
    """
    share = await _get_share(session, share_id)
    if share.recipient_user_id != recipient_id:
        raise SharingNotFoundError(share_id)
    await lock_document_row(session, share.document_id)
    share = await _get_share_for_update(session, share_id)
    if share.recipient_user_id != recipient_id:
        raise SharingNotFoundError(share_id)
    if share.status != STATUS_ACCEPTED:
        raise SharingConflictError("share_not_accepted")
    await session.delete(share)
    await session.commit()
    logger.info("share_left share_id=%s", share.id)


async def unblock_sender(
    session: AsyncSession, *, recipient_id: int, sender_id: int
) -> bool:
    """Remove a block row without resurrecting old invitations."""
    result = cast(
        "CursorResult[Any]",
        await session.execute(
            delete(DocumentShareBlock).where(
                DocumentShareBlock.blocker_user_id == recipient_id,
                DocumentShareBlock.sender_user_id == sender_id,
            )
        ),
    )
    await session.commit()
    return result.rowcount > 0


async def list_shares(
    session: AsyncSession, *, owner_id: int, document_id: int
) -> list[DocumentShare]:
    """List every share row for one owner's document."""
    doc = await session.get(Document, document_id)
    if doc is None or doc.owner_id != owner_id:
        raise SharingNotFoundError(document_id)
    result = await session.execute(
        select(DocumentShare)
        .where(DocumentShare.document_id == document_id)
        .order_by(DocumentShare.id.asc())
    )
    return list(result.scalars().all())


async def update_share_permission(
    session: AsyncSession, *, share_id: int, owner_id: int, permission: str
) -> DocumentShare:
    """Owner updates a share permission; declined shares cannot be updated.

    Document row is locked before the share row (document -> share ordering).
    """
    if permission not in PERMISSIONS:
        raise SharingValidationError("invalid_permission")
    share = await _get_owned_share(session, share_id, owner_id)
    await lock_document_row(session, share.document_id)
    share = await _get_owned_share_for_update(session, share_id, owner_id)
    if share.status == STATUS_DECLINED:
        raise SharingConflictError("share_not_pending")
    share.permission = permission
    await session.commit()
    logger.info("share_permission_updated share_id=%s", share.id)
    return share


async def revoke_share(
    session: AsyncSession, *, share_id: int, owner_id: int
) -> None:
    """Owner revokes a share by deleting the share row in one commit.

    Document row is locked before the share row (document -> share ordering).
    """
    share = await _get_owned_share(session, share_id, owner_id)
    await lock_document_row(session, share.document_id)
    share = await _get_owned_share_for_update(session, share_id, owner_id)
    await session.delete(share)
    await session.commit()
    logger.info("share_revoked share_id=%s", share.id)


async def update_share_placement(
    session: AsyncSession,
    *,
    share_id: int,
    recipient_id: int,
    folder_id: int,
) -> DocumentShare:
    """Recipient moves an accepted share's placement inside their shared subtree.

    This is a share-placement operation, separate from owner document moves.
    The target must be the recipient's shared root or a folder inside that
    root's subtree; pending/declined shares cannot be placed.
    """
    share = await _get_share_for_update(session, share_id)
    if share.recipient_user_id != recipient_id:
        raise SharingNotFoundError(share_id)
    if share.status != STATUS_ACCEPTED:
        raise SharingConflictError("share_not_accepted")
    root = await _select_shared_root(session, recipient_id)
    if root is None:
        raise SharingValidationError("invalid_folder")
    folder = await session.get(Folder, folder_id)
    if folder is None or folder.owner_id != recipient_id:
        raise SharingValidationError("invalid_folder")
    current: Folder | None = folder
    seen: set[int] = set()
    inside = False
    while current is not None and current.id not in seen:
        if current.id == root.id:
            inside = True
            break
        seen.add(current.id)
        current = (
            await session.get(Folder, current.parent_id)
            if current.parent_id is not None
            else None
        )
    if not inside:
        raise SharingValidationError("invalid_folder")
    share.folder_id = folder_id
    await session.commit()
    logger.info("share_placement_updated share_id=%s folder_id=%s", share.id, folder_id)
    return share


__all__ = [
    "ACCESS_OWNER",
    "PERMISSIONS",
    "PERMISSION_EDIT",
    "PERMISSION_VIEW",
    "SHARED_FOLDER_KIND",
    "SHARED_FOLDER_NAME",
    "STATUS_ACCEPTED",
    "STATUS_DECLINED",
    "STATUS_PENDING",
    "SharingConflictError",
    "SharingNotFoundError",
    "SharingValidationError",
    "accept_share",
    "block_sender",
    "decline_share",
    "ensure_shared_folder",
    "invite",
    "leave_share",
    "list_shares",
    "resolve_access",
    "revoke_share",
    "unblock_sender",
    "update_share_permission",
    "update_share_placement",
]