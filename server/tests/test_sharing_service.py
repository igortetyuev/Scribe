"""Unit tests for the sharing invitation/grant domain service.

Limitation note: these tests run on SQLite, which ignores ``FOR UPDATE``;
they cannot prove true PostgreSQL row-lock concurrency. Deterministic
user-row locking is exercised only for API compatibility, and the limitation
is recorded here per the stage plan.
"""

from __future__ import annotations

import pytest
from sqlalchemy import func, select

from scribe.models import DocumentShare, DocumentShareBlock, Folder, User
from scribe.services.documents import create_document
from scribe.services.sharing import (
    ACCESS_OWNER,
    SharingConflictError,
    SharingNotFoundError,
    SharingValidationError,
    accept_share,
    block_sender,
    decline_share,
    invite,
    leave_share,
    list_shares,
    resolve_access,
    revoke_share,
    unblock_sender,
    update_share_permission,
    update_share_placement,
)


async def _make_user(session, username: str) -> int:
    user = User(username=username)
    session.add(user)
    await session.commit()
    return int(user.id)


async def _make_doc(session, owner_id: int, title: str = "doc") -> int:
    doc = await create_document(session, title, owner_id)
    return int(doc.id)


async def _share_count(session, document_id: int) -> int:
    return int(
        await session.scalar(
            select(func.count())
            .select_from(DocumentShare)
            .where(DocumentShare.document_id == document_id)
        )
    )


async def _block_count(session, blocker_id: int, sender_id: int) -> int:
    return int(
        await session.scalar(
            select(func.count())
            .select_from(DocumentShareBlock)
            .where(
                DocumentShareBlock.blocker_user_id == blocker_id,
                DocumentShareBlock.sender_user_id == sender_id,
            )
        )
    )


async def _shared_root_count(session, owner_id: int) -> int:
    return int(
        await session.scalar(
            select(func.count())
            .select_from(Folder)
            .where(Folder.owner_id == owner_id, Folder.kind == "shared")
        )
    )


# --- access resolution -----------------------------------------------------


async def test_resolve_access_owner(session) -> None:
    owner_id = await _make_user(session, "owner1")
    doc_id = await _make_doc(session, owner_id)
    assert await resolve_access(session, owner_id, doc_id) == ACCESS_OWNER


async def test_resolve_access_accepted_view_and_edit(session) -> None:
    owner_id = await _make_user(session, "owner2")
    recipient_id = await _make_user(session, "rec2")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec2",
        permission="view",
    )
    await accept_share(session, share_id=int(share.id), recipient_id=recipient_id)
    assert await resolve_access(session, recipient_id, doc_id) == "view"
    await update_share_permission(
        session, share_id=int(share.id), owner_id=owner_id, permission="edit"
    )
    assert await resolve_access(session, recipient_id, doc_id) == "edit"


async def test_resolve_access_pending_and_declined_grant_nothing(session) -> None:
    owner_id = await _make_user(session, "owner3")
    recipient_id = await _make_user(session, "rec3")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec3",
        permission="view",
    )
    assert await resolve_access(session, recipient_id, doc_id) is None
    await decline_share(session, share_id=int(share.id), recipient_id=recipient_id)
    assert await resolve_access(session, recipient_id, doc_id) is None


async def test_resolve_access_null_owner_legacy_document_invisible(session) -> None:
    doc = await create_document(session, "legacy")
    user_id = await _make_user(session, "stranger")
    assert await resolve_access(session, user_id, int(doc.id)) is None


# --- invitation creation ---------------------------------------------------


async def test_invite_unknown_recipient_no_row(session) -> None:
    owner_id = await _make_user(session, "owner4")
    doc_id = await _make_doc(session, owner_id)
    with pytest.raises(SharingValidationError) as exc_info:
        await invite(
            session,
            document_id=doc_id,
            owner_id=owner_id,
            recipient_username="nobody",
            permission="view",
        )
    assert exc_info.value.code == "unknown_recipient"
    assert await _share_count(session, doc_id) == 0


async def test_invite_canonical_invalid_recipient_no_row(session) -> None:
    owner_id = await _make_user(session, "owner5")
    doc_id = await _make_doc(session, owner_id)
    with pytest.raises(SharingValidationError) as exc_info:
        await invite(
            session,
            document_id=doc_id,
            owner_id=owner_id,
            recipient_username="Иван",
            permission="view",
        )
    assert exc_info.value.code == "invalid_username"
    assert await _share_count(session, doc_id) == 0


async def test_invite_self_no_row(session) -> None:
    owner_id = await _make_user(session, "owner6")
    doc_id = await _make_doc(session, owner_id)
    with pytest.raises(SharingValidationError) as exc_info:
        await invite(
            session,
            document_id=doc_id,
            owner_id=owner_id,
            recipient_username="owner6",
            permission="view",
        )
    assert exc_info.value.code == "self_share"
    assert await _share_count(session, doc_id) == 0


async def test_invite_duplicate_same_permission_idempotent(session) -> None:
    owner_id = await _make_user(session, "owner7")
    await _make_user(session, "rec7")
    doc_id = await _make_doc(session, owner_id)
    first = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec7",
        permission="view",
    )
    second = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="  REC7 ",
        permission="view",
    )
    assert int(first.id) == int(second.id)
    assert await _share_count(session, doc_id) == 1


async def test_invite_duplicate_different_permission_conflicts(session) -> None:
    owner_id = await _make_user(session, "owner8")
    await _make_user(session, "rec8")
    doc_id = await _make_doc(session, owner_id)
    await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec8",
        permission="view",
    )
    with pytest.raises(SharingConflictError) as exc_info:
        await invite(
            session,
            document_id=doc_id,
            owner_id=owner_id,
            recipient_username="rec8",
            permission="edit",
        )
    assert exc_info.value.code == "permission_conflict"
    assert await _share_count(session, doc_id) == 1


async def test_invite_reinvites_declined_recipient_to_pending(session) -> None:
    owner_id = await _make_user(session, "owner9")
    recipient_id = await _make_user(session, "rec9")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec9",
        permission="view",
    )
    await decline_share(session, share_id=int(share.id), recipient_id=recipient_id)
    again = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec9",
        permission="view",
    )
    assert int(again.id) == int(share.id)
    assert again.status == "pending"


async def test_invite_blocked_recipient_conflicts(session) -> None:
    owner_id = await _make_user(session, "owner10")
    recipient_id = await _make_user(session, "rec10")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec10",
        permission="view",
    )
    await block_sender(session, share_id=int(share.id), recipient_id=recipient_id)
    with pytest.raises(SharingConflictError) as exc_info:
        await invite(
            session,
            document_id=doc_id,
            owner_id=owner_id,
            recipient_username="rec10",
            permission="view",
        )
    assert exc_info.value.code == "recipient_blocked"


# --- accept / decline ------------------------------------------------------


async def test_accept_twice_idempotent(session) -> None:
    owner_id = await _make_user(session, "owner11")
    recipient_id = await _make_user(session, "rec11")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec11",
        permission="edit",
    )
    first = await accept_share(session, share_id=int(share.id), recipient_id=recipient_id)
    second = await accept_share(session, share_id=int(share.id), recipient_id=recipient_id)
    assert first.status == "accepted"
    assert int(second.id) == int(first.id)
    assert second.folder_id is not None
    assert await _shared_root_count(session, recipient_id) == 1


async def test_decline_twice_idempotent(session) -> None:
    owner_id = await _make_user(session, "owner12")
    recipient_id = await _make_user(session, "rec12")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec12",
        permission="view",
    )
    first = await decline_share(session, share_id=int(share.id), recipient_id=recipient_id)
    second = await decline_share(session, share_id=int(share.id), recipient_id=recipient_id)
    assert first.status == "declined"
    assert int(second.id) == int(first.id)


async def test_accept_after_decline_without_reinvite_conflicts(session) -> None:
    owner_id = await _make_user(session, "owner13")
    recipient_id = await _make_user(session, "rec13")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec13",
        permission="view",
    )
    await decline_share(session, share_id=int(share.id), recipient_id=recipient_id)
    with pytest.raises(SharingConflictError) as exc_info:
        await accept_share(session, share_id=int(share.id), recipient_id=recipient_id)
    assert exc_info.value.code == "share_not_pending"


async def test_accept_commit_failure_leaves_no_side_effects(
    session, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner_id = await _make_user(session, "owner14")
    recipient_id = await _make_user(session, "rec14")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec14",
        permission="view",
    )

    async def failing_commit() -> None:
        raise RuntimeError("commit failed")

    share_id = int(share.id)
    monkeypatch.setattr(session, "commit", failing_commit)
    with pytest.raises(RuntimeError):
        await accept_share(session, share_id=share_id, recipient_id=recipient_id)
    await session.rollback()
    status, folder_id = (
        await session.execute(
            select(DocumentShare.status, DocumentShare.folder_id).where(
                DocumentShare.id == share_id
            )
        )
    ).one()
    assert status == "pending"
    assert folder_id is None
    assert await _shared_root_count(session, recipient_id) == 0


# --- block / unblock / leave -----------------------------------------------


async def test_block_pending_invitation_declines_and_blocks(session) -> None:
    owner_id = await _make_user(session, "owner15")
    recipient_id = await _make_user(session, "rec15")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec15",
        permission="view",
    )
    blocked = await block_sender(session, share_id=int(share.id), recipient_id=recipient_id)
    assert blocked.status == "declined"
    assert await _block_count(session, recipient_id, owner_id) == 1


async def test_block_accepted_share_conflicts(session) -> None:
    owner_id = await _make_user(session, "owner16")
    recipient_id = await _make_user(session, "rec16")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec16",
        permission="view",
    )
    await accept_share(session, share_id=int(share.id), recipient_id=recipient_id)
    with pytest.raises(SharingConflictError) as exc_info:
        await block_sender(session, share_id=int(share.id), recipient_id=recipient_id)
    assert exc_info.value.code == "must_leave_first"
    assert await _block_count(session, recipient_id, owner_id) == 0


async def test_block_commit_failure_leaves_no_side_effects(
    session, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner_id = await _make_user(session, "owner17")
    recipient_id = await _make_user(session, "rec17")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec17",
        permission="view",
    )

    async def failing_commit() -> None:
        raise RuntimeError("commit failed")

    share_id = int(share.id)
    monkeypatch.setattr(session, "commit", failing_commit)
    with pytest.raises(RuntimeError):
        await block_sender(session, share_id=share_id, recipient_id=recipient_id)
    await session.rollback()
    status = await session.scalar(
        select(DocumentShare.status).where(DocumentShare.id == share_id)
    )
    assert status == "pending"
    assert await _block_count(session, recipient_id, owner_id) == 0


async def test_unblock_removes_block_and_keeps_old_invitations(session) -> None:
    owner_id = await _make_user(session, "owner18")
    recipient_id = await _make_user(session, "rec18")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec18",
        permission="view",
    )
    await block_sender(session, share_id=int(share.id), recipient_id=recipient_id)
    assert await unblock_sender(session, recipient_id=recipient_id, sender_id=owner_id)
    assert await _block_count(session, recipient_id, owner_id) == 0
    # The old declined invitation is unchanged, not resurrected.
    fresh = await session.get(DocumentShare, int(share.id))
    assert fresh is not None
    assert fresh.status == "declined"
    # A fresh invite is allowed again after unblock.
    again = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec18",
        permission="view",
    )
    assert again.status == "pending"


async def test_repeated_block_does_not_duplicate_or_corrupt(session) -> None:
    owner_id = await _make_user(session, "ownerd")
    recipient_id = await _make_user(session, "recd")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="recd",
        permission="view",
    )
    await block_sender(session, share_id=int(share.id), recipient_id=recipient_id)
    # Repeated block must not duplicate the block row or corrupt the status.
    await block_sender(session, share_id=int(share.id), recipient_id=recipient_id)
    assert await _block_count(session, recipient_id, owner_id) == 1
    status = await session.scalar(
        select(DocumentShare.status).where(DocumentShare.id == int(share.id))
    )
    assert status == "declined"


async def test_repeated_unblock_is_harmless(session) -> None:
    owner_id = await _make_user(session, "ownere")
    recipient_id = await _make_user(session, "rece")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rece",
        permission="view",
    )
    await block_sender(session, share_id=int(share.id), recipient_id=recipient_id)
    assert await unblock_sender(session, recipient_id=recipient_id, sender_id=owner_id)
    # A second unblock with no block row is harmless and reports no removal.
    assert not await unblock_sender(
        session, recipient_id=recipient_id, sender_id=owner_id
    )
    assert await _block_count(session, recipient_id, owner_id) == 0


async def test_leave_accepted_share_deletes_row(session) -> None:
    owner_id = await _make_user(session, "owner19")
    recipient_id = await _make_user(session, "rec19")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec19",
        permission="view",
    )
    await accept_share(session, share_id=int(share.id), recipient_id=recipient_id)
    await leave_share(session, share_id=int(share.id), recipient_id=recipient_id)
    assert await session.get(DocumentShare, int(share.id)) is None


async def test_leave_pending_share_conflicts(session) -> None:
    owner_id = await _make_user(session, "owner20")
    recipient_id = await _make_user(session, "rec20")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec20",
        permission="view",
    )
    with pytest.raises(SharingConflictError) as exc_info:
        await leave_share(session, share_id=int(share.id), recipient_id=recipient_id)
    assert exc_info.value.code == "share_not_accepted"


# --- owner operations ------------------------------------------------------


async def test_list_shares_owner_only(session) -> None:
    owner_id = await _make_user(session, "owner21")
    await _make_user(session, "rec21")
    doc_id = await _make_doc(session, owner_id)
    await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec21",
        permission="view",
    )
    shares = await list_shares(session, owner_id=owner_id, document_id=doc_id)
    assert len(shares) == 1
    with pytest.raises(SharingNotFoundError):
        await list_shares(session, owner_id=owner_id + 1000, document_id=doc_id)


async def test_update_share_permission(session) -> None:
    owner_id = await _make_user(session, "owner22")
    await _make_user(session, "rec22")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec22",
        permission="view",
    )
    updated = await update_share_permission(
        session, share_id=int(share.id), owner_id=owner_id, permission="edit"
    )
    assert updated.permission == "edit"
    with pytest.raises(SharingValidationError):
        await update_share_permission(
            session, share_id=int(share.id), owner_id=owner_id, permission="manage"
        )


async def test_non_owner_cannot_update_permission(session) -> None:
    owner_id = await _make_user(session, "ownerc")
    await _make_user(session, "recc")
    other_id = await _make_user(session, "otherc")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="recc",
        permission="view",
    )
    with pytest.raises(SharingNotFoundError):
        await update_share_permission(
            session, share_id=int(share.id), owner_id=other_id, permission="edit"
        )
    # The failed attempt must not mutate the row.
    permission = await session.scalar(
        select(DocumentShare.permission).where(DocumentShare.id == int(share.id))
    )
    assert permission == "view"


async def test_non_owner_cannot_revoke(session) -> None:
    owner_id = await _make_user(session, "ownerc2")
    await _make_user(session, "recc2")
    other_id = await _make_user(session, "otherc2")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="recc2",
        permission="view",
    )
    with pytest.raises(SharingNotFoundError):
        await revoke_share(session, share_id=int(share.id), owner_id=other_id)
    # The failed attempt must not delete the row.
    assert await session.get(DocumentShare, int(share.id)) is not None


async def test_revoke_before_accept_deletes_row_no_orphan(session) -> None:
    owner_id = await _make_user(session, "owner23")
    recipient_id = await _make_user(session, "rec23")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec23",
        permission="view",
    )
    await revoke_share(session, share_id=int(share.id), owner_id=owner_id)
    assert await session.get(DocumentShare, int(share.id)) is None
    assert await _shared_root_count(session, recipient_id) == 0


async def test_revoke_during_accept_state_coherent(session) -> None:
    owner_id = await _make_user(session, "owner24")
    recipient_id = await _make_user(session, "rec24")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec24",
        permission="view",
    )
    await accept_share(session, share_id=int(share.id), recipient_id=recipient_id)
    await revoke_share(session, share_id=int(share.id), owner_id=owner_id)
    assert await session.get(DocumentShare, int(share.id)) is None
    assert await resolve_access(session, recipient_id, doc_id) is None


async def test_reinvite_after_revoke_creates_new_pending_row(session) -> None:
    owner_id = await _make_user(session, "ownerf")
    await _make_user(session, "recf")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="recf",
        permission="view",
    )
    await revoke_share(session, share_id=int(share.id), owner_id=owner_id)
    # A fresh invite after revocation is allowed and creates a new pending row.
    again = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="recf",
        permission="view",
    )
    assert again.status == "pending"
    assert await _share_count(session, doc_id) == 1


async def test_reinvite_after_leave_creates_new_pending_row(session) -> None:
    owner_id = await _make_user(session, "ownerg")
    recipient_id = await _make_user(session, "recg")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="recg",
        permission="view",
    )
    await accept_share(session, share_id=int(share.id), recipient_id=recipient_id)
    await leave_share(session, share_id=int(share.id), recipient_id=recipient_id)
    # A fresh invite after leaving is allowed and creates a new pending row.
    again = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="recg",
        permission="view",
    )
    assert again.status == "pending"
    assert await _share_count(session, doc_id) == 1


# --- recipient placement ---------------------------------------------------


async def test_update_share_placement_inside_shared_subtree(session) -> None:
    owner_id = await _make_user(session, "owner25")
    recipient_id = await _make_user(session, "rec25")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec25",
        permission="view",
    )
    accepted = await accept_share(session, share_id=int(share.id), recipient_id=recipient_id)
    root_id = int(accepted.folder_id)
    inner = Folder(name="Inner", parent_id=root_id, owner_id=recipient_id)
    session.add(inner)
    await session.commit()
    moved = await update_share_placement(
        session, share_id=int(share.id), recipient_id=recipient_id, folder_id=int(inner.id)
    )
    assert int(moved.folder_id) == int(inner.id)
    # Moving back to the shared root itself is also valid.
    moved = await update_share_placement(
        session, share_id=int(share.id), recipient_id=recipient_id, folder_id=root_id
    )
    assert int(moved.folder_id) == root_id


async def test_update_share_placement_outside_subtree_rejected(session) -> None:
    owner_id = await _make_user(session, "owner26")
    recipient_id = await _make_user(session, "rec26")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec26",
        permission="view",
    )
    accepted = await accept_share(session, share_id=int(share.id), recipient_id=recipient_id)
    root_id = int(accepted.folder_id)
    outside = Folder(name="Outside", parent_id=None, owner_id=recipient_id)
    session.add(outside)
    await session.commit()
    with pytest.raises(SharingValidationError) as exc_info:
        await update_share_placement(
            session, share_id=int(share.id), recipient_id=recipient_id, folder_id=int(outside.id)
        )
    assert exc_info.value.code == "invalid_folder"
    fresh = await session.get(DocumentShare, int(share.id))
    assert int(fresh.folder_id) == root_id


async def test_update_share_placement_other_users_tree_rejected(session) -> None:
    owner_id = await _make_user(session, "owner27")
    recipient_id = await _make_user(session, "rec27")
    other_id = await _make_user(session, "other27")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec27",
        permission="view",
    )
    await accept_share(session, share_id=int(share.id), recipient_id=recipient_id)
    other_root = Folder(name="Общие", parent_id=None, owner_id=other_id, kind="shared")
    session.add(other_root)
    await session.commit()
    with pytest.raises(SharingValidationError):
        await update_share_placement(
            session, share_id=int(share.id), recipient_id=recipient_id, folder_id=int(other_root.id)
        )


async def test_update_share_placement_pending_share_rejected(session) -> None:
    owner_id = await _make_user(session, "owner28")
    recipient_id = await _make_user(session, "rec28")
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username="rec28",
        permission="view",
    )
    root = Folder(name="Общие", parent_id=None, owner_id=recipient_id, kind="shared")
    session.add(root)
    await session.commit()
    with pytest.raises(SharingConflictError) as exc_info:
        await update_share_placement(
            session, share_id=int(share.id), recipient_id=recipient_id, folder_id=int(root.id)
        )
    assert exc_info.value.code == "share_not_accepted"
    fresh = await session.get(DocumentShare, int(share.id))
    assert fresh.folder_id is None