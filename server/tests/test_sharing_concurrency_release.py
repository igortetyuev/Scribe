"""Release-closure concurrency evidence for F-SHARE-REL-001/002.

SQLite ignores ``FOR UPDATE``, so true database serialization cannot be
proven here. What IS proven deterministically:

- lifecycle decisions use fresh post-lock state, never the stale SQLAlchemy
  identity-map object (``populate_existing`` re-read), by preloading a share
  ORM object and externally mutating its row with a non-synchronizing bulk
  update;
- winner-first loser semantics at service level (accept/decline/block and
  deleted rows);
- ``require_document_edit`` awaits the document row lock before any access
  resolution, and resolves exactly once;
- the document/share/user lock SELECTs compile to ``FOR UPDATE`` on the
  PostgreSQL dialect (and omit it on SQLite, as documented).
"""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from sqlalchemy import func, select, update
from sqlalchemy.dialects import postgresql, sqlite

from scribe.api import auth as auth_api
from scribe.models import DocumentShare, DocumentShareBlock, Folder, User
from scribe.services import documents as documents_service
from scribe.services.documents import create_document, lock_document_row
from scribe.services.sharing import (
    SharingConflictError,
    SharingNotFoundError,
    _get_share_for_update,
    _lock_users,
    accept_share,
    block_sender,
    decline_share,
    invite,
    leave_share,
    revoke_share,
)

OWNER_USERNAME = "relowner"
RECIPIENT_USERNAME = "relrec"


async def _make_user(session, username: str) -> int:
    user = User(username=username)
    session.add(user)
    await session.commit()
    return int(user.id)


async def _make_doc(session, owner_id: int) -> int:
    doc = await create_document(session, "doc", owner_id)
    return int(doc.id)


async def _pending_share(session, permission: str = "edit") -> tuple[int, int, int]:
    """Return (share_id, owner_id, recipient_id) for one pending share."""
    owner_id = await _make_user(session, OWNER_USERNAME)
    recipient_id = await _make_user(session, RECIPIENT_USERNAME)
    doc_id = await _make_doc(session, owner_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username=RECIPIENT_USERNAME,
        permission=permission,
    )
    return int(share.id), owner_id, recipient_id


async def _external_mutate(session, share_id: int, **values: str) -> None:
    """Mutate the share row bypassing the identity map entirely."""
    await session.execute(
        update(DocumentShare)
        .where(DocumentShare.id == share_id)
        .values(**values)
        .execution_options(synchronize_session=False)
    )


async def _block_row_count(session, blocker_id: int, sender_id: int) -> int:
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


# --- stale identity-map proof ----------------------------------------------


async def test_decline_uses_fresh_state_not_stale_identity_map(session) -> None:
    share_id, _, recipient_id = await _pending_share(session)
    preloaded = await session.get(DocumentShare, share_id)
    assert preloaded is not None
    await _external_mutate(session, share_id, status="accepted")
    # The preloaded object is provably stale before the service runs.
    assert preloaded.status == "pending"

    with pytest.raises(SharingConflictError) as excinfo:
        await decline_share(session, share_id=share_id, recipient_id=recipient_id)

    assert excinfo.value.code == "share_not_pending"
    # The refresh actually happened: the identity-map object was overwritten
    # with the committed row state by the locked re-read.
    assert preloaded.status == "accepted"


async def test_accept_uses_fresh_state_not_stale_identity_map(session) -> None:
    share_id, _, recipient_id = await _pending_share(session)
    preloaded = await session.get(DocumentShare, share_id)
    assert preloaded is not None
    await _external_mutate(session, share_id, status="declined")
    assert preloaded.status == "pending"

    with pytest.raises(SharingConflictError) as excinfo:
        await accept_share(session, share_id=share_id, recipient_id=recipient_id)

    assert excinfo.value.code == "share_not_pending"
    assert preloaded.status == "declined"


async def test_block_uses_fresh_state_not_stale_identity_map(session) -> None:
    share_id, owner_id, recipient_id = await _pending_share(session)
    preloaded = await session.get(DocumentShare, share_id)
    assert preloaded is not None
    await _external_mutate(session, share_id, status="accepted")
    assert preloaded.status == "pending"

    with pytest.raises(SharingConflictError) as excinfo:
        await block_sender(session, share_id=share_id, recipient_id=recipient_id)

    assert excinfo.value.code == "must_leave_first"
    assert preloaded.status == "accepted"
    # A stale read would have wrongly declined the share and inserted a
    # block row; the fresh path must do neither.
    assert await _block_row_count(session, recipient_id, owner_id) == 0


async def test_reinvite_permission_check_uses_fresh_state(session) -> None:
    share_id, owner_id, _ = await _pending_share(session, permission="edit")
    preloaded = await session.get(DocumentShare, share_id)
    assert preloaded is not None
    await _external_mutate(session, share_id, permission="view")
    assert preloaded.permission == "edit"

    doc_id = int(preloaded.document_id)
    with pytest.raises(SharingConflictError) as excinfo:
        await invite(
            session,
            document_id=doc_id,
            owner_id=owner_id,
            recipient_username=RECIPIENT_USERNAME,
            permission="edit",
        )

    # A stale read would have treated this as a same-permission duplicate
    # and returned the row; the fresh row permission conflicts instead.
    assert excinfo.value.code == "permission_conflict"
    assert preloaded.permission == "view"


async def test_reinvite_declined_refresh_flips_exactly_once(session) -> None:
    share_id, owner_id, _ = await _pending_share(session)
    preloaded = await session.get(DocumentShare, share_id)
    assert preloaded is not None
    await _external_mutate(session, share_id, status="declined")
    assert preloaded.status == "pending"

    doc_id = int(preloaded.document_id)
    share = await invite(
        session,
        document_id=doc_id,
        owner_id=owner_id,
        recipient_username=RECIPIENT_USERNAME,
        permission="edit",
    )

    # Fresh state was declined, so the re-invite flips it back to pending;
    # a stale read would have returned the row without any transition.
    assert share.id == share_id
    assert share.status == "pending"
    assert preloaded.status == "pending"
    refreshed = await session.scalar(
        select(DocumentShare.status).where(DocumentShare.id == share_id)
    )
    assert refreshed == "pending"


# --- winner-first loser semantics -------------------------------------------


async def test_accept_then_decline_loses_with_share_not_pending(session) -> None:
    share_id, _, recipient_id = await _pending_share(session)
    await accept_share(session, share_id=share_id, recipient_id=recipient_id)

    with pytest.raises(SharingConflictError) as excinfo:
        await decline_share(session, share_id=share_id, recipient_id=recipient_id)

    assert excinfo.value.code == "share_not_pending"


async def test_decline_then_accept_loses_with_share_not_pending(session) -> None:
    share_id, _, recipient_id = await _pending_share(session)
    await decline_share(session, share_id=share_id, recipient_id=recipient_id)

    with pytest.raises(SharingConflictError) as excinfo:
        await accept_share(session, share_id=share_id, recipient_id=recipient_id)

    assert excinfo.value.code == "share_not_pending"


async def test_accept_then_block_loses_with_must_leave_first(session) -> None:
    share_id, owner_id, recipient_id = await _pending_share(session)
    await accept_share(session, share_id=share_id, recipient_id=recipient_id)

    with pytest.raises(SharingConflictError) as excinfo:
        await block_sender(session, share_id=share_id, recipient_id=recipient_id)

    assert excinfo.value.code == "must_leave_first"
    assert await _block_row_count(session, recipient_id, owner_id) == 0


async def test_deleted_row_after_leave_is_not_found_and_leave_not_idempotent(
    session,
) -> None:
    share_id, _, recipient_id = await _pending_share(session)
    await accept_share(session, share_id=share_id, recipient_id=recipient_id)
    await leave_share(session, share_id=share_id, recipient_id=recipient_id)

    with pytest.raises(SharingNotFoundError):
        await accept_share(session, share_id=share_id, recipient_id=recipient_id)
    with pytest.raises(SharingNotFoundError):
        await leave_share(session, share_id=share_id, recipient_id=recipient_id)


async def test_deleted_row_after_revoke_is_not_found_and_revoke_not_idempotent(
    session,
) -> None:
    share_id, owner_id, recipient_id = await _pending_share(session)
    await revoke_share(session, share_id=share_id, owner_id=owner_id)

    with pytest.raises(SharingNotFoundError):
        await decline_share(session, share_id=share_id, recipient_id=recipient_id)
    with pytest.raises(SharingNotFoundError):
        await revoke_share(session, share_id=share_id, owner_id=owner_id)


# --- lock ordering in require_document_edit ---------------------------------


async def test_require_document_edit_locks_row_before_resolving_access(
    session, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    real_lock = documents_service.lock_document_row

    async def lock_spy(sess, doc_id) -> bool:
        events.append("lock_enter")
        locked = await real_lock(sess, doc_id)
        events.append("lock_exit")
        return locked

    real_resolve = auth_api.resolve_document_access

    async def resolve_spy(sess, user_id, doc_id):
        events.append("resolve_enter")
        access = await real_resolve(sess, user_id, doc_id)
        events.append("resolve_exit")
        return access

    monkeypatch.setattr(documents_service, "lock_document_row", lock_spy)
    monkeypatch.setattr(auth_api, "resolve_document_access", resolve_spy)

    owner_id = await _make_user(session, OWNER_USERNAME)
    doc_id = await _make_doc(session, owner_id)
    user = await session.get(User, owner_id)
    assert user is not None

    access = await auth_api.require_document_edit(session, doc_id, user)

    assert access.access == "owner"
    # The lock must be fully acquired (awaited) before resolution starts,
    # and resolution happens exactly once.
    assert events == ["lock_enter", "lock_exit", "resolve_enter", "resolve_exit"]


async def test_require_document_edit_missing_row_never_resolves_access(
    session, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    real_lock = documents_service.lock_document_row

    async def lock_spy(sess, doc_id) -> bool:
        events.append("lock_enter")
        locked = await real_lock(sess, doc_id)
        events.append("lock_exit")
        return locked

    async def resolve_spy(sess, user_id, doc_id):  # pragma: no cover
        events.append("resolve_enter")
        raise AssertionError("access resolution must not run for a missing row")

    monkeypatch.setattr(documents_service, "lock_document_row", lock_spy)
    monkeypatch.setattr(auth_api, "resolve_document_access", resolve_spy)

    owner_id = await _make_user(session, OWNER_USERNAME)
    user = await session.get(User, owner_id)
    assert user is not None

    with pytest.raises(HTTPException) as excinfo:
        await auth_api.require_document_edit(session, 999_999, user)

    assert excinfo.value.status_code == 404
    assert excinfo.value.detail == {"code": "document_not_found"}
    assert events == ["lock_enter", "lock_exit"]


# --- PostgreSQL FOR UPDATE compile proof -------------------------------------


class _StubResult:
    def scalar_one_or_none(self):
        return None


class _RecordingSession:
    """Minimal stand-in capturing the exact statements a service emits."""

    def __init__(self) -> None:
        self.statements: list = []

    async def execute(self, statement, *args, **kwargs):
        self.statements.append(statement)
        return _StubResult()


def _assert_for_update_compile(statement) -> None:
    pg_sql = str(statement.compile(dialect=postgresql.dialect()))
    assert "FOR UPDATE" in pg_sql
    sqlite_sql = str(statement.compile(dialect=sqlite.dialect()))
    assert "FOR UPDATE" not in sqlite_sql


async def test_document_lock_select_compiles_for_update_on_postgresql() -> None:
    recording = _RecordingSession()
    locked = await lock_document_row(recording, 1)

    assert locked is False  # stub returns no row; irrelevant to the proof
    assert len(recording.statements) == 1
    _assert_for_update_compile(recording.statements[0])


async def test_share_lock_select_compiles_for_update_on_postgresql() -> None:
    recording = _RecordingSession()
    with pytest.raises(SharingNotFoundError):
        await _get_share_for_update(recording, 1)

    assert len(recording.statements) == 1
    _assert_for_update_compile(recording.statements[0])


async def test_user_lock_select_compiles_for_update_on_postgresql() -> None:
    recording = _RecordingSession()
    await _lock_users(recording, 2, 1)

    assert len(recording.statements) == 1
    _assert_for_update_compile(recording.statements[0])
    # Deterministic ordering: the IN-list is sorted ascending regardless of
    # the caller's argument order.
    pg_sql = str(
        recording.statements[0].compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
        )
    )
    assert "IN (1, 2)" in pg_sql


# --- Folder.kind server default literal proof -------------------------------


def test_folder_kind_server_default_is_quoted_literal_on_postgresql() -> None:
    """F-SHARE-REL-008: ``Folder.kind`` server default must compile as a
    quoted string literal ``DEFAULT 'user'`` on PostgreSQL, not bare
    ``DEFAULT user`` (which is the SQL current-user keyword).

    This test fails against ``server_default=text("user")`` and passes
    after the fix to ``server_default="user"``.
    """
    from sqlalchemy.schema import CreateTable

    pg_sql = str(CreateTable(Folder.__table__).compile(dialect=postgresql.dialect()))

    # The kind column default must be a quoted literal, not bare keyword.
    # Look for the kind column definition and check its DEFAULT clause.
    import re

    # Match: kind VARCHAR(10) ... DEFAULT 'user' ... NOT NULL
    # or similar ordering. The key assertion: DEFAULT 'user' (quoted).
    kind_default_match = re.search(
        r"kind\s+VARCHAR\s*\(\s*10\s*\).*?DEFAULT\s+'user'",
        pg_sql,
        re.IGNORECASE | re.DOTALL,
    )
    assert kind_default_match is not None, (
        f"Folder.kind server default must be DEFAULT 'user' (quoted literal), "
        f"not bare DEFAULT user. Got: {pg_sql}"
    )

    # Explicitly assert no bare DEFAULT user for kind.
    bare_user_match = re.search(
        r"kind\s+VARCHAR\s*\(\s*10\s*\).*?DEFAULT\s+user\b(?!')",
        pg_sql,
        re.IGNORECASE | re.DOTALL,
    )
    assert bare_user_match is None, (
        f"Folder.kind server default must not be bare DEFAULT user. Got: {pg_sql}"
    )
