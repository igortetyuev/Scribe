"""Stage 061 shared-document write, copy, move, and placement enforcement."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import func, select, update

from scribe import db
from scribe.models import (
    Document,
    DocumentShare,
    Edit,
    SemanticIndexState,
    User,
    Utterance,
    Version,
)
from scribe.services import documents as documents_service
from scribe.services import worker as worker_service

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}
OWNER_USERNAME = "write-owner"
OWNER_TOKEN = "write-token-owner-000000000000000000000000000000"
VIEWER_USERNAME = "write-viewer"
VIEWER_TOKEN = "write-token-viewer-0000000000000000000000000000"
EDITOR_USERNAME = "write-editor"
EDITOR_TOKEN = "write-token-editor-0000000000000000000000000000"
MISSING_DOC_ID = 999_999
NOT_FOUND_BODY = {"detail": {"code": "document_not_found"}}
EDIT_FORBIDDEN_BODY = {"detail": {"code": "edit_access_required"}}
OWNER_FORBIDDEN_BODY = {"detail": {"code": "owner_access_required"}}
BOUNDARY_BODY = {"detail": {"code": "shared_folder_boundary"}}
INVALID_FOLDER_BODY = {"detail": {"code": "invalid_folder"}}
MIXED_PATCH_BODY = {"detail": {"code": "mixed_shared_patch_unsupported"}}
_DOC_MUTABLE_FIELDS = (
    "title",
    "folder_id",
    "head_version_id",
    "next_seq",
    "next_version_seq",
    "owner_id",
    "updated_at",
)


@pytest.fixture(autouse=True)
def clear_leases() -> Any:
    documents_service.edit_leases.clear()
    yield
    documents_service.edit_leases.clear()


@pytest.fixture
async def owner(client_factory: Any) -> AsyncClient:
    return await client_factory(username=OWNER_USERNAME, token=OWNER_TOKEN)


@pytest.fixture
async def viewer(client_factory: Any) -> AsyncClient:
    return await client_factory(username=VIEWER_USERNAME, token=VIEWER_TOKEN)


@pytest.fixture
async def editor(client_factory: Any) -> AsyncClient:
    return await client_factory(username=EDITOR_USERNAME, token=EDITOR_TOKEN)


async def _create_doc(client: AsyncClient, title: str) -> dict[str, Any]:
    response = await client.post(
        "/api/documents", headers=JSON_HEADERS, json={"title": title}
    )
    assert response.status_code == 200, response.text
    return response.json()


async def _import_doc(client: AsyncClient, title: str, content: str) -> dict[str, Any]:
    response = await client.post(
        "/api/documents/import",
        headers=JSON_HEADERS,
        json={"filename": f"{title}.md", "content": content},
    )
    assert response.status_code == 200, response.text
    return response.json()


async def _invite_and_accept(
    owner: AsyncClient,
    recipient: AsyncClient,
    doc_id: int,
    username: str,
    permission: str = "view",
) -> dict[str, Any]:
    invited = await owner.post(
        f"/api/documents/{doc_id}/shares",
        headers=JSON_HEADERS,
        json={"username": username, "permission": permission},
    )
    assert invited.status_code == 200, invited.text
    share = invited.json()
    accepted = await recipient.post(
        f"/api/shares/{share['id']}/accept", headers=JSON_HEADERS
    )
    assert accepted.status_code == 200, accepted.text
    return accepted.json()


async def _shared_root_id(client: AsyncClient) -> int:
    listing = await client.get("/api/folders")
    assert listing.status_code == 200
    rows = [row for row in listing.json() if row["kind"] == "shared"]
    assert len(rows) == 1
    return int(rows[0]["id"])


async def _create_folder(
    client: AsyncClient, name: str, parent_id: int | None = None
) -> dict[str, Any]:
    payload: dict[str, Any] = {"name": name}
    if parent_id is not None:
        payload["parent_id"] = parent_id
    response = await client.post("/api/folders", headers=JSON_HEADERS, json=payload)
    assert response.status_code == 200, response.text
    return response.json()


async def _user_id(username: str) -> int:
    async with db.get_sessionmaker()() as session:
        user_id = await session.scalar(select(User.id).where(User.username == username))
        assert user_id is not None
        return int(user_id)


async def _doc_snapshot(doc_id: int) -> dict[str, Any] | None:
    async with db.get_sessionmaker()() as session:
        doc = await session.get(Document, doc_id)
        if doc is None:
            return None
        return {name: getattr(doc, name) for name in _DOC_MUTABLE_FIELDS}


async def _counts() -> dict[str, int]:
    async with db.get_sessionmaker()() as session:
        return {
            "documents": int(
                await session.scalar(select(func.count()).select_from(Document)) or 0
            ),
            "versions": int(
                await session.scalar(select(func.count()).select_from(Version)) or 0
            ),
            "utterances": int(
                await session.scalar(
                    select(func.count()).select_from(Utterance)
                )
                or 0
            ),
            "edits": int(
                await session.scalar(select(func.count()).select_from(Edit)) or 0
            ),
            "semantic": int(
                await session.scalar(
                    select(func.count()).select_from(SemanticIndexState)
                )
                or 0
            ),
            "shares": int(
                await session.scalar(
                    select(func.count()).select_from(DocumentShare)
                )
                or 0
            ),
        }


async def _share_folder_id(share_id: int) -> int | None:
    async with db.get_sessionmaker()() as session:
        return await session.scalar(
            select(DocumentShare.folder_id).where(DocumentShare.id == share_id)
        )


def _write_endpoints() -> list[tuple[str, Callable[[AsyncClient, int], Awaitable[Any]]]]:
    return [
        (
            "patch_title",
            lambda c, d: c.patch(
                f"/api/documents/{d}", headers=JSON_HEADERS, json={"title": "renamed"}
            ),
        ),
        (
            "patch_placement",
            lambda c, d: c.patch(
                f"/api/documents/{d}", headers=JSON_HEADERS, json={"folder_id": 1}
            ),
        ),
        (
            "delete",
            lambda c, d: c.delete(f"/api/documents/{d}", headers=JSON_HEADERS),
        ),
        (
            "manual_op",
            lambda c, d: c.post(
                f"/api/documents/{d}/manual-op",
                headers=JSON_HEADERS,
                json={
                    "op": "replace",
                    "id": "blk-1",
                    "md": "x",
                    "base_version_id": 1,
                },
            ),
        ),
        (
            "content",
            lambda c, d: c.put(
                f"/api/documents/{d}/content",
                headers=JSON_HEADERS,
                json={"markdown": "# x", "base_version_id": 1},
            ),
        ),
        (
            "restore",
            lambda c, d: c.post(
                f"/api/documents/{d}/restore/1",
                headers=JSON_HEADERS,
                json={"base_version_id": 1},
            ),
        ),
        ("copy", lambda c, d: c.post(f"/api/documents/{d}/copy", headers=JSON_HEADERS)),
        (
            "lease_create",
            lambda c, d: c.post(f"/api/documents/{d}/edit-lease", headers=JSON_HEADERS),
        ),
        (
            "lease_delete",
            lambda c, d: c.delete(
                f"/api/documents/{d}/edit-lease", headers=JSON_HEADERS
            ),
        ),
        (
            "proofread",
            lambda c, d: c.post(f"/api/documents/{d}/proofread", headers=JSON_HEADERS),
        ),
        (
            "reprocess",
            lambda c, d: c.post(f"/api/documents/{d}/reprocess", headers=JSON_HEADERS),
        ),
        (
            "utterance_create",
            lambda c, d: c.post(
                f"/api/documents/{d}/utterances",
                headers=JSON_HEADERS,
                json={"text": "hello"},
            ),
        ),
        (
            "utterance_delete",
            lambda c, d: c.delete(
                f"/api/documents/{d}/utterances/1", headers=JSON_HEADERS
            ),
        ),
        (
            "utterance_retry",
            lambda c, d: c.post(
                f"/api/documents/{d}/utterances/1/retry", headers=JSON_HEADERS
            ),
        ),
    ]


WRITE_ENDPOINT_NAMES = [name for name, _ in _write_endpoints()]


# --- viewer forbidden for every write family, with no side effects ------------


@pytest.mark.parametrize(
    "endpoint_name",
    [
        "patch_title",
        "manual_op",
        "content",
        "restore",
        "proofread",
        "reprocess",
        "utterance_create",
        "utterance_delete",
        "utterance_retry",
        "lease_create",
        "lease_delete",
    ],
)
async def test_viewer_write_operations_forbidden_without_side_effects(
    owner: AsyncClient,
    viewer: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    endpoint_name: str,
) -> None:
    wakes: list[int] = []
    monkeypatch.setattr(
        worker_service,
        "wake_document",
        lambda doc_id, **kwargs: wakes.append(doc_id),
    )
    doc = await _import_doc(owner, "Viewer blocked", "Alpha\n\nBeta\n")
    await _invite_and_accept(owner, viewer, doc["id"], VIEWER_USERNAME)

    endpoint = dict(_write_endpoints())[endpoint_name]
    before_counts = await _counts()
    before_doc = await _doc_snapshot(doc["id"])

    response = await endpoint(viewer, doc["id"])

    assert response.status_code == 403, response.text
    assert response.json() == EDIT_FORBIDDEN_BODY
    assert wakes == []
    assert await _counts() == before_counts
    assert await _doc_snapshot(doc["id"]) == before_doc
    assert not documents_service.is_edit_lease_active(doc["id"])


# --- owner-only actions for recipients ----------------------------------------


async def test_viewer_delete_document_owner_required_no_effect(
    owner: AsyncClient, viewer: AsyncClient
) -> None:
    doc = await _import_doc(owner, "Keep", "Body\n")
    await _invite_and_accept(owner, viewer, doc["id"], VIEWER_USERNAME)
    before = await _doc_snapshot(doc["id"])

    deleted = await viewer.delete(
        f"/api/documents/{doc['id']}", headers=JSON_HEADERS
    )

    assert deleted.status_code == 403
    assert deleted.json() == OWNER_FORBIDDEN_BODY
    assert await _doc_snapshot(doc["id"]) == before


async def test_editor_delete_document_owner_required_no_effect(
    owner: AsyncClient, editor: AsyncClient
) -> None:
    doc = await _import_doc(owner, "Keep too", "Body\n")
    await _invite_and_accept(owner, editor, doc["id"], EDITOR_USERNAME, "edit")
    before = await _doc_snapshot(doc["id"])

    deleted = await editor.delete(
        f"/api/documents/{doc['id']}", headers=JSON_HEADERS
    )

    assert deleted.status_code == 403
    assert deleted.json() == OWNER_FORBIDDEN_BODY
    assert await _doc_snapshot(doc["id"]) == before


async def test_recipients_cannot_manage_shares(
    owner: AsyncClient, viewer: AsyncClient, editor: AsyncClient
) -> None:
    doc = await _import_doc(owner, "Shares", "Body\n")
    await _invite_and_accept(owner, viewer, doc["id"], VIEWER_USERNAME)
    await _invite_and_accept(owner, editor, doc["id"], EDITOR_USERNAME, "edit")
    shares = (
        await owner.get(f"/api/documents/{doc['id']}/shares")
    ).json()
    share_id = shares[0]["id"]

    for client in (viewer, editor):
        invited = await client.post(
            f"/api/documents/{doc['id']}/shares",
            headers=JSON_HEADERS,
            json={"username": OWNER_USERNAME, "permission": "view"},
        )
        assert invited.status_code == 403
        assert invited.json() == OWNER_FORBIDDEN_BODY
        updated = await client.patch(
            f"/api/documents/{doc['id']}/shares/{share_id}",
            headers=JSON_HEADERS,
            json={"permission": "edit"},
        )
        assert updated.status_code == 403
        assert updated.json() == OWNER_FORBIDDEN_BODY
        revoked = await client.delete(
            f"/api/documents/{doc['id']}/shares/{share_id}", headers=JSON_HEADERS
        )
        assert revoked.status_code == 403
        assert revoked.json() == OWNER_FORBIDDEN_BODY


# --- editor success for the same operation families ---------------------------


async def test_editor_title_patch_succeeds_with_metadata(
    owner: AsyncClient, editor: AsyncClient
) -> None:
    doc = await _import_doc(owner, "Editor rename", "Body\n")
    share = await _invite_and_accept(owner, editor, doc["id"], EDITOR_USERNAME, "edit")

    patched = await editor.patch(
        f"/api/documents/{doc['id']}", headers=JSON_HEADERS, json={"title": "Renamed"}
    )

    assert patched.status_code == 200, patched.text
    data = patched.json()
    assert data["title"] == "Renamed"
    assert data["access"] == "edit"
    assert data["owner_username"] == OWNER_USERNAME
    assert data["share_id"] == share["id"]
    assert data["folder_id"] == share["folder_id"]
    owner_detail = await owner.get(f"/api/documents/{doc['id']}")
    assert owner_detail.json()["title"] == "Renamed"
    assert owner_detail.json()["folder_id"] == doc["folder_id"]


async def test_viewer_title_patch_denied_without_mutation(
    owner: AsyncClient, viewer: AsyncClient
) -> None:
    doc = await _import_doc(owner, "No rename", "Body\n")
    await _invite_and_accept(owner, viewer, doc["id"], VIEWER_USERNAME)

    patched = await viewer.patch(
        f"/api/documents/{doc['id']}", headers=JSON_HEADERS, json={"title": "Nope"}
    )

    assert patched.status_code == 403
    assert patched.json() == EDIT_FORBIDDEN_BODY
    detail = await owner.get(f"/api/documents/{doc['id']}")
    assert detail.json()["title"] == "No rename"


async def test_committed_edit_to_view_downgrade_blocks_title_patch(
    owner: AsyncClient, editor: AsyncClient
) -> None:
    doc = await _import_doc(owner, "Downgrade", "Body\n")
    await _invite_and_accept(owner, editor, doc["id"], EDITOR_USERNAME, "edit")
    shares = (
        await owner.get(f"/api/documents/{doc['id']}/shares")
    ).json()
    share_id = shares[0]["id"]

    downgraded = await owner.patch(
        f"/api/documents/{doc['id']}/shares/{share_id}",
        headers=JSON_HEADERS,
        json={"permission": "view"},
    )
    assert downgraded.status_code == 200, downgraded.text

    patched = await editor.patch(
        f"/api/documents/{doc['id']}", headers=JSON_HEADERS, json={"title": "Nope"}
    )

    assert patched.status_code == 403
    assert patched.json() == EDIT_FORBIDDEN_BODY
    detail = await owner.get(f"/api/documents/{doc['id']}")
    assert detail.json()["title"] == "Downgrade"


async def test_committed_revoke_hides_document_from_recipient_writes(
    owner: AsyncClient, editor: AsyncClient
) -> None:
    doc = await _import_doc(owner, "Revoked", "Body\n")
    await _invite_and_accept(owner, editor, doc["id"], EDITOR_USERNAME, "edit")
    shares = (
        await owner.get(f"/api/documents/{doc['id']}/shares")
    ).json()
    share_id = shares[0]["id"]

    revoked = await owner.delete(
        f"/api/documents/{doc['id']}/shares/{share_id}", headers=JSON_HEADERS
    )
    assert revoked.status_code == 204, revoked.text

    patched = await editor.patch(
        f"/api/documents/{doc['id']}", headers=JSON_HEADERS, json={"title": "Nope"}
    )
    assert patched.status_code == 404
    assert patched.json() == NOT_FOUND_BODY

    content = await editor.put(
        f"/api/documents/{doc['id']}/content",
        headers=JSON_HEADERS,
        json={"markdown": "# x", "base_version_id": 1},
    )
    assert content.status_code == 404
    assert content.json() == NOT_FOUND_BODY


def _assert_edit_meta(data: dict[str, Any], share: dict[str, Any]) -> None:
    """Recipient detail-write responses carry share metadata, not owner rows."""
    assert data["access"] == "edit"
    assert data["owner_username"] == OWNER_USERNAME
    assert data["share_id"] == share["id"]
    # The caller-visible placement is the share placement, never the owner's
    # private documents.folder_id (None here).
    assert data["folder_id"] == share["folder_id"]
    assert data["folder_id"] is not None


async def test_editor_manual_op_and_content_succeed(
    owner: AsyncClient, editor: AsyncClient
) -> None:
    doc = await _import_doc(owner, "Editor edits", "Alpha\n\nBeta\n")
    share = await _invite_and_accept(owner, editor, doc["id"], EDITOR_USERNAME, "edit")
    detail = await editor.get(f"/api/documents/{doc['id']}")
    head = detail.json()["head_version"]
    block_id = head["content"]["blocks"][0]["id"]

    manual = await editor.post(
        f"/api/documents/{doc['id']}/manual-op",
        headers=JSON_HEADERS,
        json={
            "op": "replace",
            "id": block_id,
            "md": "Alpha edited",
            "base_version_id": head["id"],
        },
    )
    assert manual.status_code == 200, manual.text
    assert manual.json()["head_version"]["content"]["blocks"][0]["md"] == (
        "Alpha edited"
    )
    _assert_edit_meta(manual.json(), share)

    new_head = manual.json()["head_version_id"]
    content = await editor.put(
        f"/api/documents/{doc['id']}/content",
        headers=JSON_HEADERS,
        json={"markdown": "Alpha edited\n\nBeta\n\nGamma\n", "base_version_id": new_head},
    )
    assert content.status_code == 200, content.text
    assert len(content.json()["head_version"]["content"]["blocks"]) == 3
    _assert_edit_meta(content.json(), share)

    # Stale base version keeps the existing CAS conflict semantics.
    stale = await editor.put(
        f"/api/documents/{doc['id']}/content",
        headers=JSON_HEADERS,
        json={"markdown": "x\n", "base_version_id": head["id"]},
    )
    assert stale.status_code == 409
    assert stale.json() == {"detail": {"code": "head_moved"}}


async def test_editor_restore_succeeds(owner: AsyncClient, editor: AsyncClient) -> None:
    doc = await _import_doc(owner, "Editor restore", "Alpha\n")
    share = await _invite_and_accept(owner, editor, doc["id"], EDITOR_USERNAME, "edit")
    detail = await editor.get(f"/api/documents/{doc['id']}")
    head = detail.json()["head_version"]
    edited = await editor.put(
        f"/api/documents/{doc['id']}/content",
        headers=JSON_HEADERS,
        json={"markdown": "Alpha changed\n", "base_version_id": head["id"]},
    )
    assert edited.status_code == 200, edited.text

    restored = await editor.post(
        f"/api/documents/{doc['id']}/restore/{head['id']}",
        headers=JSON_HEADERS,
        json={"base_version_id": edited.json()["head_version_id"]},
    )
    assert restored.status_code == 200, restored.text
    assert restored.json()["head_version"]["content"] == head["content"]
    _assert_edit_meta(restored.json(), share)


async def test_editor_proofread_and_reprocess_succeed(
    owner: AsyncClient, editor: AsyncClient
) -> None:
    doc = await _import_doc(owner, "Editor worker", "Alpha\n")
    share = await _invite_and_accept(owner, editor, doc["id"], EDITOR_USERNAME, "edit")

    proofread = await editor.post(
        f"/api/documents/{doc['id']}/proofread", headers=JSON_HEADERS
    )
    assert proofread.status_code == 200, proofread.text
    assert proofread.json()["utterances"][-1]["kind"] == "proofread"
    _assert_edit_meta(proofread.json(), share)

    # Reprocess needs a replayable applied utterance and no in-flight work;
    # settle the proofread row and add an applied no-op manual utterance
    # (same markdown keeps the manual trigger from staying pending).
    async with db.get_sessionmaker()() as session:
        await session.execute(
            update(Utterance)
            .where(
                Utterance.document_id == doc["id"],
                Utterance.kind == "proofread",
            )
            .values(status="failed")
        )
        await session.commit()
    detail = await editor.get(f"/api/documents/{doc['id']}")
    head = detail.json()["head_version"]
    block_id = head["content"]["blocks"][0]["id"]
    manual = await editor.post(
        f"/api/documents/{doc['id']}/manual-op",
        headers=JSON_HEADERS,
        json={
            "op": "replace",
            "id": block_id,
            "md": "Alpha",
            "base_version_id": head["id"],
        },
    )
    assert manual.status_code == 200, manual.text
    reprocess = await editor.post(
        f"/api/documents/{doc['id']}/reprocess", headers=JSON_HEADERS
    )
    assert reprocess.status_code == 200, reprocess.text
    assert reprocess.json()["utterances"][-1]["kind"] == "reprocess"
    _assert_edit_meta(reprocess.json(), share)


async def test_editor_utterance_create_delete_retry_succeed(
    owner: AsyncClient, editor: AsyncClient
) -> None:
    doc = await _import_doc(owner, "Editor utterances", "Alpha\n")
    share = await _invite_and_accept(owner, editor, doc["id"], EDITOR_USERNAME, "edit")

    created = await editor.post(
        f"/api/documents/{doc['id']}/utterances",
        headers=JSON_HEADERS,
        json={"text": "hello"},
    )
    assert created.status_code == 200, created.text
    _assert_edit_meta(created.json(), share)
    utterance_id = created.json()["utterances"][-1]["id"]

    # Retry requires a failed utterance.
    async with db.get_sessionmaker()() as session:
        await session.execute(
            update(Utterance)
            .where(Utterance.id == utterance_id)
            .values(status="failed")
        )
        await session.commit()
    retried = await editor.post(
        f"/api/documents/{doc['id']}/utterances/{utterance_id}/retry",
        headers=JSON_HEADERS,
    )
    assert retried.status_code == 200, retried.text
    _assert_edit_meta(retried.json(), share)

    # Delete requires the newest terminal utterance.
    async with db.get_sessionmaker()() as session:
        await session.execute(
            update(Utterance)
            .where(Utterance.id == utterance_id)
            .values(status="failed")
        )
        await session.commit()
    deleted = await editor.delete(
        f"/api/documents/{doc['id']}/utterances/{utterance_id}",
        headers=JSON_HEADERS,
    )
    assert deleted.status_code == 200, deleted.text
    _assert_edit_meta(deleted.json(), share)
    assert utterance_id not in [
        row["id"] for row in deleted.json()["utterances"]
    ]


async def test_owner_detail_write_responses_carry_owner_metadata(
    owner: AsyncClient,
) -> None:
    folder = await _create_folder(owner, "Owner target")
    doc = await _import_doc(owner, "Owner writes", "Alpha\n")
    moved = await owner.patch(
        f"/api/documents/{doc['id']}",
        headers=JSON_HEADERS,
        json={"folder_id": folder["id"]},
    )
    assert moved.status_code == 200, moved.text
    assert moved.json()["access"] == "owner"
    assert moved.json()["owner_username"] == OWNER_USERNAME
    assert moved.json()["share_id"] is None
    assert moved.json()["folder_id"] == folder["id"]

    detail = await owner.get(f"/api/documents/{doc['id']}")
    head = detail.json()["head_version"]
    block_id = head["content"]["blocks"][0]["id"]
    manual = await owner.post(
        f"/api/documents/{doc['id']}/manual-op",
        headers=JSON_HEADERS,
        json={
            "op": "replace",
            "id": block_id,
            "md": "Alpha owner",
            "base_version_id": head["id"],
        },
    )
    assert manual.status_code == 200, manual.text
    data = manual.json()
    assert data["access"] == "owner"
    assert data["owner_username"] == OWNER_USERNAME
    assert data["share_id"] is None
    assert data["folder_id"] == folder["id"]


async def test_null_share_placement_never_exposes_owner_private_folder(
    owner: AsyncClient, editor: AsyncClient
) -> None:
    """Regression: an explicit NULL placement must not fall back to the
    owner's private ``documents.folder_id`` (stage-060 carry-forward)."""
    folder = await _create_folder(owner, "Owner private")
    doc = await _import_doc(owner, "Null placement", "Body\n")
    moved = await owner.patch(
        f"/api/documents/{doc['id']}",
        headers=JSON_HEADERS,
        json={"folder_id": folder["id"]},
    )
    assert moved.status_code == 200, moved.text
    share = await _invite_and_accept(owner, editor, doc["id"], EDITOR_USERNAME, "edit")

    # Simulate legacy/anomalous data: the accepted placement is NULL.
    async with db.get_sessionmaker()() as session:
        await session.execute(
            update(DocumentShare)
            .where(DocumentShare.id == share["id"])
            .values(folder_id=None)
        )
        await session.commit()

    detail = await editor.get(f"/api/documents/{doc['id']}")
    assert detail.status_code == 200, detail.text
    data = detail.json()
    assert data["folder_id"] is None
    assert data["access"] == "edit"
    assert data["owner_username"] == OWNER_USERNAME
    assert data["share_id"] == share["id"]

    patched = await editor.patch(
        f"/api/documents/{doc['id']}", headers=JSON_HEADERS, json={"title": "Renamed"}
    )
    assert patched.status_code == 200, patched.text
    assert patched.json()["folder_id"] is None
    assert patched.json()["access"] == "edit"
    assert patched.json()["share_id"] == share["id"]

    listing = (await editor.get("/api/documents")).json()
    row = next(item for item in listing if item["id"] == doc["id"])
    assert row["folder_id"] is None

    # The owner still sees the real private folder id.
    owner_detail = await owner.get(f"/api/documents/{doc['id']}")
    assert owner_detail.json()["folder_id"] == folder["id"]


async def test_editor_lease_acquire_refresh_release_succeed(
    owner: AsyncClient, editor: AsyncClient
) -> None:
    doc = await _import_doc(owner, "Editor lease", "Body\n")
    await _invite_and_accept(owner, editor, doc["id"], EDITOR_USERNAME, "edit")

    acquired = await editor.post(
        f"/api/documents/{doc['id']}/edit-lease", headers=JSON_HEADERS
    )
    assert acquired.status_code == 200, acquired.text
    token = acquired.json()["lease_token"]
    assert documents_service.is_edit_lease_active(doc["id"])

    refreshed = await editor.post(
        f"/api/documents/{doc['id']}/edit-lease",
        headers={
            **JSON_HEADERS,
            documents_service.EDIT_LEASE_TOKEN_HEADER: token,
        },
    )
    assert refreshed.status_code == 200, refreshed.text

    released = await editor.delete(
        f"/api/documents/{doc['id']}/edit-lease",
        headers={
            **JSON_HEADERS,
            documents_service.EDIT_LEASE_TOKEN_HEADER: token,
        },
    )
    assert released.status_code == 204
    assert not documents_service.is_edit_lease_active(doc["id"])


async def test_viewer_lease_endpoints_forbidden_before_lease_effect(
    owner: AsyncClient, viewer: AsyncClient
) -> None:
    doc = await _import_doc(owner, "Viewer lease", "Body\n")
    await _invite_and_accept(owner, viewer, doc["id"], VIEWER_USERNAME)

    acquired = await viewer.post(
        f"/api/documents/{doc['id']}/edit-lease", headers=JSON_HEADERS
    )
    assert acquired.status_code == 403
    assert acquired.json() == EDIT_FORBIDDEN_BODY
    released = await viewer.delete(
        f"/api/documents/{doc['id']}/edit-lease", headers=JSON_HEADERS
    )
    assert released.status_code == 403
    assert not documents_service.is_edit_lease_active(doc["id"])


# --- recipient placement moves -------------------------------------------------


async def test_recipient_placement_to_shared_root_and_descendant(
    owner: AsyncClient, viewer: AsyncClient, editor: AsyncClient
) -> None:
    doc = await _import_doc(owner, "Placement", "Body\n")
    viewer_share = await _invite_and_accept(owner, viewer, doc["id"], VIEWER_USERNAME)
    editor_share = await _invite_and_accept(owner, editor, doc["id"], EDITOR_USERNAME, "edit")

    for client, share in ((viewer, viewer_share), (editor, editor_share)):
        root_id = await _shared_root_id(client)
        moved = await client.patch(
            f"/api/documents/{doc['id']}",
            headers=JSON_HEADERS,
            json={"folder_id": root_id},
        )
        assert moved.status_code == 200, moved.text
        data = moved.json()
        assert data["folder_id"] == root_id
        assert data["share_id"] == share["id"]
        assert data["access"] in ("view", "edit")
        assert data["owner_username"] == OWNER_USERNAME
        assert await _share_folder_id(share["id"]) == root_id

        inner = await _create_folder(client, "Inner", parent_id=root_id)
        moved_inner = await client.patch(
            f"/api/documents/{doc['id']}",
            headers=JSON_HEADERS,
            json={"folder_id": inner["id"]},
        )
        assert moved_inner.status_code == 200, moved_inner.text
        assert moved_inner.json()["folder_id"] == inner["id"]
        assert await _share_folder_id(share["id"]) == inner["id"]

    # The owner's document placement is never touched by recipient moves.
    owner_detail = await owner.get(f"/api/documents/{doc['id']}")
    assert owner_detail.json()["folder_id"] == doc["folder_id"]
    assert owner_detail.json()["folder_id"] is None


@pytest.mark.parametrize(
    "target",
    ["null", "private_root", "owner_folder", "owner_shared_subtree"],
)
async def test_recipient_placement_invalid_targets_rejected_without_mutation(
    owner: AsyncClient, viewer: AsyncClient, target: str
) -> None:
    doc = await _import_doc(owner, "Bad placement", "Body\n")
    share = await _invite_and_accept(owner, viewer, doc["id"], VIEWER_USERNAME)
    root_id = await _shared_root_id(viewer)
    if target == "null":
        folder_id: int | None = None
    elif target == "private_root":
        folder_id = (await _create_folder(viewer, "Private"))["id"]
    elif target == "owner_folder":
        folder_id = (await _create_folder(owner, "Owner private"))["id"]
    else:
        owner_root = await _shared_root_id(owner)
        folder_id = (await _create_folder(owner, "Owner inner", parent_id=owner_root))[
            "id"
        ]

    patched = await viewer.patch(
        f"/api/documents/{doc['id']}",
        headers=JSON_HEADERS,
        json={"folder_id": folder_id},
    )

    assert patched.status_code == 422, patched.text
    assert patched.json() == INVALID_FOLDER_BODY
    assert await _share_folder_id(share["id"]) == root_id
    owner_detail = await owner.get(f"/api/documents/{doc['id']}")
    assert owner_detail.json()["folder_id"] is None


async def test_recipient_mixed_patch_rejected_atomically(
    owner: AsyncClient, editor: AsyncClient
) -> None:
    doc = await _import_doc(owner, "Mixed", "Body\n")
    share = await _invite_and_accept(owner, editor, doc["id"], EDITOR_USERNAME, "edit")
    root_id = await _shared_root_id(editor)

    patched = await editor.patch(
        f"/api/documents/{doc['id']}",
        headers=JSON_HEADERS,
        json={"title": "Should not apply", "folder_id": root_id},
    )

    assert patched.status_code == 422, patched.text
    assert patched.json() == MIXED_PATCH_BODY
    detail = await owner.get(f"/api/documents/{doc['id']}")
    assert detail.json()["title"] == "Mixed"
    assert await _share_folder_id(share["id"]) == share["folder_id"]


async def test_recipient_empty_patch_rejected(
    owner: AsyncClient, viewer: AsyncClient
) -> None:
    doc = await _import_doc(owner, "Empty patch", "Body\n")
    await _invite_and_accept(owner, viewer, doc["id"], VIEWER_USERNAME)
    patched = await viewer.patch(
        f"/api/documents/{doc['id']}", headers=JSON_HEADERS, json={}
    )
    assert patched.status_code == 422
    assert patched.json() == {"detail": {"code": "empty_patch"}}


# --- owner move rules ----------------------------------------------------------


async def test_owner_private_document_move_into_shared_subtree_rejected(
    owner: AsyncClient,
) -> None:
    doc = await _create_doc(owner, "Private doc")
    root_id = await _shared_root_id(owner)
    inner = await _create_folder(owner, "Inner", parent_id=root_id)

    for target in (root_id, inner["id"]):
        moved = await owner.patch(
            f"/api/documents/{doc['id']}",
            headers=JSON_HEADERS,
            json={"folder_id": target},
        )
        assert moved.status_code == 422, moved.text
        assert moved.json() == BOUNDARY_BODY
        detail = await owner.get(f"/api/documents/{doc['id']}")
        assert detail.json()["folder_id"] is None

    # Mixed owner patch is rejected atomically: the title must not apply.
    mixed = await owner.patch(
        f"/api/documents/{doc['id']}",
        headers=JSON_HEADERS,
        json={"title": "Nope", "folder_id": root_id},
    )
    assert mixed.status_code == 422
    assert mixed.json() == BOUNDARY_BODY
    detail = await owner.get(f"/api/documents/{doc['id']}")
    assert detail.json()["title"] == "Private doc"
    assert detail.json()["folder_id"] is None


async def test_owner_normal_private_moves_still_work(owner: AsyncClient) -> None:
    doc = await _create_doc(owner, "Mover")
    first = await _create_folder(owner, "First")
    second = await _create_folder(owner, "Second")

    moved = await owner.patch(
        f"/api/documents/{doc['id']}",
        headers=JSON_HEADERS,
        json={"folder_id": first["id"]},
    )
    assert moved.status_code == 200, moved.text
    assert moved.json()["folder_id"] == first["id"]

    moved_again = await owner.patch(
        f"/api/documents/{doc['id']}",
        headers=JSON_HEADERS,
        json={"folder_id": second["id"]},
    )
    assert moved_again.status_code == 200, moved_again.text

    cleared = await owner.patch(
        f"/api/documents/{doc['id']}",
        headers=JSON_HEADERS,
        json={"folder_id": None},
    )
    assert cleared.status_code == 200, cleared.text
    assert cleared.json()["folder_id"] is None


async def test_owner_legacy_shared_document_move_out_allowed(
    owner: AsyncClient,
) -> None:
    doc = await _create_doc(owner, "Legacy shared")
    root_id = await _shared_root_id(owner)
    async with db.get_sessionmaker()() as session:
        await session.execute(
            update(Document)
            .where(Document.id == doc["id"])
            .values(folder_id=root_id)
        )
        await session.commit()

    moved = await owner.patch(
        f"/api/documents/{doc['id']}",
        headers=JSON_HEADERS,
        json={"folder_id": None},
    )
    assert moved.status_code == 200, moved.text
    assert moved.json()["folder_id"] is None


# --- copy behavior --------------------------------------------------------------


async def test_recipient_copy_shared_document_is_private_root_independent(
    owner: AsyncClient, viewer: AsyncClient, editor: AsyncClient
) -> None:
    doc = await _import_doc(owner, "Copy source", "Alpha\n\nBeta\n")
    await _invite_and_accept(owner, viewer, doc["id"], VIEWER_USERNAME)
    await _invite_and_accept(owner, editor, doc["id"], EDITOR_USERNAME, "edit")
    viewer_id = await _user_id(VIEWER_USERNAME)
    editor_id = await _user_id(EDITOR_USERNAME)
    copy_ids: dict[str, int] = {}

    for client, actor_id, username in (
        (viewer, viewer_id, VIEWER_USERNAME),
        (editor, editor_id, EDITOR_USERNAME),
    ):
        copied = await client.post(
            f"/api/documents/{doc['id']}/copy", headers=JSON_HEADERS
        )
        assert copied.status_code == 200, copied.text
        copy_data = copied.json()
        copy_ids[username] = int(copy_data["id"])
        assert copy_data["folder_id"] is None
        assert copy_data["access"] == "owner"
        assert copy_data["owner_username"] == username
        assert copy_data["share_id"] is None
        async with db.get_sessionmaker()() as session:
            copy_owner = await session.scalar(
                select(Document.owner_id).where(Document.id == copy_data["id"])
            )
            assert copy_owner == actor_id
            share_rows = await session.scalar(
                select(func.count())
                .select_from(DocumentShare)
                .where(DocumentShare.document_id == copy_data["id"])
            )
            assert share_rows == 0

    # Independence: mutating the source never changes the copies.
    head = (await owner.get(f"/api/documents/{doc['id']}")).json()["head_version"]
    edited = await owner.put(
        f"/api/documents/{doc['id']}/content",
        headers=JSON_HEADERS,
        json={
            "markdown": "Alpha changed\n\nBeta\n\nGamma\n",
            "base_version_id": head["id"],
        },
    )
    assert edited.status_code == 200, edited.text
    for username, copy_id in copy_ids.items():
        client = viewer if username == VIEWER_USERNAME else editor
        copy_detail = await client.get(f"/api/documents/{copy_id}")
        assert copy_detail.status_code == 200, copy_detail.text
        assert copy_detail.json()["head_version"]["content"] == head["content"]


async def test_owner_copy_still_inherits_source_folder(owner: AsyncClient) -> None:
    folder = await _create_folder(owner, "Target")
    doc = await _create_doc(owner, "Foldered")
    moved = await owner.patch(
        f"/api/documents/{doc['id']}",
        headers=JSON_HEADERS,
        json={"folder_id": folder["id"]},
    )
    assert moved.status_code == 200, moved.text

    copied = await owner.post(f"/api/documents/{doc['id']}/copy", headers=JSON_HEADERS)
    assert copied.status_code == 200, copied.text
    assert copied.json()["folder_id"] == folder["id"]


# --- deletion with active shares ------------------------------------------------


async def test_delete_document_with_active_shares_removes_share_rows(
    owner: AsyncClient, viewer: AsyncClient
) -> None:
    doc = await _import_doc(owner, "Doomed shared", "Body\n")
    await _invite_and_accept(owner, viewer, doc["id"], VIEWER_USERNAME)

    deleted = await owner.delete(
        f"/api/documents/{doc['id']}", headers=JSON_HEADERS
    )
    assert deleted.status_code == 204

    async with db.get_sessionmaker()() as session:
        assert (
            await session.scalar(
                select(func.count())
                .select_from(DocumentShare)
                .where(DocumentShare.document_id == doc["id"])
            )
        ) == 0
        assert await session.get(Document, doc["id"]) is None
    detail = await viewer.get(f"/api/documents/{doc['id']}")
    assert detail.status_code == 404


# --- foreign/missing/NULL-owned documents stay indistinguishable 404 -----------


@pytest.mark.parametrize("doc_state", ["foreign", "missing", "null"])
@pytest.mark.parametrize("endpoint_name", WRITE_ENDPOINT_NAMES)
async def test_write_endpoints_foreign_missing_null_identical_404(
    owner: AsyncClient,
    viewer: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    doc_state: str,
    endpoint_name: str,
) -> None:
    wakes: list[int] = []
    monkeypatch.setattr(
        worker_service,
        "wake_document",
        lambda doc_id, **kwargs: wakes.append(doc_id),
    )
    if doc_state == "foreign":
        doc_id = (await _import_doc(owner, "Foreign", "Body\n"))["id"]
    elif doc_state == "null":
        async with db.get_sessionmaker()() as session:
            null_doc = await documents_service.create_document(session, "Legacy")
            doc_id = int(null_doc.id)
    else:
        doc_id = MISSING_DOC_ID

    endpoint = dict(_write_endpoints())[endpoint_name]
    before_counts = await _counts()
    before_doc = await _doc_snapshot(doc_id)

    response = await endpoint(viewer, doc_id)

    assert response.status_code == 404, response.text
    assert response.json() == NOT_FOUND_BODY
    assert wakes == []
    assert await _counts() == before_counts
    assert await _doc_snapshot(doc_id) == before_doc
    assert not documents_service.is_edit_lease_active(doc_id)