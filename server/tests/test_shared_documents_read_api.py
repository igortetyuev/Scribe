"""Stage 060 shared-document read access: detail, versions, export, list merge."""

from __future__ import annotations

from typing import Any

import pytest
from httpx import AsyncClient

from scribe import db
from scribe.services import documents as documents_service

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}

OWNER_USERNAME = "read-owner"
OWNER_TOKEN = "read-token-owner-000000000000000000000000000000"
VIEWER_USERNAME = "read-viewer"
VIEWER_TOKEN = "read-token-viewer-0000000000000000000000000000"
EDITOR_USERNAME = "read-editor"
EDITOR_TOKEN = "read-token-editor-0000000000000000000000000000"
MISSING_DOC_ID = 999_999
NOT_FOUND_BODY = {"detail": {"code": "document_not_found"}}
OWNER_FORBIDDEN_BODY = {"detail": {"code": "owner_access_required"}}
EDIT_FORBIDDEN_BODY = {"detail": {"code": "edit_access_required"}}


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


async def _create_null_owned() -> int:
    async with db.get_sessionmaker()() as session:
        doc = await documents_service.create_document(session, "Legacy doc")
        return int(doc.id)


# --- pending recipients cannot read -----------------------------------------


async def test_pending_recipient_cannot_read_content(
    owner: AsyncClient, viewer: AsyncClient
) -> None:
    doc = await _import_doc(owner, "Pending", "Hidden body\n")
    invited = await owner.post(
        f"/api/documents/{doc['id']}/shares",
        headers=JSON_HEADERS,
        json={"username": VIEWER_USERNAME, "permission": "view"},
    )
    assert invited.status_code == 200, invited.text

    detail = await viewer.get(f"/api/documents/{doc['id']}")
    assert detail.status_code == 404
    assert detail.json() == NOT_FOUND_BODY
    version = await viewer.get(f"/api/documents/{doc['id']}/versions/1")
    assert version.status_code == 404
    export = await viewer.get(f"/api/documents/{doc['id']}/export")
    assert export.status_code == 404
    listing = (await viewer.get("/api/documents")).json()
    assert doc["id"] not in [row["id"] for row in listing]


# --- accepted recipients can read -------------------------------------------


async def test_accepted_viewer_reads_detail_version_export(
    owner: AsyncClient, viewer: AsyncClient
) -> None:
    doc = await _import_doc(owner, "Viewer doc", "Readable body\n")
    share = await _invite_and_accept(owner, viewer, doc["id"], VIEWER_USERNAME, "view")

    detail = await viewer.get(f"/api/documents/{doc['id']}")
    assert detail.status_code == 200, detail.text
    data = detail.json()
    assert data["access"] == "view"
    assert data["owner_username"] == OWNER_USERNAME
    assert data["share_id"] == share["id"]
    assert data["folder_id"] == share["folder_id"]
    assert data["folder_id"] is not None

    version = await viewer.get(f"/api/documents/{doc['id']}/versions/1")
    assert version.status_code == 200
    export = await viewer.get(f"/api/documents/{doc['id']}/export")
    assert export.status_code == 200
    assert export.text == "Readable body\n"

    listing = (await viewer.get("/api/documents")).json()
    row = next(item for item in listing if item["id"] == doc["id"])
    assert row["access"] == "view"
    assert row["owner_username"] == OWNER_USERNAME
    assert row["share_id"] == share["id"]
    assert row["folder_id"] == share["folder_id"]


async def test_accepted_editor_reads_detail_version_export(
    owner: AsyncClient, editor: AsyncClient
) -> None:
    doc = await _import_doc(owner, "Editor doc", "Editor body\n")
    share = await _invite_and_accept(owner, editor, doc["id"], EDITOR_USERNAME, "edit")

    detail = await editor.get(f"/api/documents/{doc['id']}")
    assert detail.status_code == 200, detail.text
    assert detail.json()["access"] == "edit"
    assert detail.json()["share_id"] == share["id"]
    export = await editor.get(f"/api/documents/{doc['id']}/export")
    assert export.status_code == 200
    assert export.text == "Editor body\n"


async def test_owner_detail_keeps_owner_access_metadata(owner: AsyncClient) -> None:
    doc = await _import_doc(owner, "Owner doc", "Owner body\n")
    detail = await owner.get(f"/api/documents/{doc['id']}")
    assert detail.status_code == 200
    data = detail.json()
    assert data["access"] == "owner"
    assert data["owner_username"] == OWNER_USERNAME
    assert data["share_id"] is None


# --- revocation and leaving --------------------------------------------------


async def test_revoked_recipient_loses_read_access(
    owner: AsyncClient, viewer: AsyncClient
) -> None:
    doc = await _import_doc(owner, "Revoked", "Body\n")
    share = await _invite_and_accept(owner, viewer, doc["id"], VIEWER_USERNAME)
    revoked = await owner.delete(
        f"/api/documents/{doc['id']}/shares/{share['id']}", headers=JSON_HEADERS
    )
    assert revoked.status_code == 204

    detail = await viewer.get(f"/api/documents/{doc['id']}")
    assert detail.status_code == 404
    assert detail.json() == NOT_FOUND_BODY
    listing = (await viewer.get("/api/documents")).json()
    assert doc["id"] not in [row["id"] for row in listing]


async def test_left_recipient_loses_read_access(
    owner: AsyncClient, viewer: AsyncClient
) -> None:
    doc = await _import_doc(owner, "Left", "Body\n")
    share = await _invite_and_accept(owner, viewer, doc["id"], VIEWER_USERNAME)
    left = await viewer.delete(f"/api/shares/{share['id']}", headers=JSON_HEADERS)
    assert left.status_code == 204

    detail = await viewer.get(f"/api/documents/{doc['id']}")
    assert detail.status_code == 404
    assert detail.json() == NOT_FOUND_BODY


# --- foreign, missing, and NULL-owned documents ------------------------------


async def test_foreign_missing_null_documents_identical_404(
    owner: AsyncClient, viewer: AsyncClient
) -> None:
    foreign = await _import_doc(owner, "Foreign", "Body\n")
    null_doc = await _create_null_owned()

    for doc_id in (foreign["id"], MISSING_DOC_ID, null_doc):
        detail = await viewer.get(f"/api/documents/{doc_id}")
        assert detail.status_code == 404
        assert detail.json() == NOT_FOUND_BODY
        version = await viewer.get(f"/api/documents/{doc_id}/versions/1")
        assert version.status_code == 404
        export = await viewer.get(f"/api/documents/{doc_id}/export")
        assert export.status_code == 404


# --- list merge semantics ----------------------------------------------------


async def test_list_merges_owned_and_accepted_newest_first(
    owner: AsyncClient, viewer: AsyncClient
) -> None:
    owned_one = await _create_doc(owner, "Owned one")
    shared_doc = await _import_doc(owner, "Shared", "Body\n")
    owned_two = await _create_doc(owner, "Owned two")
    await _invite_and_accept(owner, viewer, shared_doc["id"], VIEWER_USERNAME)
    declined = await _create_doc(owner, "Declined")
    invited = await owner.post(
        f"/api/documents/{declined['id']}/shares",
        headers=JSON_HEADERS,
        json={"username": VIEWER_USERNAME, "permission": "view"},
    )
    assert invited.status_code == 200, invited.text
    declined_response = await viewer.post(
        f"/api/shares/{invited.json()['id']}/decline", headers=JSON_HEADERS
    )
    assert declined_response.status_code == 200, declined_response.text

    viewer_list = (await viewer.get("/api/documents")).json()
    assert [row["id"] for row in viewer_list] == [shared_doc["id"]]
    assert viewer_list[0]["access"] == "view"

    owner_list = (await owner.get("/api/documents")).json()
    assert [row["id"] for row in owner_list] == [
        declined["id"],
        owned_two["id"],
        shared_doc["id"],
        owned_one["id"],
    ]
    assert all(row["access"] == "owner" for row in owner_list)


# --- owner organization is untouched -----------------------------------------


async def test_owner_folder_id_unchanged_by_recipient_acceptance(
    owner: AsyncClient, viewer: AsyncClient
) -> None:
    doc = await _create_doc(owner, "Folder doc")
    folder = await owner.post(
        "/api/folders", headers=JSON_HEADERS, json={"name": "Target"}
    )
    assert folder.status_code == 200, folder.text
    moved = await owner.patch(
        f"/api/documents/{doc['id']}",
        headers=JSON_HEADERS,
        json={"folder_id": folder.json()["id"]},
    )
    assert moved.status_code == 200, moved.text

    share = await _invite_and_accept(owner, viewer, doc["id"], VIEWER_USERNAME)
    assert share["folder_id"] != folder.json()["id"]

    owner_detail = await owner.get(f"/api/documents/{doc['id']}")
    assert owner_detail.json()["folder_id"] == folder.json()["id"]
    viewer_detail = await viewer.get(f"/api/documents/{doc['id']}")
    assert viewer_detail.json()["folder_id"] == share["folder_id"]


# --- write behavior follows the stage-061 permission matrix -------------------


async def test_viewer_write_matrix_after_shared_write_stage(
    owner: AsyncClient, viewer: AsyncClient
) -> None:
    """Viewer writes need edit; delete stays owner-only; copy needs only view."""
    doc = await _import_doc(owner, "Write doc", "Body\n")
    await _invite_and_accept(owner, viewer, doc["id"], VIEWER_USERNAME)

    patched = await viewer.patch(
        f"/api/documents/{doc['id']}", headers=JSON_HEADERS, json={"title": "x"}
    )
    assert patched.status_code == 403
    assert patched.json() == EDIT_FORBIDDEN_BODY
    deleted = await viewer.delete(
        f"/api/documents/{doc['id']}", headers=JSON_HEADERS
    )
    assert deleted.status_code == 403
    assert deleted.json() == OWNER_FORBIDDEN_BODY
    copied = await viewer.post(
        f"/api/documents/{doc['id']}/copy", headers=JSON_HEADERS
    )
    assert copied.status_code == 200, copied.text
    assert copied.json()["folder_id"] is None


async def test_merged_list_orders_owned_and_shared_for_one_user(
    owner: AsyncClient, viewer: AsyncClient
) -> None:
    shared_doc = await _import_doc(owner, "Shared first", "Body\n")
    share = await _invite_and_accept(owner, viewer, shared_doc["id"], VIEWER_USERNAME)
    owned_doc = await _create_doc(viewer, "Owned later")

    listing = (await viewer.get("/api/documents")).json()
    assert [row["id"] for row in listing] == [owned_doc["id"], shared_doc["id"]]
    owned_row, shared_row = listing
    assert owned_row["access"] == "owner"
    assert owned_row["owner_username"] == VIEWER_USERNAME
    assert owned_row["share_id"] is None
    assert shared_row["access"] == "view"
    assert shared_row["owner_username"] == OWNER_USERNAME
    assert shared_row["share_id"] == share["id"]
    assert shared_row["folder_id"] == share["folder_id"]
