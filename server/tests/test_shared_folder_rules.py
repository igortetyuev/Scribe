"""Stage 061 shared-subtree move rules: document moves and folder kind/ancestry."""

from __future__ import annotations

from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import update

from scribe import db
from scribe.models import Document, Folder
from scribe.services import folders as folders_service

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}
OWNER_USERNAME = "rules-owner"
OWNER_TOKEN = "rules-token-owner-000000000000000000000000000000"
BOUNDARY_BODY = {"detail": {"code": "shared_folder_boundary"}}


@pytest.fixture
async def owner(client_factory: Any) -> AsyncClient:
    return await client_factory(username=OWNER_USERNAME, token=OWNER_TOKEN)


async def _create_doc(client: AsyncClient, title: str) -> dict[str, Any]:
    response = await client.post(
        "/api/documents", headers=JSON_HEADERS, json={"title": title}
    )
    assert response.status_code == 200, response.text
    return response.json()


async def _create_folder(
    client: AsyncClient, name: str, parent_id: int | None = None
) -> dict[str, Any]:
    payload: dict[str, Any] = {"name": name}
    if parent_id is not None:
        payload["parent_id"] = parent_id
    response = await client.post("/api/folders", headers=JSON_HEADERS, json=payload)
    assert response.status_code == 200, response.text
    return response.json()


async def _shared_root_id(client: AsyncClient) -> int:
    listing = await client.get("/api/folders")
    assert listing.status_code == 200
    rows = [row for row in listing.json() if row["kind"] == "shared"]
    assert len(rows) == 1
    return int(rows[0]["id"])


async def _move_doc(
    client: AsyncClient, doc_id: int, folder_id: int | None
) -> Any:
    return await client.patch(
        f"/api/documents/{doc_id}",
        headers=JSON_HEADERS,
        json={"folder_id": folder_id},
    )


# --- helper unit behavior -------------------------------------------------------


async def test_folder_in_shared_subtree_helper_uses_kind_and_ancestry(
    owner: AsyncClient,
) -> None:
    root_id = await _shared_root_id(owner)
    inner = await _create_folder(owner, "Inner", parent_id=root_id)
    deep = await _create_folder(owner, "Deep", parent_id=inner["id"])
    private = await _create_folder(owner, "Private")

    async with db.get_sessionmaker()() as session:
        assert await folders_service.folder_in_shared_subtree(session, None) is False
        assert await folders_service.folder_in_shared_subtree(session, 999_999) is False
        assert await folders_service.folder_in_shared_subtree(session, root_id) is True
        assert await folders_service.folder_in_shared_subtree(session, inner["id"]) is True
        assert await folders_service.folder_in_shared_subtree(session, deep["id"]) is True
        assert await folders_service.folder_in_shared_subtree(session, private["id"]) is False


# --- document move rules --------------------------------------------------------


async def test_private_document_cannot_enter_shared_root_or_descendants(
    owner: AsyncClient,
) -> None:
    doc = await _create_doc(owner, "Boundary doc")
    root_id = await _shared_root_id(owner)
    inner = await _create_folder(owner, "Inner", parent_id=root_id)
    deep = await _create_folder(owner, "Deep", parent_id=inner["id"])

    for target in (root_id, inner["id"], deep["id"]):
        moved = await _move_doc(owner, doc["id"], target)
        assert moved.status_code == 422, moved.text
        assert moved.json() == BOUNDARY_BODY
        detail = await owner.get(f"/api/documents/{doc['id']}")
        assert detail.json()["folder_id"] is None


async def test_private_document_moves_within_private_tree_still_work(
    owner: AsyncClient,
) -> None:
    doc = await _create_doc(owner, "Private mover")
    first = await _create_folder(owner, "First")
    second = await _create_folder(owner, "Second", parent_id=first["id"])

    moved = await _move_doc(owner, doc["id"], first["id"])
    assert moved.status_code == 200, moved.text
    moved_again = await _move_doc(owner, doc["id"], second["id"])
    assert moved_again.status_code == 200, moved_again.text
    cleared = await _move_doc(owner, doc["id"], None)
    assert cleared.status_code == 200, cleared.text
    assert cleared.json()["folder_id"] is None


async def test_legacy_shared_document_may_leave_shared_subtree(
    owner: AsyncClient,
) -> None:
    doc = await _create_doc(owner, "Legacy inside")
    root_id = await _shared_root_id(owner)
    async with db.get_sessionmaker()() as session:
        await session.execute(
            update(Document)
            .where(Document.id == doc["id"])
            .values(folder_id=root_id)
        )
        await session.commit()

    moved = await _move_doc(owner, doc["id"], None)
    assert moved.status_code == 200, moved.text
    assert moved.json()["folder_id"] is None


async def test_shared_subtree_rules_use_kind_not_localized_name(
    owner: AsyncClient,
) -> None:
    """A private folder named «Общие» is not the shared subtree."""
    doc = await _create_doc(owner, "Name trap")
    fake_root = await _create_folder(owner, "Общие")
    moved = await _move_doc(owner, doc["id"], fake_root["id"])
    assert moved.status_code == 200, moved.text
    assert moved.json()["folder_id"] == fake_root["id"]

    # The real shared root still rejects folder moves into the fake private
    # folder and private folders still cannot enter the real subtree.
    real_root = await _shared_root_id(owner)
    folder_move = await owner.patch(
        f"/api/folders/{fake_root['id']}",
        headers=JSON_HEADERS,
        json={"parent_id": real_root},
    )
    assert folder_move.status_code == 422
    assert folder_move.json() == BOUNDARY_BODY


# --- folder move/create rules keep kind/ancestry semantics ----------------------


async def test_folder_outside_into_shared_rejected_inner_outside_rejected(
    owner: AsyncClient,
) -> None:
    root_id = await _shared_root_id(owner)
    inner = await _create_folder(owner, "Inner", parent_id=root_id)
    outer = await _create_folder(owner, "Outer")

    into_shared = await owner.patch(
        f"/api/folders/{outer['id']}",
        headers=JSON_HEADERS,
        json={"parent_id": root_id},
    )
    assert into_shared.status_code == 422
    assert into_shared.json() == BOUNDARY_BODY

    out_of_shared = await owner.patch(
        f"/api/folders/{inner['id']}",
        headers=JSON_HEADERS,
        json={"parent_id": None},
    )
    assert out_of_shared.status_code == 422
    assert out_of_shared.json() == BOUNDARY_BODY

    listing = await owner.get("/api/folders")
    rows = {row["id"]: row for row in listing.json()}
    assert rows[outer["id"]]["parent_id"] is None
    assert rows[inner["id"]]["parent_id"] == root_id


async def test_folder_create_inside_shared_subtree_allowed(
    owner: AsyncClient,
) -> None:
    root_id = await _shared_root_id(owner)
    inner = await _create_folder(owner, "Inner", parent_id=root_id)
    deep = await _create_folder(owner, "Deep", parent_id=inner["id"])
    assert deep["parent_id"] == inner["id"]


async def test_shared_root_folder_itself_protected(
    owner: AsyncClient,
) -> None:
    root_id = await _shared_root_id(owner)
    renamed = await owner.patch(
        f"/api/folders/{root_id}", headers=JSON_HEADERS, json={"name": "Shared"}
    )
    assert renamed.status_code == 409
    assert renamed.json() == {"detail": {"code": "system_folder_protected"}}
    async with db.get_sessionmaker()() as session:
        folder = await session.get(Folder, root_id)
        assert folder is not None
        assert folder.name == "Общие"
        assert folder.kind == "shared"