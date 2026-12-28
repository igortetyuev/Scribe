from __future__ import annotations

import json
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncEngine

from scribe import db
from scribe.models import DocumentShare, Folder, User
from scribe.services import sharing as sharing_service

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}
SHARED_ROOT_NAME = "Общие"
SYSTEM_FOLDER_BODY = {"detail": {"code": "system_folder_protected"}}
SHARED_BOUNDARY_BODY = {"detail": {"code": "shared_folder_boundary"}}
FOLDER_NOT_EMPTY_BODY = {"detail": {"code": "folder_not_empty"}}


async def _create_folder(
    client: AsyncClient, name: str, parent_id: int | None = None
) -> dict[str, Any]:
    payload: dict[str, Any] = {"name": name}
    if parent_id is not None:
        payload["parent_id"] = parent_id
    response = await client.post(
        "/api/folders", headers=JSON_HEADERS, json=payload
    )
    assert response.status_code == 200, response.text
    data: dict[str, Any] = response.json()
    return data


async def _create_document(client: AsyncClient, title: str) -> dict[str, Any]:
    response = await client.post(
        "/api/documents", headers=JSON_HEADERS, json={"title": title}
    )
    assert response.status_code == 200, response.text
    data: dict[str, Any] = response.json()
    return data


async def _shared_root_row(client: AsyncClient) -> dict[str, Any]:
    """The single «Общие» system root row from the folder listing."""
    listing = await client.get("/api/folders")
    assert listing.status_code == 200
    rows = [row for row in listing.json() if row["name"] == SHARED_ROOT_NAME]
    assert len(rows) == 1
    return rows[0]


async def _admin_user_id() -> int:
    async with db.get_sessionmaker()() as session:
        user_id = await session.scalar(select(User.id).where(User.username == "testadmin"))
        assert user_id is not None
        return int(user_id)


async def test_folder_create_list_rename_move_delete_happy_paths(
    client: AsyncClient,
) -> None:
    root = await _create_folder(client, "Projects")
    assert root["name"] == "Projects"
    assert root["parent_id"] is None
    assert root["id"] >= 1
    assert root["created_at"] is not None
    assert root["updated_at"] is not None

    child = await _create_folder(client, "Alpha", parent_id=root["id"])
    assert child["parent_id"] == root["id"]

    listing = await client.get("/api/folders")
    assert listing.status_code == 200
    rows = listing.json()
    shared = [row for row in rows if row["name"] == SHARED_ROOT_NAME]
    assert len(shared) == 1
    assert {row["id"] for row in rows} == {root["id"], child["id"], shared[0]["id"]}
    assert all(
        set(row) == {"id", "name", "kind", "parent_id", "created_at", "updated_at"}
        for row in rows
    )

    renamed = await client.patch(
        f"/api/folders/{child['id']}", headers=JSON_HEADERS, json={"name": "Beta"}
    )
    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["name"] == "Beta"
    assert renamed.json()["parent_id"] == root["id"]

    moved = await client.patch(
        f"/api/folders/{child['id']}",
        headers=JSON_HEADERS,
        json={"parent_id": None},
    )
    assert moved.status_code == 200, moved.text
    assert moved.json()["parent_id"] is None
    assert moved.json()["name"] == "Beta"

    deleted = await client.delete(
        f"/api/folders/{child['id']}", headers=JSON_HEADERS
    )
    assert deleted.status_code == 204

    listing_after = await client.get("/api/folders")
    rows_after = listing_after.json()
    shared_after = [row for row in rows_after if row["name"] == SHARED_ROOT_NAME]
    assert {row["id"] for row in rows_after} == {root["id"], shared_after[0]["id"]}


async def test_folder_duplicate_names_allowed(client: AsyncClient) -> None:
    first = await _create_folder(client, "Notes")
    second = await _create_folder(client, "Notes")
    assert first["id"] != second["id"]
    listing = await client.get("/api/folders")
    assert sum(row["name"] == "Notes" for row in listing.json()) == 2


async def test_folder_name_length_boundary(client: AsyncClient) -> None:
    exact = await _create_folder(client, "x" * 200)
    assert exact["name"] == "x" * 200

    too_long = await client.post(
        "/api/folders", headers=JSON_HEADERS, json={"name": "x" * 201}
    )
    assert too_long.status_code == 422
    assert too_long.json()["detail"]["code"] == "folder_name_too_long"

    renamed_long = await client.patch(
        f"/api/folders/{exact['id']}",
        headers=JSON_HEADERS,
        json={"name": "x" * 201},
    )
    assert renamed_long.status_code == 422
    assert renamed_long.json()["detail"]["code"] == "folder_name_too_long"


@pytest.mark.parametrize("name", ["", "   ", "\t\n "])
async def test_folder_name_empty_or_whitespace_rejected(
    client: AsyncClient, name: str
) -> None:
    response = await client.post(
        "/api/folders", headers=JSON_HEADERS, json={"name": name}
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "folder_name_required"


@pytest.mark.parametrize("name", ["bad\x00", "bad\x01", "bad\x7f", "bad\x85"])
async def test_folder_name_control_chars_rejected(client: AsyncClient, name: str) -> None:
    response = await client.post(
        "/api/folders", headers=JSON_HEADERS, json={"name": name}
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_folder_name"


async def test_folder_name_surrogate_rejected_without_write(
    client: AsyncClient,
) -> None:
    before = await client.get("/api/folders")
    assert before.status_code == 200
    surrogate = chr(0xD800)
    response = await client.post(
        "/api/folders",
        headers=JSON_HEADERS,
        content=json.dumps({"name": "Bad " + surrogate}),
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_folder_name"
    after = await client.get("/api/folders")
    assert after.json() == before.json()


async def test_folder_move_to_self_rejected_with_cycle(
    client: AsyncClient,
) -> None:
    folder = await _create_folder(client, "Self")
    moved = await client.patch(
        f"/api/folders/{folder['id']}",
        headers=JSON_HEADERS,
        json={"parent_id": folder["id"]},
    )
    assert moved.status_code == 409
    assert moved.json()["detail"]["code"] == "folder_cycle"
    listing = await client.get("/api/folders")
    row = next(item for item in listing.json() if item["id"] == folder["id"])
    assert row["parent_id"] is None


async def test_folder_move_into_descendant_rejected_with_cycle(
    client: AsyncClient,
) -> None:
    root = await _create_folder(client, "Root")
    level1 = await _create_folder(client, "L1", parent_id=root["id"])
    level2 = await _create_folder(client, "L2", parent_id=level1["id"])
    level3 = await _create_folder(client, "L3", parent_id=level2["id"])

    moved = await client.patch(
        f"/api/folders/{root['id']}",
        headers=JSON_HEADERS,
        json={"parent_id": level3["id"]},
    )
    assert moved.status_code == 409
    assert moved.json()["detail"]["code"] == "folder_cycle"

    moved_up = await client.patch(
        f"/api/folders/{level1['id']}",
        headers=JSON_HEADERS,
        json={"parent_id": level3["id"]},
    )
    assert moved_up.status_code == 409
    assert moved_up.json()["detail"]["code"] == "folder_cycle"

    listing = await client.get("/api/folders")
    rows = {item["id"]: item for item in listing.json()}
    assert rows[root["id"]]["parent_id"] is None
    assert rows[level1["id"]]["parent_id"] == root["id"]


async def test_folder_move_into_missing_folder_rejected_without_move(
    client: AsyncClient,
) -> None:
    folder = await _create_folder(client, "Orphan")
    moved = await client.patch(
        f"/api/folders/{folder['id']}",
        headers=JSON_HEADERS,
        json={"parent_id": 999999},
    )
    assert moved.status_code == 422
    assert moved.json()["detail"]["code"] == "invalid_folder"
    listing = await client.get("/api/folders")
    row = next(item for item in listing.json() if item["id"] == folder["id"])
    assert row["parent_id"] is None


async def test_folder_patch_missing_folder_is_404(client: AsyncClient) -> None:
    missing = await client.patch(
        "/api/folders/999999", headers=JSON_HEADERS, json={"name": "Ghost"}
    )
    assert missing.status_code == 404
    assert missing.json()["detail"]["code"] == "folder_not_found"


async def test_folder_patch_empty_rejected(client: AsyncClient) -> None:
    folder = await _create_folder(client, "Untouched")
    empty = await client.patch(
        f"/api/folders/{folder['id']}", headers=JSON_HEADERS, json={}
    )
    assert empty.status_code == 422
    assert empty.json()["detail"]["code"] == "empty_patch"


async def test_folder_delete_with_child_folder_rejected(
    client: AsyncClient,
) -> None:
    parent = await _create_folder(client, "Parent")
    child = await _create_folder(client, "Child", parent_id=parent["id"])
    deleted = await client.delete(
        f"/api/folders/{parent['id']}", headers=JSON_HEADERS
    )
    assert deleted.status_code == 409
    assert deleted.json()["detail"]["code"] == "folder_not_empty"
    listing = await client.get("/api/folders")
    rows = listing.json()
    shared = [row for row in rows if row["name"] == SHARED_ROOT_NAME]
    assert {row["id"] for row in rows} == {parent["id"], child["id"], shared[0]["id"]}


async def test_folder_delete_with_document_rejected(client: AsyncClient) -> None:
    folder = await _create_folder(client, "Filled")
    doc = await _create_document(client, "Doc in folder")
    moved = await client.patch(
        f"/api/documents/{doc['id']}",
        headers=JSON_HEADERS,
        json={"folder_id": folder["id"]},
    )
    assert moved.status_code == 200, moved.text

    deleted = await client.delete(
        f"/api/folders/{folder['id']}", headers=JSON_HEADERS
    )
    assert deleted.status_code == 409
    assert deleted.json()["detail"]["code"] == "folder_not_empty"
    detail = await client.get(f"/api/documents/{doc['id']}")
    assert detail.json()["folder_id"] == folder["id"]


async def test_folder_delete_empty_twice_then_404(client: AsyncClient) -> None:
    folder = await _create_folder(client, "Empty")
    first = await client.delete(
        f"/api/folders/{folder['id']}", headers=JSON_HEADERS
    )
    assert first.status_code == 204
    second = await client.delete(
        f"/api/folders/{folder['id']}", headers=JSON_HEADERS
    )
    assert second.status_code == 404
    assert second.json()["detail"]["code"] == "folder_not_found"


async def test_folder_delete_missing_is_404(client: AsyncClient) -> None:
    missing = await client.delete("/api/folders/999999", headers=JSON_HEADERS)
    assert missing.status_code == 404
    assert missing.json()["detail"]["code"] == "folder_not_found"


async def test_folder_create_with_missing_parent_rejected(
    client: AsyncClient,
) -> None:
    created = await client.post(
        "/api/folders",
        headers=JSON_HEADERS,
        json={"name": "Bad parent", "parent_id": 999999},
    )
    assert created.status_code == 422
    assert created.json()["detail"]["code"] == "invalid_folder"


# --- shared system root «Общие» -------------------------------------------------


async def test_shared_root_listed_once_and_recreated_lazily(
    client: AsyncClient,
) -> None:
    first = await _shared_root_row(client)
    assert first["parent_id"] is None
    second = await _shared_root_row(client)
    assert second["id"] == first["id"]

    # Remove the root row directly; the next folder-tree read recreates it.
    async with db.get_sessionmaker()() as session:
        folder = await session.get(Folder, first["id"])
        assert folder is not None
        assert folder.kind == "shared"
        await session.delete(folder)
        await session.commit()

    recreated = await _shared_root_row(client)
    assert recreated["parent_id"] is None
    listing = await client.get("/api/folders")
    assert sum(row["name"] == SHARED_ROOT_NAME for row in listing.json()) == 1


async def test_folder_api_exposes_kind_field(client: AsyncClient) -> None:
    ordinary = await _create_folder(client, "Ordinary")
    assert ordinary["kind"] == "user"

    shared = await _shared_root_row(client)
    assert shared["kind"] == "shared"

    # Inner folders inside the shared subtree remain ordinary user folders.
    inner = await _create_folder(client, "Inner", parent_id=shared["id"])
    assert inner["kind"] == "user"


async def test_shared_root_rename_rejected_without_mutation(
    client: AsyncClient,
) -> None:
    shared = await _shared_root_row(client)
    renamed = await client.patch(
        f"/api/folders/{shared['id']}",
        headers=JSON_HEADERS,
        json={"name": "Shared"},
    )
    assert renamed.status_code == 409
    assert renamed.json() == SYSTEM_FOLDER_BODY
    assert (await _shared_root_row(client))["name"] == SHARED_ROOT_NAME


async def test_shared_root_move_rejected_without_mutation(
    client: AsyncClient,
) -> None:
    shared = await _shared_root_row(client)
    other = await _create_folder(client, "Other root")
    moved = await client.patch(
        f"/api/folders/{shared['id']}",
        headers=JSON_HEADERS,
        json={"parent_id": other["id"]},
    )
    assert moved.status_code == 409
    assert moved.json() == SYSTEM_FOLDER_BODY
    assert (await _shared_root_row(client))["parent_id"] is None


async def test_shared_root_delete_rejected_without_mutation(
    client: AsyncClient,
) -> None:
    shared = await _shared_root_row(client)
    deleted = await client.delete(
        f"/api/folders/{shared['id']}", headers=JSON_HEADERS
    )
    assert deleted.status_code == 409
    assert deleted.json() == SYSTEM_FOLDER_BODY
    assert (await _shared_root_row(client))["id"] == shared["id"]


async def test_create_folder_inside_shared_root_succeeds(
    client: AsyncClient,
) -> None:
    shared = await _shared_root_row(client)
    inner = await _create_folder(client, "Inner", parent_id=shared["id"])
    assert inner["parent_id"] == shared["id"]


async def test_move_inner_folder_within_shared_subtree_succeeds(
    client: AsyncClient,
) -> None:
    shared = await _shared_root_row(client)
    first = await _create_folder(client, "First", parent_id=shared["id"])
    second = await _create_folder(client, "Second", parent_id=shared["id"])
    moved = await client.patch(
        f"/api/folders/{first['id']}",
        headers=JSON_HEADERS,
        json={"parent_id": second["id"]},
    )
    assert moved.status_code == 200, moved.text
    assert moved.json()["parent_id"] == second["id"]


async def test_move_inner_folder_outside_shared_subtree_rejected(
    client: AsyncClient,
) -> None:
    shared = await _shared_root_row(client)
    inner = await _create_folder(client, "Inner", parent_id=shared["id"])
    moved = await client.patch(
        f"/api/folders/{inner['id']}",
        headers=JSON_HEADERS,
        json={"parent_id": None},
    )
    assert moved.status_code == 422
    assert moved.json() == SHARED_BOUNDARY_BODY
    listing = await client.get("/api/folders")
    row = next(item for item in listing.json() if item["id"] == inner["id"])
    assert row["parent_id"] == shared["id"]


async def test_move_outside_folder_into_shared_subtree_rejected(
    client: AsyncClient,
) -> None:
    shared = await _shared_root_row(client)
    outer = await _create_folder(client, "Outer")
    moved = await client.patch(
        f"/api/folders/{outer['id']}",
        headers=JSON_HEADERS,
        json={"parent_id": shared["id"]},
    )
    assert moved.status_code == 422
    assert moved.json() == SHARED_BOUNDARY_BODY
    listing = await client.get("/api/folders")
    row = next(item for item in listing.json() if item["id"] == outer["id"])
    assert row["parent_id"] is None


async def test_delete_empty_inner_folder_succeeds(client: AsyncClient) -> None:
    shared = await _shared_root_row(client)
    inner = await _create_folder(client, "Inner", parent_id=shared["id"])
    deleted = await client.delete(
        f"/api/folders/{inner['id']}", headers=JSON_HEADERS
    )
    assert deleted.status_code == 204
    listing = await client.get("/api/folders")
    assert inner["id"] not in [row["id"] for row in listing.json()]


async def test_ensure_shared_folder_idempotent_and_conflict_safe(
    engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with db.get_sessionmaker()() as session:
        user = User(username="ensure-tester")
        session.add(user)
        await session.commit()
        user_id = int(user.id)

        first = await sharing_service.ensure_shared_folder(session, user_id)
        second = await sharing_service.ensure_shared_folder(session, user_id)
        assert int(first.id) == int(second.id)
        assert (
            await session.scalar(
                select(func.count())
                .select_from(Folder)
                .where(Folder.owner_id == user_id, Folder.kind == "shared")
            )
        ) == 1

        # Simulate a duplicate concurrent ensure: the pre-check misses the
        # existing root, the insert hits the unique conflict, and savepoint
        # recovery re-selects the winning row.
        real_select = sharing_service._select_shared_root
        state = {"blind": True}

        async def blind_select(sess, owner_id):
            if state["blind"]:
                state["blind"] = False
                return None
            return await real_select(sess, owner_id)

        monkeypatch.setattr(sharing_service, "_select_shared_root", blind_select)
        third = await sharing_service.ensure_shared_folder(session, user_id)
        assert int(third.id) == int(first.id)
        assert (
            await session.scalar(
                select(func.count())
                .select_from(Folder)
                .where(Folder.owner_id == user_id, Folder.kind == "shared")
            )
        ) == 1


async def test_delete_inner_folder_with_share_placements_not_empty(
    client: AsyncClient,
) -> None:
    shared = await _shared_root_row(client)
    inner = await _create_folder(client, "Inner", parent_id=shared["id"])
    doc = await _create_document(client, "Shared doc")
    owner_id = await _admin_user_id()
    async with db.get_sessionmaker()() as session:
        session.add(
            DocumentShare(
                document_id=doc["id"],
                recipient_user_id=owner_id,
                permission="view",
                status="pending",
                folder_id=inner["id"],
            )
        )
        await session.commit()

    deleted = await client.delete(
        f"/api/folders/{inner['id']}", headers=JSON_HEADERS
    )
    assert deleted.status_code == 409
    assert deleted.json() == FOLDER_NOT_EMPTY_BODY
    listing = await client.get("/api/folders")
    assert inner["id"] in [row["id"] for row in listing.json()]