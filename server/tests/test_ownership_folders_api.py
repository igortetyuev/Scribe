"""Stage 047 folder REST ownership enforcement and document move validation."""

from __future__ import annotations

from typing import Any

import pytest
from conftest import seeded_user_id
from httpx import AsyncClient
from sqlalchemy import func, select

from scribe import db
from scribe.models import Document, Folder
from scribe.services import folders as folders_service

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}
FOLDER_NOT_FOUND_BODY = {"detail": {"code": "folder_not_found"}}
INVALID_FOLDER_BODY = {"detail": {"code": "invalid_folder"}}
FOLDER_NOT_EMPTY_BODY = {"detail": {"code": "folder_not_empty"}}
FOLDER_CYCLE_BODY = {"detail": {"code": "folder_cycle"}}

USER_A_USERNAME = "folder-owner-a"
USER_A_TOKEN = "folder-token-a-0000000000000000000000000000000"
USER_B_USERNAME = "folder-owner-b"
USER_B_TOKEN = "folder-token-b-0000000000000000000000000000000"
MISSING_FOLDER_ID = 999_999
_FOLDER_MUTABLE_FIELDS = ("name", "parent_id", "owner_id", "updated_at")
_DOC_MUTABLE_FIELDS = ("title", "folder_id", "owner_id", "updated_at")


@pytest.fixture
async def user_a(client_factory: Any) -> AsyncClient:
    return await client_factory(username=USER_A_USERNAME, token=USER_A_TOKEN)


@pytest.fixture
async def user_b(client_factory: Any) -> AsyncClient:
    return await client_factory(username=USER_B_USERNAME, token=USER_B_TOKEN)


async def _user_id(username: str) -> int:
    user_id = await seeded_user_id(db.get_sessionmaker(), username)
    assert user_id is not None
    return user_id


async def _create_folder_via_rest(
    client: AsyncClient, name: str, parent_id: int | None = None
) -> dict[str, Any]:
    payload: dict[str, Any] = {"name": name}
    if parent_id is not None:
        payload["parent_id"] = parent_id
    response = await client.post(
        "/api/folders", headers=JSON_HEADERS, json=payload
    )
    assert response.status_code == 200, response.text
    return response.json()


async def _create_null_owned_folder() -> int:
    """Legacy-style folder created through the service without an owner."""
    async with db.get_sessionmaker()() as session:
        folder = await folders_service.create_folder(session, name="Legacy folder")
        return int(folder.id)


async def _create_doc_via_rest(client: AsyncClient, title: str) -> dict[str, Any]:
    response = await client.post(
        "/api/documents", headers=JSON_HEADERS, json={"title": title}
    )
    assert response.status_code == 200, response.text
    return response.json()


async def _folder_snapshot(folder_id: int) -> dict[str, Any] | None:
    async with db.get_sessionmaker()() as session:
        folder = await session.get(Folder, folder_id)
        if folder is None:
            return None
        return {name: getattr(folder, name) for name in _FOLDER_MUTABLE_FIELDS}


async def _doc_snapshot(doc_id: int) -> dict[str, Any] | None:
    async with db.get_sessionmaker()() as session:
        doc = await session.get(Document, doc_id)
        if doc is None:
            return None
        return {name: getattr(doc, name) for name in _DOC_MUTABLE_FIELDS}


async def _counts() -> dict[str, int]:
    async with db.get_sessionmaker()() as session:
        return {
            "folders": int(
                await session.scalar(select(func.count()).select_from(Folder)) or 0
            ),
            "documents": int(
                await session.scalar(select(func.count()).select_from(Document)) or 0
            ),
        }


async def _folder_owner_id(folder_id: int) -> int | None:
    async with db.get_sessionmaker()() as session:
        return await session.scalar(
            select(Folder.owner_id).where(Folder.id == folder_id)
        )


async def _set_folder_parent(folder_id: int, parent_id: int | None) -> None:
    async with db.get_sessionmaker()() as session:
        folder = await session.get(Folder, folder_id)
        assert folder is not None
        folder.parent_id = parent_id
        await session.commit()


# ---------------------------------------------------------------------------
# 1. List isolation
# ---------------------------------------------------------------------------


async def test_folder_list_isolation_two_users_and_null_rows(
    user_a: AsyncClient, user_b: AsyncClient
) -> None:
    folder_a = await _create_folder_via_rest(user_a, "A folder")
    folder_b = await _create_folder_via_rest(user_b, "B folder")
    null_folder = await _create_null_owned_folder()

    list_a = (await user_a.get("/api/folders")).json()
    list_b = (await user_b.get("/api/folders")).json()

    shared_a = [row for row in list_a if row["name"] == "Общие"]
    shared_b = [row for row in list_b if row["name"] == "Общие"]
    assert len(shared_a) == 1 and len(shared_b) == 1
    assert [row["id"] for row in list_a] == [folder_a["id"], shared_a[0]["id"]]
    assert [row["id"] for row in list_b] == [folder_b["id"], shared_b[0]["id"]]
    assert null_folder not in [row["id"] for row in list_a + list_b]
    assert all("owner_id" not in row for row in list_a + list_b)


# ---------------------------------------------------------------------------
# 2. Creation assigns owner; same-owner parent works
# ---------------------------------------------------------------------------


async def test_folder_create_assigns_owner_and_same_owner_parent_ok(
    user_a: AsyncClient,
) -> None:
    owner = await _user_id(USER_A_USERNAME)

    root = await _create_folder_via_rest(user_a, "Root")
    assert "owner_id" not in root
    assert await _folder_owner_id(root["id"]) == owner

    child = await _create_folder_via_rest(user_a, "Child", parent_id=root["id"])
    assert child["parent_id"] == root["id"]
    assert "owner_id" not in child
    assert await _folder_owner_id(child["id"]) == owner


# ---------------------------------------------------------------------------
# 3. Foreign/missing/NULL patch+delete: identical 404, no admin bypass
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("folder_state", ["foreign", "missing", "null"])
@pytest.mark.parametrize("endpoint_name", ["patch", "delete"])
async def test_foreign_folder_patch_delete_identical_404(
    user_a: AsyncClient,
    user_b: AsyncClient,
    folder_state: str,
    endpoint_name: str,
) -> None:
    if folder_state == "foreign":
        folder_id = (await _create_folder_via_rest(user_b, "Foreign"))["id"]
    elif folder_state == "null":
        folder_id = await _create_null_owned_folder()
    else:
        folder_id = MISSING_FOLDER_ID

    before_counts = await _counts()
    before_snapshot = await _folder_snapshot(folder_id)

    if endpoint_name == "patch":
        response = await user_a.patch(
            f"/api/folders/{folder_id}",
            headers=JSON_HEADERS,
            json={"name": "hijacked"},
        )
    else:
        response = await user_a.delete(f"/api/folders/{folder_id}", headers=JSON_HEADERS)

    assert response.status_code == 404
    assert response.json() == FOLDER_NOT_FOUND_BODY
    assert await _counts() == before_counts
    assert await _folder_snapshot(folder_id) == before_snapshot


async def test_null_owned_folder_invisible_to_configured_admin(
    client: AsyncClient,
) -> None:
    null_folder = await _create_null_owned_folder()

    patch = await client.patch(
        f"/api/folders/{null_folder}",
        headers=JSON_HEADERS,
        json={"name": "admin-rename"},
    )
    assert patch.status_code == 404
    assert patch.json() == FOLDER_NOT_FOUND_BODY

    delete = await client.delete(f"/api/folders/{null_folder}", headers=JSON_HEADERS)
    assert delete.status_code == 404
    assert delete.json() == FOLDER_NOT_FOUND_BODY

    listing = (await client.get("/api/folders")).json()
    assert null_folder not in [row["id"] for row in listing]
    assert await _folder_snapshot(null_folder) is not None


# ---------------------------------------------------------------------------
# 4. Create with foreign/missing/NULL parent: identical 422, no folder created
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("parent_state", ["foreign", "missing", "null"])
async def test_create_with_invalid_parent_identical_422(
    user_a: AsyncClient,
    user_b: AsyncClient,
    parent_state: str,
) -> None:
    if parent_state == "foreign":
        parent_id = (await _create_folder_via_rest(user_b, "Foreign parent"))["id"]
    elif parent_state == "null":
        parent_id = await _create_null_owned_folder()
    else:
        parent_id = MISSING_FOLDER_ID

    before_counts = await _counts()

    response = await user_a.post(
        "/api/folders",
        headers=JSON_HEADERS,
        json={"name": "Bad child", "parent_id": parent_id},
    )

    assert response.status_code == 422
    assert response.json() == INVALID_FOLDER_BODY
    assert await _counts() == before_counts


# ---------------------------------------------------------------------------
# 5. Moving an owned folder under foreign/missing/NULL parent: identical 422,
#    name and parent_id unchanged (including a patch with a valid new name)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("parent_state", ["foreign", "missing", "null"])
@pytest.mark.parametrize("with_new_name", [False, True])
async def test_move_folder_under_invalid_parent_identical_422_no_mutation(
    user_a: AsyncClient,
    user_b: AsyncClient,
    parent_state: str,
    with_new_name: bool,
) -> None:
    folder = await _create_folder_via_rest(user_a, "Original")
    if parent_state == "foreign":
        parent_id = (await _create_folder_via_rest(user_b, "Foreign parent"))["id"]
    elif parent_state == "null":
        parent_id = await _create_null_owned_folder()
    else:
        parent_id = MISSING_FOLDER_ID

    before_snapshot = await _folder_snapshot(folder["id"])
    payload: dict[str, Any] = {"parent_id": parent_id}
    if with_new_name:
        payload["name"] = "Renamed too"

    response = await user_a.patch(
        f"/api/folders/{folder['id']}", headers=JSON_HEADERS, json=payload
    )

    assert response.status_code == 422
    assert response.json() == INVALID_FOLDER_BODY
    after_snapshot = await _folder_snapshot(folder["id"])
    assert after_snapshot is not None
    assert after_snapshot["name"] == before_snapshot["name"]
    assert after_snapshot["parent_id"] == before_snapshot["parent_id"]
    assert after_snapshot["owner_id"] == before_snapshot["owner_id"]


# ---------------------------------------------------------------------------
# 6. Same-user nested moves and cycle rejection; cross-user parents excluded
# ---------------------------------------------------------------------------


async def test_same_user_nested_moves_and_cycle_rejection(
    user_a: AsyncClient,
) -> None:
    root = await _create_folder_via_rest(user_a, "Root")
    level1 = await _create_folder_via_rest(user_a, "L1", parent_id=root["id"])
    level2 = await _create_folder_via_rest(user_a, "L2", parent_id=level1["id"])

    # Moving an ancestor under its own descendant is a cycle.
    cycle = await user_a.patch(
        f"/api/folders/{root['id']}",
        headers=JSON_HEADERS,
        json={"parent_id": level2["id"]},
    )
    assert cycle.status_code == 409
    assert cycle.json() == FOLDER_CYCLE_BODY

    # Moving a folder under itself is a cycle.
    self_cycle = await user_a.patch(
        f"/api/folders/{level1['id']}",
        headers=JSON_HEADERS,
        json={"parent_id": level1["id"]},
    )
    assert self_cycle.status_code == 409
    assert self_cycle.json() == FOLDER_CYCLE_BODY

    # A valid same-user move still works.
    moved = await user_a.patch(
        f"/api/folders/{level2['id']}",
        headers=JSON_HEADERS,
        json={"parent_id": root["id"]},
    )
    assert moved.status_code == 200, moved.text
    assert moved.json()["parent_id"] == root["id"]


async def test_cross_user_parent_not_used_for_cycle_traversal(
    user_a: AsyncClient, user_b: AsyncClient
) -> None:
    # Legacy cross-user link: A's folder parented under B's folder.
    folder_a = await _create_folder_via_rest(user_a, "A legacy")
    folder_b = await _create_folder_via_rest(user_b, "B parent")
    await _set_folder_parent(folder_a["id"], folder_b["id"])

    # Moving A's folder under the foreign parent is invalid_folder (422),
    # never a cycle error from traversing B's tree.
    response = await user_a.patch(
        f"/api/folders/{folder_a['id']}",
        headers=JSON_HEADERS,
        json={"parent_id": folder_b["id"]},
    )
    assert response.status_code == 422
    assert response.json() == INVALID_FOLDER_BODY

    # Detaching to root works and does not traverse into B's tree.
    detached = await user_a.patch(
        f"/api/folders/{folder_a['id']}",
        headers=JSON_HEADERS,
        json={"parent_id": None},
    )
    assert detached.status_code == 200, detached.text
    assert detached.json()["parent_id"] is None


# ---------------------------------------------------------------------------
# 7/8. Document move target validation and atomicity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target_state", ["foreign", "missing", "null"])
async def test_document_move_into_invalid_folder_422_no_mutation(
    user_a: AsyncClient,
    user_b: AsyncClient,
    target_state: str,
) -> None:
    doc = await _create_doc_via_rest(user_a, "Doc")
    if target_state == "foreign":
        folder_id = (await _create_folder_via_rest(user_b, "Foreign folder"))["id"]
    elif target_state == "null":
        folder_id = await _create_null_owned_folder()
    else:
        folder_id = MISSING_FOLDER_ID

    before_snapshot = await _doc_snapshot(doc["id"])

    response = await user_a.patch(
        f"/api/documents/{doc['id']}",
        headers=JSON_HEADERS,
        json={"folder_id": folder_id},
    )

    assert response.status_code == 422
    assert response.json() == INVALID_FOLDER_BODY
    after_snapshot = await _doc_snapshot(doc["id"])
    assert after_snapshot == before_snapshot
    assert after_snapshot is not None
    assert after_snapshot["folder_id"] is None


async def test_document_patch_valid_title_plus_foreign_folder_atomic(
    user_a: AsyncClient, user_b: AsyncClient
) -> None:
    doc = await _create_doc_via_rest(user_a, "Original title")
    foreign_folder = await _create_folder_via_rest(user_b, "Foreign folder")

    before_snapshot = await _doc_snapshot(doc["id"])

    response = await user_a.patch(
        f"/api/documents/{doc['id']}",
        headers=JSON_HEADERS,
        json={"title": "New title", "folder_id": foreign_folder["id"]},
    )

    assert response.status_code == 422
    assert response.json() == INVALID_FOLDER_BODY
    after_snapshot = await _doc_snapshot(doc["id"])
    assert after_snapshot == before_snapshot
    assert after_snapshot is not None
    assert after_snapshot["title"] == "Original title"
    assert after_snapshot["folder_id"] is None


async def test_document_move_into_same_owner_folder_still_works(
    user_a: AsyncClient,
) -> None:
    doc = await _create_doc_via_rest(user_a, "Doc")
    folder = await _create_folder_via_rest(user_a, "Target")

    moved = await user_a.patch(
        f"/api/documents/{doc['id']}",
        headers=JSON_HEADERS,
        json={"folder_id": folder["id"]},
    )
    assert moved.status_code == 200, moved.text
    assert moved.json()["folder_id"] == folder["id"]


# ---------------------------------------------------------------------------
# 9. Empty-only deletion semantics preserved
# ---------------------------------------------------------------------------


async def test_owned_folder_with_children_returns_not_empty(
    user_a: AsyncClient,
) -> None:
    parent = await _create_folder_via_rest(user_a, "Parent")
    child = await _create_folder_via_rest(user_a, "Child", parent_id=parent["id"])
    doc = await _create_doc_via_rest(user_a, "Doc in folder")
    moved = await user_a.patch(
        f"/api/documents/{doc['id']}",
        headers=JSON_HEADERS,
        json={"folder_id": parent["id"]},
    )
    assert moved.status_code == 200, moved.text

    response = await user_a.delete(f"/api/folders/{parent['id']}", headers=JSON_HEADERS)
    assert response.status_code == 409
    assert response.json() == FOLDER_NOT_EMPTY_BODY
    assert await _folder_snapshot(parent["id"]) is not None
    assert await _folder_snapshot(child["id"]) is not None


async def test_foreign_delete_of_non_empty_folder_is_404_not_409(
    user_a: AsyncClient, user_b: AsyncClient
) -> None:
    parent = await _create_folder_via_rest(user_b, "B parent")
    await _create_folder_via_rest(user_b, "B child", parent_id=parent["id"])
    before_snapshot = await _folder_snapshot(parent["id"])

    response = await user_a.delete(f"/api/folders/{parent['id']}", headers=JSON_HEADERS)

    assert response.status_code == 404
    assert response.json() == FOLDER_NOT_FOUND_BODY
    assert await _folder_snapshot(parent["id"]) == before_snapshot


async def test_owned_empty_folder_delete_still_works(user_a: AsyncClient) -> None:
    folder = await _create_folder_via_rest(user_a, "Empty")
    response = await user_a.delete(f"/api/folders/{folder['id']}", headers=JSON_HEADERS)
    assert response.status_code == 204
    assert await _folder_snapshot(folder["id"]) is None


# ---------------------------------------------------------------------------
# 10. Foreign mutations create no rows and leak no owner ids
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 11. Shared system root ownership and cross-user protection
# ---------------------------------------------------------------------------


async def test_shared_root_owned_by_creator_and_isolated(
    user_a: AsyncClient, user_b: AsyncClient
) -> None:
    owner_a = await _user_id(USER_A_USERNAME)
    owner_b = await _user_id(USER_B_USERNAME)

    list_a = (await user_a.get("/api/folders")).json()
    list_b = (await user_b.get("/api/folders")).json()
    shared_a = next(row for row in list_a if row["name"] == "Общие")
    shared_b = next(row for row in list_b if row["name"] == "Общие")

    assert shared_a["id"] != shared_b["id"]
    assert shared_a["parent_id"] is None
    assert shared_b["parent_id"] is None
    async with db.get_sessionmaker()() as session:
        assert await session.scalar(
            select(Folder.owner_id).where(Folder.id == shared_a["id"])
        ) == owner_a
        assert await session.scalar(
            select(Folder.owner_id).where(Folder.id == shared_b["id"])
        ) == owner_b


@pytest.mark.parametrize("endpoint_name", ["patch", "delete"])
async def test_foreign_shared_root_rejected_identical_404(
    user_a: AsyncClient, user_b: AsyncClient, endpoint_name: str
) -> None:
    list_b = (await user_b.get("/api/folders")).json()
    shared_b = next(row for row in list_b if row["name"] == "Общие")

    if endpoint_name == "patch":
        response = await user_a.patch(
            f"/api/folders/{shared_b['id']}",
            headers=JSON_HEADERS,
            json={"name": "hijacked"},
        )
    else:
        response = await user_a.delete(
            f"/api/folders/{shared_b['id']}", headers=JSON_HEADERS
        )

    assert response.status_code == 404
    assert response.json() == FOLDER_NOT_FOUND_BODY
    list_b_after = (await user_b.get("/api/folders")).json()
    assert shared_b["id"] in [row["id"] for row in list_b_after]


async def test_foreign_mutations_create_no_rows_and_leak_no_owner_ids(
    user_a: AsyncClient, user_b: AsyncClient
) -> None:
    foreign_folder = await _create_folder_via_rest(user_b, "Foreign")
    before_counts = await _counts()

    responses = [
        await user_a.patch(
            f"/api/folders/{foreign_folder['id']}",
            headers=JSON_HEADERS,
            json={"name": "hijacked"},
        ),
        await user_a.delete(f"/api/folders/{foreign_folder['id']}", headers=JSON_HEADERS),
        await user_a.post(
            "/api/folders",
            headers=JSON_HEADERS,
            json={"name": "Under foreign", "parent_id": foreign_folder["id"]},
        ),
        await user_a.patch(
            f"/api/folders/{foreign_folder['id']}",
            headers=JSON_HEADERS,
            json={"parent_id": foreign_folder["id"]},
        ),
    ]

    assert [r.status_code for r in responses] == [404, 404, 422, 404]
    assert all(r.json() in (FOLDER_NOT_FOUND_BODY, INVALID_FOLDER_BODY) for r in responses)
    assert await _counts() == before_counts
    assert await _folder_owner_id(foreign_folder["id"]) == await _user_id(
        USER_B_USERNAME
    )
    listing = (await user_a.get("/api/folders")).json()
    assert foreign_folder["id"] not in [row["id"] for row in listing]
    assert all("owner_id" not in row for row in listing)