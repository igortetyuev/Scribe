from __future__ import annotations

import json
from typing import Any

import pytest
from httpx import AsyncClient

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}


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
    assert {row["id"] for row in rows} == {root["id"], child["id"]}
    assert all(
        set(row) == {"id", "name", "parent_id", "created_at", "updated_at"}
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
    assert [row["id"] for row in listing_after.json()] == [root["id"]]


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
    assert {row["id"] for row in listing.json()} == {parent["id"], child["id"]}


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