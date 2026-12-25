from __future__ import annotations

from typing import Any

import pytest
from httpx import AsyncClient

from scribe import db
from scribe.services import documents as documents_service

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}
COPY_SUFFIX = " (копия)"


@pytest.fixture(autouse=True)
def clear_leases() -> Any:
    documents_service.edit_leases.clear()
    yield
    documents_service.edit_leases.clear()


async def _create_document(
    client: AsyncClient, title: str | None = "Test document"
) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if title is not None:
        payload["title"] = title
    response = await client.post("/api/documents", headers=JSON_HEADERS, json=payload)
    assert response.status_code == 200, response.text
    data: dict[str, Any] = response.json()
    return data


async def _import_document(
    client: AsyncClient, filename: str, content: str
) -> dict[str, Any]:
    response = await client.post(
        "/api/documents/import",
        headers=JSON_HEADERS,
        json={"filename": filename, "content": content},
    )
    assert response.status_code == 200, response.text
    data: dict[str, Any] = response.json()
    return data


async def _create_folder(client: AsyncClient, name: str) -> dict[str, Any]:
    response = await client.post(
        "/api/folders", headers=JSON_HEADERS, json={"name": name}
    )
    assert response.status_code == 200, response.text
    data: dict[str, Any] = response.json()
    return data


async def _copy(client: AsyncClient, doc_id: int) -> dict[str, Any]:
    response = await client.post(
        f"/api/documents/{doc_id}/copy", headers=JSON_HEADERS
    )
    assert response.status_code == 200, response.text
    data: dict[str, Any] = response.json()
    return data


async def _detail(client: AsyncClient, doc_id: int) -> dict[str, Any]:
    response = await client.get(f"/api/documents/{doc_id}")
    assert response.status_code == 200, response.text
    data: dict[str, Any] = response.json()
    return data


async def test_copy_normal_document(client: AsyncClient) -> None:
    source = await _import_document(client, "notes.md", "Alpha\n\nBeta\n")
    copy_data = await _copy(client, source["id"])

    assert copy_data["id"] != source["id"]
    assert copy_data["title"] == "notes (копия)"
    assert copy_data["folder_id"] is None
    assert copy_data["head_version_id"] is not None
    assert copy_data["head_version_id"] != source["head_version_id"]

    copy_detail = await _detail(client, copy_data["id"])
    assert copy_detail["head_version"]["seq"] == 0
    assert copy_detail["head_version"]["parent_id"] is None
    assert copy_detail["head_version"]["utterance_id"] is None
    assert copy_detail["head_version"]["content"] == (
        source["head_version"]["content"]
    )
    # No utterance or version history beyond the initial copied head version.
    assert copy_detail["versions"] == [copy_detail["head_version"]]
    assert copy_detail["utterances"] == []

    source_detail = await _detail(client, source["id"])
    assert len(source_detail["versions"]) == 1
    assert len(source_detail["utterances"]) == 1


async def test_copy_untitled_document_stays_untitled(client: AsyncClient) -> None:
    source = await _create_document(client, None)
    copy_data = await _copy(client, source["id"])
    assert copy_data["title"] is None
    copy_detail = await _detail(client, copy_data["id"])
    assert copy_detail["head_version"]["content"] == {"schema": 1, "blocks": []}


async def test_copy_title_truncation_keeps_suffix_within_limit(
    client: AsyncClient,
) -> None:
    long_title = "x" * 200
    source = await _create_document(client, long_title)
    copy_data = await _copy(client, source["id"])
    title = copy_data["title"]
    assert title is not None
    assert len(title) == 200
    assert title.endswith(COPY_SUFFIX)
    assert title == "x" * (200 - len(COPY_SUFFIX)) + COPY_SUFFIX

    # Copy of copy: another suffix, still bounded by the title limit.
    copy_of_copy = await _copy(client, copy_data["id"])
    nested_title = copy_of_copy["title"]
    assert nested_title is not None
    assert len(nested_title) == 200
    assert nested_title.endswith(COPY_SUFFIX)
    assert nested_title == title[: 200 - len(COPY_SUFFIX)] + COPY_SUFFIX

    # Short titles accumulate another suffix without truncation.
    short = await _create_document(client, "abc")
    first = await _copy(client, short["id"])
    assert first["title"] == "abc (копия)"
    second = await _copy(client, first["id"])
    assert second["title"] == "abc (копия) (копия)"
    assert len(second["title"]) <= 200


async def test_copy_cyrillic_and_mixed_unicode_title(client: AsyncClient) -> None:
    source = await _create_document(client, "Заголовок 😀 🧪")
    copy_data = await _copy(client, source["id"])
    assert copy_data["title"] == "Заголовок 😀 🧪 (копия)"


async def test_copy_inherits_source_folder(client: AsyncClient) -> None:
    folder = await _create_folder(client, "Target")
    source = await _create_document(client, "Foldered")
    moved = await client.patch(
        f"/api/documents/{source['id']}",
        headers=JSON_HEADERS,
        json={"folder_id": folder["id"]},
    )
    assert moved.status_code == 200, moved.text

    copy_data = await _copy(client, source["id"])
    assert copy_data["folder_id"] == folder["id"]


async def test_copy_is_deep_independent_of_source(client: AsyncClient) -> None:
    source = await _import_document(client, "deep.md", "Alpha\n\nBeta\n")
    copy_data = await _copy(client, source["id"])
    copy_id = copy_data["id"]

    # Mutate the source after copying; the copy must not change.
    edited = await client.put(
        f"/api/documents/{source['id']}/content",
        headers=JSON_HEADERS,
        json={
            "markdown": "Alpha changed\n\nBeta\n\nGamma\n",
            "base_version_id": source["head_version_id"],
        },
    )
    assert edited.status_code == 200, edited.text
    copy_detail = await _detail(client, copy_id)
    assert copy_detail["head_version"]["content"] == (
        source["head_version"]["content"]
    )
    assert [block["md"] for block in copy_detail["head_version"]["content"]["blocks"]] == [
        "Alpha",
        "Beta",
    ]

    # Mutating the copy must not change the source either.
    copy_block_id = copy_detail["head_version"]["content"]["blocks"][0]["id"]
    manual = await client.post(
        f"/api/documents/{copy_id}/manual-op",
        headers=JSON_HEADERS,
        json={
            "op": "replace",
            "id": copy_block_id,
            "md": "Copy only",
            "base_version_id": copy_detail["head_version_id"],
        },
    )
    assert manual.status_code == 200, manual.text
    source_detail = await _detail(client, source["id"])
    assert [
        block["md"] for block in source_detail["head_version"]["content"]["blocks"]
    ] == ["Alpha changed", "Beta", "Gamma"]


async def test_copy_missing_document_returns_404(client: AsyncClient) -> None:
    response = await client.post(
        "/api/documents/999999/copy", headers=JSON_HEADERS
    )
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "document_not_found"


async def test_copy_after_source_deletion_returns_404(client: AsyncClient) -> None:
    source = await _create_document(client, "Doomed")
    deleted = await client.delete(
        f"/api/documents/{source['id']}", headers=JSON_HEADERS
    )
    assert deleted.status_code == 204
    response = await client.post(
        f"/api/documents/{source['id']}/copy", headers=JSON_HEADERS
    )
    assert response.status_code == 404


async def test_copy_empty_document(client: AsyncClient) -> None:
    source = await _create_document(client, "Empty")
    copy_data = await _copy(client, source["id"])
    copy_detail = await _detail(client, copy_data["id"])
    assert copy_detail["head_version"]["content"] == {"schema": 1, "blocks": []}
    assert copy_detail["versions"] == [copy_detail["head_version"]]
    assert copy_detail["utterances"] == []


async def test_repeated_copy_creates_separate_documents(
    client: AsyncClient,
) -> None:
    source = await _import_document(client, "repeat.md", "One\n")
    first = await _copy(client, source["id"])
    second = await _copy(client, source["id"])
    assert first["id"] != second["id"]
    assert first["title"] == second["title"] == "repeat (копия)"
    assert first["head_version_id"] != second["head_version_id"]

    listing = await client.get("/api/documents")
    assert listing.status_code == 200
    ids = {item["id"] for item in listing.json()}
    assert {source["id"], first["id"], second["id"]} <= ids


async def test_copy_service_missing_document_raises(
    client: AsyncClient,
) -> None:
    async with db.get_sessionmaker()() as session:
        with pytest.raises(documents_service.DocumentNotFoundError):
            await documents_service.copy_document(session, 999999)
