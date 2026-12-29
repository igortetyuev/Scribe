from __future__ import annotations

import json
from typing import Any

import pytest
from conftest import TEST_ADMIN_USERNAME, seeded_user_id
from httpx import AsyncClient
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncEngine

from scribe import db
from scribe.models import (
    Document,
    Edit,
    SemanticIndexState,
    Utterance,
    Version,
)
from scribe.services import documents as documents_service
from scribe.services import worker as worker_service
from scribe.services.costs import LLM_QUOTA_UNITS_PER_USER_PER_HOUR, CostLimiter
from scribe.services.documents import (
    HeadMovedError,
    ManualOpRequest,
    commit_version,
    edit_leases,
)

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}
LEASE_TOKEN_HEADER = "X-Scribe-Edit-Lease-Token"


def _lease_headers(token: str) -> dict[str, str]:
    return {**JSON_HEADERS, LEASE_TOKEN_HEADER: token}


@pytest.fixture(autouse=True)
def clear_leases() -> Any:
    edit_leases.clear()
    yield
    edit_leases.clear()


async def _create_document(
    client: AsyncClient, title: str | None = "Test document"
) -> dict[str, Any]:
    response = await client.post(
        "/api/documents",
        headers=JSON_HEADERS,
        json={"title": title},
    )
    assert response.status_code == 200, response.text
    data: dict[str, Any] = response.json()
    return data


async def _create_folder(
    client: AsyncClient, name: str, parent_id: int | None = None
) -> dict[str, Any]:
    payload: dict[str, Any] = {"name": name}
    if parent_id is not None:
        payload["parent_id"] = parent_id
    response = await client.post("/api/folders", headers=JSON_HEADERS, json=payload)
    assert response.status_code == 200, response.text
    data: dict[str, Any] = response.json()
    return data


async def _import_document(
    client: AsyncClient,
    filename: str,
    content: str,
    title: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"filename": filename, "content": content}
    if title is not None:
        payload["title"] = title
    response = await client.post(
        "/api/documents/import",
        headers=JSON_HEADERS,
        json=payload,
    )
    assert response.status_code == 200, response.text
    data: dict[str, Any] = response.json()
    return data


def _large_markdown(total_chars: int) -> str:
    paragraph_count = 25
    content_chars = total_chars - 2 * (paragraph_count - 1)
    base, remainder = divmod(content_chars, paragraph_count)
    sizes = [base + (1 if index < remainder else 0) for index in range(paragraph_count)]
    assert max(sizes) <= 50_000
    text = "\n\n".join("a" * size for size in sizes)
    assert len(text) == total_chars
    return text


async def _counts(engine: AsyncEngine) -> dict[str, int]:
    async with db.get_sessionmaker()() as session:
        return {
            "documents": int(
                await session.scalar(select(func.count()).select_from(Document)) or 0
            ),
            "versions": int(
                await session.scalar(select(func.count()).select_from(Version)) or 0
            ),
            "utterances": int(
                await session.scalar(select(func.count()).select_from(Utterance)) or 0
            ),
            "edits": int(
                await session.scalar(select(func.count()).select_from(Edit)) or 0
            ),
        }


async def test_create_document_empty_version_and_no_utterance(
    client: AsyncClient,
) -> None:
    created = await _create_document(client, "First")
    assert created["title"] == "First"
    assert created["head_version_id"] is not None
    assert created["head_version"]["seq"] == 0
    assert created["head_version"]["parent_id"] is None
    assert created["head_version"]["utterance_id"] is None
    assert created["head_version"]["content"] == {"schema": 1, "blocks": []}
    assert len(created["versions"]) == 1
    assert created["utterances"] == []

    untitled_response = await client.post(
        "/api/documents", headers=JSON_HEADERS, json={}
    )
    assert untitled_response.status_code == 200
    untitled = untitled_response.json()
    assert untitled["title"] is None
    assert untitled["head_version"]["content"] == {"schema": 1, "blocks": []}
    assert untitled["utterances"] == []

    listing = await client.get("/api/documents")
    assert listing.status_code == 200
    ids = [item["id"] for item in listing.json()]
    assert set(ids) == {created["id"], untitled["id"]}


async def test_crud_patch_validation_and_delete_cascade(
    client: AsyncClient, engine: AsyncEngine
) -> None:
    created = await _create_document(client, "Original")
    doc_id = created["id"]

    detail = await client.get(f"/api/documents/{doc_id}")
    assert detail.status_code == 200
    data = detail.json()
    assert data["id"] == doc_id
    assert data["title"] == "Original"
    assert data["head_version_id"] == created["head_version_id"]
    assert data["head_version"]["content"] == {"schema": 1, "blocks": []}
    assert data["utterances"] == []

    patched = await client.patch(
        f"/api/documents/{doc_id}",
        headers=JSON_HEADERS,
        json={"title": "Updated"},
    )
    assert patched.status_code == 200
    assert patched.json()["title"] == "Updated"

    max_title = await client.patch(
        f"/api/documents/{doc_id}",
        headers=JSON_HEADERS,
        json={"title": "x" * 200},
    )
    assert max_title.status_code == 200
    too_long = await client.patch(
        f"/api/documents/{doc_id}",
        headers=JSON_HEADERS,
        json={"title": "x" * 201},
    )
    assert too_long.status_code == 422
    for bad_title in ("\x00bad", "\x01bad", "\x7fbad"):
        bad = await client.patch(
            f"/api/documents/{doc_id}",
            headers=JSON_HEADERS,
            json={"title": bad_title},
        )
        assert bad.status_code == 422

    imported = await _import_document(client, "notes.md", "Alpha\n\nBeta\n")
    block_id = imported["head_version"]["content"]["blocks"][0]["id"]
    applied = await client.post(
        f"/api/documents/{imported['id']}/manual-op",
        headers=JSON_HEADERS,
        json={
            "op": "replace",
            "id": block_id,
            "md": "Alpha edited",
            "base_version_id": imported["head_version_id"],
        },
    )
    assert applied.status_code == 200
    counts_before = await _counts(engine)
    assert counts_before["edits"] == 1
    assert counts_before["documents"] == 2
    assert counts_before["versions"] == 3

    removed = await client.delete(f"/api/documents/{imported['id']}", headers=JSON_HEADERS)
    assert removed.status_code == 204
    missing = await client.get(f"/api/documents/{imported['id']}")
    assert missing.status_code == 404
    counts_after = await _counts(engine)
    assert counts_after == {
        "documents": 1,
        "versions": 1,
        "utterances": 0,
        "edits": 0,
    }


async def test_import_markdown_and_text(client: AsyncClient) -> None:
    markdown_doc = await _import_document(client, "notes.md", "# Heading\n\nBody paragraph\n")
    assert markdown_doc["title"] == "notes"
    assert markdown_doc["head_version"]["seq"] == 0
    blocks = markdown_doc["head_version"]["content"]["blocks"]
    assert [block["type"] for block in blocks] == ["heading", "paragraph"]
    assert all(block["id"].startswith("b") for block in blocks)
    utterances = markdown_doc["utterances"]
    assert len(utterances) == 1
    assert utterances[0]["kind"] == "import"
    assert utterances[0]["status"] == "applied"
    assert utterances[0]["version_id"] == markdown_doc["head_version_id"]
    assert utterances[0]["edits"] == []

    exported = await client.get(f"/api/documents/{markdown_doc['id']}/export")
    assert exported.status_code == 200
    assert exported.headers["content-type"] == "text/markdown; charset=utf-8"
    assert exported.text == "# Heading\n\nBody paragraph\n"

    text_doc = await _import_document(
        client,
        "dir\\plain.txt",
        "line one\nline two\n\nsecond paragraph",
    )
    assert text_doc["title"] == "plain"
    text_blocks = text_doc["head_version"]["content"]["blocks"]
    assert [block["type"] for block in text_blocks] == ["paragraph", "paragraph"]
    assert text_blocks[0]["md"] == "line one\nline two"
    assert text_blocks[1]["md"] == "second paragraph"
    text_export = await client.get(f"/api/documents/{text_doc['id']}/export")
    assert text_export.text == "line one\nline two\n\nsecond paragraph\n"

    titled = await _import_document(
        client, "anything.markdown", "Hello\n", title="Custom title"
    )
    assert titled["title"] == "Custom title"


async def test_import_size_and_text_validation(client: AsyncClient) -> None:
    exact = await _import_document(client, "big.md", _large_markdown(1_000_000))
    assert exact["title"] == "big"
    assert len(exact["head_version"]["content"]["blocks"]) == 25

    too_large_payload = {"filename": "big.md", "content": _large_markdown(1_000_001)}
    too_large = await client.post(
        "/api/documents/import", headers=JSON_HEADERS, json=too_large_payload
    )
    assert too_large.status_code == 422

    for bad_content in ("bad\x00text", "bad\x01text", "bad\x7ftext", "bad\x85text"):
        response = await client.post(
            "/api/documents/import",
            headers=JSON_HEADERS,
            json={"filename": "bad.md", "content": bad_content},
        )
        assert response.status_code == 422

    bad_filename = await client.post(
        "/api/documents/import",
        headers=JSON_HEADERS,
        json={"filename": " ", "content": "ok"},
    )
    assert bad_filename.status_code == 422

    bad_title = await client.post(
        "/api/documents/import",
        headers=JSON_HEADERS,
        json={"filename": "ok.md", "content": "ok", "title": "x" * 201},
    )
    assert bad_title.status_code == 422

    wrong_type = await client.post(
        "/api/documents/import",
        headers=JSON_HEADERS,
        json={"filename": "ok.md", "content": 123},
    )
    assert wrong_type.status_code == 422


async def test_import_rejects_surrogates_without_writes(
    client: AsyncClient, engine: AsyncEngine
) -> None:
    before = await _counts(engine)
    surrogate = chr(0xD800)
    for filename, content in [
        ("bad.md", "Hello " + surrogate),
        ("bad.txt", "Hello " + surrogate),
    ]:
        response = await client.post(
            "/api/documents/import",
            headers=JSON_HEADERS,
            content=json.dumps({"filename": filename, "content": content}),
        )
        assert response.status_code == 422, response.text
        assert response.json()["detail"]["code"] == "invalid_document_text"
    assert await _counts(engine) == before


async def test_raw_edit_and_manual_op_reject_surrogates_without_writes(
    client: AsyncClient, engine: AsyncEngine
) -> None:
    imported = await _import_document(client, "doc.md", "Alpha\n\nBeta\n")
    doc_id = imported["id"]
    base_version_id = imported["head_version_id"]
    block_id = imported["head_version"]["content"]["blocks"][0]["id"]
    surrogate = chr(0xD800)
    before = await _counts(engine)

    raw_put = await client.put(
        f"/api/documents/{doc_id}/content",
        headers=JSON_HEADERS,
        content=json.dumps(
            {
                "markdown": "Bad " + surrogate,
                "base_version_id": base_version_id,
            }
        ),
    )
    assert raw_put.status_code == 422, raw_put.text
    assert raw_put.json()["detail"]["code"] == "invalid_document_text"

    manual = await client.post(
        f"/api/documents/{doc_id}/manual-op",
        headers=JSON_HEADERS,
        content=json.dumps(
            {
                "op": "replace",
                "id": block_id,
                "md": "Bad " + surrogate,
                "base_version_id": base_version_id,
            }
        ),
    )
    assert manual.status_code == 422, manual.text
    assert manual.json()["detail"]["code"] == "invalid_operation"
    assert manual.json()["detail"]["op_code"] == "invalid_md"

    assert await _counts(engine) == before
    detail = await client.get(f"/api/documents/{doc_id}")
    assert detail.json()["head_version_id"] == base_version_id


async def test_title_filename_reject_surrogates_and_accept_astral(
    client: AsyncClient, engine: AsyncEngine
) -> None:
    surrogate = chr(0xD800)
    before = await _counts(engine)
    bad_create = await client.post(
        "/api/documents",
        headers=JSON_HEADERS,
        content=json.dumps({"title": "Bad " + surrogate}),
    )
    assert bad_create.status_code == 422
    bad_filename = await client.post(
        "/api/documents/import",
        headers=JSON_HEADERS,
        content=json.dumps(
            {"filename": "bad" + surrogate + ".md", "content": "ok"}
        ),
    )
    assert bad_filename.status_code == 422
    assert await _counts(engine) == before

    imported = await _import_document(client, "ok.md", "Alpha\n")
    doc_id = imported["id"]
    before_patch = await _counts(engine)
    bad_patch = await client.patch(
        f"/api/documents/{doc_id}",
        headers=JSON_HEADERS,
        content=json.dumps({"title": "Bad " + surrogate}),
    )
    assert bad_patch.status_code == 422
    assert await _counts(engine) == before_patch
    unchanged = await client.get(f"/api/documents/{doc_id}")
    assert unchanged.json()["title"] == "ok"

    valid_title = "Заголовок 😀 🧪"
    created = await client.post(
        "/api/documents",
        headers=JSON_HEADERS,
        json={"title": valid_title},
    )
    assert created.status_code == 200, created.text
    assert created.json()["title"] == valid_title
    astral = await _import_document(
        client,
        "emoji-😀.md",
        "# 😀 Astral 🧪\n\nEmoji 🚀 text\n",
        title=valid_title,
    )
    blocks = astral["head_version"]["content"]["blocks"]
    assert "🧪" in blocks[0]["md"]
    assert "🚀" in blocks[1]["md"]


async def test_manual_content_reconcile_preserves_ids_and_records_ops(
    client: AsyncClient,
) -> None:
    imported = await _import_document(client, "doc.md", "First\n\nSecond\n\nThird\n")
    doc_id = imported["id"]
    base_version_id = imported["head_version_id"]
    blocks = imported["head_version"]["content"]["blocks"]
    old_ids = [block["id"] for block in blocks]

    response = await client.put(
        f"/api/documents/{doc_id}/content",
        headers=JSON_HEADERS,
        json={
            "markdown": "First\n\nSecond changed\n\nThird\n\nFourth\n",
            "base_version_id": base_version_id,
        },
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["head_version"]["seq"] == 1
    assert data["head_version"]["parent_id"] == base_version_id
    new_blocks = data["head_version"]["content"]["blocks"]
    assert [block["md"] for block in new_blocks] == [
        "First",
        "Second changed",
        "Third",
        "Fourth",
    ]
    assert [block["id"] for block in new_blocks[:3]] == old_ids
    assert new_blocks[3]["id"] not in old_ids

    manual_utterances = [
        utterance for utterance in data["utterances"] if utterance["kind"] == "manual"
    ]
    assert len(manual_utterances) == 1
    manual = manual_utterances[0]
    assert manual["status"] == "applied"
    assert manual["version_id"] == data["head_version_id"]
    assert manual["text"] == (
        "Ручное редактирование: изменено 1, добавлено 1, удалено 0"
    )
    ops = [edit["op"] for edit in manual["edits"]]
    assert {op["op"] for op in ops} == {"replace", "append"}
    replace_op = next(op for op in ops if op["op"] == "replace")
    assert replace_op["id"] == old_ids[1]
    assert replace_op["md"] == "Second changed"


async def test_manual_op_replace_delete_and_invalid_rejection(
    client: AsyncClient,
) -> None:
    imported = await _import_document(client, "ops.md", "Alpha\n\nBeta\n\nGamma\n")
    doc_id = imported["id"]
    blocks = imported["head_version"]["content"]["blocks"]
    alpha_id, beta_id, gamma_id = [block["id"] for block in blocks]
    v0 = imported["head_version_id"]

    replace = await client.post(
        f"/api/documents/{doc_id}/manual-op",
        headers=JSON_HEADERS,
        json={
            "op": "replace",
            "id": beta_id,
            "md": "Beta edited",
            "base_version_id": v0,
        },
    )
    assert replace.status_code == 200, replace.text
    replaced = replace.json()
    assert replaced["head_version"]["seq"] == 1
    replaced_blocks = replaced["head_version"]["content"]["blocks"]
    assert [block["id"] for block in replaced_blocks] == [alpha_id, beta_id, gamma_id]
    assert replaced_blocks[1]["md"] == "Beta edited"
    manual_replace = next(
        row for row in replaced["utterances"] if row["kind"] == "manual"
    )
    assert manual_replace["text"] == (
        "Ручное редактирование: изменено 1, добавлено 0, удалено 0"
    )
    assert [edit["op"]["op"] for edit in manual_replace["edits"]] == ["replace"]

    v1 = replaced["head_version_id"]
    delete = await client.post(
        f"/api/documents/{doc_id}/manual-op",
        headers=JSON_HEADERS,
        json={"op": "delete", "id": gamma_id, "base_version_id": v1},
    )
    assert delete.status_code == 200, delete.text
    deleted = delete.json()
    assert deleted["head_version"]["seq"] == 2
    assert [block["id"] for block in deleted["head_version"]["content"]["blocks"]] == [
        alpha_id,
        beta_id,
    ]
    manual_delete = [
        row for row in deleted["utterances"] if row["kind"] == "manual"
    ][-1]
    assert manual_delete["text"] == (
        "Ручное редактирование: изменено 0, добавлено 0, удалено 1"
    )
    assert manual_delete["edits"][0]["op"] == {"op": "delete", "id": gamma_id}

    invalid_payloads: list[dict[str, Any]] = [
        {"op": "append", "md": "New", "base_version_id": deleted["head_version_id"]},
        {"op": "noop", "base_version_id": deleted["head_version_id"]},
        {
            "op": "replace",
            "id": "bmissing",
            "md": "X",
            "base_version_id": deleted["head_version_id"],
        },
        {
            "op": "delete",
            "id": alpha_id,
            "base_version_id": deleted["head_version_id"],
            "extra": 1,
        },
    ]
    for payload in invalid_payloads:
        response = await client.post(
            f"/api/documents/{doc_id}/manual-op",
            headers=JSON_HEADERS,
            json=payload,
        )
        assert response.status_code == 422, payload

    stale = await client.post(
        f"/api/documents/{doc_id}/manual-op",
        headers=JSON_HEADERS,
        json={"op": "delete", "id": alpha_id, "base_version_id": v0},
    )
    assert stale.status_code == 409
    assert stale.json()["detail"]["code"] == "head_moved"


async def test_stale_base_conflicts_and_successful_match(client: AsyncClient) -> None:
    imported = await _import_document(client, "cas.md", "One\n\nTwo\n")
    doc_id = imported["id"]
    v0 = imported["head_version_id"]

    first = await client.put(
        f"/api/documents/{doc_id}/content",
        headers=JSON_HEADERS,
        json={"markdown": "One changed\n\nTwo\n", "base_version_id": v0},
    )
    assert first.status_code == 200
    v1 = first.json()["head_version_id"]
    assert v1 != v0

    stale = await client.put(
        f"/api/documents/{doc_id}/content",
        headers=JSON_HEADERS,
        json={"markdown": "Stale overwrite\n", "base_version_id": v0},
    )
    assert stale.status_code == 409
    assert stale.json()["detail"]["code"] == "head_moved"

    detail = await client.get(f"/api/documents/{doc_id}")
    assert detail.json()["head_version_id"] == v1
    assert len(detail.json()["versions"]) == 2
    assert len(detail.json()["utterances"]) == 4


async def test_restore_creates_new_head_and_historical_export(
    client: AsyncClient,
) -> None:
    imported = await _import_document(client, "history.md", "Original\n\nSecond\n")
    doc_id = imported["id"]
    v0 = imported["head_version_id"]
    v0_content = imported["head_version"]["content"]

    edited = await client.put(
        f"/api/documents/{doc_id}/content",
        headers=JSON_HEADERS,
        json={"markdown": "Changed\n\nSecond\n", "base_version_id": v0},
    )
    assert edited.status_code == 200
    v1 = edited.json()["head_version_id"]

    historical = await client.get(
        f"/api/documents/{doc_id}/export", params={"version_id": v0}
    )
    assert historical.status_code == 200
    assert historical.headers["content-type"] == "text/markdown; charset=utf-8"
    assert historical.text == "Original\n\nSecond\n"

    current = await client.get(f"/api/documents/{doc_id}/export")
    assert current.text == "Changed\n\nSecond\n"

    version_response = await client.get(f"/api/documents/{doc_id}/versions/{v0}")
    assert version_response.status_code == 200
    assert version_response.json()["content"] == v0_content

    restored = await client.post(
        f"/api/documents/{doc_id}/restore/{v0}",
        headers=JSON_HEADERS,
        json={"base_version_id": v1},
    )
    assert restored.status_code == 200, restored.text
    data = restored.json()
    assert data["head_version"]["seq"] == 2
    assert data["head_version"]["parent_id"] == v1
    assert data["head_version"]["content"] == v0_content
    restore_utterance = data["utterances"][-1]
    assert restore_utterance["kind"] == "restore"
    assert restore_utterance["status"] == "applied"
    assert restore_utterance["version_id"] == data["head_version_id"]
    assert restore_utterance["edits"] == []

    restored_export = await client.get(f"/api/documents/{doc_id}/export")
    assert restored_export.text == "Original\n\nSecond\n"
    still_historical = await client.get(
        f"/api/documents/{doc_id}/export", params={"version_id": v0}
    )
    assert still_historical.text == "Original\n\nSecond\n"

    stale_restore = await client.post(
        f"/api/documents/{doc_id}/restore/{v0}",
        headers=JSON_HEADERS,
        json={"base_version_id": v1},
    )
    assert stale_restore.status_code == 409


async def test_delete_last_utterance_rolls_back_produced_head(
    client: AsyncClient,
) -> None:
    created = await _create_document(client, "Undo history")
    doc_id = created["id"]
    v0 = created["head_version_id"]

    async with db.get_sessionmaker()() as session:
        first_version = await documents_service.update_document_content(
            session,
            doc_id,
            "First\n",
            v0,
            enqueue_trigger=False,
        )
    async with db.get_sessionmaker()() as session:
        second_version = await documents_service.update_document_content(
            session,
            doc_id,
            "First changed\n",
            first_version.id,
            enqueue_trigger=False,
        )

    detail = await client.get(f"/api/documents/{doc_id}")
    rows = detail.json()["utterances"]
    assert len(rows) == 2
    assert rows[-1]["version_id"] == second_version.id

    deleted = await client.delete(
        f"/api/documents/{doc_id}/utterances/{rows[-1]['id']}",
        headers=JSON_HEADERS,
    )
    assert deleted.status_code == 200, deleted.text
    data = deleted.json()
    assert data["head_version_id"] == first_version.id
    assert [version["seq"] for version in data["versions"]] == [0, 1]
    assert len(data["utterances"]) == 1
    assert data["utterances"][0]["version_id"] == first_version.id
    assert len(data["utterances"][0]["edits"]) == 1
    exported = await client.get(f"/api/documents/{doc_id}/export")
    assert exported.text == "First\n"

    deleted_first = await client.delete(
        f"/api/documents/{doc_id}/utterances/{data['utterances'][0]['id']}",
        headers=JSON_HEADERS,
    )
    assert deleted_first.status_code == 200, deleted_first.text
    empty = deleted_first.json()
    assert empty["head_version_id"] == v0
    assert empty["head_version"]["content"] == {"schema": 1, "blocks": []}
    assert empty["versions"] == [empty["head_version"]]
    assert empty["utterances"] == []
    exported_empty = await client.get(f"/api/documents/{doc_id}/export")
    assert exported_empty.text == "\n"


async def test_version_seq_is_not_reused_after_deleting_last_utterance(
    client: AsyncClient,
) -> None:
    created = await _create_document(client, "Undo sequence")
    doc_id = created["id"]
    v0 = created["head_version_id"]

    async with db.get_sessionmaker()() as session:
        first_version = await documents_service.update_document_content(
            session,
            doc_id,
            "First\n",
            v0,
            enqueue_trigger=False,
        )
    async with db.get_sessionmaker()() as session:
        second_version = await documents_service.update_document_content(
            session,
            doc_id,
            "First changed\n",
            first_version.id,
            enqueue_trigger=False,
        )

    detail = await client.get(f"/api/documents/{doc_id}")
    rows = detail.json()["utterances"]
    deleted = await client.delete(
        f"/api/documents/{doc_id}/utterances/{rows[-1]['id']}",
        headers=JSON_HEADERS,
    )
    assert deleted.status_code == 200, deleted.text

    async with db.get_sessionmaker()() as session:
        replacement = await documents_service.update_document_content(
            session,
            doc_id,
            "First replacement\n",
            first_version.id,
            enqueue_trigger=False,
        )

    assert replacement.seq == second_version.seq + 1
    detail_after = await client.get(f"/api/documents/{doc_id}")
    assert detail_after.status_code == 200
    assert [version["seq"] for version in detail_after.json()["versions"]] == [
        0,
        1,
        3,
    ]


async def test_delete_imported_only_step_resets_document_to_empty_baseline(
    client: AsyncClient,
) -> None:
    imported = await _import_document(client, "single.md", "Imported text\n")
    doc_id = imported["id"]
    version_id = imported["head_version_id"]
    utterance_id = imported["utterances"][0]["id"]

    deleted = await client.delete(
        f"/api/documents/{doc_id}/utterances/{utterance_id}",
        headers=JSON_HEADERS,
    )

    assert deleted.status_code == 200, deleted.text
    data = deleted.json()
    assert data["head_version_id"] == version_id
    assert data["head_version"]["content"] == {"schema": 1, "blocks": []}
    assert data["versions"] == [data["head_version"]]
    assert data["utterances"] == []
    exported = await client.get(f"/api/documents/{doc_id}/export")
    assert exported.text == "\n"


async def test_delete_last_terminal_step_without_version_keeps_document_state(
    client: AsyncClient,
) -> None:
    imported = await _import_document(client, "noop.md", "Unchanged\n")
    doc_id = imported["id"]
    head_id = imported["head_version_id"]
    created_text = await client.post(
        f"/api/documents/{doc_id}/utterances",
        headers=JSON_HEADERS,
        json={"text": "без изменений"},
    )
    assert created_text.status_code == 200, created_text.text
    row = created_text.json()["utterances"][-1]
    async with db.get_sessionmaker()() as session:
        await session.execute(
            update(Utterance)
            .where(Utterance.id == row["id"])
            .values(status="failed", version_id=head_id, ended_at=db.utcnow())
        )
        await session.commit()

    deleted = await client.delete(
        f"/api/documents/{doc_id}/utterances/{row['id']}",
        headers=JSON_HEADERS,
    )

    assert deleted.status_code == 200, deleted.text
    data = deleted.json()
    assert data["head_version_id"] == head_id
    assert data["head_version"]["content"] == imported["head_version"]["content"]
    assert [item["id"] for item in data["utterances"]] == [
        imported["utterances"][0]["id"]
    ]
    exported = await client.get(f"/api/documents/{doc_id}/export")
    assert exported.text == "Unchanged\n"


async def test_delete_last_utterance_rejects_non_last_and_busy_rows(
    client: AsyncClient,
) -> None:
    imported = await _import_document(client, "order.md", "One\n")
    doc_id = imported["id"]
    v0 = imported["head_version_id"]
    async with db.get_sessionmaker()() as session:
        await documents_service.update_document_content(
            session,
            doc_id,
            "One changed\n",
            v0,
            enqueue_trigger=False,
        )

    detail = await client.get(f"/api/documents/{doc_id}")
    rows = detail.json()["utterances"]
    assert len(rows) == 2
    non_last = await client.delete(
        f"/api/documents/{doc_id}/utterances/{rows[0]['id']}",
        headers=JSON_HEADERS,
    )
    assert non_last.status_code == 409
    assert non_last.json()["detail"]["code"] == "utterance_not_last"

    created_text = await client.post(
        f"/api/documents/{doc_id}/utterances",
        headers=JSON_HEADERS,
        json={"text": "ещё текст"},
    )
    assert created_text.status_code == 200, created_text.text
    pending_row = created_text.json()["utterances"][-1]
    busy = await client.delete(
        f"/api/documents/{doc_id}/utterances/{pending_row['id']}",
        headers=JSON_HEADERS,
    )
    assert busy.status_code == 409
    assert busy.json()["detail"]["code"] == "document_busy"


async def test_edit_lease_create_heartbeat_delete_expiry(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    created = await _create_document(client, "Lease doc")
    doc_id = created["id"]
    now = [1000.0]
    monkeypatch.setattr(edit_leases, "clock", lambda: now[0])
    assert not documents_service.is_edit_lease_active(doc_id)

    acquired = await client.post(
        f"/api/documents/{doc_id}/edit-lease", headers=JSON_HEADERS
    )
    assert acquired.status_code == 200
    acquired_json = acquired.json()
    token = acquired_json["lease_token"]
    assert acquired_json == {
        "document_id": doc_id,
        "active": True,
        "ttl_seconds": 30.0,
        "lease_token": token,
    }
    assert isinstance(token, str)
    assert 0 < len(token) <= 128
    assert documents_service.is_edit_lease_active(doc_id)
    assert documents_service.edit_leases.remaining_seconds(doc_id) == 30.0
    assert documents_service.edit_leases.remaining_seconds(doc_id, token) == 30.0

    now[0] = 1029.999
    assert documents_service.is_edit_lease_active(doc_id)
    now[0] = 1030.0
    assert not documents_service.is_edit_lease_active(doc_id)

    expired_heartbeat = await client.post(
        f"/api/documents/{doc_id}/edit-lease",
        headers=_lease_headers(token),
    )
    assert expired_heartbeat.status_code == 409
    assert expired_heartbeat.json()["detail"]["code"] == "edit_lease_not_active"

    reacquired = await client.post(
        f"/api/documents/{doc_id}/edit-lease", headers=JSON_HEADERS
    )
    assert reacquired.status_code == 200
    fresh_token = reacquired.json()["lease_token"]
    assert fresh_token != token
    assert documents_service.is_edit_lease_active(doc_id)
    assert documents_service.edit_leases.remaining_seconds(doc_id, fresh_token) == 30.0

    now[0] = 1040.0
    heartbeat = await client.post(
        f"/api/documents/{doc_id}/edit-lease",
        headers=_lease_headers(fresh_token),
    )
    assert heartbeat.status_code == 200
    assert heartbeat.json()["lease_token"] == fresh_token
    assert heartbeat.json()["ttl_seconds"] == 30.0
    assert documents_service.edit_leases.remaining_seconds(doc_id, fresh_token) == 30.0

    released = await client.delete(
        f"/api/documents/{doc_id}/edit-lease",
        headers=_lease_headers(fresh_token),
    )
    assert released.status_code == 204
    assert not documents_service.is_edit_lease_active(doc_id)

    repeated = await client.delete(
        f"/api/documents/{doc_id}/edit-lease",
        headers=_lease_headers(fresh_token),
    )
    assert repeated.status_code == 409
    assert repeated.json()["detail"]["code"] == "edit_lease_not_active"

    missing = await client.post("/api/documents/999999/edit-lease", headers=JSON_HEADERS)
    assert missing.status_code == 404
    missing_with_token = await client.post(
        "/api/documents/999999/edit-lease",
        headers=_lease_headers(fresh_token),
    )
    assert missing_with_token.status_code == 404
    missing_delete = await client.delete(
        "/api/documents/999999/edit-lease", headers=JSON_HEADERS
    )
    assert missing_delete.status_code == 404

    await client.post(f"/api/documents/{doc_id}/edit-lease", headers=JSON_HEADERS)
    assert documents_service.is_edit_lease_active(doc_id)
    stale = await client.put(
        f"/api/documents/{doc_id}/content",
        headers=JSON_HEADERS,
        json={
            "markdown": "ignored\n",
            "base_version_id": created["head_version_id"] + 999,
        },
    )
    assert stale.status_code == 409


async def test_edit_lease_tokens_are_independent_and_release_isolated(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    created = await _create_document(client, "Independent leases")
    doc_id = created["id"]
    now = [1000.0]
    monkeypatch.setattr(edit_leases, "clock", lambda: now[0])

    first = await client.post(
        f"/api/documents/{doc_id}/edit-lease", headers=JSON_HEADERS
    )
    assert first.status_code == 200
    token_one = first.json()["lease_token"]

    now[0] = 1005.0
    second = await client.post(
        f"/api/documents/{doc_id}/edit-lease", headers=JSON_HEADERS
    )
    assert second.status_code == 200
    token_two = second.json()["lease_token"]
    assert token_one != token_two

    now[0] = 1010.0
    heartbeat = await client.post(
        f"/api/documents/{doc_id}/edit-lease",
        headers=_lease_headers(token_one),
    )
    assert heartbeat.status_code == 200
    assert heartbeat.json()["lease_token"] == token_one
    assert documents_service.edit_leases.remaining_seconds(doc_id, token_one) == 30.0
    assert documents_service.edit_leases.remaining_seconds(doc_id, token_two) == 25.0

    now[0] = 1035.0
    assert documents_service.edit_leases.remaining_seconds(doc_id, token_two) == 0.0
    stale_heartbeat = await client.post(
        f"/api/documents/{doc_id}/edit-lease",
        headers=_lease_headers(token_two),
    )
    assert stale_heartbeat.status_code == 409
    assert stale_heartbeat.json()["detail"]["code"] == "edit_lease_not_active"
    assert documents_service.is_edit_lease_active(doc_id)
    assert documents_service.edit_leases.remaining_seconds(doc_id, token_one) == 5.0

    released_one = await client.delete(
        f"/api/documents/{doc_id}/edit-lease",
        headers=_lease_headers(token_one),
    )
    assert released_one.status_code == 204
    assert not documents_service.is_edit_lease_active(doc_id)

    third = await client.post(
        f"/api/documents/{doc_id}/edit-lease", headers=JSON_HEADERS
    )
    fourth = await client.post(
        f"/api/documents/{doc_id}/edit-lease", headers=JSON_HEADERS
    )
    token_three = third.json()["lease_token"]
    token_four = fourth.json()["lease_token"]
    released_three = await client.delete(
        f"/api/documents/{doc_id}/edit-lease",
        headers=_lease_headers(token_three),
    )
    assert released_three.status_code == 204
    assert documents_service.is_edit_lease_active(doc_id)
    assert documents_service.edit_leases.remaining_seconds(doc_id, token_four) == 30.0
    assert documents_service.edit_leases.remaining_seconds(doc_id, token_three) == 0.0

    released_four = await client.delete(
        f"/api/documents/{doc_id}/edit-lease",
        headers=_lease_headers(token_four),
    )
    assert released_four.status_code == 204
    assert not documents_service.is_edit_lease_active(doc_id)


async def test_edit_lease_rejects_invalid_tokens_without_mutation(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    created = await _create_document(client, "Invalid tokens")
    doc_id = created["id"]
    now = [1000.0]
    monkeypatch.setattr(edit_leases, "clock", lambda: now[0])
    acquired = await client.post(
        f"/api/documents/{doc_id}/edit-lease", headers=JSON_HEADERS
    )
    token = acquired.json()["lease_token"]

    case_variant = token.swapcase()
    if case_variant == token:
        case_variant = f"{token}x"
    invalid_tokens = [
        "",
        "unknown-token",
        "not a token!",
        f" {token} ",
        token[:-1],
        case_variant,
        "a" * 129,
        "a" * 128,
    ]
    for invalid in invalid_tokens:
        heartbeat = await client.post(
            f"/api/documents/{doc_id}/edit-lease",
            headers=_lease_headers(invalid),
        )
        assert heartbeat.status_code == 409
        assert heartbeat.json()["detail"]["code"] == "edit_lease_not_active"
        if invalid:
            assert invalid not in heartbeat.text
        release = await client.delete(
            f"/api/documents/{doc_id}/edit-lease",
            headers=_lease_headers(invalid),
        )
        assert release.status_code == 409
        assert release.json()["detail"]["code"] == "edit_lease_not_active"
        if invalid:
            assert invalid not in release.text

    assert documents_service.is_edit_lease_active(doc_id)
    assert documents_service.edit_leases.remaining_seconds(doc_id, token) == 30.0

    legacy_release = await client.delete(
        f"/api/documents/{doc_id}/edit-lease", headers=JSON_HEADERS
    )
    assert legacy_release.status_code == 409
    assert legacy_release.json()["detail"]["code"] == "edit_lease_not_active"
    assert documents_service.is_edit_lease_active(doc_id)
    assert documents_service.edit_leases.remaining_seconds(doc_id, token) == 30.0


async def test_edit_lease_cap_boundary_and_expired_purge(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    created = await _create_document(client, "Lease cap")
    doc_id = created["id"]
    other = await _create_document(client, "Other lease cap")
    other_doc_id = other["id"]
    now = [1000.0]
    monkeypatch.setattr(edit_leases, "clock", lambda: now[0])

    tokens: set[str] = set()
    for _ in range(
        documents_service.MAX_ACTIVE_EDIT_LEASES_PER_DOCUMENT
    ):
        response = await client.post(
            f"/api/documents/{doc_id}/edit-lease", headers=JSON_HEADERS
        )
        assert response.status_code == 200
        tokens.add(response.json()["lease_token"])
    assert len(tokens) == 32
    assert documents_service.MAX_ACTIVE_EDIT_LEASES_PER_DOCUMENT == 32

    overflow = await client.post(
        f"/api/documents/{doc_id}/edit-lease", headers=JSON_HEADERS
    )
    assert overflow.status_code == 409
    assert overflow.json() == {"detail": {"code": "too_many_edit_leases"}}
    assert documents_service.is_edit_lease_active(doc_id)

    other_acquire = await client.post(
        f"/api/documents/{other_doc_id}/edit-lease", headers=JSON_HEADERS
    )
    assert other_acquire.status_code == 200

    now[0] = 1030.0
    after_expiry = await client.post(
        f"/api/documents/{doc_id}/edit-lease", headers=JSON_HEADERS
    )
    assert after_expiry.status_code == 200
    fresh_token = after_expiry.json()["lease_token"]
    assert fresh_token not in tokens
    old_token = next(iter(tokens))
    stale = await client.post(
        f"/api/documents/{doc_id}/edit-lease",
        headers=_lease_headers(old_token),
    )
    assert stale.status_code == 409
    assert stale.json()["detail"]["code"] == "edit_lease_not_active"


async def test_document_deletion_clears_all_edit_lease_tokens(
    client: AsyncClient,
) -> None:
    created = await _create_document(client, "Delete leases")
    doc_id = created["id"]
    other = await _create_document(client, "Keep lease")
    other_doc_id = other["id"]
    first = await client.post(
        f"/api/documents/{doc_id}/edit-lease", headers=JSON_HEADERS
    )
    second = await client.post(
        f"/api/documents/{doc_id}/edit-lease", headers=JSON_HEADERS
    )
    token = first.json()["lease_token"]
    assert second.status_code == 200
    other_lease = await client.post(
        f"/api/documents/{other_doc_id}/edit-lease", headers=JSON_HEADERS
    )
    assert other_lease.status_code == 200
    assert documents_service.is_edit_lease_active(doc_id)

    deleted = await client.delete(f"/api/documents/{doc_id}", headers=JSON_HEADERS)
    assert deleted.status_code == 204
    assert not documents_service.is_edit_lease_active(doc_id)
    assert documents_service.edit_leases.remaining_seconds(doc_id) == 0.0
    assert documents_service.is_edit_lease_active(other_doc_id)

    heartbeat = await client.post(
        f"/api/documents/{doc_id}/edit-lease",
        headers=_lease_headers(token),
    )
    assert heartbeat.status_code == 404


async def test_edit_lease_restart_and_redaction(
    client: AsyncClient,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = await _create_document(client, "Restart leases")
    doc_id = created["id"]
    now = [1000.0]
    monkeypatch.setattr(edit_leases, "clock", lambda: now[0])
    caplog.set_level("DEBUG")
    acquired = await client.post(
        f"/api/documents/{doc_id}/edit-lease", headers=JSON_HEADERS
    )
    token = acquired.json()["lease_token"]

    second = await client.post(
        f"/api/documents/{doc_id}/edit-lease", headers=JSON_HEADERS
    )
    second_token = second.json()["lease_token"]
    assert second_token != token
    assert documents_service.is_edit_lease_active(doc_id)
    assert documents_service.edit_leases.remaining_seconds(doc_id, token) == 30.0

    rejected = await client.post(
        f"/api/documents/{doc_id}/edit-lease",
        headers=_lease_headers(f"{token}-foreign"),
    )
    assert rejected.status_code == 409
    assert rejected.json()["detail"]["code"] == "edit_lease_not_active"
    assert token not in rejected.text

    edit_leases.clear()
    assert not documents_service.is_edit_lease_active(doc_id)
    old_heartbeat = await client.post(
        f"/api/documents/{doc_id}/edit-lease",
        headers=_lease_headers(token),
    )
    assert old_heartbeat.status_code == 409
    assert old_heartbeat.json()["detail"]["code"] == "edit_lease_not_active"
    reacquired = await client.post(
        f"/api/documents/{doc_id}/edit-lease", headers=JSON_HEADERS
    )
    assert reacquired.status_code == 200
    new_token = reacquired.json()["lease_token"]
    assert new_token != token

    legacy_heartbeat = await client.post(
        f"/api/documents/{doc_id}/edit-lease", headers=JSON_HEADERS
    )
    assert legacy_heartbeat.status_code == 200
    legacy_token = legacy_heartbeat.json()["lease_token"]
    assert legacy_token != new_token
    assert documents_service.edit_leases.remaining_seconds(doc_id, new_token) == 30.0

    legacy_delete = await client.delete(
        f"/api/documents/{doc_id}/edit-lease", headers=JSON_HEADERS
    )
    assert legacy_delete.status_code == 409
    released = await client.delete(
        f"/api/documents/{doc_id}/edit-lease",
        headers=_lease_headers(new_token),
    )
    assert released.status_code == 204
    assert documents_service.is_edit_lease_active(doc_id)

    for value in (token, second_token, new_token):
        assert value not in caplog.text
        assert value not in rejected.text

async def test_service_commit_version_stale_rolls_back(
    client: AsyncClient,
) -> None:
    imported = await _import_document(client, "service.md", "One\n\nTwo\n")
    doc_id = imported["id"]
    v0 = imported["head_version_id"]
    content = imported["head_version"]["content"]
    block_id = content["blocks"][0]["id"]
    op = {"op": "replace", "id": block_id, "md": "One changed"}

    async with db.get_sessionmaker()() as session:
        seq = await documents_service.allocate_utterance_seq(session, doc_id)
        winner = Utterance(
            document_id=doc_id,
            seq=seq,
            kind="manual",
            status="pending",
            text="winner",
        )
        session.add(winner)
        await session.commit()
        winner_id = winner.id

    new_content = {
        "schema": 1,
        "blocks": [
            {**content["blocks"][0], "md": "One changed"},
            content["blocks"][1],
        ],
    }
    async with db.get_sessionmaker()() as session:
        version = await commit_version(session, doc_id, v0, new_content, winner_id, [op])
        winner_version_id = version.id

    async with db.get_sessionmaker()() as session:
        seq = await documents_service.allocate_utterance_seq(session, doc_id)
        loser = Utterance(
            document_id=doc_id,
            seq=seq,
            kind="manual",
            status="pending",
            text="loser",
        )
        session.add(loser)
        await session.commit()
        loser_id = loser.id

    async with db.get_sessionmaker()() as session:
        with pytest.raises(HeadMovedError):
            await commit_version(session, doc_id, v0, new_content, loser_id, [op])

    async with db.get_sessionmaker()() as session:
        doc = await session.get(Document, doc_id)
        assert doc is not None
        assert doc.head_version_id == winner_version_id
        versions = (
            await session.execute(
                select(Version)
                .where(Version.document_id == doc_id)
                .order_by(Version.seq.asc())
            )
        ).scalars().all()
        assert [version.seq for version in versions] == [0, 1]
        edits = (
            await session.execute(select(Edit).order_by(Edit.id.asc()))
        ).scalars().all()
        assert len(edits) == 1
        assert edits[0].utterance_id == winner_id
        loser_row = await session.get(Utterance, loser_id)
        assert loser_row is not None
        assert loser_row.status == "pending"
        assert loser_row.version_id is None


async def test_concurrent_commit_unit_simulated_exactly_one_cas_winner(
    client: AsyncClient,
) -> None:
    imported = await _import_document(client, "race.md", "One\n\nTwo\n")
    doc_id = imported["id"]
    v0 = imported["head_version_id"]
    content = imported["head_version"]["content"]
    block_id = content["blocks"][0]["id"]
    op_a = {"op": "replace", "id": block_id, "md": "Winner A"}
    op_b = {"op": "replace", "id": block_id, "md": "Loser B"}

    utterance_ids: list[int] = []
    for label in ("A", "B"):
        async with db.get_sessionmaker()() as session:
            seq = await documents_service.allocate_utterance_seq(session, doc_id)
            utterance = Utterance(
                document_id=doc_id,
                seq=seq,
                kind="manual",
                status="pending",
                text=label,
            )
            session.add(utterance)
            await session.commit()
            utterance_ids.append(utterance.id)

    content_a = {
        "schema": 1,
        "blocks": [{**content["blocks"][0], "md": "Winner A"}, content["blocks"][1]],
    }
    content_b = {
        "schema": 1,
        "blocks": [{**content["blocks"][0], "md": "Loser B"}, content["blocks"][1]],
    }

    # Both commits were prepared against the same base v0. The first wins the
    # CAS; the second session represents a concurrent commit whose base is old.
    async with db.get_sessionmaker()() as session:
        winner = await commit_version(session, doc_id, v0, content_a, utterance_ids[0], [op_a])

    async with db.get_sessionmaker()() as session:
        with pytest.raises(HeadMovedError):
            await commit_version(session, doc_id, v0, content_b, utterance_ids[1], [op_b])

    async with db.get_sessionmaker()() as session:
        doc = await session.get(Document, doc_id)
        assert doc is not None
        assert doc.head_version_id == winner.id
        versions = (
            await session.execute(select(Version).where(Version.document_id == doc_id))
        ).scalars().all()
        assert len(versions) == 2
        edits = (await session.execute(select(Edit))).scalars().all()
        assert len(edits) == 1
        assert edits[0].utterance_id == utterance_ids[0]
        winner_row = await session.get(Utterance, utterance_ids[0])
        loser_row = await session.get(Utterance, utterance_ids[1])
        assert winner_row is not None and winner_row.status == "applied"
        assert winner_row.version_id == winner.id
        assert loser_row is not None and loser_row.status == "pending"
        assert loser_row.version_id is None

    # ManualOpRequest parsing keeps only replace/delete operations.
    parsed = ManualOpRequest.model_validate(
        {"op": "delete", "id": block_id, "base_version_id": v0}
    )
    assert parsed.root.op == "delete"


async def test_create_text_utterance_enqueues_typed_text_as_speech(
    client: AsyncClient,
) -> None:
    created = await _create_document(client, "Typed input")
    doc_id = created["id"]

    response = await client.post(
        f"/api/documents/{doc_id}/utterances",
        headers=JSON_HEADERS,
        json={"text": "  Первая строка" + "\r\n" + "Вторая строка  "},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["utterances"]) == 1
    row = body["utterances"][0]
    assert row["document_id"] == doc_id
    assert row["seq"] == 1
    assert row["kind"] == "speech"
    assert row["status"] == "pending"
    assert row["text"] == "Первая строка" + "\n" + "Вторая строка"
    assert row["started_at"] is not None
    assert row["ended_at"] is not None

    missing = await client.post(
        "/api/documents/999999/utterances",
        headers=JSON_HEADERS,
        json={"text": "текст"},
    )
    assert missing.status_code == 404
    assert missing.json()["detail"]["code"] == "document_not_found"


async def test_create_text_utterance_validation(
    client: AsyncClient,
) -> None:
    created = await _create_document(client, "Typed validation")
    doc_id = created["id"]

    cases = [
        ("   \n\t  ", "utterance_text_required"),
        ("x" * 20_001, "utterance_text_too_large"),
        ("bad\x01text", "invalid_utterance_text"),
    ]
    for text, code in cases:
        response = await client.post(
            f"/api/documents/{doc_id}/utterances",
            headers=JSON_HEADERS,
            json={"text": text},
        )
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == code

    detail = await client.get(f"/api/documents/{doc_id}")
    assert detail.status_code == 200
    assert detail.json()["utterances"] == []


async def test_copy_endpoint_response_shape_and_missing_404(
    client: AsyncClient,
) -> None:
    created = await _create_document(client, "Copy me")
    response = await client.post(
        f"/api/documents/{created['id']}/copy", headers=JSON_HEADERS
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["id"] != created["id"]
    assert data["title"] == "Copy me (копия)"
    assert data["folder_id"] is None
    assert data["head_version_id"] is not None
    assert data["head_version_id"] != created["head_version_id"]

    missing = await client.post(
        "/api/documents/999999/copy", headers=JSON_HEADERS
    )
    assert missing.status_code == 404
    assert missing.json()["detail"]["code"] == "document_not_found"


async def test_document_patch_folder_id_tristate(client: AsyncClient) -> None:
    created = await _create_document(client, "Folder tri-state")
    doc_id = created["id"]
    assert created["folder_id"] is None
    folder = await _create_folder(client, "Target")
    nested = await _create_folder(client, "Nested", parent_id=folder["id"])

    # folder_id absent: folder unchanged.
    patched = await client.patch(
        f"/api/documents/{doc_id}",
        headers=JSON_HEADERS,
        json={"title": "Renamed"},
    )
    assert patched.status_code == 200, patched.text
    assert patched.json()["title"] == "Renamed"
    assert patched.json()["folder_id"] is None

    # integer: moved to an existing folder.
    moved = await client.patch(
        f"/api/documents/{doc_id}",
        headers=JSON_HEADERS,
        json={"folder_id": folder["id"]},
    )
    assert moved.status_code == 200, moved.text
    assert moved.json()["folder_id"] == folder["id"]

    # any existing folder tree is allowed.
    moved_nested = await client.patch(
        f"/api/documents/{doc_id}",
        headers=JSON_HEADERS,
        json={"folder_id": nested["id"]},
    )
    assert moved_nested.status_code == 200, moved_nested.text
    assert moved_nested.json()["folder_id"] == nested["id"]

    # absent: folder unchanged even when the document sits in a folder.
    title_only = await client.patch(
        f"/api/documents/{doc_id}",
        headers=JSON_HEADERS,
        json={"title": "Renamed again"},
    )
    assert title_only.status_code == 200, title_only.text
    assert title_only.json()["folder_id"] == nested["id"]

    # null: moved to root.
    rooted = await client.patch(
        f"/api/documents/{doc_id}",
        headers=JSON_HEADERS,
        json={"folder_id": None},
    )
    assert rooted.status_code == 200, rooted.text
    assert rooted.json()["folder_id"] is None

    # unknown folder id: validation failure, no move.
    bad = await client.patch(
        f"/api/documents/{doc_id}",
        headers=JSON_HEADERS,
        json={"folder_id": 999999},
    )
    assert bad.status_code == 422
    assert bad.json()["detail"]["code"] == "invalid_folder"
    detail = await client.get(f"/api/documents/{doc_id}")
    assert detail.json()["folder_id"] is None

    # neither title nor folder_id: empty patch rejected.
    empty = await client.patch(
        f"/api/documents/{doc_id}", headers=JSON_HEADERS, json={}
    )
    assert empty.status_code == 422
    assert empty.json()["detail"]["code"] == "empty_patch"

    # folder_id serialized in list and detail responses.
    listing = await client.get("/api/documents")
    assert listing.status_code == 200
    assert listing.json()[0]["folder_id"] is None
    assert detail.json()["folder_id"] is None


async def test_document_folder_move_does_not_dirty_semantic_index(
    client: AsyncClient,
) -> None:
    created = await _create_document(client, "Dirty check")
    doc_id = created["id"]
    folder = await _create_folder(client, "F")
    async with db.get_sessionmaker()() as session:
        session.add(
            SemanticIndexState(
                document_id=doc_id,
                dirty_seq=3,
                indexed_seq=3,
                cleanup_seq=3,
                created_at=db.utcnow(),
                updated_at=db.utcnow(),
            )
        )
        await session.commit()

    moved = await client.patch(
        f"/api/documents/{doc_id}",
        headers=JSON_HEADERS,
        json={"folder_id": folder["id"]},
    )
    assert moved.status_code == 200, moved.text

    async with db.get_sessionmaker()() as session:
        row = (
            await session.execute(
                select(SemanticIndexState).where(
                    SemanticIndexState.document_id == doc_id
                )
            )
        ).scalar_one()
        assert row.dirty_seq == 3
        assert row.indexed_seq == 3


# --- LLM admission quota (stage 073) -----------------------------------------


async def _fresh_quota_limiter(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[CostLimiter, int]:
    """Install one fresh limiter into both charging paths.

    Returns the limiter and the current admin user id so tests can prefill
    exactly the acting user's quota without cross-test contamination.
    """
    limiter = CostLimiter()
    monkeypatch.setattr(worker_service.worker_manager, "_cost_limiter", limiter)
    monkeypatch.setattr(documents_service, "_default_cost_limiter", limiter)
    user_id = await seeded_user_id(db.get_sessionmaker(), TEST_ADMIN_USERNAME)
    assert user_id is not None
    return limiter, user_id


def _fill_quota(limiter: CostLimiter, user_id: int) -> None:
    """Fill the user's rolling window exactly to the cap."""
    while limiter.try_admit_llm(user_id):
        pass


async def _manual_trigger_count() -> int:
    async with db.get_sessionmaker()() as session:
        count = await session.scalar(
            select(func.count())
            .select_from(Utterance)
            .where(Utterance.kind == "manual_trigger")
        )
        return int(count or 0)


async def test_quota_text_utterance_rejected_before_row(
    client: AsyncClient, engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    imported = await _import_document(client, "quota.md", "Alpha\n\nBeta\n")
    doc_id = imported["id"]
    limiter, user_id = await _fresh_quota_limiter(monkeypatch)
    _fill_quota(limiter, user_id)
    before = await _counts(engine)

    response = await client.post(
        f"/api/documents/{doc_id}/utterances",
        headers=JSON_HEADERS,
        json={"text": "typed replica"},
    )

    assert response.status_code == 429
    assert response.json()["detail"] == {"code": "quota_exceeded"}
    assert await _counts(engine) == before


async def test_quota_proofread_rejected_before_row(
    client: AsyncClient, engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    imported = await _import_document(client, "quota.md", "Alpha\n\nBeta\n")
    doc_id = imported["id"]
    limiter, user_id = await _fresh_quota_limiter(monkeypatch)
    _fill_quota(limiter, user_id)
    before = await _counts(engine)

    response = await client.post(
        f"/api/documents/{doc_id}/proofread",
        headers=JSON_HEADERS,
    )

    assert response.status_code == 429
    assert response.json()["detail"] == {"code": "quota_exceeded"}
    assert await _counts(engine) == before


async def test_quota_manual_content_update_rejected_before_rows(
    client: AsyncClient, engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    imported = await _import_document(client, "quota.md", "Alpha\n\nBeta\n")
    doc_id = imported["id"]
    v0 = imported["head_version_id"]
    limiter, user_id = await _fresh_quota_limiter(monkeypatch)
    _fill_quota(limiter, user_id)
    before = await _counts(engine)

    response = await client.put(
        f"/api/documents/{doc_id}/content",
        headers=JSON_HEADERS,
        json={"markdown": "Alpha changed\n\nBeta\n", "base_version_id": v0},
    )

    assert response.status_code == 429
    assert response.json()["detail"] == {"code": "quota_exceeded"}
    assert await _counts(engine) == before
    detail = await client.get(f"/api/documents/{doc_id}")
    assert detail.json()["head_version_id"] == v0


async def test_quota_manual_content_update_no_diff_consumes_no_quota(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    imported = await _import_document(client, "quota.md", "Alpha\n\nBeta\n")
    doc_id = imported["id"]
    v0 = imported["head_version_id"]
    limiter, user_id = await _fresh_quota_limiter(monkeypatch)
    # Exactly one unit short of the cap: a no-diff save must not consume it.
    limiter.admit_llm(user_id, LLM_QUOTA_UNITS_PER_USER_PER_HOUR - 1)

    response = await client.put(
        f"/api/documents/{doc_id}/content",
        headers=JSON_HEADERS,
        json={"markdown": "Alpha\n\nBeta\n", "base_version_id": v0},
    )

    assert response.status_code == 200, response.text
    assert await _manual_trigger_count() == 0
    # If the no-diff save had consumed the 240th unit, this admission would fail.
    assert limiter.try_admit_llm(user_id, 1) is True


async def test_quota_restore_rejected_before_rows(
    client: AsyncClient, engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    imported = await _import_document(client, "quota.md", "Original\n\nSecond\n")
    doc_id = imported["id"]
    v0 = imported["head_version_id"]
    limiter, user_id = await _fresh_quota_limiter(monkeypatch)

    # One changed version created before the quota is exhausted.
    edited = await client.put(
        f"/api/documents/{doc_id}/content",
        headers=JSON_HEADERS,
        json={"markdown": "Changed\n\nSecond\n", "base_version_id": v0},
    )
    assert edited.status_code == 200, edited.text
    v1 = edited.json()["head_version_id"]

    _fill_quota(limiter, user_id)
    before = await _counts(engine)

    response = await client.post(
        f"/api/documents/{doc_id}/restore/{v0}",
        headers=JSON_HEADERS,
        json={"base_version_id": v1},
    )

    assert response.status_code == 429
    assert response.json()["detail"] == {"code": "quota_exceeded"}
    assert await _counts(engine) == before
    detail = await client.get(f"/api/documents/{doc_id}")
    assert detail.json()["head_version_id"] == v1


async def test_quota_retry_rejected_before_mutation(
    client: AsyncClient, engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    imported = await _import_document(client, "quota.md", "Alpha\n")
    doc_id = imported["id"]
    async with db.get_sessionmaker()() as session:
        seq = await documents_service.allocate_utterance_seq(session, doc_id)
        failed = Utterance(
            document_id=doc_id,
            seq=seq,
            kind="speech",
            status="failed",
            text="failed replica",
            error_code="llm_invalid_output",
            error_detail="bad reply",
        )
        session.add(failed)
        await session.commit()
        failed_id = failed.id

    limiter, user_id = await _fresh_quota_limiter(monkeypatch)
    _fill_quota(limiter, user_id)
    before = await _counts(engine)

    response = await client.post(
        f"/api/documents/{doc_id}/utterances/{failed_id}/retry",
        headers=JSON_HEADERS,
    )

    assert response.status_code == 429
    assert response.json()["detail"] == {"code": "quota_exceeded"}
    assert await _counts(engine) == before
    async with db.get_sessionmaker()() as session:
        row = await session.get(Utterance, failed_id)
        assert row is not None
        assert row.status == "failed"
        assert row.error_code == "llm_invalid_output"
