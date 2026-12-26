"""Stage 046 document REST ownership enforcement (two-user isolation)."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from conftest import seeded_user_id
from httpx import AsyncClient
from sqlalchemy import func, select

from scribe import db
from scribe.models import Document, Edit, SemanticIndexState, Utterance, Version
from scribe.services import documents as documents_service
from scribe.services import worker as worker_service

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}
NOT_FOUND_BODY = {"detail": {"code": "document_not_found"}}

USER_A_USERNAME = "owner-a"
USER_A_TOKEN = "ownership-token-a-00000000000000000000000000000"
USER_B_USERNAME = "owner-b"
USER_B_TOKEN = "ownership-token-b-00000000000000000000000000000"
MISSING_DOC_ID = 999_999
SEED_MOMENT = datetime(2026, 1, 1, tzinfo=UTC)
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
async def user_a(client_factory: Any) -> AsyncClient:
    return await client_factory(username=USER_A_USERNAME, token=USER_A_TOKEN)


@pytest.fixture
async def user_b(client_factory: Any) -> AsyncClient:
    return await client_factory(username=USER_B_USERNAME, token=USER_B_TOKEN)


async def _user_id(username: str) -> int:
    user_id = await seeded_user_id(db.get_sessionmaker(), username)
    assert user_id is not None
    return user_id


async def _create_via_rest(client: AsyncClient, title: str) -> dict[str, Any]:
    response = await client.post(
        "/api/documents", headers=JSON_HEADERS, json={"title": title}
    )
    assert response.status_code == 200, response.text
    return response.json()


async def _create_null_owned() -> int:
    """Legacy-style document created through the service without an owner."""
    async with db.get_sessionmaker()() as session:
        doc = await documents_service.create_document(session, "Legacy doc")
        return int(doc.id)


async def _owner_id(doc_id: int) -> int | None:
    async with db.get_sessionmaker()() as session:
        return await session.scalar(
            select(Document.owner_id).where(Document.id == doc_id)
        )


async def _seed_semantic_state(doc_id: int) -> None:
    """Insert a SemanticIndexState row with known dirty/claim metadata."""
    async with db.get_sessionmaker()() as session:
        session.add(
            SemanticIndexState(
                document_id=doc_id,
                dirty_seq=3,
                indexed_seq=1,
                cleanup_seq=0,
                first_dirty_at=SEED_MOMENT,
                last_dirty_at=SEED_MOMENT,
                attempts=2,
                next_attempt_at=SEED_MOMENT + timedelta(hours=1),
                last_error_code="seed_error",
                last_error_at=SEED_MOMENT,
                last_success_at=SEED_MOMENT,
                claim_token="seed-claim-token",
                claim_expires_at=SEED_MOMENT + timedelta(hours=1),
            )
        )
        await session.commit()


async def _doc_snapshot(doc_id: int) -> dict[str, Any] | None:
    async with db.get_sessionmaker()() as session:
        doc = await session.get(Document, doc_id)
        if doc is None:
            return None
        return {name: getattr(doc, name) for name in _DOC_MUTABLE_FIELDS}


async def _semantic_snapshot(doc_id: int) -> dict[str, Any] | None:
    async with db.get_sessionmaker()() as session:
        state = await session.get(SemanticIndexState, doc_id)
        if state is None:
            return None
        return {
            column.name: getattr(state, column.name)
            for column in SemanticIndexState.__table__.columns
        }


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
        }


def _endpoints() -> list[tuple[str, Callable[[AsyncClient, int], Awaitable[Any]]]]:
    return [
        ("detail", lambda c, d: c.get(f"/api/documents/{d}")),
        (
            "patch",
            lambda c, d: c.patch(
                f"/api/documents/{d}", headers=JSON_HEADERS, json={"title": "renamed"}
            ),
        ),
        (
            "delete",
            lambda c, d: c.delete(f"/api/documents/{d}", headers=JSON_HEADERS),
        ),
        ("version_read", lambda c, d: c.get(f"/api/documents/{d}/versions/1")),
        ("export", lambda c, d: c.get(f"/api/documents/{d}/export")),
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
            lambda c, d: c.delete(f"/api/documents/{d}/edit-lease", headers=JSON_HEADERS),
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


ENDPOINT_NAMES = [name for name, _ in _endpoints()]


async def test_list_isolation_two_users_and_null_rows(
    user_a: AsyncClient, user_b: AsyncClient
) -> None:
    doc_a = await _create_via_rest(user_a, "A doc")
    doc_b = await _create_via_rest(user_b, "B doc")
    null_doc = await _create_null_owned()

    list_a = (await user_a.get("/api/documents")).json()
    list_b = (await user_b.get("/api/documents")).json()

    assert [doc["id"] for doc in list_a] == [doc_a["id"]]
    assert [doc["id"] for doc in list_b] == [doc_b["id"]]
    assert null_doc not in [doc["id"] for doc in list_a + list_b]
    assert all("owner_id" not in doc for doc in list_a + list_b)


async def test_create_and_import_assign_owner(user_a: AsyncClient) -> None:
    owner = await _user_id(USER_A_USERNAME)

    created = await _create_via_rest(user_a, "Owned")
    assert "owner_id" not in created
    assert await _owner_id(created["id"]) == owner

    detail = (await user_a.get(f"/api/documents/{created['id']}")).json()
    assert "owner_id" not in detail

    imported_response = await user_a.post(
        "/api/documents/import",
        headers=JSON_HEADERS,
        json={"filename": "notes.md", "content": "Alpha\n\nBeta\n"},
    )
    assert imported_response.status_code == 200, imported_response.text
    imported = imported_response.json()
    assert "owner_id" not in imported
    assert await _owner_id(imported["id"]) == owner


async def test_copy_owned_document_owned_by_copier(user_a: AsyncClient) -> None:
    owner = await _user_id(USER_A_USERNAME)
    source = await _create_via_rest(user_a, "Source")

    copy_response = await user_a.post(
        f"/api/documents/{source['id']}/copy", headers=JSON_HEADERS
    )
    assert copy_response.status_code == 200, copy_response.text
    copy_data = copy_response.json()
    assert "owner_id" not in copy_data
    assert copy_data["id"] != source["id"]
    assert await _owner_id(copy_data["id"]) == owner


async def test_foreign_copy_returns_404_and_creates_no_document(
    user_a: AsyncClient, user_b: AsyncClient
) -> None:
    foreign = await _create_via_rest(user_b, "Foreign")
    before = await _counts()

    response = await user_a.post(
        f"/api/documents/{foreign['id']}/copy", headers=JSON_HEADERS
    )

    assert response.status_code == 404
    assert response.json() == NOT_FOUND_BODY
    assert await _counts() == before


async def test_null_owned_document_invisible_to_admin(client: AsyncClient) -> None:
    null_doc = await _create_null_owned()

    detail = await client.get(f"/api/documents/{null_doc}")
    assert detail.status_code == 404
    assert detail.json() == NOT_FOUND_BODY

    patch = await client.patch(
        f"/api/documents/{null_doc}", headers=JSON_HEADERS, json={"title": "x"}
    )
    assert patch.status_code == 404
    assert patch.json() == NOT_FOUND_BODY

    listing = (await client.get("/api/documents")).json()
    assert null_doc not in [doc["id"] for doc in listing]


async def test_utterance_paths_under_foreign_document_return_document_404(
    user_a: AsyncClient, user_b: AsyncClient
) -> None:
    foreign = await _create_via_rest(user_b, "Foreign")
    created = await user_b.post(
        f"/api/documents/{foreign['id']}/utterances",
        headers=JSON_HEADERS,
        json={"text": "hello"},
    )
    assert created.status_code == 200, created.text
    utterance_id = created.json()["utterances"][-1]["id"]

    delete_response = await user_a.delete(
        f"/api/documents/{foreign['id']}/utterances/{utterance_id}",
        headers=JSON_HEADERS,
    )
    assert delete_response.status_code == 404
    assert delete_response.json() == NOT_FOUND_BODY

    retry_response = await user_a.post(
        f"/api/documents/{foreign['id']}/utterances/{utterance_id}/retry",
        headers=JSON_HEADERS,
    )
    assert retry_response.status_code == 404
    assert retry_response.json() == NOT_FOUND_BODY


@pytest.mark.parametrize("doc_state", ["foreign", "missing", "null"])
@pytest.mark.parametrize("endpoint_name", ENDPOINT_NAMES)
async def test_document_scoped_endpoints_identical_404(
    user_a: AsyncClient,
    user_b: AsyncClient,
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
        doc_id = (await _create_via_rest(user_b, "Foreign"))["id"]
        await _seed_semantic_state(doc_id)
    elif doc_state == "null":
        doc_id = await _create_null_owned()
        await _seed_semantic_state(doc_id)
    else:
        doc_id = MISSING_DOC_ID

    endpoint = dict(_endpoints())[endpoint_name]
    before_counts = await _counts()
    before_doc = await _doc_snapshot(doc_id)
    before_semantic = await _semantic_snapshot(doc_id)

    response = await endpoint(user_a, doc_id)

    assert response.status_code == 404
    assert response.json() == NOT_FOUND_BODY
    assert wakes == []
    assert await _counts() == before_counts
    assert await _doc_snapshot(doc_id) == before_doc
    assert await _semantic_snapshot(doc_id) == before_semantic
    if doc_state == "missing":
        assert before_doc is None
        assert before_semantic is None
    if endpoint_name.startswith("lease"):
        assert not documents_service.is_edit_lease_active(doc_id)