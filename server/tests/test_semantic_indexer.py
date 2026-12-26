from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterator, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from scribe import cli, db
from scribe.db import Base, utcnow
from scribe.models import SemanticIndexState, User
from scribe.semantic import indexer as indexer_module
from scribe.semantic import notify
from scribe.semantic.errors import SemanticError
from scribe.semantic.indexer import SemanticClients, SemanticIndexer
from scribe.semantic.outbox import claim_document, mark_document_dirty
from scribe.services import documents as documents_service
from scribe.services.documents import edit_leases
from scribe.services.settings import SemanticUpdate, SettingsUpdate, update_settings

QDRANT_URL = "http://qdrant.example.test:6333"
EMBEDDING_URL = "http://embedding.example.test:11434"
COLLECTION = "scribe_documents__bgem3"
VECTOR_NAME = "ollama-bge-m3"
TEST_OWNER_USERNAME = "semantic-owner"
_UNSET_OWNER = object()


@pytest.fixture
async def engine(tmp_path: Path) -> AsyncEngine:
    eng = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'semantic-indexer.sqlite'}",
        connect_args={"timeout": 30},
    )

    @event.listens_for(eng.sync_engine, "connect")
    def _enable_sqlite_fks(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    db.set_engine(eng)
    try:
        yield eng
    finally:
        await db.dispose_engine()


@pytest.fixture
def sessions(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return db.get_sessionmaker()


@pytest.fixture(autouse=True)
def _reset() -> Iterator[None]:
    notify.reset_listeners()
    edit_leases.clear()
    yield
    notify.reset_listeners()
    edit_leases.clear()


class FakeClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.current = start if start is not None else utcnow()

    def __call__(self) -> datetime:
        return self.current

    def advance(self, seconds: float) -> None:
        self.current = self.current + timedelta(seconds=seconds)


class FakeEmbedder:
    def __init__(
        self,
        *,
        dim: int = 3,
        error: Exception | None = None,
        callback: Callable[[list[str]], Awaitable[Any] | Any] | None = None,
    ) -> None:
        self.dim = dim
        self.error = error
        self.callback = callback
        self.calls: list[list[str]] = []

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        batch = list(texts)
        self.calls.append(batch)
        if self.callback is not None:
            result = self.callback(batch)
            if isinstance(result, Awaitable):
                await result
        if self.error is not None:
            raise self.error
        return [[1.0] * self.dim for _ in batch]


class FakeQdrant:
    def __init__(self) -> None:
        self.collections: dict[str, dict[str, Any]] = {}
        self.points: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.errors: dict[str, list[Exception]] = {}

    def _record(self, name: str, **info: Any) -> None:
        self.calls.append((name, info))
        errors = self.errors.get(name)
        if errors:
            raise errors.pop(0)

    def call_names(self) -> list[str]:
        return [name for name, _ in self.calls]

    def clear_calls(self) -> None:
        self.calls.clear()

    def seed_collection(
        self,
        *,
        size: int = 3,
        vector_name: str = VECTOR_NAME,
    ) -> None:
        self.collections[COLLECTION] = {
            "size": size,
            "vector_name": vector_name,
        }

    def add_point(
        self,
        point_id: str,
        *,
        document_id: int,
        vector: list[float] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        if not self.collections:
            self.seed_collection(size=len(vector or [1.0, 1.0, 1.0]))
        point_payload = dict(payload or {})
        point_payload.setdefault("document_id", document_id)
        self.points[point_id] = {
            "id": point_id,
            "vector": {
                self.collections[COLLECTION]["vector_name"]: vector
                if vector is not None
                else [1.0, 1.0, 1.0]
            },
            "payload": point_payload,
        }

    async def collection_vector_size(
        self, collection: str, vector_name: str
    ) -> int:
        self._record("collection_vector_size", collection=collection)
        info = self.collections.get(collection)
        if info is None:
            raise SemanticError("collection_missing")
        if info["vector_name"] != vector_name:
            raise SemanticError("vector_missing")
        return int(info["size"])

    async def create_collection(
        self, collection: str, vector_name: str, size: int
    ) -> None:
        self._record(
            "create_collection",
            collection=collection,
            vector_name=vector_name,
            size=size,
        )
        self.collections[collection] = {
            "size": size,
            "vector_name": vector_name,
        }

    async def ensure_payload_index(
        self, collection: str, field_name: str = "document_id"
    ) -> None:
        self._record(
            "ensure_payload_index",
            collection=collection,
            field_name=field_name,
        )

    async def upsert(
        self, collection: str, points: Sequence[dict[str, Any]]
    ) -> None:
        self._record("upsert", collection=collection, count=len(points))
        if collection not in self.collections:
            raise SemanticError("collection_missing")
        for point in points:
            stored = {
                "id": str(point["id"]),
                "vector": dict(point["vector"]),
                "payload": dict(point["payload"]),
            }
            self.points[stored["id"]] = stored

    async def scroll_document(
        self, collection: str, document_id: int
    ) -> list[dict[str, Any]]:
        self._record(
            "scroll_document",
            collection=collection,
            document_id=document_id,
        )
        if collection not in self.collections:
            raise SemanticError("collection_missing")
        return [
            {"id": point["id"], "payload": dict(point["payload"])}
            for point in self.points.values()
            if point["payload"].get("document_id") == document_id
        ]

    async def delete_points(
        self, collection: str, ids: Sequence[Any]
    ) -> None:
        self._record(
            "delete_points", collection=collection, ids=[str(item) for item in ids]
        )
        if collection not in self.collections:
            raise SemanticError("collection_missing")
        for point_id in ids:
            self.points.pop(str(point_id), None)

    async def delete_document(self, collection: str, document_id: int) -> None:
        self._record(
            "delete_document", collection=collection, document_id=document_id
        )
        if collection not in self.collections:
            raise SemanticError("collection_missing")
        for point_id, point in list(self.points.items()):
            if point["payload"].get("document_id") == document_id:
                self.points.pop(point_id, None)

    async def set_document_payload(
        self,
        collection: str,
        document_id: int,
        payload: dict[str, Any],
    ) -> None:
        self._record(
            "set_document_payload",
            collection=collection,
            document_id=document_id,
            payload_keys=sorted(payload),
        )
        if collection not in self.collections:
            raise SemanticError("collection_missing")
        for point in self.points.values():
            if point["payload"].get("document_id") == document_id:
                point["payload"].update(payload)

    async def scroll_document_ids(self, collection: str) -> list[int]:
        self._record("scroll_document_ids", collection=collection)
        if collection not in self.collections:
            raise SemanticError("collection_missing")
        ids: list[int] = []
        seen: set[int] = set()
        for point in self.points.values():
            doc_id = point["payload"].get("document_id")
            if isinstance(doc_id, int) and doc_id not in seen:
                seen.add(doc_id)
                ids.append(doc_id)
        return ids


async def _set_semantic(
    sessions: async_sessionmaker[AsyncSession],
    *,
    enabled: bool = True,
    indexing: bool = True,
    debounce: int = 1,
) -> None:
    async with sessions() as session:
        await update_settings(
            session,
            SettingsUpdate(
                semantic=SemanticUpdate(
                    enabled=enabled,
                    indexing_enabled=indexing,
                    qdrant_url=QDRANT_URL,
                    embedding_base_url=EMBEDDING_URL,
                    index_collection=COLLECTION,
                    index_vector_name=VECTOR_NAME,
                    index_debounce_s=debounce,
                )
            ),
        )


async def _ensure_owner(
    sessions: async_sessionmaker[AsyncSession],
    *,
    username: str = TEST_OWNER_USERNAME,
) -> int:
    async with sessions() as session:
        user = await session.scalar(
            select(User).where(User.username == username)
        )
        if user is None:
            user = User(username=username, password_hash=None)
            session.add(user)
        await session.commit()
        return int(user.id)


async def _import_doc(
    sessions: async_sessionmaker[AsyncSession],
    markdown: str = "# One\n\nAlpha\n\n# Two\n\nBeta\n",
    *,
    title: str = "Doc",
    owner_id: Any = _UNSET_OWNER,
) -> int:
    if owner_id is _UNSET_OWNER:
        owner_id = await _ensure_owner(sessions)
    async with sessions() as session:
        doc = await documents_service.import_document(
            session,
            filename="doc.md",
            content=markdown,
            title=title,
            owner_id=owner_id,
        )
        return int(doc.id)


async def _state(
    sessions: async_sessionmaker[AsyncSession], doc_id: int
) -> SemanticIndexState:
    async with sessions() as session:
        state = await session.get(SemanticIndexState, doc_id)
        assert state is not None
        return state


async def _state_or_none(
    sessions: async_sessionmaker[AsyncSession], doc_id: int
) -> SemanticIndexState | None:
    async with sessions() as session:
        return await session.get(SemanticIndexState, doc_id)


async def _mark(
    sessions: async_sessionmaker[AsyncSession],
    doc_id: int,
    clock: FakeClock,
) -> None:
    async with sessions() as session:
        await mark_document_dirty(
            session, doc_id, create_if_enabled=False, force=True, now=clock()
        )
        await session.commit()


def _indexer(
    sessions: async_sessionmaker[AsyncSession],
    qdrant: FakeQdrant,
    embedder: FakeEmbedder,
    clock: FakeClock,
) -> SemanticIndexer:
    return SemanticIndexer(
        sessionmaker=sessions,
        clients_factory=lambda semantic: SemanticClients(embedder, qdrant),
        clock=clock,
    )


async def test_full_reconcile_creates_collection_upserts_and_completes(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions)
    clock.advance(2)
    qdrant = FakeQdrant()
    embedder = FakeEmbedder(dim=3)
    idx = _indexer(sessions, qdrant, embedder, clock)

    assert await idx.process_due_once()
    assert qdrant.call_names() == [
        "collection_vector_size",
        "create_collection",
        "ensure_payload_index",
        "ensure_payload_index",
        "upsert",
    ]
    ensure_fields = [
        info["field_name"]
        for name, info in qdrant.calls
        if name == "ensure_payload_index"
    ]
    assert ensure_fields == ["document_id", "owner_id"]
    assert qdrant.collections[COLLECTION] == {
        "size": 3,
        "vector_name": VECTOR_NAME,
    }
    assert len(embedder.calls) == 1 and len(embedder.calls[0]) == 2
    assert len(qdrant.points) == 2
    owner_id = await _ensure_owner(sessions)
    payloads = [point["payload"] for point in qdrant.points.values()]
    assert all(payload["source"] == "scribe" for payload in payloads)
    assert all(payload["document_id"] == doc_id for payload in payloads)
    assert all(payload["owner_id"] == owner_id for payload in payloads)
    assert all(payload["title"] == "Doc" for payload in payloads)
    assert all(payload["version_seq"] == 0 for payload in payloads)
    assert all(payload["chunk_key"] for payload in payloads)
    assert all(payload["content_hash"] for payload in payloads)
    assert all(payload["text"] for payload in payloads)
    assert all("indexed_at" in payload for payload in payloads)
    state = await _state(sessions, doc_id)
    assert state.dirty_seq == 1
    assert state.indexed_seq == 1
    assert state.cleanup_seq == 1
    assert state.first_dirty_at is None
    assert state.last_dirty_at is None
    assert state.last_success_at is not None
    assert state.claim_token is None
    assert not await idx.process_due_once()


async def test_repeated_reconcile_is_idempotent_with_no_extra_writes(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions)
    clock.advance(2)
    qdrant = FakeQdrant()
    embedder = FakeEmbedder(dim=3)
    idx = _indexer(sessions, qdrant, embedder, clock)
    assert await idx.process_due_once()

    await _mark(sessions, doc_id, clock)
    clock.advance(2)
    qdrant.clear_calls()
    embedder.calls.clear()
    assert await idx.process_due_once()
    assert embedder.calls == []
    names = qdrant.call_names()
    assert "upsert" not in names
    assert "delete_points" not in names
    assert "set_document_payload" not in names
    assert "create_collection" not in names
    assert names == ["collection_vector_size", "scroll_document"]
    state = await _state(sessions, doc_id)
    assert state.indexed_seq == state.dirty_seq == 2


async def test_changed_and_removed_chunks_embed_and_delete_correctly(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions)
    clock.advance(2)
    qdrant = FakeQdrant()
    embedder = FakeEmbedder(dim=3)
    idx = _indexer(sessions, qdrant, embedder, clock)
    assert await idx.process_due_once()
    initial_ids = set(qdrant.points)

    async with sessions() as session:
        doc = await documents_service.get_document(session, doc_id)
        assert doc.head_version_id is not None
        await documents_service.update_document_content(
            session,
            doc_id,
            "# One\n\nAlpha changed\n\n# Two\n\nBeta",
            doc.head_version_id,
        )
    clock.advance(2)
    qdrant.clear_calls()
    embedder.calls.clear()
    assert await idx.process_due_once()
    assert len(embedder.calls) == 1 and len(embedder.calls[0]) == 1
    assert qdrant.call_names().count("upsert") == 1
    assert "delete_points" not in qdrant.call_names()
    assert set(qdrant.points) == initial_ids

    async with sessions() as session:
        doc = await documents_service.get_document(session, doc_id)
        assert doc.head_version_id is not None
        await documents_service.update_document_content(
            session,
            doc_id,
            "# One\n\nAlpha changed 2",
            doc.head_version_id,
        )
    clock.advance(2)
    qdrant.clear_calls()
    embedder.calls.clear()
    assert await idx.process_due_once()
    assert len(embedder.calls) == 1 and len(embedder.calls[0]) == 1
    assert "delete_points" in qdrant.call_names()
    assert len(qdrant.points) == 1
    assert len(initial_ids) == 2
    state = await _state(sessions, doc_id)
    assert state.indexed_seq == state.dirty_seq == 3


async def test_missing_document_deletes_points_by_filter(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions)
    clock.advance(2)
    qdrant = FakeQdrant()
    embedder = FakeEmbedder(dim=3)
    idx = _indexer(sessions, qdrant, embedder, clock)
    assert await idx.process_due_once()
    assert len(qdrant.points) == 2
    async with sessions() as session:
        await documents_service.delete_document(session, doc_id)
    clock.advance(2)
    qdrant.clear_calls()
    assert await idx.process_due_once()
    assert "delete_document" in qdrant.call_names()
    assert qdrant.points == {}
    state = await _state(sessions, doc_id)
    assert state.indexed_seq == state.cleanup_seq == state.dirty_seq


async def test_owner_index_ensure_cache_is_keyed_by_backend_and_collection(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions)
    clock.advance(2)
    backend_a = FakeQdrant()
    backend_b = FakeQdrant()
    backend_b.seed_collection(size=3)
    backends = {
        QDRANT_URL: backend_a,
        "http://other-qdrant.example.test:6333": backend_b,
    }
    embedder = FakeEmbedder(dim=3)

    def factory(semantic: Any) -> SemanticClients:
        return SemanticClients(embedder, backends[semantic.qdrant_url])

    idx = SemanticIndexer(
        sessionmaker=sessions,
        clients_factory=factory,
        clock=clock,
    )
    assert await idx.process_due_once()
    assert backend_a.call_names() == [
        "collection_vector_size",
        "create_collection",
        "ensure_payload_index",
        "ensure_payload_index",
        "upsert",
    ]
    assert backend_b.calls == []

    # Same backend+collection: cached success avoids a redundant ensure.
    await _mark(sessions, doc_id, clock)
    clock.advance(2)
    backend_a.clear_calls()
    embedder.calls.clear()
    assert await idx.process_due_once()
    assert backend_a.call_names() == [
        "collection_vector_size",
        "scroll_document",
    ]

    # Runtime settings change to a different backend with the same
    # collection name: the owner index must be ensured on backend B before
    # its first upsert.
    async with sessions() as session:
        await update_settings(
            session,
            SettingsUpdate(
                semantic=SemanticUpdate(
                    qdrant_url="http://other-qdrant.example.test:6333"
                )
            ),
        )
    await _mark(sessions, doc_id, clock)
    clock.advance(2)
    backend_b.clear_calls()
    embedder.calls.clear()
    assert await idx.process_due_once()
    assert backend_b.call_names() == [
        "collection_vector_size",
        "scroll_document",
        "ensure_payload_index",
        "upsert",
    ]
    ensure_indices = [
        index
        for index, (name, info) in enumerate(backend_b.calls)
        if name == "ensure_payload_index"
    ]
    assert len(ensure_indices) == 1
    ensure_index = ensure_indices[0]
    assert backend_b.calls[ensure_index][1] == {
        "collection": COLLECTION,
        "field_name": "owner_id",
    }
    first_upsert_index = backend_b.call_names().index("upsert")
    assert ensure_index < first_upsert_index
    owner_id = await _ensure_owner(sessions)
    assert all(
        point["payload"]["owner_id"] == owner_id
        for point in backend_b.points.values()
    )


async def test_owner_index_ensure_failure_is_retryable_and_blocks_upsert(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions)
    clock.advance(2)
    qdrant = FakeQdrant()
    qdrant.seed_collection(size=3)
    embedder = FakeEmbedder(dim=3)
    idx = _indexer(sessions, qdrant, embedder, clock)
    qdrant.errors["ensure_payload_index"] = [SemanticError("timeout")]
    assert await idx.process_due_once()
    state = await _state(sessions, doc_id)
    assert state.indexed_seq == 0
    assert state.attempts == 1
    assert state.last_error_code == "timeout"
    assert state.next_attempt_at is not None
    assert "upsert" not in qdrant.call_names()
    assert qdrant.points == {}

    clock.advance(10)
    qdrant.clear_calls()
    embedder.calls.clear()
    assert await idx.process_due_once()
    names = qdrant.call_names()
    assert names.count("ensure_payload_index") == 1
    ensure_index = names.index("ensure_payload_index")
    assert qdrant.calls[ensure_index][1] == {
        "collection": COLLECTION,
        "field_name": "owner_id",
    }
    assert "upsert" in names
    assert ensure_index < names.index("upsert")
    assert len(qdrant.points) == 2
    owner_id = await _ensure_owner(sessions)
    assert all(
        point["payload"]["owner_id"] == owner_id
        for point in qdrant.points.values()
    )
    state = await _state(sessions, doc_id)
    assert state.indexed_seq == state.dirty_seq == 1


@pytest.mark.parametrize(
    "corrupt_owner",
    ["missing", "mismatched"],
)
async def test_legacy_points_without_owner_are_repaired_without_reembedding(
    sessions: async_sessionmaker[AsyncSession],
    corrupt_owner: str,
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions)
    clock.advance(2)
    qdrant = FakeQdrant()
    embedder = FakeEmbedder(dim=3)
    idx = _indexer(sessions, qdrant, embedder, clock)
    assert await idx.process_due_once()
    owner_id = await _ensure_owner(sessions)
    assert len(qdrant.points) == 2

    for point in qdrant.points.values():
        if corrupt_owner == "missing":
            point["payload"].pop("owner_id", None)
        else:
            point["payload"]["owner_id"] = owner_id + 100
    await _mark(sessions, doc_id, clock)
    clock.advance(2)
    qdrant.clear_calls()
    embedder.calls.clear()
    assert await idx.process_due_once()
    assert embedder.calls == []
    names = qdrant.call_names()
    assert "upsert" not in names
    assert "delete_points" not in names
    assert "create_collection" not in names
    assert "set_document_payload" in names
    payload_calls = [
        info for name, info in qdrant.calls if name == "set_document_payload"
    ]
    assert payload_calls[0]["payload_keys"] == sorted(
        ["version_id", "version_seq", "title", "updated_at", "owner_id"]
    )
    assert all(
        point["payload"]["owner_id"] == owner_id
        for point in qdrant.points.values()
    )
    state = await _state(sessions, doc_id)
    assert state.indexed_seq == state.dirty_seq == 2


async def test_null_owned_document_is_not_indexed_and_points_removed(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions, owner_id=None)
    clock.advance(2)
    qdrant = FakeQdrant()
    qdrant.seed_collection(size=3)
    qdrant.add_point("legacy-1", document_id=doc_id, payload={"title": "Doc"})
    embedder = FakeEmbedder(dim=3)
    idx = _indexer(sessions, qdrant, embedder, clock)
    assert await idx.process_due_once()
    assert embedder.calls == []
    names = qdrant.call_names()
    assert "upsert" not in names
    assert "create_collection" not in names
    assert "delete_document" in names
    assert qdrant.points == {}
    state = await _state(sessions, doc_id)
    assert state.indexed_seq == state.dirty_seq == 1
    assert state.last_success_at is not None

    await _mark(sessions, doc_id, clock)
    clock.advance(2)
    qdrant.clear_calls()
    assert await idx.process_due_once()
    assert "delete_document" in qdrant.call_names()
    assert embedder.calls == []
    state = await _state(sessions, doc_id)
    assert state.indexed_seq == state.dirty_seq == 2


async def test_cleanup_null_owned_document_deletes_points(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions, owner_id=None)
    clock.advance(2)
    qdrant = FakeQdrant()
    qdrant.seed_collection(size=3)
    qdrant.add_point("legacy-1", document_id=doc_id, payload={"title": "Doc"})
    await _set_semantic(sessions, enabled=True, indexing=False, debounce=1)
    embedder = FakeEmbedder(dim=3)
    idx = _indexer(sessions, qdrant, embedder, clock)
    assert await idx.process_due_once()
    assert embedder.calls == []
    assert "delete_document" in qdrant.call_names()
    assert "upsert" not in qdrant.call_names()
    assert qdrant.points == {}
    state = await _state(sessions, doc_id)
    assert state.cleanup_seq == state.dirty_seq == 1
    assert state.indexed_seq == 0


async def test_tombstone_reconcile_still_deletes_original_after_replacement(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_a = await _import_doc(sessions, "# A\n\nAlpha", title="A")
    doc_b = await _import_doc(sessions, "# B\n\nBeta", title="B")
    assert doc_b > doc_a
    clock.advance(2)
    qdrant = FakeQdrant()
    embedder = FakeEmbedder(dim=3)
    idx = _indexer(sessions, qdrant, embedder, clock)
    assert await idx.process_due_once()
    assert await idx.process_due_once()
    assert not await idx.process_due_once()
    assert {point["payload"]["document_id"] for point in qdrant.points.values()} == {
        doc_a,
        doc_b,
    }

    await _set_semantic(sessions, enabled=True, indexing=False, debounce=1)
    async with sessions() as session:
        await documents_service.delete_document(session, doc_b)
    async with sessions() as session:
        replacement = await documents_service.create_document(session, "Replacement")
        replacement_id = int(replacement.id)
    assert replacement_id > max(doc_a, doc_b)
    assert replacement_id == doc_b + 1
    async with sessions() as session:
        await documents_service.update_document_title(
            session, replacement_id, "Renamed replacement"
        )
    assert await _state_or_none(sessions, replacement_id) is None
    async with sessions() as session:
        replacement = await documents_service.get_document(session, replacement_id)
        assert replacement.head_version_id is not None
        await documents_service.update_document_content(
            session,
            replacement_id,
            "Replacement content edited while indexing is disabled",
            replacement.head_version_id,
        )
    assert await _state_or_none(sessions, replacement_id) is None

    await _set_semantic(sessions, enabled=True, indexing=True, debounce=1)
    clock.advance(2)
    qdrant.clear_calls()
    embedder.calls.clear()
    assert await idx.process_due_once()
    delete_calls = [
        info for name, info in qdrant.calls if name == "delete_document"
    ]
    assert delete_calls == [
        {"collection": COLLECTION, "document_id": doc_b}
    ]
    assert embedder.calls == []
    assert "upsert" not in qdrant.call_names()
    assert {point["payload"]["document_id"] for point in qdrant.points.values()} == {
        doc_a,
    }
    state_b = await _state(sessions, doc_b)
    assert state_b.indexed_seq == state_b.cleanup_seq == state_b.dirty_seq == 2
    assert await _state_or_none(sessions, replacement_id) is None


async def test_dimension_mismatch_writes_nothing_and_retries(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions)
    clock.advance(2)
    qdrant = FakeQdrant()
    qdrant.seed_collection(size=4)
    embedder = FakeEmbedder(dim=3)
    idx = _indexer(sessions, qdrant, embedder, clock)
    assert await idx.process_due_once()
    names = qdrant.call_names()
    assert "upsert" not in names
    assert "delete_points" not in names
    assert "delete_document" not in names
    assert "set_document_payload" not in names
    assert "create_collection" not in names
    state = await _state(sessions, doc_id)
    assert state.indexed_seq == 0
    assert state.attempts == 1
    assert state.last_error_code == "dimension_mismatch"
    assert state.next_attempt_at is not None

    clock.advance(10)
    qdrant.clear_calls()
    qdrant.collections[COLLECTION]["vector_name"] = "wrong-vector"
    assert await idx.process_due_once()
    assert "upsert" not in qdrant.call_names()
    state = await _state(sessions, doc_id)
    assert state.last_error_code == "dimension_mismatch"
    assert state.indexed_seq == 0


async def test_cleanup_title_change_deletes_stale_title_points_without_writes(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions)
    clock.advance(2)
    qdrant = FakeQdrant()
    embedder = FakeEmbedder(dim=3)
    idx = _indexer(sessions, qdrant, embedder, clock)
    assert await idx.process_due_once()
    last_success = (await _state(sessions, doc_id)).last_success_at

    await _set_semantic(sessions, enabled=True, indexing=False)
    async with sessions() as session:
        await documents_service.update_document_title(session, doc_id, "Renamed")
    qdrant.clear_calls()
    embedder.calls.clear()
    assert await idx.process_due_once()
    assert embedder.calls == []
    names = qdrant.call_names()
    assert "upsert" not in names
    assert "set_document_payload" not in names
    assert "create_collection" not in names
    assert "delete_points" in names
    assert qdrant.points == {}
    state = await _state(sessions, doc_id)
    assert state.cleanup_seq == state.dirty_seq == 2
    assert state.indexed_seq == 1
    assert state.last_success_at == last_success
    assert state.first_dirty_at is not None


async def test_cleanup_removes_changed_removed_and_keeps_unchanged(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(
        sessions, "# One\n\nAlpha\n\n# Two\n\nBeta\n\n# Three\n\nGamma"
    )
    clock.advance(2)
    qdrant = FakeQdrant()
    embedder = FakeEmbedder(dim=3)
    idx = _indexer(sessions, qdrant, embedder, clock)
    assert await idx.process_due_once()
    assert len(qdrant.points) == 3
    await _set_semantic(sessions, enabled=True, indexing=False)

    async with sessions() as session:
        doc = await documents_service.get_document(session, doc_id)
        assert doc.head_version_id is not None
        await documents_service.update_document_content(
            session,
            doc_id,
            "# One\n\nAlpha changed\n\n# Two\n\nBeta",
            doc.head_version_id,
        )
    qdrant.clear_calls()
    embedder.calls.clear()
    assert await idx.process_due_once()
    assert embedder.calls == []
    names = qdrant.call_names()
    assert "upsert" not in names
    assert "set_document_payload" not in names
    assert "create_collection" not in names
    assert qdrant.call_names().count("delete_points") == 1
    assert len(qdrant.points) == 1
    remaining = next(iter(qdrant.points.values()))
    assert remaining["payload"]["title"] == "Doc"
    state = await _state(sessions, doc_id)
    assert state.cleanup_seq == state.dirty_seq == 2
    assert state.indexed_seq == 1


async def test_cleanup_missing_collection_counts_clean_and_does_not_create(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions)
    await _set_semantic(sessions, enabled=True, indexing=False)
    await _mark(sessions, doc_id, clock)
    qdrant = FakeQdrant()
    embedder = FakeEmbedder(dim=3)
    idx = _indexer(sessions, qdrant, embedder, clock)
    assert await idx.process_due_once()
    assert embedder.calls == []
    assert "create_collection" not in qdrant.call_names()
    assert "upsert" not in qdrant.call_names()
    assert "delete_document" not in qdrant.call_names()
    state = await _state(sessions, doc_id)
    assert state.cleanup_seq == state.dirty_seq == 2
    assert state.indexed_seq == 0
    assert state.last_success_at is None


async def test_cleanup_missing_document_deletes_by_filter_and_preserves_indexed(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions)
    clock.advance(2)
    qdrant = FakeQdrant()
    embedder = FakeEmbedder(dim=3)
    idx = _indexer(sessions, qdrant, embedder, clock)
    assert await idx.process_due_once()
    last_success = (await _state(sessions, doc_id)).last_success_at
    await _set_semantic(sessions, enabled=True, indexing=False)
    async with sessions() as session:
        await documents_service.delete_document(session, doc_id)
    qdrant.clear_calls()
    embedder.calls.clear()
    assert await idx.process_due_once()
    assert "delete_document" in qdrant.call_names()
    assert embedder.calls == []
    assert "upsert" not in qdrant.call_names()
    assert "set_document_payload" not in qdrant.call_names()
    assert qdrant.points == {}
    state = await _state(sessions, doc_id)
    assert state.cleanup_seq == state.dirty_seq == 2
    assert state.indexed_seq == 1
    assert state.last_success_at == last_success


async def test_master_disabled_makes_zero_outbound_calls_and_keeps_row(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions)
    await _set_semantic(sessions, enabled=False, indexing=False)
    qdrant = FakeQdrant()
    embedder = FakeEmbedder(dim=3)
    idx = _indexer(sessions, qdrant, embedder, clock)
    assert not await idx.process_due_once()
    assert await idx.startup_sweep() == 0
    assert qdrant.calls == []
    assert embedder.calls == []
    state = await _state(sessions, doc_id)
    assert state.dirty_seq == 1
    assert state.indexed_seq == 0


async def test_retry_backoff_persists_across_restart_and_success_clears(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=2)
    doc_id = await _import_doc(sessions)
    clock.advance(3)
    qdrant = FakeQdrant()
    failing = FakeEmbedder(error=SemanticError("timeout"))
    idx = _indexer(sessions, qdrant, failing, clock)
    assert await idx.process_due_once()
    state = await _state(sessions, doc_id)
    assert state.attempts == 1
    assert state.last_error_code == "timeout"
    assert state.indexed_seq == 0
    assert state.next_attempt_at is not None

    qdrant.clear_calls()
    assert not await idx.process_due_once()
    assert qdrant.calls == []
    assert len(failing.calls) == 1

    restarted = _indexer(sessions, qdrant, FakeEmbedder(dim=3), clock)
    clock.advance(3)
    assert await restarted.process_due_once()
    state = await _state(sessions, doc_id)
    assert state.indexed_seq == state.dirty_seq == 1
    assert state.attempts == 0
    assert state.last_error_code is None
    assert state.next_attempt_at is None


async def test_retry_never_drops_work_and_backoff_caps_at_300s(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=10)
    doc_id = await _import_doc(sessions)
    clock.advance(20)
    qdrant = FakeQdrant()
    embedder = FakeEmbedder(error=SemanticError("timeout"))
    idx = _indexer(sessions, qdrant, embedder, clock)
    for _ in range(10):
        assert await idx.process_due_once()
        state = await _state(sessions, doc_id)
        assert state.indexed_seq == 0
        assert state.dirty_seq == 1
        assert state.next_attempt_at is not None
        delay = (state.next_attempt_at.replace(tzinfo=UTC) - clock()).total_seconds()
        if state.attempts >= 9:
            assert delay == pytest.approx(300.0, abs=0.01)
        clock.advance(delay + 0.1)
    state = await _state(sessions, doc_id)
    assert state.attempts == 10
    assert state.last_error_code == "timeout"


async def test_post_upsert_failure_is_idempotent_on_retry(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions)
    clock.advance(2)
    qdrant = FakeQdrant()
    embedder = FakeEmbedder(dim=3)
    idx = _indexer(sessions, qdrant, embedder, clock)
    assert await idx.process_due_once()
    async with sessions() as session:
        doc = await documents_service.get_document(session, doc_id)
        assert doc.head_version_id is not None
        await documents_service.update_document_content(
            session,
            doc_id,
            "# One\n\nAlpha changed",
            doc.head_version_id,
        )
    qdrant.errors["delete_points"] = [SemanticError("timeout")]
    clock.advance(2)
    qdrant.clear_calls()
    embedder.calls.clear()
    assert await idx.process_due_once()
    state = await _state(sessions, doc_id)
    assert state.indexed_seq == 1
    assert state.attempts == 1
    assert state.last_error_code == "timeout"
    assert len(qdrant.points) == 2

    clock.advance(5)
    qdrant.clear_calls()
    embedder.calls.clear()
    assert await idx.process_due_once()
    assert embedder.calls == []
    assert "upsert" not in qdrant.call_names()
    assert len(qdrant.points) == 1
    state = await _state(sessions, doc_id)
    assert state.indexed_seq == state.dirty_seq == 2
    assert state.attempts == 0


async def test_cancellation_releases_claim_and_never_marks_success(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions)
    clock.advance(2)
    qdrant = FakeQdrant()

    async def cancel_embed(_texts: list[str]) -> None:
        raise asyncio.CancelledError

    embedder = FakeEmbedder(callback=cancel_embed)
    idx = _indexer(sessions, qdrant, embedder, clock)
    with pytest.raises(asyncio.CancelledError):
        await idx.process_due_once()
    state = await _state(sessions, doc_id)
    assert state.indexed_seq == 0
    assert state.claim_token is None
    assert state.next_attempt_at is None


async def test_mutation_during_reconcile_prevents_stale_completion(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions)
    clock.advance(2)
    qdrant = FakeQdrant()

    async def mutate_title(_texts: list[str]) -> None:
        async with sessions() as session:
            await documents_service.update_document_title(
                session, doc_id, "Changed mid-index"
            )

    embedder = FakeEmbedder(dim=3, callback=mutate_title)
    idx = _indexer(sessions, qdrant, embedder, clock)
    assert await idx.process_due_once()
    state = await _state(sessions, doc_id)
    assert state.dirty_seq == 2
    assert state.indexed_seq == 0
    assert state.claim_token is None
    assert "upsert" not in qdrant.call_names()

    clock.advance(2)
    qdrant.clear_calls()
    embedder.callback = None
    assert await idx.process_due_once()
    state = await _state(sessions, doc_id)
    assert state.indexed_seq == state.dirty_seq == 2


async def test_expired_lease_is_reclaimed_by_next_consumer(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions)
    async with sessions() as session:
        token = await claim_document(
            session,
            doc_id,
            target_seq=1,
            mode="full",
            now=clock() - timedelta(seconds=500),
            lease_seconds=120,
        )
        assert token is not None
        await session.commit()
    clock.advance(2)
    qdrant = FakeQdrant()
    embedder = FakeEmbedder(dim=3)
    idx = _indexer(sessions, qdrant, embedder, clock)
    assert await idx.process_due_once()
    state = await _state(sessions, doc_id)
    assert state.indexed_seq == state.dirty_seq == 1
    assert state.claim_token is None


async def test_startup_recovery_and_sweep_force_marks_only_qdrant_ids(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    # Create documents while disabled/untracked.
    await _set_semantic(sessions, enabled=False, indexing=False)
    doc_a = await _import_doc(sessions, "Alpha", title="A")
    doc_b = await _import_doc(sessions, "Beta", title="B")
    await _set_semantic(sessions, debounce=1)
    qdrant = FakeQdrant()
    qdrant.seed_collection(size=3)
    qdrant.add_point("p-a", document_id=doc_a, payload={"title": "A"})
    qdrant.add_point("p-orphan", document_id=999999, payload={"title": "Orphan"})
    embedder = FakeEmbedder(dim=3)
    idx = _indexer(sessions, qdrant, embedder, clock)
    await _mark(sessions, doc_a, clock)  # A already dirty; force increments again.
    dirty_a_before = (await _state(sessions, doc_a)).dirty_seq

    marked = await idx.startup_sweep()
    assert marked == 2
    assert (await _state(sessions, doc_a)).dirty_seq == dirty_a_before + 1
    assert (await _state(sessions, 999999)).dirty_seq == 1
    async with sessions() as session:
        assert await session.get(SemanticIndexState, doc_b) is None
    assert qdrant.call_names().count("scroll_document_ids") == 1
    assert "upsert" not in qdrant.call_names()

    # Dirty rows are recoverable from the durable table without notifications.
    recovered = await idx.recover()
    assert doc_a in recovered
    assert 999999 in recovered
    assert doc_b not in recovered


async def test_startup_sweep_failure_does_not_raise_or_block_startup(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    await _set_semantic(sessions, debounce=1)
    qdrant = FakeQdrant()
    qdrant.errors["scroll_document_ids"] = [SemanticError("connect_error")]
    idx = _indexer(sessions, qdrant, FakeEmbedder(dim=3), FakeClock())
    assert await idx.startup_sweep() == 0
    assert await idx.recover() == []


async def test_runner_start_recovery_and_shutdown_are_deterministic(
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions)
    clock.advance(2)
    qdrant = FakeQdrant()
    embedder = FakeEmbedder(dim=3)

    async def fake_sleep(_delay: float) -> None:
        await asyncio.sleep(0.01)

    idx = SemanticIndexer(
        sessionmaker=sessions,
        clients_factory=lambda semantic: SemanticClients(embedder, qdrant),
        clock=clock,
        sleep=fake_sleep,
        poll_interval=0.01,
    )
    idx.start()
    for _ in range(100):
        state = await _state(sessions, doc_id)
        if state.indexed_seq == 1:
            break
        await asyncio.sleep(0.01)
    await idx.shutdown()
    state = await _state(sessions, doc_id)
    assert state.indexed_seq == 1
    assert notify.listener_count() == 0


async def test_cli_dry_run_is_pure_and_reports_counts(
    sessions: async_sessionmaker[AsyncSession],
    engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions, "# One\n\nAlpha")
    qdrant = FakeQdrant()
    embedder = FakeEmbedder(dim=3)
    monkeypatch.setattr(
        indexer_module,
        "create_semantic_clients",
        lambda semantic: SemanticClients(embedder, qdrant),
    )
    # Apply once to populate index; then add a stale point.
    assert cli.main(["reindex-semantic", "--doc-id", str(doc_id), "--apply"]) is None
    qdrant.add_point(
        "stale-point",
        document_id=doc_id,
        payload={
            "title": "Doc",
            "chunk_key": "old",
            "content_hash": "old",
            "version_id": 0,
        },
    )
    state_before = await _state(sessions, doc_id)
    snapshot = (
        state_before.dirty_seq,
        state_before.indexed_seq,
        state_before.cleanup_seq,
        state_before.first_dirty_at,
        state_before.last_dirty_at,
        state_before.attempts,
        state_before.updated_at,
    )
    qdrant.clear_calls()
    embedder.calls.clear()
    assert cli.main(["reindex-semantic", "--doc-id", str(doc_id)]) is None
    output = capsys.readouterr().out
    assert f"doc_id={doc_id}" in output
    assert "embed=0" in output
    assert "delete=1" in output
    assert embedder.calls == []
    names = qdrant.call_names()
    assert "upsert" not in names
    assert "delete_points" not in names
    assert "set_document_payload" not in names
    assert "create_collection" not in names
    state_after = await _state(sessions, doc_id)
    assert (
        state_after.dirty_seq,
        state_after.indexed_seq,
        state_after.cleanup_seq,
        state_after.first_dirty_at,
        state_after.last_dirty_at,
        state_after.attempts,
        state_after.updated_at,
    ) == snapshot


async def test_cli_apply_guard_direct_apply_and_failure_exit_codes(
    sessions: async_sessionmaker[AsyncSession],
    engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions)
    qdrant = FakeQdrant()
    embedder = FakeEmbedder(dim=3)
    monkeypatch.setattr(
        indexer_module,
        "create_semantic_clients",
        lambda semantic: SemanticClients(embedder, qdrant),
    )

    await _set_semantic(sessions, enabled=True, indexing=False)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["reindex-semantic", "--doc-id", str(doc_id), "--apply"])
    assert exit_info.value.code == 2
    assert qdrant.calls == []
    assert embedder.calls == []
    assert (await _state(sessions, doc_id)).dirty_seq == 1

    await _set_semantic(sessions, enabled=True, indexing=True)
    assert cli.main(["reindex-semantic", "--doc-id", str(doc_id), "--apply"]) is None
    state = await _state(sessions, doc_id)
    assert state.indexed_seq == state.cleanup_seq == state.dirty_seq == 2
    assert len(qdrant.points) == 2

    await _mark(sessions, doc_id, clock)
    qdrant.points.clear()
    embedder.error = SemanticError("timeout")
    with pytest.raises(SystemExit) as failure_info:
        cli.main(["reindex-semantic", "--doc-id", str(doc_id), "--apply"])
    assert failure_info.value.code == 1
    state = await _state(sessions, doc_id)
    assert state.attempts == 1
    assert state.last_error_code == "timeout"


async def test_cli_apply_defers_when_claim_held_and_prints_deferred(
    sessions: async_sessionmaker[AsyncSession],
    engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clock = FakeClock()
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions)
    async with sessions() as session:
        held = await claim_document(
            session,
            doc_id,
            target_seq=1,
            mode="full",
            now=clock(),
            lease_seconds=3600,
        )
        assert held is not None
        await session.commit()
    qdrant = FakeQdrant()
    embedder = FakeEmbedder(dim=3)
    monkeypatch.setattr(
        indexer_module,
        "create_semantic_clients",
        lambda semantic: SemanticClients(embedder, qdrant),
    )
    monkeypatch.setattr(cli, "REINDEX_CLAIM_WAIT_TIMEOUT_S", 0.03)
    monkeypatch.setattr(cli, "REINDEX_CLAIM_WAIT_INTERVAL_S", 0.005)
    with pytest.raises(SystemExit) as defer_info:
        cli.main(["reindex-semantic", "--doc-id", str(doc_id), "--apply"])
    assert defer_info.value.code == 3
    assert "deferred" in capsys.readouterr().out
    assert embedder.calls == []
    assert "upsert" not in qdrant.call_names()
    state = await _state(sessions, doc_id)
    assert state.dirty_seq == 2
    assert state.claim_token == held
    assert state.indexed_seq == 0


async def test_cli_all_apply_processes_current_documents_and_tracked_tombstones(
    sessions: async_sessionmaker[AsyncSession],
    engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    await _set_semantic(sessions, debounce=1)
    doc_a = await _import_doc(sessions, "# A\n\nAlpha", title="A")
    doc_b = await _import_doc(sessions, "# B\n\nBeta", title="B")
    async with sessions() as session:
        owner_id = await _ensure_owner(sessions)
        doc_c = await documents_service.create_document(
            session, "C", owner_id=owner_id
        )
        doc_c_id = int(doc_c.id)
    async with sessions() as session:
        await documents_service.delete_document(session, doc_b)

    qdrant = FakeQdrant()
    embedder = FakeEmbedder(dim=3)
    monkeypatch.setattr(
        indexer_module,
        "create_semantic_clients",
        lambda semantic: SemanticClients(embedder, qdrant),
    )
    assert cli.main(["reindex-semantic", "--all", "--apply"]) is None
    state_a = await _state(sessions, doc_a)
    assert state_a.indexed_seq == state_a.cleanup_seq == state_a.dirty_seq
    state_b = await _state(sessions, doc_b)
    assert state_b.indexed_seq == state_b.cleanup_seq == state_b.dirty_seq
    state_c = await _state(sessions, doc_c_id)
    assert state_c.indexed_seq == state_c.cleanup_seq == state_c.dirty_seq == 1
    assert "delete_document" in qdrant.call_names()
    assert "upsert" in qdrant.call_names()
    output = capsys.readouterr().out
    assert f"doc_id={doc_a}" in output
    assert f"doc_id={doc_b}" in output
    assert f"doc_id={doc_c_id}" in output


async def test_cli_dry_run_transport_failure_exits_one(
    sessions: async_sessionmaker[AsyncSession],
    engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _set_semantic(sessions, debounce=1)
    doc_id = await _import_doc(sessions, "# One\n\nAlpha")
    qdrant = FakeQdrant()
    qdrant.errors["scroll_document"] = [SemanticError("connect_error")]
    monkeypatch.setattr(
        indexer_module,
        "create_semantic_clients",
        lambda semantic: SemanticClients(FakeEmbedder(dim=3), qdrant),
    )
    with pytest.raises(SystemExit) as error_info:
        cli.main(["reindex-semantic", "--doc-id", str(doc_id)])
    assert error_info.value.code == 1
