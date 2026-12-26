import asyncio
import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from conftest import (
    TEST_ADMIN_USERNAME,
    auth_cookie,
    seed_auth_user,
    seeded_user_id,
)
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from scribe import cli
from scribe import db as db_module
from scribe.app import create_app
from scribe.config import get_settings
from scribe.db import Base
from scribe.models import SemanticIndexState
from scribe.semantic import check
from scribe.semantic import indexer as indexer_module
from scribe.semantic import retrieval as retrieval_module
from scribe.semantic.errors import SemanticError

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}


class FakeEmbedder:
    def __init__(
        self,
        dimension: int = 4,
        error: BaseException | None = None,
    ) -> None:
        self.dimension = dimension
        self.error = error
        self.calls: list[list[str]] = []

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.error is not None:
            raise self.error
        return [[0.5] * self.dimension for _ in texts]


class FakeQdrant:
    def __init__(
        self,
        *,
        version: str = "1.16.0",
        sizes: dict[tuple[str, str], int] | None = None,
        errors: dict[tuple[str, str], BaseException] | None = None,
        server_error: BaseException | None = None,
        search_hits: dict[str, list[dict[str, Any]]] | None = None,
        search_errors: dict[tuple[str, str], BaseException] | None = None,
        collection_delays: dict[tuple[str, str], float] | None = None,
    ) -> None:
        self.version = version
        self.sizes = sizes or {}
        self.errors = errors or {}
        self.server_error = server_error
        self.search_hits = search_hits or {}
        self.search_errors = search_errors or {}
        self.collection_delays = collection_delays or {}
        self.server_calls = 0
        self.size_calls: list[tuple[str, str]] = []
        self.cancelled_collections: list[tuple[str, str]] = []
        self.search_calls: list[
            tuple[str, str, int, int | None, int | None]
        ] = []
        self.search_payload_fields: list[Sequence[str] | None] = []

    async def server_info(self) -> dict[str, Any]:
        self.server_calls += 1
        if self.server_error is not None:
            raise self.server_error
        return {"version": self.version}

    async def collection_vector_size(
        self, collection: str, vector_name: str
    ) -> int:
        self.size_calls.append((collection, vector_name))
        key = (collection, vector_name)
        delay = self.collection_delays.get(key)
        if delay is not None:
            try:
                await asyncio.sleep(delay)
            except asyncio.CancelledError:
                self.cancelled_collections.append(key)
                raise
        if key in self.errors:
            raise self.errors[key]
        return self.sizes.get(key, 4)

    async def search(
        self,
        collection: str,
        vector_name: str,
        vector: list[float],
        limit: int,
        exclude_document_id: int | None = None,
        *,
        owner_id: int | None = None,
        payload_fields: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        del vector
        self.search_calls.append(
            (collection, vector_name, limit, exclude_document_id, owner_id)
        )
        self.search_payload_fields.append(payload_fields)
        key = (collection, vector_name)
        if key in self.search_errors:
            raise self.search_errors[key]
        hits = list(self.search_hits.get(collection, []))
        if owner_id is not None:
            hits = [
                hit
                for hit in hits
                if hit.get("payload", {}).get("owner_id") == owner_id
            ]
        return hits


def _install_fakes(
    monkeypatch: pytest.MonkeyPatch,
    embedder: FakeEmbedder,
    qdrant: FakeQdrant,
) -> None:
    monkeypatch.setattr(
        check, "_default_embedder", lambda _semantic: embedder
    )
    monkeypatch.setattr(check, "_default_qdrant", lambda _semantic: qdrant)


async def _configure(
    client: AsyncClient, **overrides: Any
) -> None:
    semantic: dict[str, Any] = {
        "enabled": False,
        "retrieval_enabled": False,
        "indexing_enabled": False,
        "qdrant_url": "http://qdrant.example:6333",
        "embedding_api": "ollama",
        "embedding_base_url": "http://embed.example:11434",
        "embedding_model": "bge-m3",
        "embedding_timeout_s": 2,
        "search_collections": [
            {"collection": "docs", "vector_name": "docs_vec", "enabled": True},
            {
                "collection": "disabled",
                "vector_name": "disabled_vec",
                "enabled": False,
            },
        ],
        "index_collection": "scribe_index",
        "index_vector_name": "index_vec",
        "top_k": 5,
        "max_context_chars": 4000,
        "index_debounce_s": 10,
    }
    semantic.update(overrides)
    response = await client.put(
        "/api/settings", headers=JSON_HEADERS, json={"semantic": semantic}
    )
    assert response.status_code == 200, response.text


async def _post_check(
    client: AsyncClient, payload: dict[str, Any] | None = None
) -> Any:
    return await client.post(
        "/api/semantic/check", headers=JSON_HEADERS, json=payload or {}
    )


async def test_check_happy_path_and_disabled_master(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _configure(client)
    embedder = FakeEmbedder(dimension=4)
    qdrant = FakeQdrant(version="1.16.0")
    _install_fakes(monkeypatch, embedder, qdrant)

    response = await client.post("/api/semantic/check", headers=JSON_HEADERS)
    assert response.status_code == 200
    data = response.json()
    assert data["embedding"] == {
        "ok": True,
        "dimension": 4,
        "error_code": None,
    }
    assert data["qdrant"] == {
        "ok": True,
        "version": "1.16.0",
        "error_code": None,
    }
    assert data["collections"] == [
        {
            "collection": "docs",
            "vector_name": "docs_vec",
            "role": "search",
            "exists": True,
            "vector_found": True,
            "size": 4,
            "compatible": True,
            "error_code": None,
        },
        {
            "collection": "scribe_index",
            "vector_name": "index_vec",
            "role": "index",
            "exists": True,
            "vector_found": True,
            "size": 4,
            "compatible": True,
            "error_code": None,
        },
    ]
    assert "search" not in data
    assert qdrant.size_calls == [
        ("docs", "docs_vec"),
        ("scribe_index", "index_vec"),
    ]
    assert qdrant.search_calls == []
    assert embedder.calls == [[check.EMBEDDING_TEST_TEXT]]
    assert check.EMBEDDING_TEST_TEXT not in response.text
    assert "http://qdrant.example" not in response.text
    assert "http://embed.example" not in response.text


async def test_check_embedding_timeout(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _configure(client, search_collections=[])
    embedder = FakeEmbedder(error=SemanticError("timeout"))
    qdrant = FakeQdrant()
    _install_fakes(monkeypatch, embedder, qdrant)

    response = await _post_check(client)
    assert response.status_code == 200
    data = response.json()
    assert data["embedding"] == {
        "ok": False,
        "dimension": None,
        "error_code": "timeout",
    }
    assert data["qdrant"]["ok"] is True
    assert data["collections"][0]["compatible"] is False
    assert data["collections"][0]["error_code"] == "timeout"


async def test_check_embedding_failure_preserves_probe_facts_and_precedence(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _configure(client)
    embedder = FakeEmbedder(error=SemanticError("timeout"))
    qdrant = FakeQdrant(
        errors={
            ("docs", "docs_vec"): SemanticError(
                "collection_missing", status=404
            )
        }
    )
    _install_fakes(monkeypatch, embedder, qdrant)

    response = await _post_check(client)
    data = response.json()
    docs, index_item = data["collections"]
    assert docs["exists"] is False
    assert docs["vector_found"] is False
    assert docs["compatible"] is False
    assert docs["error_code"] == "collection_missing"
    assert index_item["exists"] is True
    assert index_item["vector_found"] is True
    assert index_item["size"] == 4
    assert index_item["compatible"] is False
    assert index_item["error_code"] == "timeout"


async def test_check_partial_collection_timeout_preserves_results(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _configure(client, embedding_timeout_s=1)
    embedder = FakeEmbedder(dimension=4)
    qdrant = FakeQdrant(
        version="1.16.0",
        sizes={
            ("docs", "docs_vec"): 4,
            ("scribe_index", "index_vec"): 4,
        },
        collection_delays={("scribe_index", "index_vec"): 2.0},
    )
    _install_fakes(monkeypatch, embedder, qdrant)

    response = await _post_check(client)
    assert response.status_code == 200
    data = response.json()
    assert data["qdrant"] == {
        "ok": True,
        "version": "1.16.0",
        "error_code": None,
    }
    docs, index_item = data["collections"]
    assert docs["exists"] is True
    assert docs["vector_found"] is True
    assert docs["size"] == 4
    assert docs["compatible"] is True
    assert docs["error_code"] is None
    assert index_item["exists"] is False
    assert index_item["vector_found"] is False
    assert index_item["size"] is None
    assert index_item["compatible"] is False
    assert index_item["error_code"] == "timeout"
    assert qdrant.cancelled_collections == [("scribe_index", "index_vec")]
    assert check.semantic_check_ok(data) is False


async def test_check_qdrant_401(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _configure(client)
    embedder = FakeEmbedder()
    unauthorized = SemanticError("http_401", status=401)
    qdrant = FakeQdrant(
        server_error=unauthorized,
        errors={
            ("docs", "docs_vec"): unauthorized,
            ("scribe_index", "index_vec"): unauthorized,
        },
    )
    _install_fakes(monkeypatch, embedder, qdrant)

    response = await _post_check(client)
    assert response.status_code == 200
    data = response.json()
    assert data["embedding"]["ok"] is True
    assert data["qdrant"] == {
        "ok": False,
        "version": None,
        "error_code": "http_401",
    }
    assert len(data["collections"]) == 2
    for item in data["collections"]:
        assert item["exists"] is False
        assert item["vector_found"] is False
        assert item["compatible"] is False
        assert item["error_code"] == "http_401"


async def test_check_collection_missing(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _configure(client)
    embedder = FakeEmbedder()
    qdrant = FakeQdrant(
        errors={
            ("docs", "docs_vec"): SemanticError(
                "collection_missing", status=404
            )
        }
    )
    _install_fakes(monkeypatch, embedder, qdrant)

    response = await _post_check(client)
    data = response.json()
    search_item = data["collections"][0]
    assert search_item == {
        "collection": "docs",
        "vector_name": "docs_vec",
        "role": "search",
        "exists": False,
        "vector_found": False,
        "size": None,
        "compatible": False,
        "error_code": "collection_missing",
    }
    assert data["collections"][1]["compatible"] is True


async def test_check_vector_missing(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _configure(client)
    embedder = FakeEmbedder()
    qdrant = FakeQdrant(
        errors={
            ("docs", "docs_vec"): SemanticError("vector_missing", status=404)
        }
    )
    _install_fakes(monkeypatch, embedder, qdrant)

    response = await _post_check(client)
    item = response.json()["collections"][0]
    assert item == {
        "collection": "docs",
        "vector_name": "docs_vec",
        "role": "search",
        "exists": True,
        "vector_found": False,
        "size": None,
        "compatible": False,
        "error_code": "vector_missing",
    }


async def test_check_dimension_mismatch(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _configure(client)
    embedder = FakeEmbedder(dimension=4)
    qdrant = FakeQdrant(sizes={("docs", "docs_vec"): 8})
    _install_fakes(monkeypatch, embedder, qdrant)

    response = await _post_check(client)
    data = response.json()
    item = data["collections"][0]
    assert item["exists"] is True
    assert item["vector_found"] is True
    assert item["size"] == 8
    assert item["compatible"] is False
    assert item["error_code"] == "dimension_mismatch"
    assert qdrant.search_calls == []
    assert check.semantic_check_ok(data) is False


async def test_check_query_returns_metadata_without_text(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    await _configure(client)
    admin_id = await seeded_user_id(
        db_module.get_sessionmaker(), TEST_ADMIN_USERNAME
    )
    assert admin_id is not None
    query = "private query phrase"
    embedder = FakeEmbedder(dimension=4)
    qdrant = FakeQdrant(
        search_hits={
            "docs": [
                {
                    "score": 0.9,
                    "payload": {
                        "document_id": 1,
                        "title": "Doc One",
                        "metadata": {
                            "title": "Doc One",
                            "text": "SECRET META",
                            "extra": "SECRET EXTRA",
                        },
                        "text": "SECRET SNIPPET",
                        "chunk": "SECRET CHUNK",
                    },
                }
            ],
            "scribe_index": [
                {
                    "score": 0.8,
                    "payload": {
                        "document_id": 2,
                        "title": "Doc Two",
                        "owner_id": admin_id,
                        "text": "SECRET INDEX TEXT",
                    },
                }
            ],
        }
    )
    _install_fakes(monkeypatch, embedder, qdrant)
    caplog.set_level(logging.WARNING)

    response = await _post_check(client, {"query": query})
    assert response.status_code == 200
    data = response.json()
    assert data["search"] == [
        {
            "collection": "docs",
            "hits": [
                {"score": 0.9, "document_id": 1, "title": "Doc One"}
            ],
        },
        {
            "collection": "scribe_index",
            "hits": [
                {"score": 0.8, "document_id": 2, "title": "Doc Two"}
            ],
        },
    ]
    assert query not in response.text
    assert check.EMBEDDING_TEST_TEXT not in response.text
    assert "SECRET SNIPPET" not in response.text
    assert "SECRET CHUNK" not in response.text
    assert "SECRET META" not in response.text
    assert "SECRET EXTRA" not in response.text
    assert "SECRET INDEX TEXT" not in response.text
    assert query not in caplog.text
    assert check.EMBEDDING_TEST_TEXT not in caplog.text
    assert "SECRET SNIPPET" not in caplog.text
    assert "http://qdrant.example" not in caplog.text
    assert embedder.calls == [[check.EMBEDDING_TEST_TEXT], [query]]
    assert qdrant.search_calls == [
        ("docs", "docs_vec", 5, None, None),
        ("scribe_index", "index_vec", 5, None, admin_id),
    ]
    assert qdrant.search_payload_fields == [
        ("document_id", "title", "metadata"),
        ("document_id", "title", "metadata"),
    ]


async def test_check_search_overflow_is_invalid_response(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _configure(client, top_k=1)
    admin_id = await seeded_user_id(
        db_module.get_sessionmaker(), TEST_ADMIN_USERNAME
    )
    assert admin_id is not None
    embedder = FakeEmbedder(dimension=4)
    qdrant = FakeQdrant(
        search_hits={
            "docs": [
                {
                    "score": 0.9,
                    "payload": {"document_id": 1, "title": "One"},
                },
                {
                    "score": 0.8,
                    "payload": {"document_id": 2, "title": "Two"},
                },
            ],
            "scribe_index": [
                {
                    "score": 0.7,
                    "payload": {
                        "document_id": 3,
                        "title": "Three",
                        "owner_id": admin_id,
                    },
                }
            ],
        }
    )
    _install_fakes(monkeypatch, embedder, qdrant)

    response = await _post_check(client, {"query": "q"})
    assert response.status_code == 200
    data = response.json()
    assert data["search"][0] == {
        "collection": "docs",
        "hits": [],
        "error_code": "invalid_response",
    }
    assert data["search"][1] == {
        "collection": "scribe_index",
        "hits": [{"score": 0.7, "document_id": 3, "title": "Three"}],
    }
    assert "One" not in response.text
    assert "Two" not in response.text
    assert check.semantic_check_ok(data) is False


async def test_check_deduplicates_same_collection_and_vector_for_roles(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _configure(
        client,
        search_collections=[
            {"collection": "shared", "vector_name": "vec", "enabled": True}
        ],
        index_collection="shared",
        index_vector_name="vec",
    )
    admin_id = await seeded_user_id(
        db_module.get_sessionmaker(), TEST_ADMIN_USERNAME
    )
    assert admin_id is not None
    embedder = FakeEmbedder(dimension=4)
    qdrant = FakeQdrant(
        search_hits={
            "shared": [
                {
                    "score": 0.5,
                    "payload": {
                        "document_id": 9,
                        "title": "Shared",
                        "owner_id": admin_id,
                    },
                }
            ]
        }
    )
    _install_fakes(monkeypatch, embedder, qdrant)

    response = await _post_check(client, {"query": "q"})
    assert response.status_code == 200
    data = response.json()
    assert [item["role"] for item in data["collections"]] == [
        "search",
        "index",
    ]
    assert qdrant.size_calls == [("shared", "vec")]
    assert len(qdrant.search_calls) == 1
    assert qdrant.search_payload_fields == [
        ("document_id", "title", "metadata")
    ]
    assert data["search"] == [
        {
            "collection": "shared",
            "hits": [{"score": 0.5, "document_id": 9, "title": "Shared"}],
        }
    ]


async def test_check_generated_index_owner_isolation(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _configure(client)
    admin_id = await seeded_user_id(
        db_module.get_sessionmaker(), TEST_ADMIN_USERNAME
    )
    assert admin_id is not None
    embedder = FakeEmbedder(dimension=4)
    qdrant = FakeQdrant(
        search_hits={
            "docs": [
                {
                    "score": 0.95,
                    "payload": {
                        "document_id": 1,
                        "title": "Shared Doc",
                    },
                }
            ],
            "scribe_index": [
                {
                    "score": 0.99,
                    "payload": {
                        "document_id": 10,
                        "title": "Foreign Doc",
                        "owner_id": admin_id + 100,
                    },
                },
                {
                    "score": 0.5,
                    "payload": {
                        "document_id": 11,
                        "title": "Own Doc",
                        "owner_id": admin_id,
                    },
                },
                {
                    "score": 0.9,
                    "payload": {
                        "document_id": 12,
                        "title": "Legacy Doc",
                    },
                },
            ],
        }
    )
    _install_fakes(monkeypatch, embedder, qdrant)

    response = await _post_check(client, {"query": "q"})
    assert response.status_code == 200
    data = response.json()
    docs_entry, index_entry = data["search"]
    assert docs_entry["collection"] == "docs"
    assert [hit["title"] for hit in docs_entry["hits"]] == ["Shared Doc"]
    assert index_entry["collection"] == "scribe_index"
    assert [hit["title"] for hit in index_entry["hits"]] == ["Own Doc"]
    assert "Foreign Doc" not in response.text
    assert "Legacy Doc" not in response.text
    calls = {call[0]: call for call in qdrant.search_calls}
    assert calls["scribe_index"][4] == admin_id
    assert calls["docs"][4] is None


async def test_run_semantic_check_default_owner_is_unfiltered_operator_mode(
    client: AsyncClient,
    session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _configure(client)
    embedder = FakeEmbedder(dimension=4)
    qdrant = FakeQdrant(
        search_hits={
            "scribe_index": [
                {
                    "score": 0.9,
                    "payload": {
                        "document_id": 1,
                        "title": "Any Owner",
                        "owner_id": 99,
                    },
                },
                {
                    "score": 0.8,
                    "payload": {
                        "document_id": 2,
                        "title": "Legacy Doc",
                    },
                },
            ],
        }
    )
    _install_fakes(monkeypatch, embedder, qdrant)

    result = await check.run_semantic_check(
        session,
        query="q",
        embedder_factory=lambda _semantic: embedder,
        qdrant_factory=lambda _semantic: qdrant,
    )
    index_entry = next(
        item
        for item in result["search"]
        if item["collection"] == "scribe_index"
    )
    assert [hit["title"] for hit in index_entry["hits"]] == [
        "Any Owner",
        "Legacy Doc",
    ]
    calls = {call[0]: call for call in qdrant.search_calls}
    assert calls["scribe_index"][4] is None


@pytest.mark.parametrize(
    "payload",
    [
        {"query": "x" * 501},
        {"query": 123},
        {"qdrant_url": "http://evil.example"},
        {"embedding_base_url": "http://evil.example"},
    ],
)
async def test_check_invalid_body_returns_422(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, Any],
) -> None:
    await _configure(client)
    embedder = FakeEmbedder()
    qdrant = FakeQdrant()
    _install_fakes(monkeypatch, embedder, qdrant)

    response = await _post_check(client, payload)
    assert response.status_code == 422
    assert "http://evil.example" not in response.text
    assert "x" * 501 not in response.text
    assert embedder.calls == []
    assert qdrant.server_calls == 0
    assert qdrant.size_calls == []


async def test_check_post_without_x_scribe_header_is_forbidden(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _configure(client)
    embedder = FakeEmbedder()
    qdrant = FakeQdrant()
    _install_fakes(monkeypatch, embedder, qdrant)

    response = await client.post(
        "/api/semantic/check",
        headers={"Content-Type": "application/json"},
        content=b"{}",
    )
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "csrf_required"
    assert embedder.calls == []
    assert qdrant.server_calls == 0


async def test_check_redacts_secrets_query_and_embedding_input(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    await _configure(client, search_collections=[])
    query = "TOPSECRET QUERY PHRASE"
    leak = (
        f"{check.EMBEDDING_TEST_TEXT} {query} "
        "http://secret.internal:6333 hidden-key"
    )
    embedder = FakeEmbedder(error=RuntimeError(leak))
    qdrant = FakeQdrant(
        server_error=RuntimeError(leak),
        errors={("scribe_index", "index_vec"): RuntimeError(leak)},
    )
    _install_fakes(monkeypatch, embedder, qdrant)
    caplog.set_level(logging.WARNING)

    response = await _post_check(client, {"query": query})
    assert response.status_code == 200
    combined = response.text + "\n" + caplog.text
    assert query not in combined
    assert check.EMBEDDING_TEST_TEXT not in combined
    assert "http://secret.internal" not in combined
    assert "hidden-key" not in combined
    data = response.json()
    assert data["embedding"]["error_code"] == "embedding_error"
    assert data["qdrant"]["error_code"] == "qdrant_error"
    assert data["collections"][0]["error_code"] == "qdrant_error"


async def test_status_shape_and_zero_network(
    client: AsyncClient,
    session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime.now(UTC)
    session.add_all(
        [
            SemanticIndexState(
                document_id=1,
                dirty_seq=2,
                indexed_seq=1,
                cleanup_seq=2,
            ),
            SemanticIndexState(
                document_id=2,
                dirty_seq=2,
                indexed_seq=2,
                cleanup_seq=1,
                attempts=2,
                next_attempt_at=now + timedelta(minutes=1),
                last_error_code="timeout",
                last_error_at=now,
                last_success_at=now - timedelta(minutes=5),
            ),
            SemanticIndexState(
                document_id=3,
                dirty_seq=1,
                indexed_seq=1,
                cleanup_seq=1,
                claim_token="claim-1",
                claim_expires_at=now + timedelta(minutes=1),
            ),
        ]
    )
    await session.commit()

    class _RunningTask:
        def done(self) -> bool:
            return False

    monkeypatch.setattr(
        indexer_module.semantic_indexer,
        "_runner_task",
        _RunningTask(),
        raising=False,
    )
    monkeypatch.setattr(retrieval_module.last_retrieval, "at", now)
    monkeypatch.setattr(retrieval_module.last_retrieval, "hits", 2)
    monkeypatch.setattr(retrieval_module.last_retrieval, "chars", 42)
    monkeypatch.setattr(
        retrieval_module.last_retrieval, "error_code", None
    )

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("outbound transport called")

    monkeypatch.setattr(httpx.AsyncClient, "__init__", _boom)
    monkeypatch.setattr(check, "_default_embedder", _boom)
    monkeypatch.setattr(check, "_default_qdrant", _boom)

    response = await client.get("/api/semantic/status")
    assert response.status_code == 200
    data = response.json()
    assert data["started"] is True
    assert data["full_dirty_count"] == 1
    assert data["cleanup_dirty_count"] == 1
    assert data["claimed_count"] == 1
    assert data["retrying_count"] == 1
    assert data["last_error_code"] == "timeout"
    assert data["last_error_at"] is not None
    assert data["last_success_at"] is not None
    expected_retrieval = {
        "at": now.isoformat(),
        "hits": 2,
        "chars": 42,
        "error_code": None,
    }
    assert data["last_retrieval"] == expected_retrieval
    assert "retrieval" not in data


async def test_get_settings_zero_transport(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("outbound transport called")

    monkeypatch.setattr(httpx.AsyncClient, "__init__", _boom)
    monkeypatch.setattr(check, "_default_embedder", _boom)
    monkeypatch.setattr(check, "_default_qdrant", _boom)

    response = await client.get("/api/settings")
    assert response.status_code == 200
    assert response.json()["semantic"]["enabled"] is False


def test_cli_main_exit_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str | None] = []

    async def ok(query: str | None) -> int:
        seen.append(query)
        return 0

    monkeypatch.setattr(cli, "_semantic_check", ok)
    assert cli.main(["semantic-check", "--query", "abc"]) is None
    assert seen == ["abc"]

    async def fail(_query: str | None) -> int:
        return 1

    monkeypatch.setattr(cli, "_semantic_check", fail)
    with pytest.raises(SystemExit) as exc:
        cli.main(["semantic-check"])
    assert exc.value.code == 1


async def test_cli_semantic_check_output_and_exit_codes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = f"sqlite+aiosqlite:///{tmp_path}/cli-semantic.db"
    monkeypatch.setenv("SCRIBE_DATABASE_URL", db_path)
    get_settings.cache_clear()
    engine = create_async_engine(db_path)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    db_module.set_engine(engine)
    try:
        await seed_auth_user(db_module.get_sessionmaker())
        app = create_app()
        transport = ASGITransport(app=app)
        async with AsyncClient(
            transport=transport, base_url="http://127.0.0.1", headers=auth_cookie()
        ) as client:
            await _configure(client)
        embedder = FakeEmbedder()
        qdrant = FakeQdrant()
        _install_fakes(monkeypatch, embedder, qdrant)

        code = await cli._semantic_check(None)
        captured = capsys.readouterr()
        assert code == 0
        data = json.loads(captured.out)
        assert data["embedding"]["ok"] is True
        assert check.EMBEDDING_TEST_TEXT not in captured.out + captured.err
        assert "http://qdrant.example" not in captured.out + captured.err
        assert db_module._engine is None
        assert db_module._sessionmaker is None

        qdrant.server_error = SemanticError("http_401", status=401)
        query = "secret cli query"
        code = await cli._semantic_check(query)
        captured = capsys.readouterr()
        assert code == 1
        data = json.loads(captured.out)
        assert data["qdrant"]["error_code"] == "http_401"
        assert query not in captured.out + captured.err
        assert check.EMBEDDING_TEST_TEXT not in captured.out + captured.err
        assert "http://qdrant.example" not in captured.out + captured.err
        assert db_module._engine is None
        assert db_module._sessionmaker is None
    finally:
        await db_module.dispose_engine()
