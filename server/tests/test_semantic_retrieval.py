from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import httpx
import pytest

from scribe.config import get_settings
from scribe.doc.blocks import Block
from scribe.semantic import EmbeddingClient, SemanticError
from scribe.semantic import retrieval as retrieval_module
from scribe.semantic.keys import embedding_key_for, qdrant_key_for
from scribe.semantic.retrieval import (
    last_retrieval,
    reset_dimension_cache,
    reset_retrieval_stats,
    retrieve_reference_context,
)
from scribe.services.settings import SearchCollection, SemanticSettings

QDRANT_URL = "http://qdrant.example.test:6333"
EMBEDDING_URL = "http://embedding.example.test:11434"


@pytest.fixture(autouse=True)
def _reset_retrieval_state() -> Any:
    reset_dimension_cache()
    reset_retrieval_stats()
    yield
    reset_dimension_cache()
    reset_retrieval_stats()


def _blocks() -> list[Block]:
    return [
        Block(id="baaaaaaa", type="paragraph", md="First block"),
        Block(id="baaaaaab", type="paragraph", md="Last block"),
    ]


def _settings(**overrides: Any) -> SemanticSettings:
    values: dict[str, Any] = {
        "enabled": True,
        "retrieval_enabled": True,
        "qdrant_url": QDRANT_URL,
        "embedding_base_url": EMBEDDING_URL,
        "search_collections": [
            SearchCollection(
                collection="docs",
                vector_name="vec",
                enabled=True,
            )
        ],
    }
    values.update(overrides)
    return SemanticSettings(**values)


class FakeEmbedder:
    def __init__(
        self,
        *vectors: list[float],
        error: Exception | None = None,
        delay: float = 0.0,
    ) -> None:
        self.vectors = list(vectors) or [[1.0, 2.0, 3.0]]
        self.error = error
        self.delay = delay
        self.calls: list[list[str]] = []

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return [list(self.vectors[0]) for _ in texts]


class FakeQdrant:
    def __init__(
        self,
        sizes: Mapping[tuple[str, str], int] | None = None,
        hits: Mapping[str, list[dict[str, Any]]] | None = None,
        errors: Mapping[str, Exception] | None = None,
    ) -> None:
        self.sizes = dict(sizes or {})
        self.hits = {key: list(value) for key, value in (hits or {}).items()}
        self.errors = dict(errors or {})
        self.size_calls: list[tuple[str, str]] = []
        self.search_calls: list[dict[str, Any]] = []

    async def collection_vector_size(
        self, collection: str, vector_name: str
    ) -> int:
        self.size_calls.append((collection, vector_name))
        error = self.errors.get(collection)
        if error is not None:
            raise error
        return self.sizes.get((collection, vector_name), 3)

    async def search(
        self,
        collection: str,
        vector_name: str,
        vector: Sequence[float],
        limit: int,
        exclude_document_id: int | None = None,
        *,
        owner_id: int | None = None,
    ) -> list[dict[str, Any]]:
        self.search_calls.append(
            {
                "collection": collection,
                "vector_name": vector_name,
                "vector": list(vector),
                "limit": limit,
                "exclude_document_id": exclude_document_id,
                "owner_id": owner_id,
            }
        )
        error = self.errors.get(f"search:{collection}")
        if error is not None:
            raise error
        hits = [dict(hit) for hit in self.hits.get(collection, [])]
        if owner_id is not None:
            hits = [
                hit
                for hit in hits
                if hit.get("payload", {}).get("owner_id") == owner_id
            ]
        if exclude_document_id is not None:
            hits = [
                hit
                for hit in hits
                if hit.get("payload", {}).get("document_id")
                != exclude_document_id
            ]
        return hits


async def _run(
    semantic: SemanticSettings,
    *,
    embedder: Any,
    qdrant: Any,
    title: str | None = "Title",
    replica: str = "Replica text",
    blocks: Sequence[Block] | None = None,
    recent: Sequence[str] = (),
    document_id: int = 10,
    owner_id: int | None = None,
    factories: tuple[Callable[..., Any], Callable[..., Any]] | None = None,
) -> list[dict[str, Any]]:
    embedder_factory, qdrant_factory = factories or (
        lambda: embedder,
        lambda: qdrant,
    )
    return await retrieve_reference_context(
        semantic,
        title=title,
        replica=replica,
        recent=recent,
        blocks=_blocks() if blocks is None else blocks,
        document_id=document_id,
        owner_id=owner_id,
        embedder_factory=embedder_factory,
        qdrant_factory=qdrant_factory,
    )


async def test_disabled_or_disabled_retrieval_returns_empty_without_factories() -> None:
    factory_calls = 0

    def factory(*_args: Any) -> Any:
        nonlocal factory_calls
        factory_calls += 1
        raise AssertionError("factory must not be called")

    collection = SearchCollection(collection="docs", vector_name="vec")
    disabled = SemanticSettings(search_collections=[collection])
    retrieval_disabled = SemanticSettings(
        enabled=True,
        retrieval_enabled=False,
        search_collections=[collection],
    )
    no_enabled_collection = SemanticSettings.model_construct(
        enabled=True,
        retrieval_enabled=True,
        qdrant_url=QDRANT_URL,
        embedding_base_url=EMBEDDING_URL,
        search_collections=[
            SearchCollection(
                collection="docs",
                vector_name="vec",
                enabled=False,
            )
        ],
    )

    for semantic in (disabled, retrieval_disabled, no_enabled_collection):
        result = await retrieve_reference_context(
            semantic,
            title="Title",
            replica="Replica",
            recent=[],
            blocks=_blocks(),
            document_id=1,
            embedder_factory=factory,
            qdrant_factory=factory,
        )
        assert result == []
    assert factory_calls == 0
    assert last_retrieval.at is None


async def test_query_uses_title_replica_and_last_non_empty_block_collapsed() -> None:
    embedder = FakeEmbedder()
    qdrant = FakeQdrant()
    blocks = [
        Block(id="baaaaaaa", type="paragraph", md="Earlier block"),
        Block(id="baaaaaab", type="paragraph", md="  Last\n\tblock  "),
        Block(id="baaaaaac", type="paragraph", md="  \n "),
    ]
    result = await _run(
        _settings(),
        embedder=embedder,
        qdrant=qdrant,
        title="  My\n title ",
        replica="replica\ttext  here",
        recent=["RECENT_SECRET"],
        blocks=blocks,
    )

    assert result == []
    assert len(embedder.calls) == 1
    assert embedder.calls[0] == ["My title replica text here Last block"]
    assert "Earlier block" not in embedder.calls[0][0]
    assert "RECENT_SECRET" not in embedder.calls[0][0]


async def test_query_caps_each_part_and_total_length() -> None:
    embedder = FakeEmbedder()
    qdrant = FakeQdrant()
    blocks = [
        Block(id="baaaaaaa", type="paragraph", md="A" * 300),
        Block(id="baaaaaab", type="paragraph", md="C" * 900),
    ]
    await _run(
        _settings(),
        embedder=embedder,
        qdrant=qdrant,
        title="T" * 300,
        replica="R" * 2500,
        blocks=blocks,
    )

    assert len(embedder.calls) == 1
    query = embedder.calls[0][0]
    assert len(query) == 2000
    assert query.startswith("T" * 200 + " " + "R" * 1500)
    assert query.endswith("C" * (2000 - 200 - 1 - 1500 - 1))

    await _run(
        _settings(),
        embedder=embedder,
        qdrant=qdrant,
        title="T" * 250 + "Z",
        replica="rep",
        blocks=[Block(id="baaaaaaa", type="paragraph", md="blk")],
    )
    assert embedder.calls[1] == ["T" * 200 + " rep blk"]
    assert "Z" not in embedder.calls[1][0]


async def test_embed_once_and_query_collections_concurrently() -> None:
    class ConcurrentQdrant(FakeQdrant):
        def __init__(self) -> None:
            super().__init__(hits={"one": [], "two": []})
            self.started = {"one": asyncio.Event(), "two": asyncio.Event()}

        async def search(
            self,
            collection: str,
            vector_name: str,
            vector: Sequence[float],
            limit: int,
            exclude_document_id: int | None = None,
        ) -> list[dict[str, Any]]:
            self.started[collection].set()
            other = "two" if collection == "one" else "one"
            await asyncio.wait_for(self.started[other].wait(), timeout=0.5)
            return await super().search(
                collection,
                vector_name,
                vector,
                limit,
                exclude_document_id=exclude_document_id,
            )

    semantic = _settings(
        search_collections=[
            SearchCollection(collection="one", vector_name="vec"),
            SearchCollection(collection="two", vector_name="vec"),
        ]
    )
    embedder = FakeEmbedder()
    qdrant = ConcurrentQdrant()
    result = await _run(semantic, embedder=embedder, qdrant=qdrant)

    assert result == []
    assert len(embedder.calls) == 1
    assert sorted(call["collection"] for call in qdrant.search_calls) == [
        "one",
        "two",
    ]


async def test_dimension_mismatch_collection_skipped_and_compatible_used(
    caplog: pytest.LogCaptureFixture,
) -> None:
    semantic = _settings(
        search_collections=[
            SearchCollection(collection="hermes", vector_name="vec384"),
            SearchCollection(collection="docs", vector_name="vec1024"),
        ]
    )
    embedder = FakeEmbedder([0.5] * 1024)
    qdrant = FakeQdrant(
        sizes={("hermes", "vec384"): 384, ("docs", "vec1024"): 1024},
        hits={
            "hermes": [
                {
                    "score": 0.99,
                    "payload": {"text": "wrong vector space"},
                }
            ],
            "docs": [
                {
                    "score": 0.8,
                    "payload": {"text": "compatible snippet"},
                }
            ],
        },
    )
    caplog.set_level(logging.WARNING)

    result = await _run(semantic, embedder=embedder, qdrant=qdrant)

    assert [item["text"] for item in result] == ["compatible snippet"]
    assert [call["collection"] for call in qdrant.search_calls] == ["docs"]
    searched = qdrant.search_calls[0]
    assert len(searched["vector"]) == 1024
    assert searched["collection"] != "hermes"
    assert "semantic_collection_skipped code=dimension_mismatch" in caplog.text
    assert "wrong vector space" not in caplog.text

    await _run(semantic, embedder=embedder, qdrant=qdrant)
    assert len(qdrant.size_calls) == 2


async def test_dimension_cache_expires_after_300_seconds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [100.0]
    monkeypatch.setattr(retrieval_module.time, "monotonic", lambda: now[0])
    embedder = FakeEmbedder()
    qdrant = FakeQdrant()
    semantic = _settings()

    await _run(semantic, embedder=embedder, qdrant=qdrant)
    await _run(semantic, embedder=embedder, qdrant=qdrant)
    assert len(qdrant.size_calls) == 1

    now[0] = 399.0
    await _run(semantic, embedder=embedder, qdrant=qdrant)
    assert len(qdrant.size_calls) == 1

    now[0] = 400.0
    await _run(semantic, embedder=embedder, qdrant=qdrant)
    assert len(qdrant.size_calls) == 2


async def test_dimension_cache_keyed_by_url_collection_and_vector() -> None:
    embedder = FakeEmbedder()
    qdrant = FakeQdrant()
    await _run(
        _settings(
            search_collections=[
                SearchCollection(collection="docs", vector_name="vec_a"),
                SearchCollection(collection="docs2", vector_name="vec_a"),
            ]
        ),
        embedder=embedder,
        qdrant=qdrant,
    )
    assert qdrant.size_calls == [("docs", "vec_a"), ("docs2", "vec_a")]

    await _run(
        _settings(
            qdrant_url="http://other-qdrant.example.test:6333",
            search_collections=[
                SearchCollection(collection="docs", vector_name="vec_a"),
                SearchCollection(collection="docs2", vector_name="vec_a"),
            ],
        ),
        embedder=embedder,
        qdrant=qdrant,
    )
    assert len(qdrant.size_calls) == 4

    await _run(
        _settings(
            search_collections=[
                SearchCollection(collection="docs", vector_name="vec_b"),
                SearchCollection(collection="docs2", vector_name="vec_b"),
            ]
        ),
        embedder=embedder,
        qdrant=qdrant,
    )
    assert len(qdrant.size_calls) == 6


async def test_payload_text_fallbacks_and_metadata_mapping() -> None:
    hits = [
        {
            "score": 0.9,
            "payload": {
                "document": "from document",
                "metadata": {
                    "title": "Nested title",
                    "path": "nested/path",
                    "document_id": 7,
                },
            },
        },
        {
            "score": 0.8,
            "payload": {
                "text": "from text",
                "title": "Top title",
                "source": "top-source",
                "document_id": 8,
            },
        },
        {
            "score": 0.7,
            "payload": {
                "content": "from content",
                "file_path": "top/file",
            },
        },
        {
            "score": 0.6,
            "payload": {
                "page_content": "from page_content",
                "url": "https://docs.example.test/item",
            },
        },
        {
            "score": 0.5,
            "payload": {"chunk": "from chunk"},
        },
        {
            "score": 0.4,
            "payload": {"document": {"not": "text"}, "text": "fallback text"},
        },
        {
            "score": 0.3,
            "payload": {"text": " \x00\x01 "},
        },
    ]
    semantic = _settings(top_k=10, max_context_chars=4000)
    result = await _run(
        semantic,
        embedder=FakeEmbedder(),
        qdrant=FakeQdrant(hits={"docs": hits}),
    )

    by_text = {item["text"]: item for item in result}
    assert set(by_text) == {
        "from document",
        "from text",
        "from content",
        "from page_content",
        "from chunk",
        "fallback text",
    }
    assert [item["text"] for item in result] == [
        "from document",
        "from text",
        "from content",
        "from page_content",
        "from chunk",
        "fallback text",
    ]
    assert by_text["from document"] == {
        "source": "docs",
        "score": 0.9,
        "title": "Nested title",
        "path": "nested/path",
        "document_id": 7,
        "text": "from document",
    }
    assert by_text["from text"]["title"] == "Top title"
    assert by_text["from text"]["path"] == "top-source"
    assert by_text["from text"]["document_id"] == 8
    assert by_text["from content"]["path"] == "top/file"
    assert by_text["from page_content"]["path"] == "https://docs.example.test/item"
    assert "title" not in by_text["from chunk"]
    assert last_retrieval.hits == len(result)
    assert last_retrieval.chars == sum(len(item["text"]) for item in result)
    assert last_retrieval.error_code is None
    assert last_retrieval.at is not None


async def test_snippet_sanitization_replaces_surrogates_and_strips_controls() -> None:
    raw = "hello\ud800\x00\x01\x7f\x85\n\tworld"
    hits = [
        {"score": 0.9, "payload": {"text": raw}},
        {"score": 0.8, "payload": {"text": "\x00\x01\x85 \ud800"}},
    ]
    result = await _run(
        _settings(top_k=10),
        embedder=FakeEmbedder(),
        qdrant=FakeQdrant(hits={"docs": hits}),
    )

    assert len(result) == 1
    text = result[0]["text"]
    assert "\ud800" not in text
    assert "\ufffd" in text
    assert "\x00" not in text
    assert "\x01" not in text
    assert "\x7f" not in text
    assert "\x85" not in text
    assert "hello" in text
    assert "world" in text
    assert "\n\t" in text


async def test_dedup_normalized_exact_and_contained_snippets() -> None:
    hits = [
        {"score": 0.5, "payload": {"text": "Hello   WORLD"}},
        {"score": 0.9, "payload": {"text": "hello world"}},
        {"score": 0.8, "payload": {"text": "say hello world again"}},
        {"score": 0.7, "payload": {"text": "FILE"}},
        {"score": 0.6, "payload": {"text": "\ufb01le"}},
        {"score": 0.4, "payload": {"text": "other snippet"}},
    ]
    result = await _run(
        _settings(top_k=10),
        embedder=FakeEmbedder(),
        qdrant=FakeQdrant(hits={"docs": hits}),
    )

    assert [item["text"] for item in result] == [
        "hello world",
        "FILE",
        "other snippet",
    ]
    assert [item["score"] for item in result] == [0.9, 0.7, 0.4]


async def test_top_k_sort_order_and_context_char_truncation() -> None:
    hits = [
        {"score": 0.5, "payload": {"text": "low score"}},
        {"score": 0.9, "payload": {"text": "a" * 300}},
        {"score": 0.8, "payload": {"text": "b" * 500}},
        {"score": 0.7, "payload": {"text": "c" * 200}},
    ]
    result = await _run(
        _settings(top_k=3, max_context_chars=500),
        embedder=FakeEmbedder(),
        qdrant=FakeQdrant(hits={"docs": hits}),
    )

    assert [item["score"] for item in result] == [0.9, 0.8]
    assert result[0]["text"] == "a" * 300
    assert result[1]["text"] == "b" * 200
    assert sum(len(item["text"]) for item in result) == 500

    hits_short_remaining = [
        {"score": 0.9, "payload": {"text": "x" * 450}},
        {"score": 0.8, "payload": {"text": "y" * 40}},
    ]
    result = await _run(
        _settings(top_k=5, max_context_chars=500),
        embedder=FakeEmbedder(),
        qdrant=FakeQdrant(hits={"docs": hits_short_remaining}),
    )
    assert [item["text"] for item in result] == ["x" * 450]

    top_k_result = await _run(
        _settings(top_k=2, max_context_chars=4000),
        embedder=FakeEmbedder(),
        qdrant=FakeQdrant(hits={"docs": hits}),
    )
    assert [item["score"] for item in top_k_result] == [0.9, 0.8]


async def test_self_exclusion_only_for_configured_index_collection() -> None:
    semantic = _settings(
        index_collection="scribe_index",
        search_collections=[
            SearchCollection(collection="scribe_index", vector_name="vec"),
            SearchCollection(collection="external", vector_name="vec"),
        ],
    )
    qdrant = FakeQdrant(
        hits={
            "scribe_index": [
                {
                    "score": 0.9,
                    "payload": {
                        "text": "index hit",
                        "document_id": 1,
                        "owner_id": 7,
                    },
                }
            ],
            "external": [
                {"score": 0.8, "payload": {"text": "external hit", "document_id": 1}}
            ],
        }
    )
    result = await _run(
        semantic,
        embedder=FakeEmbedder(),
        qdrant=qdrant,
        document_id=42,
        owner_id=7,
    )

    assert [item["text"] for item in result] == ["index hit", "external hit"]
    calls = {call["collection"]: call for call in qdrant.search_calls}
    assert calls["scribe_index"]["exclude_document_id"] == 42
    assert calls["scribe_index"]["owner_id"] == 7
    assert calls["external"]["exclude_document_id"] is None
    assert calls["external"]["owner_id"] is None


async def test_generated_index_owner_isolation_and_fail_closed() -> None:
    semantic = _settings(
        index_collection="scribe_index",
        search_collections=[
            SearchCollection(collection="scribe_index", vector_name="vec"),
            SearchCollection(collection="external", vector_name="vec"),
        ],
    )
    qdrant = FakeQdrant(
        hits={
            "scribe_index": [
                {
                    "score": 0.99,
                    "payload": {
                        "text": "foreign hit",
                        "document_id": 5,
                        "owner_id": 99,
                    },
                },
                {
                    "score": 0.5,
                    "payload": {
                        "text": "own hit",
                        "document_id": 43,
                        "owner_id": 7,
                    },
                },
                {
                    "score": 0.9,
                    "payload": {"text": "legacy hit", "document_id": 6},
                },
            ],
            "external": [
                {
                    "score": 0.8,
                    "payload": {"text": "external hit", "document_id": 1},
                }
            ],
        }
    )
    result = await _run(
        semantic,
        embedder=FakeEmbedder(),
        qdrant=qdrant,
        document_id=42,
        owner_id=7,
    )

    assert [item["text"] for item in result] == ["external hit", "own hit"]
    calls = {call["collection"]: call for call in qdrant.search_calls}
    assert calls["scribe_index"]["owner_id"] == 7
    assert calls["scribe_index"]["exclude_document_id"] == 42
    assert calls["external"]["owner_id"] is None
    assert calls["external"]["exclude_document_id"] is None

    qdrant.search_calls.clear()
    result = await _run(
        semantic,
        embedder=FakeEmbedder(),
        qdrant=qdrant,
        document_id=42,
    )

    assert [item["text"] for item in result] == ["external hit"]
    assert [call["collection"] for call in qdrant.search_calls] == ["external"]


async def test_timeout_returns_empty_records_stats_and_redacted_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    semantic = _settings(embedding_timeout_s=1)
    embedder = FakeEmbedder(delay=5.0)
    result = await _run(
        semantic,
        embedder=embedder,
        qdrant=FakeQdrant(),
        replica="SECRET_QUERY_TEXT",
        title="SECRET_TITLE",
    )

    assert result == []
    assert last_retrieval.error_code == "timeout"
    assert last_retrieval.hits == 0
    assert last_retrieval.chars == 0
    assert last_retrieval.at is not None
    assert "semantic_retrieval_failed code=timeout" in caplog.text
    assert "SECRET_QUERY_TEXT" not in caplog.text
    assert "SECRET_TITLE" not in caplog.text
    assert QDRANT_URL not in caplog.text


@pytest.mark.parametrize(
    ("handler", "expected_code"),
    [
        (
            lambda request: httpx.ConnectError("SECRET_URL", request=request),
            "connect_error",
        ),
        (lambda request: httpx.Response(500), "http_500"),
        (lambda request: httpx.Response(200, content=b"not json"), "invalid_response"),
        (
            lambda request: httpx.Response(200, json={"embeddings": [[1.0, True]]}),
            "invalid_response",
        ),
    ],
)
async def test_embedding_failures_return_empty_and_never_call_qdrant(
    handler: Callable[[httpx.Request], Any],
    expected_code: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def mock_handler(request: httpx.Request) -> httpx.Response:
        result = handler(request)
        if isinstance(result, httpx.Response):
            return result
        raise result

    caplog.set_level(logging.WARNING)
    embedder = EmbeddingClient(
        "ollama",
        EMBEDDING_URL,
        "test-model",
        1.0,
        transport=httpx.MockTransport(mock_handler),
    )
    qdrant_calls = 0

    def qdrant_factory(*_args: Any) -> Any:
        nonlocal qdrant_calls
        qdrant_calls += 1
        return FakeQdrant()

    result = await retrieve_reference_context(
        _settings(),
        title="SECRET_TITLE",
        replica="SECRET_QUERY_TEXT",
        recent=[],
        blocks=_blocks(),
        document_id=1,
        embedder_factory=lambda: embedder,
        qdrant_factory=qdrant_factory,
    )

    assert result == []
    assert qdrant_calls == 0
    assert last_retrieval.error_code == expected_code
    assert last_retrieval.hits == 0
    assert last_retrieval.chars == 0
    assert f"semantic_retrieval_failed code={expected_code}" in caplog.text
    assert "SECRET_QUERY_TEXT" not in caplog.text
    assert "SECRET_TITLE" not in caplog.text
    assert "SECRET_URL" not in caplog.text
    assert EMBEDDING_URL not in caplog.text


async def test_qdrant_failure_returns_empty_with_code_only_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    qdrant = FakeQdrant(errors={"docs": SemanticError("collection_missing")})
    result = await _run(
        _settings(),
        embedder=FakeEmbedder(),
        qdrant=qdrant,
        replica="SECRET_QUERY_TEXT",
    )

    assert result == []
    assert last_retrieval.error_code == "collection_missing"
    assert "semantic_retrieval_failed code=collection_missing" in caplog.text
    assert "SECRET_QUERY_TEXT" not in caplog.text
    assert QDRANT_URL not in caplog.text


def test_env_keys_are_origin_gated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCRIBE_SEMANTIC_QDRANT_URL", "http://qdrant.env.test:6333")
    monkeypatch.setenv("SCRIBE_QDRANT_API_KEY", "q-secret")
    monkeypatch.setenv(
        "SCRIBE_SEMANTIC_EMBEDDING_BASE_URL",
        "https://embed.env.test/api/embed",
    )
    monkeypatch.setenv("SCRIBE_EMBEDDING_API_KEY", "e-secret")
    get_settings.cache_clear()

    assert qdrant_key_for("http://qdrant.env.test:6333/") == "q-secret"
    assert qdrant_key_for("https://qdrant.env.test:6333") is None
    assert qdrant_key_for("http://other.example.test:6333") is None
    assert qdrant_key_for("") is None

    assert embedding_key_for("https://embed.env.test") == "e-secret"
    assert embedding_key_for("https://embed.env.test:443/") == "e-secret"
    assert embedding_key_for("http://embed.env.test") is None
    assert embedding_key_for("https://other.example.test") is None
    assert embedding_key_for("not-a-url") is None

    monkeypatch.setenv("SCRIBE_QDRANT_API_KEY", "")
    monkeypatch.setenv("SCRIBE_EMBEDDING_API_KEY", "")
    get_settings.cache_clear()
    assert qdrant_key_for("http://qdrant.env.test:6333") is None
    assert embedding_key_for("https://embed.env.test") is None

    monkeypatch.setenv("SCRIBE_SEMANTIC_QDRANT_URL", "")
    monkeypatch.setenv("SCRIBE_SEMANTIC_EMBEDDING_BASE_URL", "")
    monkeypatch.setenv("SCRIBE_QDRANT_API_KEY", "q-secret")
    monkeypatch.setenv("SCRIBE_EMBEDDING_API_KEY", "e-secret")
    get_settings.cache_clear()
    assert qdrant_key_for("http://qdrant.env.test:6333") is None
    assert embedding_key_for("https://embed.env.test") is None


async def test_default_factories_pass_origin_gated_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SCRIBE_SEMANTIC_QDRANT_URL", QDRANT_URL)
    monkeypatch.setenv("SCRIBE_SEMANTIC_EMBEDDING_BASE_URL", EMBEDDING_URL)
    monkeypatch.setenv("SCRIBE_QDRANT_API_KEY", "q-secret")
    monkeypatch.setenv("SCRIBE_EMBEDDING_API_KEY", "e-secret")
    get_settings.cache_clear()
    created: dict[str, Any] = {}

    class FakeEmbeddingClient:
        def __init__(
            self,
            api: str,
            base_url: str,
            model: str,
            timeout_s: float,
            api_key: str | None = None,
            transport: Any = None,
        ) -> None:
            created["embedding_key"] = api_key

        async def embed(self, texts: Sequence[str]) -> list[list[float]]:
            return [[1.0, 2.0]]

    class FakeQdrantClient:
        def __init__(
            self,
            base_url: str,
            timeout_s: float,
            api_key: str | None = None,
            transport: Any = None,
        ) -> None:
            created["qdrant_key"] = api_key

        async def collection_vector_size(
            self, collection: str, vector_name: str
        ) -> int:
            return 2

        async def search(
            self,
            collection: str,
            vector_name: str,
            vector: Sequence[float],
            limit: int,
            exclude_document_id: int | None = None,
        ) -> list[dict[str, Any]]:
            return []

    monkeypatch.setattr(retrieval_module, "EmbeddingClient", FakeEmbeddingClient)
    monkeypatch.setattr(retrieval_module, "QdrantClient", FakeQdrantClient)
    semantic = _settings()
    result = await retrieve_reference_context(
        semantic,
        title="Title",
        replica="Replica",
        recent=[],
        blocks=_blocks(),
        document_id=1,
    )
    assert result == []
    assert created == {"embedding_key": "e-secret", "qdrant_key": "q-secret"}

    created.clear()
    result = await retrieve_reference_context(
        _settings(
            qdrant_url="http://other-qdrant.example.test:6333",
            embedding_base_url="http://other-embedding.example.test:11434",
        ),
        title="Title",
        replica="Replica",
        recent=[],
        blocks=_blocks(),
        document_id=1,
    )
    assert result == []
    assert created == {"embedding_key": None, "qdrant_key": None}
