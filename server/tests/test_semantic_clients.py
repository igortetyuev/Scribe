import json
import logging
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

import scribe.semantic.embedding as embedding_module
import scribe.semantic.qdrant as qdrant_module
from scribe.semantic import EmbeddingClient, QdrantClient, SemanticError
from scribe.semantic.embedding import (
    MAX_BATCH_SIZE,
    MAX_INPUT_CHARS,
    MAX_LEGACY_CACHE_ENTRIES,
    MAX_RESPONSE_BYTES,
    reset_ollama_legacy_cache,
)


@pytest.fixture(autouse=True)
def _clear_legacy_cache() -> None:
    reset_ollama_legacy_cache()


def _embedding_client(
    handler: Callable[[httpx.Request], Any],
    *,
    api: str = "ollama",
    base_url: str = "https://embedding.example.test",
    api_key: str | None = None,
) -> EmbeddingClient:
    return EmbeddingClient(
        api,  # type: ignore[arg-type]
        base_url,
        "test-model",
        2.0,
        api_key=api_key,
        transport=httpx.MockTransport(handler),
    )


def _qdrant_client(
    handler: Callable[[httpx.Request], Any],
    *,
    base_url: str = "https://qdrant.example.test",
    api_key: str | None = None,
) -> QdrantClient:
    return QdrantClient(
        base_url,
        2.0,
        api_key=api_key,
        transport=httpx.MockTransport(handler),
    )


async def test_ollama_batch_success_and_request_shape() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"embeddings": [[1, 2], [3, 4]]})

    client = _embedding_client(handler, base_url="https://embedding.example.test/")
    result = await client.embed(["first input", "second input"])

    assert result == [[1.0, 2.0], [3.0, 4.0]]
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert str(request.url) == "https://embedding.example.test/api/embed"
    assert "authorization" not in request.headers
    assert json.loads(request.content) == {
        "model": "test-model",
        "input": ["first input", "second input"],
    }


async def test_embedding_batches_at_most_16_and_caps_input_chars() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "embeddings": [
                    [1.0, float(index)] for index in range(len(body["input"]))
                ]
            },
        )

    texts = ["x" * (MAX_INPUT_CHARS + 1000)] + [
        f"input-{index}" for index in range(MAX_BATCH_SIZE)
    ]
    client = _embedding_client(handler)
    result = await client.embed(texts)

    assert len(result) == MAX_BATCH_SIZE + 1
    assert len(requests) == 2
    first_body = json.loads(requests[0].content)
    second_body = json.loads(requests[1].content)
    assert len(first_body["input"]) == MAX_BATCH_SIZE
    assert len(first_body["input"][0]) == MAX_INPUT_CHARS
    assert second_body["input"] == [f"input-{MAX_BATCH_SIZE - 1}"]
    assert requests[0].url.path == "/api/embed"


async def test_ollama_legacy_fallback_cached_after_404() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/api/embed":
            return httpx.Response(404)
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={"embedding": [float(len(body["prompt"])), 1.0]},
        )

    client = _embedding_client(handler)
    first = await client.embed(["one", "two"])
    assert first == [[3.0, 1.0], [3.0, 1.0]]
    assert [request.url.path for request in requests] == [
        "/api/embed",
        "/api/embeddings",
        "/api/embeddings",
    ]
    legacy_bodies = [json.loads(request.content) for request in requests[1:]]
    assert legacy_bodies == [
        {"model": "test-model", "prompt": "one"},
        {"model": "test-model", "prompt": "two"},
    ]

    requests.clear()
    second = await client.embed(["three"])
    assert second == [[5.0, 1.0]]
    assert [request.url.path for request in requests] == ["/api/embeddings"]


async def test_legacy_cache_is_bounded() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            return httpx.Response(404)
        return httpx.Response(200, json={"embedding": [1.0]})

    for index in range(MAX_LEGACY_CACHE_ENTRIES + 1):
        client = _embedding_client(
            handler,
            base_url=f"https://ollama-{index}.example.test",
        )
        assert await client.embed(["x"]) == [[1.0]]
    assert len(embedding_module._OLLAMA_LEGACY_CACHE) == MAX_LEGACY_CACHE_ENTRIES
    assert (
        "https://ollama-0.example.test"
        not in embedding_module._OLLAMA_LEGACY_CACHE
    )


async def test_ollama_legacy_404_returns_http_404() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(404)

    client = _embedding_client(handler)
    with pytest.raises(SemanticError) as exc_info:
        await client.embed(["secret input"])

    error = exc_info.value
    assert error.code == "http_404"
    assert error.status == 404
    assert [request.url.path for request in requests] == [
        "/api/embed",
        "/api/embeddings",
    ]
    assert "secret input" not in str(error)


async def test_openai_out_of_order_indices_are_sorted() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [3, 4]},
                    {"index": 0, "embedding": [1, 2]},
                ]
            },
        )

    client = _embedding_client(
        handler,
        api="openai",
        base_url="https://embedding.example.test/embeddings/",
        api_key="test-embedding-key",
    )
    result = await client.embed(["first", "second"])

    assert result == [[1.0, 2.0], [3.0, 4.0]]
    assert len(requests) == 1
    request = requests[0]
    assert str(request.url) == "https://embedding.example.test/embeddings"
    assert request.headers["authorization"] == "Bearer test-embedding-key"
    assert json.loads(request.content) == {
        "model": "test-model",
        "input": ["first", "second"],
    }


@pytest.mark.parametrize(
    ("payload", "texts"),
    [
        ({"data": [{"embedding": [1.0, 2.0]}]}, ["a"]),
        (
            {
                "data": [
                    {"index": 0, "embedding": [1.0, 2.0]},
                    {"index": 0, "embedding": [3.0, 4.0]},
                ]
            },
            ["a", "b"],
        ),
        ({"data": [{"index": 0, "embedding": [1.0, 2.0]}]}, ["a", "b"]),
        (
            {
                "data": [
                    {"index": 0, "embedding": [1.0, 2.0]},
                    {"index": 1, "embedding": [3.0, 4.0]},
                    {"index": 2, "embedding": [5.0, 6.0]},
                ]
            },
            ["a", "b"],
        ),
        ({"data": [{"index": True, "embedding": [1.0, 2.0]}]}, ["a"]),
        ({"data": "not-a-list"}, ["a"]),
    ],
)
async def test_openai_invalid_indices_counts_and_shape(
    payload: dict[str, Any],
    texts: list[str],
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    client = _embedding_client(handler, api="openai")
    with pytest.raises(SemanticError) as exc_info:
        await client.embed(texts)
    assert exc_info.value.code == "invalid_response"


@pytest.mark.parametrize(
    ("raw_body", "texts"),
    [
        (b'{"embeddings":[[NaN,1.0]]}', ["a"]),
        (b'{"embeddings":[[Infinity,1.0]]}', ["a"]),
        (b'{"embeddings":[[true,1.0]]}', ["a"]),
        (b'{"embeddings":[[1.0,2.0],[1.0]]}', ["a", "b"]),
        (b'{"embeddings":[[]]}', ["a"]),
        (b'{"embeddings":[[1.0,"two"]]}', ["a"]),
        (b"not json", ["a"]),
        (b'{"embeddings":"not-a-list"}', ["a"]),
    ],
)
async def test_embedding_rejects_malformed_vectors(
    raw_body: bytes,
    texts: list[str],
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=raw_body)

    client = _embedding_client(handler)
    with pytest.raises(SemanticError) as exc_info:
        await client.embed(texts)
    assert exc_info.value.code == "invalid_response"


class _TrackedStream(httpx.AsyncByteStream):
    def __init__(self, data: bytes, *, chunk_size: int = 1024) -> None:
        self._data = data
        self._chunk_size = chunk_size
        self.emitted = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for start in range(0, len(self._data), self._chunk_size):
            chunk = self._data[start : start + self._chunk_size]
            self.emitted += len(chunk)
            yield chunk

    async def aclose(self) -> None:
        return None


async def test_embedding_response_over_8mib_is_rejected_while_streaming() -> None:
    stream = _TrackedStream(b"x" * (MAX_RESPONSE_BYTES + 4096))

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=stream)

    client = _embedding_client(handler)
    with pytest.raises(SemanticError) as exc_info:
        await client.embed(["a"])
    assert exc_info.value.code == "response_too_large"
    assert stream.emitted < len(stream._data)


async def test_qdrant_response_over_8mib_is_rejected() -> None:
    stream = _TrackedStream(b"x" * (MAX_RESPONSE_BYTES + 4096))

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=stream)

    client = _qdrant_client(handler)
    with pytest.raises(SemanticError) as exc_info:
        await client.server_info()
    assert exc_info.value.code == "response_too_large"
    assert stream.emitted < len(stream._data)


@pytest.mark.parametrize(
    ("error_factory", "expected_code"),
    [
        (
            lambda request: httpx.ReadTimeout("slow", request=request),
            "timeout",
        ),
        (
            lambda request: httpx.ConnectError("refused", request=request),
            "connect_error",
        ),
    ],
)
async def test_timeout_and_connect_error_mapping(
    error_factory: Callable[[httpx.Request], Exception],
    expected_code: str,
) -> None:
    calls = 0

    async def embedding_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise error_factory(request)

    embedder = _embedding_client(embedding_handler)
    with pytest.raises(SemanticError) as exc_info:
        await embedder.embed(["a"])
    assert exc_info.value.code == expected_code
    assert calls == 1

    calls = 0

    async def qdrant_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise error_factory(request)

    qdrant = _qdrant_client(qdrant_handler)
    with pytest.raises(SemanticError) as exc_info:
        await qdrant.server_info()
    assert exc_info.value.code == expected_code
    assert calls == 1


async def test_unknown_http_status_418_and_qdrant_statuses() -> None:
    embedding_requests: list[httpx.Request] = []

    async def embedding_handler(request: httpx.Request) -> httpx.Response:
        embedding_requests.append(request)
        return httpx.Response(418)

    embedder = _embedding_client(embedding_handler)
    with pytest.raises(SemanticError) as exc_info:
        await embedder.embed(["a"])
    assert exc_info.value.code == "http_418"
    assert exc_info.value.status == 418
    assert len(embedding_requests) == 1

    for status in (401, 500, 418):
        qdrant_requests: list[httpx.Request] = []

        async def handler(
            request: httpx.Request,
            *,
            _status: int = status,
            _requests: list[httpx.Request] = qdrant_requests,
        ) -> httpx.Response:
            _requests.append(request)
            return httpx.Response(_status)

        qdrant = _qdrant_client(handler)
        with pytest.raises(SemanticError) as exc_info:
            await qdrant.server_info()
        assert exc_info.value.code == f"http_{status}"
        assert exc_info.value.status == status
        assert len(qdrant_requests) == 1


async def test_qdrant_named_vector_config_and_missing_cases() -> None:
    requests: list[httpx.Request] = []

    async def named_handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "result": {
                    "config": {
                        "params": {
                            "vectors": {
                                "test_vector": {"size": 384, "distance": "Cosine"}
                            }
                        }
                    }
                },
            },
        )

    client = _qdrant_client(named_handler)
    size = await client.collection_vector_size("test_collection", "test_vector")
    assert size == 384
    assert len(requests) == 1
    assert requests[0].method == "GET"
    assert requests[0].url.path == "/collections/test_collection"
    assert "api-key" not in requests[0].headers

    async def unnamed_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "result": {
                    "config": {
                        "params": {
                            "vectors": {"size": 384, "distance": "Cosine"}
                        }
                    }
                },
            },
        )

    unnamed = _qdrant_client(unnamed_handler)
    with pytest.raises(SemanticError) as exc_info:
        await unnamed.collection_vector_size("test_collection", "test_vector")
    assert exc_info.value.code == "vector_missing"

    async def missing_vector_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "result": {
                    "config": {
                        "params": {
                            "vectors": {
                                "other_vector": {"size": 384, "distance": "Cosine"}
                            }
                        }
                    }
                },
            },
        )

    missing_vector = _qdrant_client(missing_vector_handler)
    with pytest.raises(SemanticError) as exc_info:
        await missing_vector.collection_vector_size("test_collection", "test_vector")
    assert exc_info.value.code == "vector_missing"

    async def missing_collection_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    missing_collection = _qdrant_client(missing_collection_handler)
    with pytest.raises(SemanticError) as exc_info:
        await missing_collection.collection_vector_size(
            "test_collection", "test_vector"
        )
    assert exc_info.value.code == "collection_missing"
    assert exc_info.value.status == 404


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"not json"),
        httpx.Response(200, json={"status": "error", "result": {}}),
        httpx.Response(200, json={"status": "ok", "result": {}}),
    ],
)
async def test_qdrant_malformed_success_body_is_invalid_response(
    response: httpx.Response,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return response

    client = _qdrant_client(handler)
    with pytest.raises(SemanticError) as exc_info:
        await client.collection_vector_size("test_collection", "test_vector")
    assert exc_info.value.code == "invalid_response"


async def test_qdrant_search_body_and_exclusion_filter() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "result": [
                    {
                        "id": "point-1",
                        "score": 0.9,
                        "payload": {"document_id": 1},
                    }
                ],
            },
        )

    client = _qdrant_client(handler, api_key="test-qdrant-key")
    hits = await client.search(
        "test_collection",
        "test_vector",
        [0.1, 0.2],
        limit=5,
    )
    assert hits == [
        {"id": "point-1", "score": 0.9, "payload": {"document_id": 1}}
    ]
    first = requests[0]
    assert first.method == "POST"
    assert first.url.path == "/collections/test_collection/points/search"
    assert first.headers["api-key"] == "test-qdrant-key"
    assert "authorization" not in first.headers
    assert json.loads(first.content) == {
        "vector": {"name": "test_vector", "vector": [0.1, 0.2]},
        "limit": 5,
        "with_payload": True,
        "with_vector": False,
    }

    await client.search(
        "test_collection",
        "test_vector",
        [0.1, 0.2],
        limit=3,
        exclude_document_id=42,
    )
    second_body = json.loads(requests[1].content)
    assert second_body["filter"] == {
        "must_not": [
            {"key": "document_id", "match": {"value": 42}}
        ]
    }
    assert second_body["limit"] == 3
    assert second_body["with_payload"] is True

    await client.search(
        "test_collection",
        "test_vector",
        [0.1, 0.2],
        limit=2,
        payload_fields=("document_id", "title", "metadata"),
    )
    third_body = json.loads(requests[2].content)
    assert third_body["with_payload"] == ["document_id", "title", "metadata"]

    await client.search(
        "test_collection",
        "test_vector",
        [0.1, 0.2],
        limit=2,
        payload_fields=[],
    )
    fourth_body = json.loads(requests[3].content)
    assert fourth_body["with_payload"] == []

    await client.search(
        "test_collection",
        "test_vector",
        [0.1, 0.2],
        limit=4,
        owner_id=7,
    )
    owner_body = json.loads(requests[4].content)
    assert owner_body["filter"] == {
        "must": [{"key": "owner_id", "match": {"value": 7}}]
    }
    assert "must_not" not in owner_body["filter"]

    await client.search(
        "test_collection",
        "test_vector",
        [0.1, 0.2],
        limit=4,
        exclude_document_id=42,
        owner_id=7,
    )
    combined_body = json.loads(requests[5].content)
    assert combined_body["filter"] == {
        "must": [{"key": "owner_id", "match": {"value": 7}}],
        "must_not": [{"key": "document_id", "match": {"value": 42}}],
    }

    requests.clear()
    with pytest.raises(ValueError):
        await client.search(
            "test_collection",
            "test_vector",
            [0.1, 0.2],
            limit=4,
            owner_id=True,
        )
    with pytest.raises(ValueError):
        await client.search(
            "test_collection",
            "test_vector",
            [0.1, 0.2],
            limit=4,
            owner_id="7",
        )
    assert requests == []


async def test_qdrant_search_rejects_more_hits_than_limit() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "result": [
                    {"id": "point-1", "score": 0.9, "payload": {}},
                    {"id": "point-2", "score": 0.8, "payload": {}},
                ],
            },
        )

    client = _qdrant_client(handler)
    with pytest.raises(SemanticError) as exc_info:
        await client.search(
            "test_collection",
            "test_vector",
            [0.1, 0.2],
            limit=1,
        )
    assert exc_info.value.code == "invalid_response"


async def test_qdrant_scroll_document_pagination_and_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = json.loads(request.content)
        if body.get("offset") is None:
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "result": {
                        "points": [{"id": "p1", "payload": {"chunk_key": "c1"}}],
                        "next_page_offset": 2,
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "result": {
                    "points": [{"id": "p2", "payload": {"chunk_key": "c2"}}],
                    "next_page_offset": None,
                },
            },
        )

    client = _qdrant_client(handler)
    points = await client.scroll_document("test_collection", 7)
    assert [point["id"] for point in points] == ["p1", "p2"]
    assert len(requests) == 2
    assert requests[0].url.path == "/collections/test_collection/points/scroll"
    first_body = json.loads(requests[0].content)
    assert first_body["filter"] == {
        "must": [{"key": "document_id", "match": {"value": 7}}]
    }
    assert first_body["limit"] == 256
    assert first_body["with_payload"] == [
        "content_hash",
        "chunk_key",
        "version_id",
        "title",
        "owner_id",
    ]
    assert first_body["with_vector"] is False
    assert "offset" not in first_body
    assert json.loads(requests[1].content)["offset"] == 2

    requests.clear()
    monkeypatch.setattr(qdrant_module, "MAX_SCROLL_POINTS", 3)

    async def cap_handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = json.loads(request.content)
        offset = body.get("offset") or 0
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "result": {
                    "points": [
                        {"id": f"p{offset + 1}", "payload": {}},
                        {"id": f"p{offset + 2}", "payload": {}},
                    ],
                    "next_page_offset": offset + 2,
                },
            },
        )

    capped = _qdrant_client(cap_handler)
    capped_points = await capped.scroll_document("test_collection", 7)
    assert len(capped_points) == 3
    assert len(requests) == 2


async def test_qdrant_scroll_document_ids_pagination_and_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = json.loads(request.content)
        if body.get("offset") is None:
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "result": {
                        "points": [
                            {"id": "p1", "payload": {"document_id": 1}},
                            {"id": "p2", "payload": {"document_id": 1}},
                        ],
                        "next_page_offset": "next",
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "result": {
                    "points": [{"id": "p3", "payload": {"document_id": 2}}],
                    "next_page_offset": None,
                },
            },
        )

    client = _qdrant_client(handler)
    ids = await client.scroll_document_ids("test_collection")
    assert ids == [1, 2]
    assert len(requests) == 2
    first_body = json.loads(requests[0].content)
    assert first_body["with_payload"] == ["document_id"]
    assert first_body["with_vector"] is False
    assert first_body["limit"] == 256
    assert "filter" not in first_body
    assert json.loads(requests[1].content)["offset"] == "next"

    requests.clear()
    monkeypatch.setattr(qdrant_module, "MAX_SCROLL_DOCUMENT_IDS", 2)

    async def cap_handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "result": {
                    "points": [
                        {"id": "p1", "payload": {"document_id": 1}},
                        {"id": "p2", "payload": {"document_id": 2}},
                    ],
                    "next_page_offset": "more",
                },
            },
        )

    capped = _qdrant_client(cap_handler)
    capped_ids = await capped.scroll_document_ids("test_collection")
    assert capped_ids == [1, 2]
    assert len(requests) == 1


async def test_qdrant_server_info_and_mutation_request_shapes() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "GET" and request.url.path == "/":
            return httpx.Response(
                200,
                json={"title": "qdrant", "version": "1.7.4"},
            )
        return httpx.Response(
            200,
            json={"status": "ok", "result": {"operation_id": 1}},
        )

    client = _qdrant_client(handler)
    info = await client.server_info()
    assert info == {"title": "qdrant", "version": "1.7.4"}
    assert requests[0].method == "GET"
    assert requests[0].url.path == "/"

    await client.create_collection("test_collection", "test_vector", 384)
    create_request = requests[-1]
    assert create_request.method == "PUT"
    assert create_request.url.path == "/collections/test_collection"
    assert json.loads(create_request.content) == {
        "vectors": {
            "test_vector": {"size": 384, "distance": "Cosine"}
        }
    }

    await client.ensure_payload_index("test_collection", "document_id")
    index_request = requests[-1]
    assert index_request.method == "PUT"
    assert index_request.url.path == "/collections/test_collection/index"
    assert json.loads(index_request.content) == {
        "field_name": "document_id",
        "field_schema": "integer",
    }

    await client.ensure_payload_index("test_collection", "owner_id")
    owner_index_request = requests[-1]
    assert owner_index_request.method == "PUT"
    assert owner_index_request.url.path == "/collections/test_collection/index"
    assert json.loads(owner_index_request.content) == {
        "field_name": "owner_id",
        "field_schema": "integer",
    }

    points = [
        {
            "id": f"point-{index}",
            "vector": {"test_vector": [0.1, 0.2]},
            "payload": {"document_id": 7},
        }
        for index in range(65)
    ]
    await client.upsert("test_collection", points)
    upsert_requests = requests[-2:]
    assert len(upsert_requests) == 2
    for upsert_request in upsert_requests:
        assert upsert_request.method == "PUT"
        assert upsert_request.url.path == "/collections/test_collection/points"
        assert upsert_request.url.params["wait"] == "true"
    first_body = json.loads(upsert_requests[0].content)
    second_body = json.loads(upsert_requests[1].content)
    assert len(first_body["points"]) == 64
    assert len(second_body["points"]) == 1
    assert first_body["points"][0] == points[0]

    await client.delete_points("test_collection", ["point-1", "point-2"])
    delete_points_request = requests[-1]
    assert delete_points_request.method == "POST"
    assert delete_points_request.url.path == "/collections/test_collection/points/delete"
    assert delete_points_request.url.params["wait"] == "true"
    assert json.loads(delete_points_request.content) == {
        "points": ["point-1", "point-2"]
    }

    await client.delete_document("test_collection", 7)
    delete_document_body = json.loads(requests[-1].content)
    assert delete_document_body == {
        "filter": {"must": [{"key": "document_id", "match": {"value": 7}}]}
    }

    await client.set_document_payload(
        "test_collection",
        7,
        {"title": "updated title", "version_id": "v2"},
    )
    update_request = requests[-1]
    assert update_request.url.path == "/collections/test_collection/points/payload"
    assert update_request.url.params["wait"] == "true"
    assert json.loads(update_request.content) == {
        "payload": {"title": "updated title", "version_id": "v2"},
        "filter": {"must": [{"key": "document_id", "match": {"value": 7}}]},
    }

    await client.upsert("test_collection", [])
    await client.delete_points("test_collection", [])


@pytest.mark.parametrize(
    "bad_name",
    ["../etc", "a/b", ".hidden", "name%2f", "x" * 129, ""],
)
async def test_qdrant_invalid_names_fail_before_network(bad_name: str) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"status": "ok", "result": True})

    client = _qdrant_client(handler)

    async def call(index: int) -> None:
        if index == 0:
            await client.collection_vector_size(bad_name, "test_vector")
        elif index == 1:
            await client.collection_vector_size("test_collection", bad_name)
        elif index == 2:
            await client.create_collection(bad_name, "test_vector", 3)
        elif index == 3:
            await client.create_collection("test_collection", bad_name, 3)
        elif index == 4:
            await client.search(bad_name, "test_vector", [0.1], 1)
        elif index == 5:
            await client.search("test_collection", bad_name, [0.1], 1)
        elif index == 6:
            await client.upsert(bad_name, [{"id": "p", "vector": {}}])
        elif index == 7:
            await client.scroll_document(bad_name, 1)
        elif index == 8:
            await client.scroll_document_ids(bad_name)
        elif index == 9:
            await client.delete_points(bad_name, ["p"])
        elif index == 10:
            await client.delete_document(bad_name, 1)
        elif index == 11:
            await client.set_document_payload(bad_name, 1, {})
        elif index == 12:
            await client.ensure_payload_index(bad_name)

    for method_index in range(13):
        with pytest.raises(SemanticError) as exc_info:
            await call(method_index)
        assert exc_info.value.code == "invalid_name"
    assert requests == []


async def test_auth_headers_and_redaction_in_errors_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_text = "SECRET_INPUT_AND_DOCUMENT_TEXT"
    secret_body = "SECRET_RESPONSE_BODY"
    key = "test-api-key-value"
    embedding_requests: list[httpx.Request] = []

    async def embedding_handler(request: httpx.Request) -> httpx.Response:
        embedding_requests.append(request)
        return httpx.Response(
            500,
            content=f"{secret_body} {key}".encode(),
        )

    embedder = _embedding_client(embedding_handler, api_key=key)
    with (
        caplog.at_level(logging.DEBUG),
        pytest.raises(SemanticError) as exc_info,
    ):
        await embedder.embed([secret_text])

    error = exc_info.value
    assert error.code == "http_500"
    assert embedding_requests[0].headers["authorization"] == f"Bearer {key}"
    for sensitive in (
        secret_text,
        secret_body,
        key,
        "https://embedding.example.test",
    ):
        assert sensitive not in str(error)
        assert sensitive not in repr(error)
        assert sensitive not in caplog.text

    qdrant_requests: list[httpx.Request] = []

    async def qdrant_handler(request: httpx.Request) -> httpx.Response:
        qdrant_requests.append(request)
        return httpx.Response(
            401,
            content=f"{secret_body} {key}".encode(),
        )

    qdrant = _qdrant_client(qdrant_handler, api_key=key)
    caplog.clear()
    with (
        caplog.at_level(logging.DEBUG),
        pytest.raises(SemanticError) as exc_info,
    ):
        await qdrant.server_info()

    error = exc_info.value
    assert error.code == "http_401"
    assert qdrant_requests[0].headers["api-key"] == key
    assert "authorization" not in qdrant_requests[0].headers
    for sensitive in (
        secret_body,
        key,
        "https://qdrant.example.test",
    ):
        assert sensitive not in str(error)
        assert sensitive not in repr(error)
        assert sensitive not in caplog.text


async def test_missing_api_keys_omit_auth_headers() -> None:
    embedding_requests: list[httpx.Request] = []

    async def embedding_handler(request: httpx.Request) -> httpx.Response:
        embedding_requests.append(request)
        return httpx.Response(200, json={"embeddings": [[1.0]]})

    embedder = _embedding_client(embedding_handler, api_key=None)
    await embedder.embed(["a"])
    assert "authorization" not in embedding_requests[0].headers

    qdrant_requests: list[httpx.Request] = []

    async def qdrant_handler(request: httpx.Request) -> httpx.Response:
        qdrant_requests.append(request)
        return httpx.Response(200, json={"title": "qdrant", "version": "1.7.4"})

    qdrant = _qdrant_client(qdrant_handler, api_key=None)
    await qdrant.server_info()
    assert "api-key" not in qdrant_requests[0].headers


# --- Egress validation tests (stage 071) --------------------------------------


async def test_embedding_egress_private_literal_zero_transport() -> None:
    """Private IP literal causes zero transport requests with egress error."""
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"embeddings": [[1.0]]})

    client = _embedding_client(handler, base_url="http://192.168.2.1")
    with pytest.raises(SemanticError) as exc_info:
        await client.embed(["x"])

    assert exc_info.value.code == "base_url_egress_blocked"
    assert len(requests) == 0


async def test_qdrant_egress_private_literal_zero_transport() -> None:
    """Private IP literal causes zero transport requests with egress error."""
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"title": "qdrant", "version": "1.7.4"})

    client = _qdrant_client(handler, base_url="http://192.168.2.1")
    with pytest.raises(SemanticError) as exc_info:
        await client.server_info()

    assert exc_info.value.code == "base_url_egress_blocked"
    assert len(requests) == 0


async def test_embedding_egress_validates_each_batch_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Egress validation runs for each batch request, not just constructor."""
    from scribe.semantic import embedding as embedding_module

    validation_calls: list[str] = []
    original_validate = embedding_module.assert_egress_allowed

    async def spy_validate(url: str) -> None:
        validation_calls.append(url)
        await original_validate(url)

    monkeypatch.setattr(embedding_module, "assert_egress_allowed", spy_validate)

    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "embeddings": [
                    [1.0, float(index)] for index in range(len(body["input"]))
                ]
            },
        )

    # Create enough inputs to require 2 batch requests (MAX_BATCH_SIZE + 1)
    texts = [f"input-{index}" for index in range(MAX_BATCH_SIZE + 1)]
    client = _embedding_client(handler)
    await client.embed(texts)

    assert len(validation_calls) == 2
    assert len(requests) == 2


async def test_qdrant_egress_validates_each_upsert_chunk_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Egress validation runs for each upsert chunk request."""
    from scribe.semantic import qdrant as qdrant_module

    validation_calls: list[str] = []
    original_validate = qdrant_module.assert_egress_allowed

    async def spy_validate(url: str) -> None:
        validation_calls.append(url)
        await original_validate(url)

    monkeypatch.setattr(qdrant_module, "assert_egress_allowed", spy_validate)

    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"status": "ok", "result": True})

    # Create more than MAX_UPSERT_POINTS points to require 2 chunk requests
    points = [
        {
            "id": f"point-{index}",
            "vector": {"test_vector": [0.1, 0.2]},
            "payload": {"document_id": 7},
        }
        for index in range(65)
    ]
    client = _qdrant_client(handler, base_url="https://qdrant.example.test")
    await client.upsert("test_collection", points)

    assert len(validation_calls) == 2
    assert len(requests) == 2


async def test_embedding_redirect_not_followed() -> None:
    """Redirect responses are not followed; exactly one transport request."""
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            302,
            headers={"Location": "http://internal.example.com/api/embed"},
        )

    client = _embedding_client(handler)
    with pytest.raises(SemanticError) as exc_info:
        await client.embed(["x"])

    assert exc_info.value.code == "http_302"
    assert len(requests) == 1


async def test_qdrant_redirect_not_followed() -> None:
    """Redirect responses are not followed; exactly one transport request."""
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            302,
            headers={"Location": "http://internal.example.com/"},
        )

    client = _qdrant_client(handler)
    with pytest.raises(SemanticError) as exc_info:
        await client.server_info()

    assert exc_info.value.code == "http_302"
    assert len(requests) == 1


async def test_embedding_egress_loopback_allowed_preserves_status_classification() -> None:
    """Loopback URLs are allowed; status codes are preserved, not egress errors."""
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(401)

    client = _embedding_client(handler, base_url="http://127.0.0.1:11434")
    with pytest.raises(SemanticError) as exc_info:
        await client.embed(["x"])

    assert exc_info.value.code == "http_401"
    assert exc_info.value.status == 401
    assert len(requests) == 1


async def test_qdrant_egress_loopback_allowed_preserves_status_classification() -> None:
    """Loopback URLs are allowed; status codes are preserved, not egress errors."""
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500)

    client = _qdrant_client(handler, base_url="http://127.0.0.1:6333")
    with pytest.raises(SemanticError) as exc_info:
        await client.server_info()

    assert exc_info.value.code == "http_500"
    assert exc_info.value.status == 500
    assert len(requests) == 1


async def test_embedding_egress_resolver_failure_zero_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hostname resolution failure blocks embedding before transport."""
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise AssertionError("transport should not be called")

    async def fail_resolve(host: str, port: int) -> list[tuple[object, ...]]:
        raise OSError("resolution failed")

    monkeypatch.setattr("scribe.egress._resolve_host", fail_resolve)
    client = _embedding_client(handler, base_url="http://blocked-resolver.test")
    with pytest.raises(SemanticError) as exc_info:
        await client.embed(["x"])

    assert exc_info.value.code == "base_url_egress_blocked"
    assert calls == 0


async def test_qdrant_egress_resolver_failure_zero_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hostname resolution failure blocks Qdrant before transport."""
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise AssertionError("transport should not be called")

    async def fail_resolve(host: str, port: int) -> list[tuple[object, ...]]:
        raise OSError("resolution failed")

    monkeypatch.setattr("scribe.egress._resolve_host", fail_resolve)
    client = _qdrant_client(handler, base_url="http://blocked-resolver.test")
    with pytest.raises(SemanticError) as exc_info:
        await client.server_info()

    assert exc_info.value.code == "base_url_egress_blocked"
    assert calls == 0
