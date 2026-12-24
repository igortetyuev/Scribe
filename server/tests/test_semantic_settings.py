import logging

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from scribe.config import get_settings
from scribe.models import AppSetting
from scribe.services.settings import (
    EffectiveSettings,
    SemanticSettings,
    get_effective_settings,
)

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}

DEFAULT_SEMANTIC = {
    "enabled": False,
    "retrieval_enabled": False,
    "indexing_enabled": False,
    "qdrant_url": "",
    "embedding_api": "ollama",
    "embedding_base_url": "",
    "embedding_model": "bge-m3",
    "embedding_timeout_s": 10,
    "search_collections": [],
    "index_collection": "scribe_documents__bgem3",
    "index_vector_name": "ollama-bge-m3",
    "top_k": 5,
    "max_context_chars": 4000,
    "index_debounce_s": 10,
}

QDRANT_URL = "http://qdrant.example:6333"
EMBEDDING_URL = "http://embed.example:11434"


async def test_semantic_defaults_are_disabled(client: AsyncClient) -> None:
    response = await client.get("/api/settings")
    assert response.status_code == 200
    assert response.json()["semantic"] == DEFAULT_SEMANTIC


async def test_semantic_env_overrides_reflected_and_keys_not_exposed(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    qdrant_key = "qdrant-secret-XYZ"
    embedding_key = "embedding-secret-XYZ"
    monkeypatch.setenv("SCRIBE_SEMANTIC_QDRANT_URL", f"{QDRANT_URL}/")
    monkeypatch.setenv("SCRIBE_SEMANTIC_EMBEDDING_API", "openai")
    monkeypatch.setenv(
        "SCRIBE_SEMANTIC_EMBEDDING_BASE_URL",
        "https://embed.example/api/embeddings/",
    )
    monkeypatch.setenv("SCRIBE_SEMANTIC_EMBEDDING_MODEL", "text-embedding-test")
    monkeypatch.setenv("SCRIBE_SEMANTIC_INDEX_COLLECTION", "custom_docs")
    monkeypatch.setenv("SCRIBE_SEMANTIC_INDEX_VECTOR_NAME", "custom_vec")
    monkeypatch.setenv("SCRIBE_QDRANT_API_KEY", qdrant_key)
    monkeypatch.setenv("SCRIBE_EMBEDDING_API_KEY", embedding_key)
    get_settings.cache_clear()

    response = await client.get("/api/settings")
    assert response.status_code == 200
    assert response.json()["semantic"] == {
        **DEFAULT_SEMANTIC,
        "qdrant_url": QDRANT_URL,
        "embedding_api": "openai",
        "embedding_base_url": "https://embed.example",
        "embedding_model": "text-embedding-test",
        "index_collection": "custom_docs",
        "index_vector_name": "custom_vec",
    }
    assert qdrant_key not in response.text
    assert embedding_key not in response.text


async def test_semantic_env_keys_not_stored_in_settings_row(
    client: AsyncClient,
    session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SCRIBE_QDRANT_API_KEY", "qdrant-secret-XYZ")
    monkeypatch.setenv("SCRIBE_EMBEDDING_API_KEY", "embedding-secret-XYZ")
    get_settings.cache_clear()

    put = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"semantic": {"top_k": 6}},
    )
    assert put.status_code == 200
    row = await session.scalar(select(AppSetting).where(AppSetting.key == "semantic"))
    assert row is not None
    assert "qdrant-secret-XYZ" not in str(row.value)
    assert "embedding-secret-XYZ" not in str(row.value)
    assert "api_key" not in row.value


@pytest.mark.parametrize(
    "bad_url",
    [
        "ftp://qdrant.example",
        "not-a-url",
        "http://user:pass@qdrant.example",
        "http://user@qdrant.example",
        "http://qdrant.example/?query=1",
        "http://qdrant.example/#fragment",
        "http://qdrant.example/\x00",
        "http://qdrant.example/\n",
    ],
)
@pytest.mark.parametrize("field", ["qdrant_url", "embedding_base_url"])
async def test_semantic_invalid_urls_rejected(
    client: AsyncClient, field: str, bad_url: str
) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"semantic": {field: bad_url}},
    )
    assert response.status_code == 422


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://embed.example/api/embed", "https://embed.example"),
        ("https://embed.example/api/embed/", "https://embed.example"),
        ("https://embed.example/api/embeddings", "https://embed.example"),
        ("https://embed.example/api/embeddings/", "https://embed.example"),
        ("https://embed.example/embeddings", "https://embed.example"),
        ("https://embed.example/v1/embeddings/", "https://embed.example/v1"),
    ],
)
async def test_semantic_embedding_url_suffix_normalized(
    client: AsyncClient, url: str, expected: str
) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"semantic": {"embedding_base_url": url}},
    )
    assert response.status_code == 200
    assert response.json()["semantic"]["embedding_base_url"] == expected


@pytest.mark.parametrize(
    "bad_name",
    ["../x", "", ".hidden", "a" * 129, "bad/name", "bad name", "bad\x00name"],
)
@pytest.mark.parametrize("field", ["index_collection", "index_vector_name"])
async def test_semantic_invalid_index_names_rejected(
    client: AsyncClient, field: str, bad_name: str
) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"semantic": {field: bad_name}},
    )
    assert response.status_code == 422


@pytest.mark.parametrize(
    "bad_name",
    ["../x", "", ".hidden", "a" * 129, "bad/name", "bad name", "bad\x00name"],
)
@pytest.mark.parametrize("field", ["collection", "vector_name"])
async def test_semantic_invalid_search_collection_names_rejected(
    client: AsyncClient, field: str, bad_name: str
) -> None:
    entry = {
        "collection": "valid_docs",
        "vector_name": "valid_vec",
        "enabled": True,
    }
    entry[field] = bad_name
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"semantic": {"search_collections": [entry]}},
    )
    assert response.status_code == 422


async def test_semantic_duplicate_collections_rejected(client: AsyncClient) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={
            "semantic": {
                "search_collections": [
                    {
                        "collection": "docs",
                        "vector_name": "vec_a",
                        "enabled": True,
                    },
                    {
                        "collection": "docs",
                        "vector_name": "vec_b",
                        "enabled": True,
                    },
                ]
            }
        },
    )
    assert response.status_code == 422


async def test_semantic_more_than_eight_collections_rejected(
    client: AsyncClient,
) -> None:
    entries = [
        {
            "collection": f"docs_{index}",
            "vector_name": f"vec_{index}",
            "enabled": True,
        }
        for index in range(9)
    ]
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"semantic": {"search_collections": entries}},
    )
    assert response.status_code == 422


async def test_semantic_eight_collections_accepted(client: AsyncClient) -> None:
    entries = [
        {
            "collection": f"docs_{index}",
            "vector_name": f"vec_{index}",
            "enabled": True,
        }
        for index in range(8)
    ]
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"semantic": {"search_collections": entries}},
    )
    assert response.status_code == 200
    assert response.json()["semantic"]["search_collections"] == entries


@pytest.mark.parametrize(
    "collections",
    [
        [],
        [{"collection": "docs", "vector_name": "vec", "enabled": False}],
    ],
)
async def test_semantic_enabled_retrieval_requires_enabled_collection(
    client: AsyncClient, collections: list[dict[str, object]]
) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={
            "semantic": {
                "enabled": True,
                "retrieval_enabled": True,
                "qdrant_url": QDRANT_URL,
                "embedding_base_url": EMBEDDING_URL,
                "search_collections": collections,
            }
        },
    )
    assert response.status_code == 422


async def test_semantic_enabled_retrieval_requires_urls(client: AsyncClient) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={
            "semantic": {
                "enabled": True,
                "retrieval_enabled": True,
                "search_collections": [
                    {"collection": "docs", "vector_name": "vec", "enabled": True}
                ],
            }
        },
    )
    assert response.status_code == 422


async def test_semantic_enabled_retrieval_valid_accepted(client: AsyncClient) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={
            "semantic": {
                "enabled": True,
                "retrieval_enabled": True,
                "qdrant_url": QDRANT_URL,
                "embedding_base_url": EMBEDDING_URL,
                "search_collections": [
                    {"collection": "docs", "vector_name": "vec", "enabled": True}
                ],
            }
        },
    )
    assert response.status_code == 200
    assert response.json()["semantic"]["enabled"] is True
    assert response.json()["semantic"]["retrieval_enabled"] is True


@pytest.mark.parametrize(
    "urls",
    [
        {},
        {"qdrant_url": QDRANT_URL},
        {"embedding_base_url": EMBEDDING_URL},
    ],
)
async def test_semantic_enabled_indexing_requires_urls(
    client: AsyncClient, urls: dict[str, str]
) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={
            "semantic": {
                "enabled": True,
                "indexing_enabled": True,
                **urls,
            }
        },
    )
    assert response.status_code == 422


async def test_semantic_enabled_indexing_valid_accepted(client: AsyncClient) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={
            "semantic": {
                "enabled": True,
                "indexing_enabled": True,
                "qdrant_url": QDRANT_URL,
                "embedding_base_url": EMBEDDING_URL,
            }
        },
    )
    assert response.status_code == 200
    assert response.json()["semantic"]["indexing_enabled"] is True


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("embedding_timeout_s", 0),
        ("embedding_timeout_s", 121),
        ("top_k", 0),
        ("top_k", 21),
        ("max_context_chars", 499),
        ("max_context_chars", 20001),
        ("index_debounce_s", 0),
        ("index_debounce_s", 601),
        ("embedding_timeout_s", "10"),
        ("embedding_timeout_s", 10.0),
        ("embedding_timeout_s", True),
        ("top_k", "5"),
        ("top_k", 5.0),
        ("max_context_chars", "4000"),
        ("max_context_chars", 4000.0),
        ("index_debounce_s", "10"),
        ("index_debounce_s", 10.0),
    ],
)
async def test_semantic_numeric_bounds_and_strict_ints(
    client: AsyncClient, field: str, bad_value: object
) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"semantic": {field: bad_value}},
    )
    assert response.status_code == 422


async def test_semantic_numeric_boundaries_accepted(client: AsyncClient) -> None:
    low = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={
            "semantic": {
                "embedding_timeout_s": 1,
                "top_k": 1,
                "max_context_chars": 500,
                "index_debounce_s": 1,
            }
        },
    )
    assert low.status_code == 200
    assert low.json()["semantic"]["top_k"] == 1
    high = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={
            "semantic": {
                "embedding_timeout_s": 120,
                "top_k": 20,
                "max_context_chars": 20000,
                "index_debounce_s": 600,
            }
        },
    )
    assert high.status_code == 200
    assert high.json()["semantic"]["max_context_chars"] == 20000


async def test_semantic_partial_update_preserves_other_fields(
    client: AsyncClient,
) -> None:
    seeded = {
        "qdrant_url": QDRANT_URL,
        "embedding_api": "openai",
        "embedding_base_url": EMBEDDING_URL,
        "embedding_model": "custom-model",
        "embedding_timeout_s": 30,
        "search_collections": [
            {"collection": "docs", "vector_name": "docs_vec", "enabled": True}
        ],
        "index_collection": "idx_docs",
        "index_vector_name": "idx_vec",
        "top_k": 9,
        "max_context_chars": 9000,
        "index_debounce_s": 30,
    }
    put = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"semantic": seeded},
    )
    assert put.status_code == 200
    assert put.json()["semantic"] == {**DEFAULT_SEMANTIC, **seeded}

    partial = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"semantic": {"top_k": 7}},
    )
    assert partial.status_code == 200
    assert partial.json()["semantic"] == {**DEFAULT_SEMANTIC, **seeded, "top_k": 7}


async def test_semantic_update_leaves_other_sections_unchanged(
    client: AsyncClient,
) -> None:
    seed = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={
            "llm": {"model": "custom-llm", "timeout_s": 45},
            "proofread": {"auto_pause_s": 30},
            "stt": {"chunk_ms": 640},
        },
    )
    assert seed.status_code == 200
    before = seed.json()

    update = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={
            "semantic": {
                "qdrant_url": QDRANT_URL,
                "top_k": 8,
            }
        },
    )
    assert update.status_code == 200
    after = update.json()
    assert after["semantic"]["qdrant_url"] == QDRANT_URL
    assert after["semantic"]["top_k"] == 8
    assert after["llm"] == before["llm"]
    assert after["stt"] == before["stt"]
    assert after["vad"] == before["vad"]
    assert after["proofread"] == before["proofread"]
    assert after["llm_key"] == before["llm_key"]


async def test_semantic_invalid_update_has_no_partial_write(
    client: AsyncClient,
) -> None:
    seed = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"llm": {"model": "stable-llm"}, "semantic": {"top_k": 6}},
    )
    assert seed.status_code == 200

    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={
            "llm": {"model": "should-not-stick"},
            "semantic": {
                "enabled": True,
                "retrieval_enabled": True,
                "qdrant_url": QDRANT_URL,
                "embedding_base_url": EMBEDDING_URL,
            },
        },
    )
    assert response.status_code == 422

    got = await client.get("/api/settings")
    assert got.status_code == 200
    assert got.json()["llm"]["model"] == "stable-llm"
    assert got.json()["semantic"]["top_k"] == 6
    assert got.json()["semantic"]["enabled"] is False


@pytest.mark.parametrize(
    "corrupt_value",
    [
        {
            "enabled": True,
            "retrieval_enabled": True,
            "qdrant_url": "ftp://secret-host-should-not-log",
            "embedding_base_url": "ftp://secret-host-should-not-log",
        },
        {"enabled": "yes"},
        {"bogus": "value"},
        "not-a-dict",
    ],
)
async def test_corrupt_stored_semantic_falls_back_to_disabled_defaults(
    client: AsyncClient,
    session: AsyncSession,
    caplog: pytest.LogCaptureFixture,
    corrupt_value: object,
) -> None:
    row = await session.get(AppSetting, "semantic")
    if row is None:
        session.add(AppSetting(key="semantic", value=corrupt_value))
    else:
        row.value = corrupt_value
    await session.commit()

    with caplog.at_level(logging.WARNING, logger="scribe.services.settings"):
        response = await client.get("/api/settings")
        assert response.status_code == 200
        assert response.json()["semantic"] == DEFAULT_SEMANTIC

        effective: EffectiveSettings = await get_effective_settings(session)
        assert effective.semantic == SemanticSettings()

    warning_records = [
        record
        for record in caplog.records
        if record.name == "scribe.services.settings" and record.levelno >= logging.WARNING
    ]
    assert warning_records
    assert {record.getMessage() for record in warning_records} == {
        "semantic_settings_invalid"
    }
    assert "secret-host-should-not-log" not in caplog.text


async def test_semantic_unknown_field_rejected(client: AsyncClient) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"semantic": {"bogus": 1}},
    )
    assert response.status_code == 422


async def test_semantic_search_collection_unknown_field_rejected(
    client: AsyncClient,
) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={
            "semantic": {
                "search_collections": [
                    {
                        "collection": "docs",
                        "vector_name": "vec",
                        "enabled": True,
                        "bogus": 1,
                    }
                ]
            }
        },
    )
    assert response.status_code == 422
