import hashlib
import json
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, inspect, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from scribe.app import create_app
from scribe.config import get_settings
from scribe.models import AppSetting
from scribe.services.settings import (
    DEFAULT_SYSTEM_PROMPT,
    LlmSettings,
    normalize_base_url,
    url_origin,
)

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}


async def test_defaults_round_trip(client: AsyncClient) -> None:
    response = await client.get("/api/settings")
    assert response.status_code == 200
    data = response.json()
    assert data["stt"] == {
        "base_url": "http://127.0.0.1:8300",
        "model": "gigaam-v4",
        "language": "ru",
        "chunk_ms": 320,
        "streaming": "auto",
    }
    assert data["llm"]["base_url"] == "https://api.deepseek.com"
    assert data["llm"]["model"] == "deepseek-v4-pro"
    assert data["llm"]["temperature"] == 0.2
    assert data["llm"]["max_tokens"] == 8192
    assert data["llm"]["timeout_s"] == 60
    assert data["llm"]["context_replicas"] == 3
    assert data["llm"]["system_prompt"] == DEFAULT_SYSTEM_PROMPT
    assert data["vad"] == {
        "pause_s": 5.0,
        "segment_silence_ms": 700,
        "max_segment_s": 25,
        "max_utterance_s": 120,
    }
    assert data["proofread"] == {"auto_pause_s": 60, "max_doc_chars": 60000}
    assert data["semantic"] == {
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
    assert data["llm_key"] == {
        "configured": False,
        "source": "none",
        "origin_matches": False,
    }


async def test_default_system_prompt_is_exact(client: AsyncClient) -> None:
    assert len(DEFAULT_SYSTEM_PROMPT) == 4811
    assert hashlib.sha256(DEFAULT_SYSTEM_PROMPT.encode("utf-8")).hexdigest() == (
        "3620f990a9b94266b1d1c3ea1ac0760ab593c5588d658b66ef45f858fd592869"
    )
    response = await client.get("/api/settings")
    assert response.status_code == 200
    assert response.json()["llm"]["system_prompt"] == DEFAULT_SYSTEM_PROMPT


async def test_settings_round_trip_and_normalization(client: AsyncClient) -> None:
    payload = {
        "stt": {
            "base_url": "http://127.0.0.1:8300/v1/audio/transcriptions/stream/",
            "model": "gigaam-v4",
            "language": "ru",
            "chunk_ms": 640,
            "streaming": "on",
        },
        "llm": {
            "base_url": "https://api.deepseek.com/v1/chat/completions/",
            "model": "deepseek-chat",
            "temperature": 0.5,
            "max_tokens": 1024,
            "timeout_s": 30,
            "system_prompt": "Custom prompt",
            "context_replicas": 2,
        },
        "vad": {
            "pause_s": 10,
            "segment_silence_ms": 500,
            "max_segment_s": 20,
            "max_utterance_s": 90,
        },
        "semantic": {
            "enabled": True,
            "retrieval_enabled": True,
            "qdrant_url": "http://qdrant.example:6333/",
            "embedding_api": "openai",
            "embedding_base_url": "http://embed.example:11434/api/embed/",
            "embedding_model": "custom-embed",
            "embedding_timeout_s": 20,
            "search_collections": [
                {"collection": "docs", "vector_name": "docs_vec", "enabled": True}
            ],
            "index_collection": "docs_index",
            "index_vector_name": "docs_vec",
            "top_k": 10,
            "max_context_chars": 8000,
            "index_debounce_s": 20,
        },
    }
    put = await client.put("/api/settings", headers=JSON_HEADERS, json=payload)
    assert put.status_code == 200
    data = put.json()
    assert data["stt"]["base_url"] == "http://127.0.0.1:8300"
    assert data["stt"]["chunk_ms"] == 640
    assert data["stt"]["streaming"] == "on"
    assert data["llm"]["base_url"] == "https://api.deepseek.com/v1"
    assert data["llm"]["model"] == "deepseek-chat"
    assert data["llm"]["system_prompt"] == "Custom prompt"
    assert data["vad"]["pause_s"] == 10.0
    assert data["semantic"]["qdrant_url"] == "http://qdrant.example:6333"
    assert data["semantic"]["embedding_base_url"] == "http://embed.example:11434"
    assert data["semantic"]["embedding_api"] == "openai"
    assert data["semantic"]["top_k"] == 10

    got = await client.get("/api/settings")
    assert got.status_code == 200
    assert got.json()["stt"] == data["stt"]
    assert got.json()["llm"] == data["llm"]
    assert got.json()["vad"] == data["vad"]
    assert got.json()["semantic"] == data["semantic"]

    partial = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"vad": {"pause_s": 1}},
    )
    assert partial.status_code == 200
    partial_data = partial.json()
    assert partial_data["vad"]["pause_s"] == 1.0
    assert partial_data["vad"]["segment_silence_ms"] == 500
    assert partial_data["llm"]["model"] == "deepseek-chat"
    assert partial_data["stt"]["chunk_ms"] == 640
    assert partial_data["semantic"] == data["semantic"]


@pytest.mark.parametrize("pause_s", [1, 1.0, 60, 60.0])
async def test_pause_s_boundaries_accepted(
    client: AsyncClient, pause_s: float
) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"vad": {"pause_s": pause_s}},
    )
    assert response.status_code == 200
    assert response.json()["vad"]["pause_s"] == float(pause_s)


@pytest.mark.parametrize("pause_s", [0, 0.5, 0.99, 60.01, 61])
async def test_pause_s_out_of_range_rejected(
    client: AsyncClient, pause_s: float
) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"vad": {"pause_s": pause_s}},
    )
    assert response.status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {"llm": {"temperature": -0.1}},
        {"llm": {"temperature": 2.1}},
        {"llm": {"max_tokens": 0}},
        {"llm": {"timeout_s": 0}},
        {"llm": {"context_replicas": 4}},
        {"llm": {"model": ""}},
        {"stt": {"chunk_ms": 10}},
        {"stt": {"streaming": "maybe"}},
        {"stt": {"model": ""}},
        {"vad": {"segment_silence_ms": 0}},
        {"vad": {"max_segment_s": 0}},
        {"vad": {"max_utterance_s": 0}},
    ],
)
async def test_invalid_ranges_rejected(
    client: AsyncClient, payload: dict[str, object]
) -> None:
    response = await client.put("/api/settings", headers=JSON_HEADERS, json=payload)
    assert response.status_code == 422


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "ftp://example.com",
        "not-a-url",
        "http://",
        "https:///path",
        "http://host:badport",
        "http://host/?query=1",
        "http://host/#fragment",
        "http://user:pass@host",
        "http://host/has space",
    ],
)
async def test_invalid_llm_base_url_rejected(client: AsyncClient, bad_url: str) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"llm": {"base_url": bad_url}},
    )
    assert response.status_code == 422


@pytest.mark.parametrize(
    "bad_url",
    [
        "ftp://example.com",
        "not-a-url",
        "http://",
        "http://host:badport",
        "http://host/?query=1",
        "http://host/#fragment",
        "http://user:pass@host",
        "http://host/has space",
    ],
)
async def test_invalid_stt_base_url_rejected(client: AsyncClient, bad_url: str) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"stt": {"base_url": bad_url}},
    )
    assert response.status_code == 422


async def test_empty_stt_base_url_allowed(client: AsyncClient) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"stt": {"base_url": ""}},
    )
    assert response.status_code == 200
    assert response.json()["stt"]["base_url"] == ""


@pytest.mark.parametrize(
    "payload",
    [
        {"llm_key": {"configured": True}},
        {"api_key": "secret-top-level-XYZ"},
        {"llm_secret": {"$secret": "secret-top-level-XYZ"}},
        {"llm": {"api_key": "secret-nested-XYZ"}},
        {"stt": {"api_key": "secret-nested-XYZ"}},
        {"vad": {"api_key": "secret-nested-XYZ"}},
    ],
)
async def test_general_put_rejects_key_fields_without_echo(
    client: AsyncClient, payload: dict[str, object]
) -> None:
    response = await client.put("/api/settings", headers=JSON_HEADERS, json=payload)
    assert response.status_code == 422
    assert "secret-top-level-XYZ" not in response.text
    assert "secret-nested-XYZ" not in response.text


async def test_settings_reject_surrogates_without_overwrite_and_accept_unicode(
    client: AsyncClient,
) -> None:
    valid = {
        "stt": {"model": "gigaam-😀", "language": "ru"},
        "llm": {"model": "model-🚀", "system_prompt": "Prior prompt 😀"},
    }
    put = await client.put("/api/settings", headers=JSON_HEADERS, json=valid)
    assert put.status_code == 200, put.text
    snapshot = put.json()
    surrogate = chr(0xD800)
    bad_payloads = [
        {"llm": {"system_prompt": "Bad " + surrogate}},
        {"llm": {"model": "bad-" + surrogate}},
        {"stt": {"language": "ru-" + surrogate}},
        {"stt": {"model": "bad-" + surrogate}},
        {"llm": {"base_url": "https://api.deepseek.com/" + surrogate}},
        {"stt": {"base_url": "http://127.0.0.1:8300/" + surrogate}},
    ]
    for payload in bad_payloads:
        response = await client.put(
            "/api/settings",
            headers=JSON_HEADERS,
            content=json.dumps(payload),
        )
        assert response.status_code == 422, payload

    got = await client.get("/api/settings")
    assert got.status_code == 200
    data = got.json()
    assert data["llm"]["system_prompt"] == "Prior prompt 😀"
    assert data["llm"]["model"] == "model-🚀"
    assert data["stt"]["model"] == "gigaam-😀"
    assert data["stt"]["language"] == "ru"
    assert data["llm"]["base_url"] == snapshot["llm"]["base_url"]
    assert data["stt"]["base_url"] == snapshot["stt"]["base_url"]

    with pytest.raises(ValueError, match="base_url_invalid"):
        normalize_base_url(
            "https://api.deepseek.com/" + surrogate, required=True
        )


async def test_url_helpers() -> None:
    assert normalize_base_url(
        "https://API.DeepSeek.com:443/v1/chat/completions/",
        required=True,
        strip_suffixes=("/chat/completions",),
    ) == "https://api.deepseek.com/v1"
    assert url_origin("https://api.deepseek.com/v1") == "https://api.deepseek.com"
    assert url_origin("https://api.deepseek.com:443/v1") == "https://api.deepseek.com"
    assert url_origin("http://127.0.0.1:9000/v1") == "http://127.0.0.1:9000"
    with pytest.raises(ValueError, match="base_url_required"):
        normalize_base_url("   ", required=True)
    assert normalize_base_url("   ", required=False) == ""


@pytest.mark.parametrize("auto_pause_s", [0, 10, 3600])
async def test_auto_pause_s_boundaries_accepted(
    client: AsyncClient, auto_pause_s: int
) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"proofread": {"auto_pause_s": auto_pause_s}},
    )
    assert response.status_code == 200
    assert response.json()["proofread"]["auto_pause_s"] == auto_pause_s


@pytest.mark.parametrize("auto_pause_s", [-1, 9, 3601, 60.5])
async def test_auto_pause_s_out_of_range_rejected(
    client: AsyncClient, auto_pause_s: float
) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"proofread": {"auto_pause_s": auto_pause_s}},
    )
    assert response.status_code == 422


@pytest.mark.parametrize("max_doc_chars", [1000, 200000])
async def test_max_doc_chars_boundaries_accepted(
    client: AsyncClient, max_doc_chars: int
) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"proofread": {"max_doc_chars": max_doc_chars}},
    )
    assert response.status_code == 200
    assert response.json()["proofread"]["max_doc_chars"] == max_doc_chars


@pytest.mark.parametrize("max_doc_chars", [999, 200001])
async def test_max_doc_chars_out_of_range_rejected(
    client: AsyncClient, max_doc_chars: int
) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"proofread": {"max_doc_chars": max_doc_chars}},
    )
    assert response.status_code == 422


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("auto_pause_s", "60"),
        ("auto_pause_s", "3600"),
        ("auto_pause_s", 60.0),
        ("auto_pause_s", 10.5),
        ("auto_pause_s", True),
        ("auto_pause_s", False),
        ("auto_pause_s", None),
        ("auto_pause_s", "abc"),
        ("auto_pause_s", []),
        ("auto_pause_s", {}),
        ("max_doc_chars", "60000"),
        ("max_doc_chars", "1000"),
        ("max_doc_chars", 60000.0),
        ("max_doc_chars", 1000.5),
        ("max_doc_chars", True),
        ("max_doc_chars", False),
        ("max_doc_chars", None),
        ("max_doc_chars", "abc"),
        ("max_doc_chars", []),
        ("max_doc_chars", {}),
    ],
)
async def test_proofread_strict_int_rejects_coercion_without_overwrite(
    client: AsyncClient, field: str, bad_value: object
) -> None:
    seed = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"proofread": {"auto_pause_s": 120, "max_doc_chars": 5000}},
    )
    assert seed.status_code == 200

    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"proofread": {field: bad_value}},
    )
    assert response.status_code == 422, (field, bad_value, response.text)

    got = await client.get("/api/settings")
    assert got.status_code == 200
    assert got.json()["proofread"] == {
        "auto_pause_s": 120,
        "max_doc_chars": 5000,
    }


async def test_proofread_unknown_key_rejected(client: AsyncClient) -> None:
    response = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"proofread": {"auto_pause_s": 60, "bogus": 1}},
    )
    assert response.status_code == 422


async def test_proofread_partial_update_preserves_other_field(
    client: AsyncClient,
) -> None:
    put = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"proofread": {"auto_pause_s": 120, "max_doc_chars": 5000}},
    )
    assert put.status_code == 200
    assert put.json()["proofread"] == {"auto_pause_s": 120, "max_doc_chars": 5000}

    partial = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"proofread": {"auto_pause_s": 0}},
    )
    assert partial.status_code == 200
    assert partial.json()["proofread"] == {"auto_pause_s": 0, "max_doc_chars": 5000}

    partial = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"proofread": {"max_doc_chars": 1000}},
    )
    assert partial.status_code == 200
    assert partial.json()["proofread"] == {"auto_pause_s": 0, "max_doc_chars": 1000}


async def test_llm_only_update_isolates_proofread_row(
    client: AsyncClient, session: AsyncSession
) -> None:
    put = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"proofread": {"auto_pause_s": 30}},
    )
    assert put.status_code == 200

    llm_put = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"llm": {"model": "deepseek-chat"}},
    )
    assert llm_put.status_code == 200
    assert llm_put.json()["proofread"] == {"auto_pause_s": 30, "max_doc_chars": 60000}

    row = await session.scalar(select(AppSetting).where(AppSetting.key == "llm"))
    assert row is not None
    assert set(row.value.keys()) == set(LlmSettings.model_fields)


async def test_missing_proofread_row_yields_defaults(
    client: AsyncClient, engine: AsyncEngine
) -> None:
    put = await client.put(
        "/api/settings",
        headers=JSON_HEADERS,
        json={"proofread": {"auto_pause_s": 100, "max_doc_chars": 2000}},
    )
    assert put.status_code == 200

    async with engine.begin() as connection:
        await connection.execute(
            delete(AppSetting.__table__).where(AppSetting.key == "proofread")
        )

    got = await client.get("/api/settings")
    assert got.status_code == 200
    assert got.json()["proofread"] == {"auto_pause_s": 60, "max_doc_chars": 60000}


async def test_put_without_x_scribe_header_is_forbidden(client: AsyncClient) -> None:
    response = await client.put(
        "/api/settings",
        headers={"Content-Type": "application/json"},
        json={"proofread": {"auto_pause_s": 30}},
    )
    assert response.status_code == 403


async def test_healthz_reports_db_ok(client: AsyncClient) -> None:
    response = await client.get("/api/healthz")
    assert response.status_code == 200
    assert response.json() == {"db": "ok"}


async def test_schema_metadata_creates_all_tables(engine: AsyncEngine) -> None:
    async with engine.connect() as connection:
        tables = await connection.run_sync(
            lambda sync_conn: inspect(sync_conn).get_table_names()
        )
    assert set(tables) == {
        "documents",
        "utterances",
        "versions",
        "edits",
        "app_settings",
        "semantic_index_state",
        "folders",
        "users",
        "auth_sessions",
        "document_shares",
        "document_share_blocks",
    }


async def test_static_web_dist_served_when_present(
    engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    web_dist = tmp_path / "dist"
    web_dist.mkdir()
    (web_dist / "index.html").write_text("<html>scribe</html>", encoding="utf-8")
    monkeypatch.setenv("SCRIBE_WEB_DIST", str(web_dist))
    get_settings.cache_clear()
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as http:
        index = await http.get("/")
        assert index.status_code == 200
        assert "scribe" in index.text
        api = await http.get("/api/settings")
        assert api.status_code == 401
        assert api.json() == {"detail": {"code": "authentication_required"}}
