"""Best-effort semantic reference retrieval for speech editing."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import time
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from scribe.doc.blocks import Block
from scribe.semantic.embedding import EmbeddingClient
from scribe.semantic.errors import SemanticError
from scribe.semantic.keys import embedding_key_for, qdrant_key_for
from scribe.semantic.qdrant import QdrantClient
from scribe.services.settings import SearchCollection, SemanticSettings
from scribe.text import replace_surrogates

logger = logging.getLogger(__name__)

COLLECTION_DIM_TTL_S = 300.0
MAX_CACHE_ENTRIES = 128
MAX_TITLE_CHARS = 200
MAX_REPLICA_CHARS = 1500
MAX_LAST_BLOCK_CHARS = 500
MAX_QUERY_CHARS = 2000
MIN_TRUNCATED_CHARS = 100
TEXT_PAYLOAD_KEYS = ("document", "text", "content", "page_content", "chunk")
PATH_PAYLOAD_KEYS = ("path", "source", "file_path", "url")

_DIMENSION_CACHE: dict[tuple[str, str, str], tuple[int, float]] = {}


class Embedder(Protocol):
    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class QdrantSearcher(Protocol):
    async def collection_vector_size(
        self, collection: str, vector_name: str
    ) -> int: ...

    async def search(
        self,
        collection: str,
        vector_name: str,
        vector: Sequence[float],
        limit: int,
        exclude_document_id: int | None = None,
        *,
        owner_id: int | None = None,
    ) -> list[dict[str, Any]]: ...


EmbedderFactory = Callable[..., Embedder]
QdrantFactory = Callable[..., QdrantSearcher]


@dataclass(slots=True)
class RetrievalStats:
    at: datetime | None = None
    hits: int = 0
    chars: int = 0
    error_code: str | None = None


last_retrieval = RetrievalStats()


@dataclass(slots=True)
class _Candidate:
    source: str
    score: float
    text: str
    title: str | None = None
    path: str | None = None
    document_id: int | str | None = None


def reset_retrieval_stats() -> None:
    last_retrieval.at = None
    last_retrieval.hits = 0
    last_retrieval.chars = 0
    last_retrieval.error_code = None


def reset_dimension_cache() -> None:
    _DIMENSION_CACHE.clear()


def _invoke_factory[T](
    factory: Callable[..., T],
    semantic: SemanticSettings,
) -> T:
    try:
        parameters = inspect.signature(factory).parameters.values()
    except (TypeError, ValueError):
        return factory(semantic)
    positional = [
        parameter
        for parameter in parameters
        if parameter.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    has_varargs = any(
        parameter.kind is inspect.Parameter.VAR_POSITIONAL
        for parameter in parameters
    )
    if not positional and not has_varargs:
        return factory()
    return factory(semantic)


def _default_embedder(semantic: SemanticSettings) -> Embedder:
    return EmbeddingClient(
        semantic.embedding_api,
        semantic.embedding_base_url,
        semantic.embedding_model,
        float(semantic.embedding_timeout_s),
        api_key=embedding_key_for(semantic.embedding_base_url),
    )


def _default_qdrant(semantic: SemanticSettings) -> QdrantSearcher:
    return QdrantClient(
        semantic.qdrant_url,
        float(semantic.embedding_timeout_s),
        api_key=qdrant_key_for(semantic.qdrant_url),
    )


def _collapse_whitespace(value: str) -> str:
    return " ".join(replace_surrogates(value).split())


def _block_markdown(block: Block | Mapping[str, Any]) -> str:
    value = block.md if isinstance(block, Block) else block.get("md", "")
    return value if isinstance(value, str) else ""


def _build_query(
    title: str | None,
    replica: str,
    blocks: Sequence[Block | Mapping[str, Any]],
) -> str:
    parts: list[str] = []
    if title:
        normalized_title = _collapse_whitespace(title)[:MAX_TITLE_CHARS]
        if normalized_title:
            parts.append(normalized_title)
    normalized_replica = _collapse_whitespace(replica)[:MAX_REPLICA_CHARS]
    if normalized_replica:
        parts.append(normalized_replica)
    for block in reversed(blocks):
        markdown = _collapse_whitespace(_block_markdown(block))
        if markdown:
            parts.append(markdown[:MAX_LAST_BLOCK_CHARS])
            break
    return " ".join(parts)[:MAX_QUERY_CHARS]


def _sanitize_text(value: str) -> str:
    sanitized = replace_surrogates(value)
    chars: list[str] = []
    for char in sanitized:
        code = ord(char)
        if char in "\n\t":
            chars.append(char)
        elif code < 0x20 or 0x7F <= code <= 0x9F:
            continue
        else:
            chars.append(char)
    return "".join(chars).strip()


def _metadata_string(
    metadata: Mapping[str, Any],
    payload: Mapping[str, Any],
    keys: Sequence[str],
) -> str | None:
    for source in (metadata, payload):
        for key in keys:
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                sanitized = _sanitize_text(value)
                if sanitized:
                    return sanitized
    return None


def _metadata_document_id(
    metadata: Mapping[str, Any],
    payload: Mapping[str, Any],
) -> int | str | None:
    for source in (metadata, payload):
        value = source.get("document_id")
        if isinstance(value, bool) or value is None:
            continue
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            sanitized = _sanitize_text(value)
            if sanitized:
                return sanitized
    return None


def _extract_candidate(collection: str, hit: Mapping[str, Any]) -> _Candidate | None:
    score_raw = hit.get("score")
    if isinstance(score_raw, bool) or not isinstance(score_raw, (int, float)):
        return None
    score = float(score_raw)
    if not math.isfinite(score):
        return None
    payload = hit.get("payload")
    if not isinstance(payload, Mapping):
        return None

    raw_text: str | None = None
    for key in TEXT_PAYLOAD_KEYS:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            raw_text = value
            break
    if raw_text is None:
        return None
    text = _sanitize_text(raw_text)
    if not text:
        return None

    metadata_raw = payload.get("metadata")
    metadata: Mapping[str, Any] = (
        metadata_raw if isinstance(metadata_raw, Mapping) else {}
    )
    return _Candidate(
        source=collection,
        score=score,
        text=text,
        title=_metadata_string(metadata, payload, ("title",)),
        path=_metadata_string(metadata, payload, PATH_PAYLOAD_KEYS),
        document_id=_metadata_document_id(metadata, payload),
    )


def _normalize_dedup(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def _output_item(candidate: _Candidate, text: str) -> dict[str, Any]:
    item: dict[str, Any] = {
        "source": candidate.source,
        "score": round(candidate.score, 4),
    }
    if candidate.title is not None:
        item["title"] = candidate.title
    if candidate.path is not None:
        item["path"] = candidate.path
    if candidate.document_id is not None:
        item["document_id"] = candidate.document_id
    item["text"] = text
    return item


def _select_items(
    candidates: Sequence[_Candidate],
    *,
    top_k: int,
    max_context_chars: int,
) -> list[dict[str, Any]]:
    ordered = sorted(candidates, key=lambda candidate: candidate.score, reverse=True)
    kept: list[_Candidate] = []
    kept_normalized: list[str] = []
    for candidate in ordered:
        normalized = _normalize_dedup(candidate.text)
        if not normalized:
            continue
        if any(
            normalized in existing or existing in normalized
            for existing in kept_normalized
        ):
            continue
        kept.append(candidate)
        kept_normalized.append(normalized)
        if len(kept) >= top_k:
            break

    items: list[dict[str, Any]] = []
    used = 0
    for candidate in kept:
        remaining = max_context_chars - used
        if remaining < MIN_TRUNCATED_CHARS:
            break
        text = candidate.text
        if len(text) > remaining:
            text = text[:remaining].rstrip()
            if not text:
                break
            items.append(_output_item(candidate, text))
            used += len(text)
            break
        items.append(_output_item(candidate, text))
        used += len(text)
    return items


def _cache_key(
    qdrant_url: str,
    collection: str,
    vector_name: str,
) -> tuple[str, str, str]:
    return (qdrant_url, collection, vector_name)


def _cached_vector_size(key: tuple[str, str, str]) -> int | None:
    entry = _DIMENSION_CACHE.get(key)
    if entry is None:
        return None
    size, expires_at = entry
    if time.monotonic() >= expires_at:
        _DIMENSION_CACHE.pop(key, None)
        return None
    return size


def _store_vector_size(key: tuple[str, str, str], size: int) -> None:
    now = time.monotonic()
    expired = [
        cache_key
        for cache_key, (_size, expires_at) in _DIMENSION_CACHE.items()
        if now >= expires_at
    ]
    for cache_key in expired:
        _DIMENSION_CACHE.pop(cache_key, None)
    while len(_DIMENSION_CACHE) >= MAX_CACHE_ENTRIES:
        oldest = next(iter(_DIMENSION_CACHE))
        _DIMENSION_CACHE.pop(oldest, None)
    _DIMENSION_CACHE[key] = (size, now + COLLECTION_DIM_TTL_S)


def _validated_vector(raw_vectors: Any) -> list[float]:
    if not isinstance(raw_vectors, list) or len(raw_vectors) != 1:
        raise SemanticError("invalid_response")
    raw_vector = raw_vectors[0]
    if not isinstance(raw_vector, list) or not raw_vector:
        raise SemanticError("invalid_response")
    vector: list[float] = []
    for value in raw_vector:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SemanticError("invalid_response")
        number = float(value)
        if not math.isfinite(number):
            raise SemanticError("invalid_response")
        vector.append(number)
    return vector


async def _collection_size(
    qdrant: QdrantSearcher,
    semantic: SemanticSettings,
    collection: str,
    vector_name: str,
) -> int:
    key = _cache_key(semantic.qdrant_url, collection, vector_name)
    cached = _cached_vector_size(key)
    if cached is not None:
        return cached
    size = await qdrant.collection_vector_size(collection, vector_name)
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise SemanticError("invalid_response")
    _store_vector_size(key, size)
    return size


async def _query_collection(
    idx: int,
    entry: SearchCollection,
    semantic: SemanticSettings,
    qdrant: QdrantSearcher,
    vector: Sequence[float],
    document_id: int,
    owner_id: int | None,
) -> list[_Candidate]:
    if entry.collection == semantic.index_collection and owner_id is None:
        logger.warning(
            "semantic_collection_skipped code=owner_unavailable idx=%s",
            idx,
        )
        return []
    size = await _collection_size(
        qdrant,
        semantic,
        entry.collection,
        entry.vector_name,
    )
    if size != len(vector):
        logger.warning(
            "semantic_collection_skipped code=dimension_mismatch idx=%s",
            idx,
        )
        return []
    if entry.collection == semantic.index_collection:
        hits = await qdrant.search(
            entry.collection,
            entry.vector_name,
            vector,
            semantic.top_k,
            exclude_document_id=document_id,
            owner_id=owner_id,
        )
    else:
        hits = await qdrant.search(
            entry.collection,
            entry.vector_name,
            vector,
            semantic.top_k,
        )
    candidates: list[_Candidate] = []
    for hit in hits:
        if not isinstance(hit, Mapping):
            continue
        candidate = _extract_candidate(entry.collection, hit)
        if candidate is not None:
            candidates.append(candidate)
    return candidates


def _record_success(items: Sequence[Mapping[str, Any]]) -> None:
    last_retrieval.at = datetime.now(UTC)
    last_retrieval.hits = len(items)
    chars = 0
    for item in items:
        text = item.get("text")
        if isinstance(text, str):
            chars += len(text)
    last_retrieval.chars = chars
    last_retrieval.error_code = None


def _record_failure(code: str) -> None:
    last_retrieval.at = datetime.now(UTC)
    last_retrieval.hits = 0
    last_retrieval.chars = 0
    last_retrieval.error_code = code


async def _retrieve(
    semantic: SemanticSettings,
    *,
    title: str | None,
    replica: str,
    blocks: Sequence[Block | Mapping[str, Any]],
    document_id: int,
    owner_id: int | None,
    enabled: Sequence[tuple[int, SearchCollection]],
    embedder_factory: EmbedderFactory | None,
    qdrant_factory: QdrantFactory | None,
) -> list[dict[str, Any]]:
    query = _build_query(title, replica, blocks)
    if not query:
        _record_success([])
        return []

    embedder = (
        _default_embedder(semantic)
        if embedder_factory is None
        else _invoke_factory(embedder_factory, semantic)
    )
    raw_vectors = await embedder.embed([query])
    vector = _validated_vector(raw_vectors)
    qdrant = (
        _default_qdrant(semantic)
        if qdrant_factory is None
        else _invoke_factory(qdrant_factory, semantic)
    )
    results = await asyncio.gather(
        *(
            _query_collection(
                idx,
                entry,
                semantic,
                qdrant,
                vector,
                document_id,
                owner_id,
            )
            for idx, entry in enabled
        )
    )
    candidates = [candidate for group in results for candidate in group]
    items = _select_items(
        candidates,
        top_k=semantic.top_k,
        max_context_chars=semantic.max_context_chars,
    )
    _record_success(items)
    return items


async def retrieve_reference_context(
    semantic: SemanticSettings,
    *,
    title: str | None,
    replica: str,
    recent: Sequence[str],
    blocks: Sequence[Block | Mapping[str, Any]],
    document_id: int,
    owner_id: int | None = None,
    embedder_factory: EmbedderFactory | None = None,
    qdrant_factory: QdrantFactory | None = None,
) -> list[dict[str, Any]]:
    """Retrieve bounded reference snippets; every failure degrades to ``[]``."""
    del recent
    enabled = [
        (idx, entry)
        for idx, entry in enumerate(semantic.search_collections)
        if entry.enabled
    ]
    if not (semantic.enabled and semantic.retrieval_enabled) or not enabled:
        return []
    try:
        return await asyncio.wait_for(
            _retrieve(
                semantic,
                title=title,
                replica=replica,
                blocks=blocks,
                document_id=document_id,
                owner_id=owner_id,
                enabled=enabled,
                embedder_factory=embedder_factory,
                qdrant_factory=qdrant_factory,
            ),
            timeout=float(semantic.embedding_timeout_s),
        )
    except TimeoutError:
        _record_failure("timeout")
        logger.warning("semantic_retrieval_failed code=timeout")
        return []
    except Exception as exc:
        code = exc.code if isinstance(exc, SemanticError) else "retrieval_error"
        _record_failure(code)
        logger.warning("semantic_retrieval_failed code=%s", code)
        return []


__all__ = [
    "COLLECTION_DIM_TTL_S",
    "MAX_CACHE_ENTRIES",
    "MAX_LAST_BLOCK_CHARS",
    "MAX_QUERY_CHARS",
    "MAX_REPLICA_CHARS",
    "MAX_TITLE_CHARS",
    "MIN_TRUNCATED_CHARS",
    "Embedder",
    "EmbedderFactory",
    "QdrantFactory",
    "QdrantSearcher",
    "RetrievalStats",
    "last_retrieval",
    "reset_dimension_cache",
    "reset_retrieval_stats",
    "retrieve_reference_context",
]
