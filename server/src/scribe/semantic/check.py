"""Explicit operator-triggered semantic connectivity checks and local status."""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from scribe.models import SemanticIndexState
from scribe.semantic import indexer as indexer_module
from scribe.semantic import retrieval as retrieval_module
from scribe.semantic.embedding import EmbeddingClient
from scribe.semantic.errors import SemanticError
from scribe.semantic.keys import embedding_key_for, qdrant_key_for
from scribe.semantic.qdrant import QdrantClient
from scribe.services.settings import SemanticSettings, get_effective_settings
from scribe.text import replace_surrogates

logger = logging.getLogger(__name__)

EMBEDDING_TEST_TEXT = "scribe semantic connectivity check"
MAX_QUERY_CHARS = 500
MAX_TITLE_CHARS = 200
MISSING_COLLECTION_CODES = frozenset({"collection_missing", "http_404"})
_SEARCH_PAYLOAD_FIELDS = ("document_id", "title", "metadata")


class Embedder(Protocol):
    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class QdrantChecker(Protocol):
    async def server_info(self) -> dict[str, Any]: ...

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
        payload_fields: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]: ...


EmbedderFactory = Callable[..., Embedder]
QdrantFactory = Callable[..., QdrantChecker]


@dataclass(frozen=True, slots=True)
class _CollectionSpec:
    collection: str
    vector_name: str
    role: str


def _invoke_factory[T](factory: Callable[..., T], semantic: SemanticSettings) -> T:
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
    if not semantic.embedding_base_url:
        raise SemanticError("not_configured")
    return EmbeddingClient(
        semantic.embedding_api,
        semantic.embedding_base_url,
        semantic.embedding_model,
        float(semantic.embedding_timeout_s),
        api_key=embedding_key_for(semantic.embedding_base_url),
    )


def _default_qdrant(semantic: SemanticSettings) -> QdrantChecker:
    if not semantic.qdrant_url:
        raise SemanticError("not_configured")
    return QdrantClient(
        semantic.qdrant_url,
        float(semantic.embedding_timeout_s),
        api_key=qdrant_key_for(semantic.qdrant_url),
    )


def _resolve_embedder(
    semantic: SemanticSettings,
    factory: EmbedderFactory | None,
) -> tuple[Embedder | None, str | None]:
    try:
        if factory is None:
            return _default_embedder(semantic), None
        return _invoke_factory(factory, semantic), None
    except SemanticError as exc:
        logger.warning("semantic_check_client_failed code=%s", exc.code)
        return None, exc.code
    except Exception:
        logger.warning("semantic_check_client_failed code=config_error")
        return None, "config_error"


def _resolve_qdrant(
    semantic: SemanticSettings,
    factory: QdrantFactory | None,
) -> tuple[QdrantChecker | None, str | None]:
    try:
        if factory is None:
            return _default_qdrant(semantic), None
        return _invoke_factory(factory, semantic), None
    except SemanticError as exc:
        logger.warning("semantic_check_client_failed code=%s", exc.code)
        return None, exc.code
    except Exception:
        logger.warning("semantic_check_client_failed code=config_error")
        return None, "config_error"


def _validated_single_vector(raw_vectors: Any) -> list[float]:
    if not isinstance(raw_vectors, (list, tuple)) or len(raw_vectors) != 1:
        raise SemanticError("invalid_response")
    raw_vector = raw_vectors[0]
    if not isinstance(raw_vector, (list, tuple)) or not raw_vector:
        raise SemanticError("invalid_response")
    vector: list[float] = []
    for value in raw_vector:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SemanticError("invalid_response")
        try:
            number = float(value)
        except (OverflowError, ValueError):
            raise SemanticError("invalid_response") from None
        if not math.isfinite(number):
            raise SemanticError("invalid_response")
        vector.append(number)
    return vector


def _embedding_result(
    ok: bool,
    dimension: int | None,
    error_code: str | None,
) -> dict[str, Any]:
    return {
        "ok": ok,
        "dimension": dimension,
        "error_code": error_code,
    }


async def _run_embedding_probe(
    embedder: Embedder | None,
    init_error: str | None,
    timeout_s: float,
) -> tuple[dict[str, Any], int | None]:
    if embedder is None:
        code = init_error or "not_configured"
        return _embedding_result(False, None, code), None
    try:
        raw = await asyncio.wait_for(
            embedder.embed([EMBEDDING_TEST_TEXT]),
            timeout=timeout_s,
        )
        vector = _validated_single_vector(raw)
        return _embedding_result(True, len(vector), None), len(vector)
    except TimeoutError:
        logger.warning("semantic_check_embedding_failed code=timeout")
        return _embedding_result(False, None, "timeout"), None
    except SemanticError as exc:
        code = exc.code
        logger.warning("semantic_check_embedding_failed code=%s", code)
        return _embedding_result(False, None, code), None
    except Exception:
        logger.warning("semantic_check_embedding_failed code=embedding_error")
        return _embedding_result(False, None, "embedding_error"), None


async def _embed_query_vector(
    embedder: Embedder | None,
    init_error: str | None,
    query: str,
    timeout_s: float,
) -> tuple[list[float] | None, str | None]:
    if embedder is None:
        return None, init_error or "not_configured"
    try:
        safe_query = replace_surrogates(query)
        raw = await asyncio.wait_for(
            embedder.embed([safe_query]),
            timeout=timeout_s,
        )
        return _validated_single_vector(raw), None
    except TimeoutError:
        logger.warning("semantic_check_query_embedding_failed code=timeout")
        return None, "timeout"
    except SemanticError as exc:
        code = exc.code
        logger.warning("semantic_check_query_embedding_failed code=%s", code)
        return None, code
    except Exception:
        logger.warning(
            "semantic_check_query_embedding_failed code=embedding_error"
        )
        return None, "embedding_error"


def _collection_specs(semantic: SemanticSettings) -> list[_CollectionSpec]:
    specs: list[_CollectionSpec] = []
    seen: set[tuple[str, str, str]] = set()

    def add(collection: str, vector_name: str, role: str) -> None:
        key = (collection, vector_name, role)
        if key not in seen:
            seen.add(key)
            specs.append(_CollectionSpec(collection, vector_name, role))

    for entry in semantic.search_collections:
        if entry.enabled:
            add(entry.collection, entry.vector_name, "search")
    add(semantic.index_collection, semantic.index_vector_name, "index")
    return specs


def _unique_pairs(
    specs: Sequence[_CollectionSpec],
) -> list[tuple[str, str]]:
    seen: set[tuple[str, str]] = set()
    pairs: list[tuple[str, str]] = []
    for spec in specs:
        key = (spec.collection, spec.vector_name)
        if key not in seen:
            seen.add(key)
            pairs.append(key)
    return pairs


async def _bounded_results[T](
    items: Sequence[tuple[Coroutine[Any, Any, T], T]],
    *,
    deadline: float,
) -> list[T]:
    if not items:
        return []
    loop = asyncio.get_running_loop()
    tasks = [asyncio.create_task(awaitable) for awaitable, _ in items]
    try:
        remaining = max(0.0, deadline - loop.time())
        _done, pending = await asyncio.wait(tasks, timeout=remaining)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        results: list[T] = []
        for task, (_awaitable, fallback) in zip(tasks, items, strict=True):
            try:
                results.append(task.result())
            except asyncio.CancelledError:
                results.append(fallback)
        return results
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def _probe_qdrant_server(qdrant: QdrantChecker) -> dict[str, Any]:
    try:
        payload = await qdrant.server_info()
        version = (
            payload.get("version") if isinstance(payload, Mapping) else None
        )
        if not isinstance(version, str) or not version:
            raise SemanticError("invalid_response")
        return {"ok": True, "version": version, "error_code": None}
    except TimeoutError:
        logger.warning("semantic_check_qdrant_failed code=timeout")
        return {"ok": False, "version": None, "error_code": "timeout"}
    except SemanticError as exc:
        code = exc.code
        logger.warning("semantic_check_qdrant_failed code=%s", code)
        return {"ok": False, "version": None, "error_code": code}
    except Exception:
        logger.warning("semantic_check_qdrant_failed code=qdrant_error")
        return {"ok": False, "version": None, "error_code": "qdrant_error"}


async def _probe_collection(
    qdrant: QdrantChecker,
    collection: str,
    vector_name: str,
) -> tuple[bool, bool, int | None, str | None]:
    try:
        size = await qdrant.collection_vector_size(collection, vector_name)
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise SemanticError("invalid_response")
        return True, True, size, None
    except TimeoutError:
        logger.warning("semantic_check_collection_failed code=timeout")
        return False, False, None, "timeout"
    except SemanticError as exc:
        code = (
            "collection_missing"
            if exc.code in MISSING_COLLECTION_CODES
            else exc.code
        )
        if code != "vector_missing":
            logger.warning("semantic_check_collection_failed code=%s", code)
        if code == "vector_missing":
            return True, False, None, "vector_missing"
        return False, False, None, code
    except Exception:
        logger.warning("semantic_check_collection_failed code=qdrant_error")
        return False, False, None, "qdrant_error"


def _collection_item(
    spec: _CollectionSpec,
    probe: tuple[bool, bool, int | None, str | None],
    embedding_dimension: int | None,
    embedding_error: str | None,
) -> dict[str, Any]:
    exists, vector_found, size, code = probe
    compatible = False
    if exists and vector_found and size is not None:
        if embedding_dimension is not None:
            compatible = size == embedding_dimension
            if not compatible and code is None:
                code = "dimension_mismatch"
        elif code is None:
            code = embedding_error or "embedding_unavailable"
    return {
        "collection": spec.collection,
        "vector_name": spec.vector_name,
        "role": spec.role,
        "exists": exists,
        "vector_found": vector_found,
        "size": size,
        "compatible": compatible,
        "error_code": code,
    }


def _sanitize_text(value: str, max_chars: int) -> str:
    sanitized = replace_surrogates(value)
    cleaned: list[str] = []
    for char in sanitized:
        code = ord(char)
        if char in "\n\t" or (code >= 0x20 and not 0x7F <= code <= 0x9F):
            cleaned.append(char)
    return "".join(cleaned).strip()[:max_chars]


def _metadata_title(
    metadata: Mapping[str, Any],
    payload: Mapping[str, Any],
) -> str | None:
    for source in (metadata, payload):
        value = source.get("title")
        if isinstance(value, str) and value.strip():
            sanitized = _sanitize_text(value, MAX_TITLE_CHARS)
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
        if isinstance(value, str) and value.strip():
            sanitized = _sanitize_text(value, MAX_TITLE_CHARS)
            if sanitized:
                return sanitized
    return None


def _metadata_hit(hit: Mapping[str, Any]) -> dict[str, Any] | None:
    score_raw = hit.get("score")
    if isinstance(score_raw, bool) or not isinstance(score_raw, (int, float)):
        return None
    score = float(score_raw)
    if not math.isfinite(score):
        return None
    payload_raw = hit.get("payload")
    payload: Mapping[str, Any] = (
        payload_raw if isinstance(payload_raw, Mapping) else {}
    )
    metadata_raw = payload.get("metadata")
    metadata: Mapping[str, Any] = (
        metadata_raw if isinstance(metadata_raw, Mapping) else {}
    )
    item: dict[str, Any] = {"score": round(score, 4)}
    document_id = _metadata_document_id(metadata, payload)
    if document_id is not None:
        item["document_id"] = document_id
    title = _metadata_title(metadata, payload)
    if title is not None:
        item["title"] = title
    return item


async def _search_target(
    qdrant: QdrantChecker,
    pair: tuple[str, str],
    vector: Sequence[float],
    limit: int,
    owner_id: int | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    collection, vector_name = pair
    try:
        raw_hits = await qdrant.search(
            collection,
            vector_name,
            vector,
            limit,
            owner_id=owner_id,
            payload_fields=_SEARCH_PAYLOAD_FIELDS,
        )
        if not isinstance(raw_hits, list) or len(raw_hits) > limit:
            raise SemanticError("invalid_response")
        hits: list[dict[str, Any]] = []
        for raw_hit in raw_hits:
            if not isinstance(raw_hit, Mapping):
                continue
            normalized = _metadata_hit(raw_hit)
            if normalized is not None:
                hits.append(normalized)
        return hits, None
    except TimeoutError:
        logger.warning("semantic_check_search_failed code=timeout")
        return [], "timeout"
    except SemanticError as exc:
        code = exc.code
        logger.warning("semantic_check_search_failed code=%s", code)
        return [], code
    except Exception:
        logger.warning("semantic_check_search_failed code=qdrant_error")
        return [], "qdrant_error"


def _search_error_entries(
    specs: Sequence[_CollectionSpec],
    code: str,
) -> list[dict[str, Any]]:
    collections: list[str] = []
    seen: set[str] = set()
    for spec in specs:
        if spec.collection not in seen:
            seen.add(spec.collection)
            collections.append(spec.collection)
    return [
        {"collection": collection, "hits": [], "error_code": code}
        for collection in collections
    ]


async def _run_qdrant_stage(
    qdrant: QdrantChecker | None,
    init_error: str | None,
    semantic: SemanticSettings,
    specs: Sequence[_CollectionSpec],
    pairs: Sequence[tuple[str, str]],
    embedding_dimension: int | None,
    embedding_error: str | None,
    query_present: bool,
    query_vector: list[float] | None,
    query_error: str | None,
    timeout_s: float,
    owner_id: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    if qdrant is None:
        code = init_error or "not_configured"
        qdrant_result: dict[str, Any] = {
            "ok": False,
            "version": None,
            "error_code": code,
        }
        probes: dict[tuple[str, str], tuple[bool, bool, int | None, str | None]] = {
            pair: (False, False, None, code) for pair in pairs
        }
        collections = [
            _collection_item(
                spec,
                probes[(spec.collection, spec.vector_name)],
                embedding_dimension,
                embedding_error,
            )
            for spec in specs
        ]
        search = (
            _search_error_entries(specs, query_error or code)
            if query_present
            else []
        )
        return qdrant_result, collections, search

    deadline = asyncio.get_running_loop().time() + timeout_s
    probe_items: list[tuple[Coroutine[Any, Any, Any], Any]] = [
        (
            _probe_qdrant_server(qdrant),
            {"ok": False, "version": None, "error_code": "timeout"},
        )
    ]
    for collection, vector_name in pairs:
        probe_items.append(
            (
                _probe_collection(qdrant, collection, vector_name),
                (False, False, None, "timeout"),
            )
        )
    results = await _bounded_results(probe_items, deadline=deadline)
    qdrant_result = results[0]
    probes = {}
    for index, pair in enumerate(pairs):
        probes[pair] = results[index + 1]

    collections = [
        _collection_item(
            spec,
            probes[(spec.collection, spec.vector_name)],
            embedding_dimension,
            embedding_error,
        )
        for spec in specs
    ]

    search_items: list[dict[str, Any]] = []
    if query_present:
        if query_vector is None:
            search_items = _search_error_entries(
                specs, query_error or "embedding_error"
            )
        else:
            compatible_pairs: list[tuple[str, str]] = []
            for pair in pairs:
                exists, vector_found, size, _code = probes[pair]
                if (
                    exists
                    and vector_found
                    and size is not None
                    and size == len(query_vector)
                ):
                    compatible_pairs.append(pair)
            if compatible_pairs:
                search_jobs: list[
                    tuple[
                        Coroutine[
                            Any,
                            Any,
                            tuple[list[dict[str, Any]], str | None],
                        ],
                        tuple[list[dict[str, Any]], str | None],
                    ]
                ] = [
                    (
                        _search_target(
                            qdrant,
                            pair,
                            query_vector,
                            semantic.top_k,
                            owner_id=(
                                owner_id
                                if pair[0] == semantic.index_collection
                                else None
                            ),
                        ),
                        ([], "timeout"),
                    )
                    for pair in compatible_pairs
                ]
                search_results = await _bounded_results(
                    search_jobs, deadline=deadline
                )
                collection_order: list[str] = []
                grouped_hits: dict[str, list[dict[str, Any]]] = {}
                grouped_error: dict[str, str] = {}
                for pair, result in zip(
                    compatible_pairs, search_results, strict=True
                ):
                    collection = pair[0]
                    if collection not in grouped_hits:
                        collection_order.append(collection)
                        grouped_hits[collection] = []
                    hits, target_code = result
                    grouped_hits[collection].extend(hits)
                    if (
                        target_code is not None
                        and collection not in grouped_error
                    ):
                        grouped_error[collection] = target_code
                for collection in collection_order:
                    entry: dict[str, Any] = {
                        "collection": collection,
                        "hits": grouped_hits[collection],
                    }
                    if collection in grouped_error:
                        entry["error_code"] = grouped_error[collection]
                    search_items.append(entry)
    return qdrant_result, collections, search_items


async def run_semantic_check(
    session: AsyncSession,
    *,
    query: str | None = None,
    owner_id: int | None = None,
    embedder_factory: EmbedderFactory | None = None,
    qdrant_factory: QdrantFactory | None = None,
) -> dict[str, Any]:
    """Run a bounded, read-only semantic connectivity check.

    ``owner_id`` filters the generated Scribe index collection only;
    ``None`` is the approved operator diagnostic mode (no owner filter).
    """
    if query is not None and len(query) > MAX_QUERY_CHARS:
        raise ValueError("query_too_long")
    effective = await get_effective_settings(session)
    semantic = effective.semantic
    await session.rollback()
    timeout_s = max(0.001, float(semantic.embedding_timeout_s))
    embedder, embedder_error = _resolve_embedder(semantic, embedder_factory)
    qdrant, qdrant_error = _resolve_qdrant(semantic, qdrant_factory)

    embedding_result, embedding_dimension = await _run_embedding_probe(
        embedder, embedder_error, timeout_s
    )
    embedding_error_raw = embedding_result.get("error_code")
    embedding_error = (
        embedding_error_raw if isinstance(embedding_error_raw, str) else None
    )

    query_vector: list[float] | None = None
    query_error: str | None = None
    if query is not None:
        query_vector, query_error = await _embed_query_vector(
            embedder, embedder_error, query, timeout_s
        )

    specs = _collection_specs(semantic)
    pairs = _unique_pairs(specs)
    qdrant_result, collections, search_items = await _run_qdrant_stage(
        qdrant,
        qdrant_error,
        semantic,
        specs,
        pairs,
        embedding_dimension,
        embedding_error,
        query is not None,
        query_vector,
        query_error,
        timeout_s,
        owner_id,
    )

    result: dict[str, Any] = {
        "embedding": embedding_result,
        "qdrant": qdrant_result,
        "collections": collections,
    }
    if query is not None:
        result["search"] = search_items
    return result


def semantic_check_ok(result: Mapping[str, Any]) -> bool:
    embedding = result.get("embedding")
    if (
        not isinstance(embedding, Mapping)
        or embedding.get("ok") is not True
        or embedding.get("error_code") is not None
    ):
        return False
    qdrant = result.get("qdrant")
    if (
        not isinstance(qdrant, Mapping)
        or qdrant.get("ok") is not True
        or qdrant.get("error_code") is not None
    ):
        return False
    collections = result.get("collections")
    if not isinstance(collections, list):
        return False
    for item in collections:
        if not isinstance(item, Mapping):
            return False
        if (
            item.get("exists") is not True
            or item.get("vector_found") is not True
            or item.get("compatible") is not True
            or item.get("error_code") is not None
        ):
            return False
    search = result.get("search")
    if isinstance(search, list):
        for entry in search:
            if isinstance(entry, Mapping) and entry.get("error_code") is not None:
                return False
    return True


def _iso(value: Any) -> str | None:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, str):
        return value
    return None


async def get_semantic_status(session: AsyncSession) -> dict[str, Any]:
    """Return durable indexing and retrieval status without any network calls."""
    full_dirty = int(
        await session.scalar(
            select(func.count())
            .select_from(SemanticIndexState)
            .where(
                SemanticIndexState.indexed_seq < SemanticIndexState.dirty_seq
            )
        )
        or 0
    )
    cleanup_dirty = int(
        await session.scalar(
            select(func.count())
            .select_from(SemanticIndexState)
            .where(
                SemanticIndexState.cleanup_seq < SemanticIndexState.dirty_seq
            )
        )
        or 0
    )
    claimed = int(
        await session.scalar(
            select(func.count())
            .select_from(SemanticIndexState)
            .where(SemanticIndexState.claim_token.is_not(None))
        )
        or 0
    )
    retrying = int(
        await session.scalar(
            select(func.count())
            .select_from(SemanticIndexState)
            .where(SemanticIndexState.next_attempt_at.is_not(None))
        )
        or 0
    )
    error_row = (
        await session.execute(
            select(
                SemanticIndexState.last_error_code,
                SemanticIndexState.last_error_at,
            )
            .where(SemanticIndexState.last_error_at.is_not(None))
            .order_by(SemanticIndexState.last_error_at.desc())
            .limit(1)
        )
    ).first()
    last_error_code: str | None = None
    last_error_at: str | None = None
    if error_row is not None:
        code_value = error_row[0]
        if isinstance(code_value, str):
            last_error_code = code_value
        last_error_at = _iso(error_row[1])
    last_success_raw = await session.scalar(
        select(func.max(SemanticIndexState.last_success_at))
    )

    runner_task: Any = getattr(
        indexer_module.semantic_indexer, "_runner_task", None
    )
    started = bool(runner_task is not None and not runner_task.done())
    stats = retrieval_module.last_retrieval
    retrieval = {
        "at": _iso(stats.at),
        "hits": int(stats.hits),
        "chars": int(stats.chars),
        "error_code": stats.error_code,
    }
    return {
        "started": started,
        "full_dirty_count": full_dirty,
        "cleanup_dirty_count": cleanup_dirty,
        "claimed_count": claimed,
        "retrying_count": retrying,
        "last_error_code": last_error_code,
        "last_error_at": last_error_at,
        "last_success_at": _iso(last_success_raw),
        "last_retrieval": retrieval,
    }


__all__ = [
    "EMBEDDING_TEST_TEXT",
    "MAX_QUERY_CHARS",
    "Embedder",
    "EmbedderFactory",
    "QdrantChecker",
    "QdrantFactory",
    "get_semantic_status",
    "run_semantic_check",
    "semantic_check_ok",
]
