"""Async HTTP client for Ollama and OpenAI-compatible embedding services."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any, Literal

import httpx

from scribe.egress import EGRESS_BLOCKED_CODE, EgressBlockedError, assert_egress_allowed
from scribe.semantic.errors import SemanticError
from scribe.services.settings import (
    SEMANTIC_EMBEDDING_SUFFIXES,
    normalize_base_url,
)

MAX_BATCH_SIZE = 16
MAX_INPUT_CHARS = 8000
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
MAX_LEGACY_CACHE_ENTRIES = 64
OLLAMA_EMBED_PATH = "/api/embed"
OLLAMA_LEGACY_EMBED_PATH = "/api/embeddings"
OPENAI_EMBED_PATH = "/embeddings"

_OLLAMA_LEGACY_CACHE: dict[str, None] = {}


def reset_ollama_legacy_cache() -> None:
    """Clear the bounded Ollama legacy-endpoint cache (used by tests)."""
    _OLLAMA_LEGACY_CACHE.clear()


def _is_legacy_ollama(base_url: str) -> bool:
    return base_url in _OLLAMA_LEGACY_CACHE


def _remember_legacy_ollama(base_url: str) -> None:
    if base_url in _OLLAMA_LEGACY_CACHE:
        return
    if len(_OLLAMA_LEGACY_CACHE) >= MAX_LEGACY_CACHE_ENTRIES:
        oldest = next(iter(_OLLAMA_LEGACY_CACHE))
        _OLLAMA_LEGACY_CACHE.pop(oldest)
    _OLLAMA_LEGACY_CACHE[base_url] = None


def _invalid_response() -> SemanticError:
    return SemanticError("invalid_response")


def _validate_vectors(
    raw_vectors: list[Any],
    expected_count: int,
) -> list[list[float]]:
    if len(raw_vectors) != expected_count:
        raise _invalid_response()
    dimension: int | None = None
    vectors: list[list[float]] = []
    for raw in raw_vectors:
        if not isinstance(raw, list) or not raw:
            raise _invalid_response()
        if dimension is None:
            dimension = len(raw)
        elif len(raw) != dimension:
            raise _invalid_response()
        vector: list[float] = []
        for value in raw:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise _invalid_response()
            try:
                number = float(value)
            except (OverflowError, ValueError):
                raise _invalid_response() from None
            if not math.isfinite(number):
                raise _invalid_response()
            vector.append(number)
        vectors.append(vector)
    return vectors


def _parse_ollama_batch(payload: Any, expected_count: int) -> list[list[float]]:
    if not isinstance(payload, dict):
        raise _invalid_response()
    embeddings = payload.get("embeddings")
    if not isinstance(embeddings, list):
        raise _invalid_response()
    return _validate_vectors(embeddings, expected_count)


def _parse_ollama_legacy(payload: Any) -> list[float]:
    if not isinstance(payload, dict):
        raise _invalid_response()
    return _validate_vectors([payload.get("embedding")], 1)[0]


def _parse_openai(payload: Any, expected_count: int) -> list[list[float]]:
    if not isinstance(payload, dict):
        raise _invalid_response()
    data = payload.get("data")
    if not isinstance(data, list) or len(data) != expected_count:
        raise _invalid_response()
    indexed: dict[int, Any] = {}
    for item in data:
        if not isinstance(item, dict):
            raise _invalid_response()
        index = item.get("index")
        if isinstance(index, bool) or not isinstance(index, int):
            raise _invalid_response()
        if index < 0 or index >= expected_count or index in indexed:
            raise _invalid_response()
        indexed[index] = item.get("embedding")
    if len(indexed) != expected_count:
        raise _invalid_response()
    ordered = [indexed[index] for index in range(expected_count)]
    return _validate_vectors(ordered, expected_count)


class EmbeddingClient:
    """Bounded async embedding client with stable error codes and no retries."""

    def __init__(
        self,
        api: Literal["ollama", "openai"],
        base_url: str,
        model: str,
        timeout_s: float,
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if api not in {"ollama", "openai"}:
            raise ValueError("unsupported embedding api")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if not model:
            raise ValueError("model must not be empty")
        self._api: Literal["ollama", "openai"] = api
        self._base_url = normalize_base_url(
            base_url,
            required=True,
            strip_suffixes=SEMANTIC_EMBEDDING_SUFFIXES,
        )
        self._model = model
        self._timeout_s = timeout_s
        self._api_key = api_key
        self._transport = transport

    def _timeout(self) -> httpx.Timeout:
        return httpx.Timeout(self._timeout_s, connect=min(10.0, self._timeout_s))

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    async def _post_json(self, path: str, body: dict[str, Any]) -> Any:
        try:
            await assert_egress_allowed(self._base_url)
        except EgressBlockedError:
            raise SemanticError(EGRESS_BLOCKED_CODE) from None
        url = f"{self._base_url}{path}"
        try:
            async with (
                httpx.AsyncClient(
                    timeout=self._timeout(),
                    transport=self._transport,
                    follow_redirects=False,
                ) as http,
                http.stream(
                    "POST",
                    url,
                    json=body,
                    headers=self._headers(),
                ) as response,
            ):
                status = response.status_code
                if not 200 <= status < 300:
                    raise SemanticError(f"http_{status}", status=status)
                raw = bytearray()
                too_large = False
                async for chunk in response.aiter_bytes():
                    raw.extend(chunk)
                    if len(raw) > MAX_RESPONSE_BYTES:
                        too_large = True
                        break
                if too_large:
                    raise SemanticError("response_too_large", status=status)
        except SemanticError:
            raise
        except httpx.TimeoutException:
            raise SemanticError("timeout") from None
        except (httpx.HTTPError, OSError):
            raise SemanticError("connect_error") from None
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise SemanticError("invalid_response", status=status) from None

    async def _embed_legacy_batch(self, batch: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in batch:
            payload = await self._post_json(
                OLLAMA_LEGACY_EMBED_PATH,
                {"model": self._model, "prompt": text},
            )
            vectors.append(_parse_ollama_legacy(payload))
        return _validate_vectors(vectors, len(batch))

    async def _embed_ollama_batch(self, batch: list[str]) -> list[list[float]]:
        if _is_legacy_ollama(self._base_url):
            return await self._embed_legacy_batch(batch)
        try:
            payload = await self._post_json(
                OLLAMA_EMBED_PATH,
                {"model": self._model, "input": batch},
            )
        except SemanticError as error:
            if error.code != "http_404":
                raise
            _remember_legacy_ollama(self._base_url)
            return await self._embed_legacy_batch(batch)
        return _parse_ollama_batch(payload, len(batch))

    async def _embed_openai_batch(self, batch: list[str]) -> list[list[float]]:
        payload = await self._post_json(
            OPENAI_EMBED_PATH,
            {"model": self._model, "input": batch},
        )
        return _parse_openai(payload, len(batch))

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        inputs = list(texts)
        if not inputs:
            return []
        bounded: list[str] = []
        for text in inputs:
            if not isinstance(text, str):
                raise TypeError("texts must contain strings")
            bounded.append(text[:MAX_INPUT_CHARS])

        results: list[list[float]] = []
        for start in range(0, len(bounded), MAX_BATCH_SIZE):
            batch = bounded[start : start + MAX_BATCH_SIZE]
            if self._api == "openai":
                vectors = await self._embed_openai_batch(batch)
            else:
                vectors = await self._embed_ollama_batch(batch)
            results.extend(vectors)
        return _validate_vectors(results, len(bounded))


__all__ = [
    "MAX_BATCH_SIZE",
    "MAX_INPUT_CHARS",
    "MAX_LEGACY_CACHE_ENTRIES",
    "MAX_RESPONSE_BYTES",
    "OLLAMA_EMBED_PATH",
    "OLLAMA_LEGACY_EMBED_PATH",
    "OPENAI_EMBED_PATH",
    "EmbeddingClient",
    "reset_ollama_legacy_cache",
]
