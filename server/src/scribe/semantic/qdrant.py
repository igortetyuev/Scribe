"""Async HTTP client for Qdrant with bounded responses and stable errors."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import quote

import httpx

from scribe.egress import EGRESS_BLOCKED_CODE, EgressBlockedError, assert_egress_allowed
from scribe.semantic.errors import SemanticError
from scribe.services.settings import normalize_base_url

MAX_RESPONSE_BYTES = 8 * 1024 * 1024
MAX_UPSERT_POINTS = 64
MAX_SCROLL_POINTS = 10_000
MAX_SCROLL_DOCUMENT_IDS = 100_000
SCROLL_PAGE_LIMIT = 256
DOCUMENT_PAYLOAD_FIELDS = [
    "content_hash",
    "chunk_key",
    "version_id",
    "title",
    "owner_id",
]

_SEMANTIC_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")


def _validate_name(value: str) -> str:
    if (
        not isinstance(value, str)
        or value.startswith(".")
        or _SEMANTIC_NAME_RE.fullmatch(value) is None
    ):
        raise SemanticError("invalid_name")
    return value


def _validate_vector_size(size: int) -> int:
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise ValueError("size must be a positive integer")
    return size


def _normalize_search_vector(vector: Sequence[float]) -> list[float]:
    values = list(vector)
    if not values:
        raise SemanticError("invalid_response")
    normalized: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SemanticError("invalid_response")
        try:
            number = float(value)
        except (OverflowError, ValueError):
            raise SemanticError("invalid_response") from None
        if not math.isfinite(number):
            raise SemanticError("invalid_response")
        normalized.append(number)
    return normalized


def _ok_result(payload: Any) -> Any:
    if not isinstance(payload, dict) or payload.get("status") != "ok":
        raise SemanticError("invalid_response")
    if "result" not in payload:
        raise SemanticError("invalid_response")
    return payload["result"]


def _validate_mutation_result(payload: Any) -> None:
    result = _ok_result(payload)
    if not isinstance(result, (bool, dict)):
        raise SemanticError("invalid_response")


def _document_filter(document_id: int) -> dict[str, Any]:
    return {
        "must": [
            {
                "key": "document_id",
                "match": {"value": document_id},
            }
        ]
    }


class QdrantClient:
    """Bounded async Qdrant client using the legacy point-search endpoint."""

    def __init__(
        self,
        base_url: str,
        timeout_s: float,
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self._base_url = normalize_base_url(base_url, required=True)
        self._timeout_s = timeout_s
        self._api_key = api_key
        self._transport = transport

    def _timeout(self) -> httpx.Timeout:
        return httpx.Timeout(self._timeout_s, connect=min(10.0, self._timeout_s))

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self._api_key:
            headers["api-key"] = self._api_key
        return headers

    async def _request_json(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        not_found_code: str | None = None,
    ) -> Any:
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
                    method,
                    url,
                    json=body,
                    headers=self._headers(),
                ) as response,
            ):
                status = response.status_code
                if not 200 <= status < 300:
                    if status == 404 and not_found_code is not None:
                        raise SemanticError(not_found_code, status=status)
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

    @staticmethod
    def _collection_path(collection: str) -> str:
        quoted = quote(_validate_name(collection), safe="")
        return f"/collections/{quoted}"

    async def server_info(self) -> dict[str, Any]:
        payload = await self._request_json("GET", "/")
        if not isinstance(payload, dict):
            raise SemanticError("invalid_response")
        version = payload.get("version")
        if not isinstance(version, str) or not version:
            raise SemanticError("invalid_response")
        return payload

    async def collection_vector_size(
        self,
        collection: str,
        vector_name: str,
    ) -> int:
        collection = _validate_name(collection)
        vector_name = _validate_name(vector_name)
        payload = await self._request_json(
            "GET",
            self._collection_path(collection),
            not_found_code="collection_missing",
        )
        result = _ok_result(payload)
        if not isinstance(result, dict):
            raise SemanticError("invalid_response")
        config = result.get("config")
        if not isinstance(config, dict):
            raise SemanticError("invalid_response")
        params = config.get("params")
        if not isinstance(params, dict):
            raise SemanticError("invalid_response")
        vectors = params.get("vectors")
        if not isinstance(vectors, dict):
            raise SemanticError("invalid_response")

        if vector_name in vectors:
            entry = vectors[vector_name]
            if not isinstance(entry, dict):
                raise SemanticError("invalid_response")
            size = entry.get("size")
            if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
                raise SemanticError("invalid_response")
            return size

        unnamed_size = vectors.get("size")
        if "size" in vectors or "distance" in vectors:
            if (
                isinstance(unnamed_size, bool)
                or not isinstance(unnamed_size, int)
                or unnamed_size <= 0
            ):
                raise SemanticError("invalid_response")
            raise SemanticError("vector_missing")
        if not vectors or all(isinstance(value, dict) for value in vectors.values()):
            raise SemanticError("vector_missing")
        raise SemanticError("invalid_response")

    async def create_collection(
        self,
        collection: str,
        vector_name: str,
        size: int,
    ) -> None:
        collection = _validate_name(collection)
        vector_name = _validate_name(vector_name)
        size = _validate_vector_size(size)
        payload = await self._request_json(
            "PUT",
            self._collection_path(collection),
            {
                "vectors": {
                    vector_name: {
                        "size": size,
                        "distance": "Cosine",
                    }
                }
            },
        )
        _validate_mutation_result(payload)

    async def ensure_payload_index(
        self,
        collection: str,
        field_name: str = "document_id",
    ) -> None:
        collection = _validate_name(collection)
        payload = await self._request_json(
            "PUT",
            f"{self._collection_path(collection)}/index",
            {
                "field_name": field_name,
                "field_schema": "integer",
            },
        )
        _validate_mutation_result(payload)

    async def upsert(
        self,
        collection: str,
        points: Sequence[Mapping[str, Any]],
    ) -> None:
        collection = _validate_name(collection)
        items = list(points)
        if not items:
            return
        path = f"{self._collection_path(collection)}/points?wait=true"
        for start in range(0, len(items), MAX_UPSERT_POINTS):
            batch = [dict(point) for point in items[start : start + MAX_UPSERT_POINTS]]
            payload = await self._request_json("PUT", path, {"points": batch})
            _validate_mutation_result(payload)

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
    ) -> list[dict[str, Any]]:
        collection = _validate_name(collection)
        vector_name = _validate_name(vector_name)
        normalized_vector = _normalize_search_vector(vector)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        if owner_id is not None and (
            isinstance(owner_id, bool) or not isinstance(owner_id, int)
        ):
            raise ValueError("owner_id must be an integer")
        with_payload: bool | list[str] = (
            True if payload_fields is None else list(payload_fields)
        )
        body: dict[str, Any] = {
            "vector": {
                "name": vector_name,
                "vector": normalized_vector,
            },
            "limit": limit,
            "with_payload": with_payload,
            "with_vector": False,
        }
        search_filter: dict[str, Any] = {}
        if owner_id is not None:
            search_filter["must"] = [
                {
                    "key": "owner_id",
                    "match": {"value": owner_id},
                }
            ]
        if exclude_document_id is not None:
            search_filter["must_not"] = [
                {
                    "key": "document_id",
                    "match": {"value": exclude_document_id},
                }
            ]
        if search_filter:
            body["filter"] = search_filter
        payload = await self._request_json(
            "POST",
            f"{self._collection_path(collection)}/points/search",
            body,
        )
        result = _ok_result(payload)
        if not isinstance(result, list) or len(result) > limit:
            raise SemanticError("invalid_response")
        hits: list[dict[str, Any]] = []
        for item in result:
            if not isinstance(item, dict):
                raise SemanticError("invalid_response")
            hits.append(item)
        return hits

    async def scroll_document(
        self,
        collection: str,
        document_id: int,
    ) -> list[dict[str, Any]]:
        collection = _validate_name(collection)
        path = f"{self._collection_path(collection)}/points/scroll"
        points: list[dict[str, Any]] = []
        offset: Any = None
        while len(points) < MAX_SCROLL_POINTS:
            body: dict[str, Any] = {
                "filter": _document_filter(document_id),
                "limit": SCROLL_PAGE_LIMIT,
                "with_payload": DOCUMENT_PAYLOAD_FIELDS,
                "with_vector": False,
            }
            if offset is not None:
                body["offset"] = offset
            payload = await self._request_json("POST", path, body)
            result = _ok_result(payload)
            if not isinstance(result, dict):
                raise SemanticError("invalid_response")
            page = result.get("points")
            if not isinstance(page, list):
                raise SemanticError("invalid_response")
            for item in page:
                if not isinstance(item, dict):
                    raise SemanticError("invalid_response")
                points.append(item)
                if len(points) >= MAX_SCROLL_POINTS:
                    break
            next_offset = result.get("next_page_offset")
            if (
                next_offset is None
                or len(points) >= MAX_SCROLL_POINTS
                or not page
            ):
                break
            offset = next_offset
        return points

    async def scroll_document_ids(self, collection: str) -> list[int]:
        collection = _validate_name(collection)
        path = f"{self._collection_path(collection)}/points/scroll"
        ids: list[int] = []
        seen: set[int] = set()
        scanned = 0
        offset: Any = None
        while scanned < MAX_SCROLL_DOCUMENT_IDS:
            body: dict[str, Any] = {
                "limit": SCROLL_PAGE_LIMIT,
                "with_payload": ["document_id"],
                "with_vector": False,
            }
            if offset is not None:
                body["offset"] = offset
            payload = await self._request_json("POST", path, body)
            result = _ok_result(payload)
            if not isinstance(result, dict):
                raise SemanticError("invalid_response")
            page = result.get("points")
            if not isinstance(page, list):
                raise SemanticError("invalid_response")
            for item in page:
                if not isinstance(item, dict):
                    raise SemanticError("invalid_response")
                item_payload = item.get("payload")
                if not isinstance(item_payload, dict):
                    raise SemanticError("invalid_response")
                document_id = item_payload.get("document_id")
                if isinstance(document_id, bool) or not isinstance(document_id, int):
                    raise SemanticError("invalid_response")
                scanned += 1
                if document_id not in seen:
                    seen.add(document_id)
                    ids.append(document_id)
                if scanned >= MAX_SCROLL_DOCUMENT_IDS:
                    break
            next_offset = result.get("next_page_offset")
            if (
                next_offset is None
                or scanned >= MAX_SCROLL_DOCUMENT_IDS
                or not page
            ):
                break
            offset = next_offset
        return ids

    async def delete_points(
        self,
        collection: str,
        ids: Sequence[Any],
    ) -> None:
        collection = _validate_name(collection)
        point_ids = list(ids)
        if not point_ids:
            return
        payload = await self._request_json(
            "POST",
            f"{self._collection_path(collection)}/points/delete?wait=true",
            {"points": point_ids},
        )
        _validate_mutation_result(payload)

    async def delete_document(self, collection: str, document_id: int) -> None:
        collection = _validate_name(collection)
        payload = await self._request_json(
            "POST",
            f"{self._collection_path(collection)}/points/delete?wait=true",
            {"filter": _document_filter(document_id)},
        )
        _validate_mutation_result(payload)

    async def set_document_payload(
        self,
        collection: str,
        document_id: int,
        payload: Mapping[str, Any],
    ) -> None:
        collection = _validate_name(collection)
        body = {
            "payload": dict(payload),
            "filter": _document_filter(document_id),
        }
        response = await self._request_json(
            "POST",
            f"{self._collection_path(collection)}/points/payload?wait=true",
            body,
        )
        _validate_mutation_result(response)


__all__ = [
    "DOCUMENT_PAYLOAD_FIELDS",
    "MAX_RESPONSE_BYTES",
    "MAX_SCROLL_DOCUMENT_IDS",
    "MAX_SCROLL_POINTS",
    "MAX_UPSERT_POINTS",
    "SCROLL_PAGE_LIMIT",
    "QdrantClient",
]
