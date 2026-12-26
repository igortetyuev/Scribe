"""Durable semantic index runner, reconciliation, cleanup, and recovery."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from scribe.db import get_sessionmaker, utcnow
from scribe.doc.blocks import BlockDocument
from scribe.models import Document, SemanticIndexState, Version
from scribe.semantic import notify as semantic_notify
from scribe.semantic.chunking import Chunk, chunk_blocks, chunk_point_id
from scribe.semantic.embedding import MAX_BATCH_SIZE, EmbeddingClient
from scribe.semantic.errors import SemanticError
from scribe.semantic.keys import embedding_key_for, qdrant_key_for
from scribe.semantic.outbox import (
    IndexMode,
    claim_document,
    complete_cleanup,
    complete_full,
    get_dirty_document_ids,
    mark_document_dirty,
    record_failure,
    refresh_claim,
    release_claim,
)
from scribe.semantic.qdrant import MAX_UPSERT_POINTS, QdrantClient
from scribe.services.settings import (
    SemanticSettings,
    get_effective_settings,
)

logger = logging.getLogger(__name__)

DEFAULT_POLL_INTERVAL_S = 15.0
DEFAULT_CLAIM_WAIT_TIMEOUT_S = 300.0
DEFAULT_CLAIM_WAIT_INTERVAL_S = 0.5
MIN_LEASE_SECONDS = 120.0
MISSING_COLLECTION_CODES = frozenset({"collection_missing", "http_404"})


class Embedder(Protocol):
    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class IndexQdrant(Protocol):
    async def collection_vector_size(
        self, collection: str, vector_name: str
    ) -> int: ...

    async def create_collection(
        self, collection: str, vector_name: str, size: int
    ) -> None: ...

    async def ensure_payload_index(
        self, collection: str, field_name: str = "document_id"
    ) -> None: ...

    async def upsert(
        self, collection: str, points: Sequence[Mapping[str, Any]]
    ) -> None: ...

    async def scroll_document(
        self, collection: str, document_id: int
    ) -> list[dict[str, Any]]: ...

    async def delete_points(
        self, collection: str, ids: Sequence[Any]
    ) -> None: ...

    async def delete_document(
        self, collection: str, document_id: int
    ) -> None: ...

    async def set_document_payload(
        self,
        collection: str,
        document_id: int,
        payload: Mapping[str, Any],
    ) -> None: ...

    async def scroll_document_ids(self, collection: str) -> list[int]: ...


@dataclass(slots=True)
class SemanticClients:
    embedder: Embedder
    qdrant: IndexQdrant


@dataclass(frozen=True, slots=True)
class DocumentSnapshot:
    document_id: int
    version_id: int
    version_seq: int
    title: str | None
    updated_at: str
    blocks: list[Any]
    owner_id: int | None = None


@dataclass(frozen=True, slots=True)
class _Candidate:
    document_id: int
    dirty_seq: int
    attempts: int
    first_dirty_at: datetime | None
    last_dirty_at: datetime | None
    next_attempt_at: datetime | None


@dataclass(slots=True)
class ReconcileResult:
    document_id: int
    mode: IndexMode
    chunks: int = 0
    embedded: int = 0
    upserted: int = 0
    deleted: int = 0
    metadata_updated: bool = False
    missing_document: bool = False


class ClaimLostError(Exception):
    """The claimed generation/token no longer owns the right to write."""


ClientsFactory = Callable[..., Any]
ClockFn = Callable[[], datetime]
SleepFn = Callable[[float], Awaitable[Any]]


async def _asyncio_sleep(delay: float) -> None:
    await asyncio.sleep(delay)


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _error_code(exc: BaseException) -> str:
    if isinstance(exc, SemanticError):
        return exc.code
    return "indexing_error"


def create_semantic_clients(semantic: SemanticSettings) -> SemanticClients:
    embedder = EmbeddingClient(
        semantic.embedding_api,
        semantic.embedding_base_url,
        semantic.embedding_model,
        float(semantic.embedding_timeout_s),
        api_key=embedding_key_for(semantic.embedding_base_url),
    )
    qdrant = QdrantClient(
        semantic.qdrant_url,
        float(semantic.embedding_timeout_s),
        api_key=qdrant_key_for(semantic.qdrant_url),
    )
    return SemanticClients(embedder=embedder, qdrant=qdrant)


def _invoke_clients_factory(
    factory: ClientsFactory,
    semantic: SemanticSettings,
) -> Any:
    try:
        parameters = list(inspect.signature(factory).parameters.values())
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


def _coerce_clients(value: Any) -> SemanticClients:
    if isinstance(value, SemanticClients):
        return value
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return SemanticClients(embedder=value[0], qdrant=value[1])
    embedder = getattr(value, "embedder", None)
    qdrant = getattr(value, "qdrant", None)
    if embedder is not None and qdrant is not None:
        return SemanticClients(embedder=embedder, qdrant=qdrant)
    raise TypeError("invalid semantic clients factory result")


def _validated_vectors(
    raw_vectors: Any, expected_count: int
) -> list[list[float]]:
    if not isinstance(raw_vectors, list) or len(raw_vectors) != expected_count:
        raise SemanticError("invalid_response")
    vectors: list[list[float]] = []
    dimension: int | None = None
    for raw in raw_vectors:
        if not isinstance(raw, (list, tuple)) or not raw:
            raise SemanticError("invalid_response")
        if dimension is None:
            dimension = len(raw)
        elif len(raw) != dimension:
            raise SemanticError("invalid_response")
        vector: list[float] = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise SemanticError("invalid_response")
            number = float(item)
            if not math.isfinite(number):
                raise SemanticError("invalid_response")
            vector.append(number)
        vectors.append(vector)
    return vectors


def _point_id_of(item: Mapping[str, Any]) -> str | None:
    value = item.get("id")
    if value is None:
        return None
    return str(value)


def _payload_of(item: Mapping[str, Any]) -> dict[str, Any]:
    payload = item.get("payload")
    if isinstance(payload, dict):
        return payload
    return {}


class SemanticIndexer:
    """One durable outbox consumer with injectable DB/clients/clock/sleep."""

    def __init__(
        self,
        sessionmaker: async_sessionmaker[AsyncSession] | None = None,
        clients_factory: ClientsFactory | None = None,
        clock: ClockFn | None = None,
        sleep: SleepFn | None = None,
        *,
        poll_interval: float = DEFAULT_POLL_INTERVAL_S,
    ) -> None:
        self._sessionmaker = sessionmaker
        self._clients_factory = clients_factory
        self._clock = clock if clock is not None else utcnow
        self._custom_sleep = sleep is not None
        self._sleep = sleep if sleep is not None else _asyncio_sleep
        self.poll_interval = max(0.001, poll_interval)
        self._wake_event = asyncio.Event()
        self._runner_task: asyncio.Task[None] | None = None
        self._unregister: Callable[[], None] | None = None
        self._stopping = False
        self._owner_index_ensured: set[tuple[str, str]] = set()

    def _sessions(self) -> async_sessionmaker[AsyncSession]:
        if self._sessionmaker is not None:
            return self._sessionmaker
        return get_sessionmaker()

    def _now(self) -> datetime:
        return _utc(self._clock())

    def notify(self, doc_id: int) -> None:
        del doc_id
        self._wake_event.set()

    def start(self) -> None:
        if self._runner_task is not None and not self._runner_task.done():
            return
        self._stopping = False
        self._unregister = semantic_notify.register_listener(self.notify)
        self._runner_task = asyncio.create_task(
            self._run_loop(), name="scribe-semantic-indexer"
        )

    async def shutdown(self) -> None:
        self._stopping = True
        self._wake_event.set()
        unregister = self._unregister
        self._unregister = None
        if unregister is not None:
            unregister()
        task = self._runner_task
        self._runner_task = None
        if task is not None:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _run_loop(self) -> None:
        try:
            await self.recover()
            await self.startup_sweep()
            while not self._stopping:
                try:
                    processed = await self.process_due_once()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning(
                        "semantic_index_loop_error code=%s",
                        _error_code(exc),
                    )
                    processed = False
                if processed:
                    continue
                if self._stopping:
                    break
                await self._wait_for_next_scan()
        except asyncio.CancelledError:
            raise

    async def _wait_for_next_scan(self) -> None:
        if self._custom_sleep:
            await self._sleep(self.poll_interval)
            return
        try:
            await asyncio.wait_for(
                self._wake_event.wait(), timeout=self.poll_interval
            )
        except TimeoutError:
            pass
        finally:
            self._wake_event.clear()

    async def _load_semantic(self) -> SemanticSettings | None:
        try:
            async with self._sessions()() as session:
                effective = await get_effective_settings(session)
                await session.rollback()
                return effective.semantic
        except Exception:
            return None

    async def _resolve_clients(self, semantic: SemanticSettings) -> SemanticClients:
        if self._clients_factory is None:
            return create_semantic_clients(semantic)
        result = _invoke_clients_factory(self._clients_factory, semantic)
        if inspect.isawaitable(result):
            result = await result
        return _coerce_clients(result)

    async def recover(self) -> list[int]:
        """Read durable dirty rows from semantic_index_state only."""
        try:
            async with self._sessions()() as session:
                ids = await get_dirty_document_ids(session)
                await session.rollback()
        except Exception as exc:
            logger.warning(
                "semantic_recovery_failed code=%s", _error_code(exc)
            )
            return []
        if ids:
            self._wake_event.set()
        return ids

    async def startup_sweep(self) -> int:
        """Force-mark only ids already present in the index collection.

        Sweep failures are swallowed and never prevent application startup.
        """
        marked = 0
        try:
            semantic = await self._load_semantic()
            if (
                semantic is None
                or not semantic.enabled
                or not semantic.indexing_enabled
            ):
                return 0
            clients = await self._resolve_clients(semantic)
            try:
                ids = await clients.qdrant.scroll_document_ids(
                    semantic.index_collection
                )
            except Exception as exc:
                logger.warning(
                    "semantic_startup_sweep_failed code=%s", _error_code(exc)
                )
                return 0
            sessions = self._sessions()
            for raw_id in ids:
                if isinstance(raw_id, bool) or not isinstance(raw_id, int):
                    continue
                try:
                    async with sessions() as session:
                        await mark_document_dirty(
                            session,
                            raw_id,
                            create_if_enabled=False,
                            force=True,
                            now=self._now(),
                        )
                        await session.commit()
                    marked += 1
                except Exception as exc:
                    logger.warning(
                        "semantic_startup_mark_failed code=%s",
                        _error_code(exc),
                    )
        except Exception as exc:
            logger.warning(
                "semantic_startup_sweep_failed code=%s", _error_code(exc)
            )
        if marked:
            self._wake_event.set()
        return marked

    async def _load_candidates(
        self, mode: IndexMode, now: datetime
    ) -> list[_Candidate]:
        pending = (
            SemanticIndexState.indexed_seq < SemanticIndexState.dirty_seq
            if mode == "full"
            else SemanticIndexState.cleanup_seq < SemanticIndexState.dirty_seq
        )
        async with self._sessions()() as session:
            result = await session.execute(
                select(SemanticIndexState)
                .where(
                    pending,
                    or_(
                        SemanticIndexState.claim_token.is_(None),
                        SemanticIndexState.claim_expires_at.is_(None),
                        SemanticIndexState.claim_expires_at <= now,
                    ),
                )
                .order_by(SemanticIndexState.document_id.asc())
            )
            rows = list(result.scalars().all())
            candidates = [
                _Candidate(
                    document_id=int(row.document_id),
                    dirty_seq=int(row.dirty_seq),
                    attempts=int(row.attempts),
                    first_dirty_at=row.first_dirty_at,
                    last_dirty_at=row.last_dirty_at,
                    next_attempt_at=row.next_attempt_at,
                )
                for row in rows
            ]
            await session.rollback()
        return candidates

    @staticmethod
    def _is_due(
        candidate: _Candidate,
        mode: IndexMode,
        semantic: SemanticSettings,
        now: datetime,
    ) -> bool:
        if (
            candidate.next_attempt_at is not None
            and now < _utc(candidate.next_attempt_at)
        ):
            return False
        if mode == "cleanup":
            return True
        debounce = timedelta(seconds=semantic.index_debounce_s)
        due_times: list[datetime] = []
        if candidate.last_dirty_at is not None:
            due_times.append(_utc(candidate.last_dirty_at) + debounce)
        if candidate.first_dirty_at is not None:
            due_times.append(_utc(candidate.first_dirty_at) + 5 * debounce)
        if not due_times:
            return True
        return now >= min(due_times)

    @staticmethod
    def lease_seconds(semantic: SemanticSettings) -> float:
        return max(
            MIN_LEASE_SECONDS,
            float(semantic.embedding_timeout_s) + 60.0,
        )

    async def process_due_once(self) -> bool:
        semantic = await self._load_semantic()
        if semantic is None or not semantic.enabled:
            return False
        mode: IndexMode = "full" if semantic.indexing_enabled else "cleanup"
        now = self._now()
        candidates = await self._load_candidates(mode, now)
        lease = self.lease_seconds(semantic)
        for candidate in candidates:
            if not self._is_due(candidate, mode, semantic, now):
                continue
            claim_now = self._now()
            async with self._sessions()() as session:
                token = await claim_document(
                    session,
                    candidate.document_id,
                    target_seq=candidate.dirty_seq,
                    mode=mode,
                    now=claim_now,
                    lease_seconds=lease,
                )
                if token is not None:
                    await session.commit()
                else:
                    await session.rollback()
            if token is None:
                continue
            try:
                clients = await self._resolve_clients(semantic)
            except Exception as exc:
                code = _error_code(exc)
                await self._record_failure_and_release(
                    candidate.document_id,
                    candidate.dirty_seq,
                    token,
                    candidate.attempts,
                    semantic.index_debounce_s,
                    code,
                )
                logger.warning(
                    "semantic_index_failed doc_id=%s code=%s attempt=%s",
                    candidate.document_id,
                    code,
                    candidate.attempts + 1,
                )
                return True
            await self._execute_claimed(
                candidate.document_id,
                candidate.dirty_seq,
                token,
                candidate.attempts,
                semantic,
                clients,
                mode,
            )
            return True
        return False

    async def _refresh_or_raise(
        self,
        doc_id: int,
        target_seq: int,
        token: str,
        lease_seconds: float,
    ) -> None:
        async with self._sessions()() as session:
            ok = await refresh_claim(
                session,
                doc_id,
                target_seq=target_seq,
                token=token,
                now=self._now(),
                lease_seconds=lease_seconds,
            )
            if ok:
                await session.commit()
            else:
                await session.rollback()
        if not ok:
            raise ClaimLostError

    async def _release_claim_safely(self, doc_id: int, token: str) -> None:
        try:
            async with self._sessions()() as session:
                released = await release_claim(
                    session, doc_id, token=token, now=self._now()
                )
                if released:
                    await session.commit()
                else:
                    await session.rollback()
        except Exception as exc:
            logger.warning(
                "semantic_release_failed code=%s", _error_code(exc)
            )

    async def _record_failure_and_release(
        self,
        doc_id: int,
        target_seq: int,
        token: str,
        attempts_at_claim: int,
        debounce_s: float,
        code: str,
    ) -> bool:
        try:
            async with self._sessions()() as session:
                recorded = await record_failure(
                    session,
                    doc_id,
                    target_seq=target_seq,
                    token=token,
                    now=self._now(),
                    attempts_at_claim=attempts_at_claim,
                    debounce_s=debounce_s,
                    error_code=code,
                )
                if recorded:
                    await session.commit()
                else:
                    await session.rollback()
        except Exception as exc:
            logger.warning(
                "semantic_failure_record_error code=%s", _error_code(exc)
            )
            recorded = False
        if not recorded:
            await self._release_claim_safely(doc_id, token)
        return recorded

    async def _complete(
        self,
        doc_id: int,
        target_seq: int,
        token: str,
        mode: IndexMode,
    ) -> bool:
        async with self._sessions()() as session:
            if mode == "full":
                ok = await complete_full(
                    session,
                    doc_id,
                    target_seq=target_seq,
                    token=token,
                    now=self._now(),
                )
            else:
                ok = await complete_cleanup(
                    session,
                    doc_id,
                    target_seq=target_seq,
                    token=token,
                    now=self._now(),
                )
            if ok:
                await session.commit()
            else:
                await session.rollback()
        return ok

    async def _execute_claimed(
        self,
        doc_id: int,
        target_seq: int,
        token: str,
        attempts_at_claim: int,
        semantic: SemanticSettings,
        clients: SemanticClients,
        mode: IndexMode,
    ) -> tuple[str, ReconcileResult | None]:
        try:
            if mode == "full":
                result = await self._reconcile_full(
                    doc_id, target_seq, token, semantic, clients
                )
            else:
                result = await self._reconcile_cleanup(
                    doc_id, target_seq, token, semantic, clients
                )
            return "success", result
        except ClaimLostError:
            await self._release_claim_safely(doc_id, token)
            return "stale", None
        except asyncio.CancelledError:
            with contextlib.suppress(BaseException):
                await asyncio.shield(
                    self._release_claim_safely(doc_id, token)
                )
            raise
        except Exception as exc:
            code = _error_code(exc)
            await self._record_failure_and_release(
                doc_id,
                target_seq,
                token,
                attempts_at_claim,
                semantic.index_debounce_s,
                code,
            )
            logger.warning(
                "semantic_index_failed doc_id=%s code=%s attempt=%s",
                doc_id,
                code,
                attempts_at_claim + 1,
            )
            return "failed", None

    async def _read_snapshot(self, doc_id: int) -> DocumentSnapshot | None:
        async with self._sessions()() as session:
            doc = await session.get(Document, doc_id)
            if doc is None:
                await session.rollback()
                return None
            version_id = 0
            version_seq = 0
            blocks: list[Any] = []
            if doc.head_version_id is not None:
                version = await session.get(Version, doc.head_version_id)
                if version is None or version.document_id != doc.id:
                    await session.rollback()
                    raise SemanticError("invalid_document")
                version_id = int(version.id)
                version_seq = int(version.seq)
                try:
                    document = BlockDocument.model_validate(version.content)
                except Exception:
                    await session.rollback()
                    raise SemanticError("invalid_document") from None
                blocks = list(document.blocks)
            updated_at = doc.updated_at
            title = doc.title
            owner_id = doc.owner_id
            await session.rollback()
        updated_iso = (
            updated_at.isoformat()
            if isinstance(updated_at, datetime)
            else str(updated_at)
        )
        return DocumentSnapshot(
            document_id=doc_id,
            version_id=version_id,
            version_seq=version_seq,
            title=title,
            updated_at=updated_iso,
            blocks=blocks,
            owner_id=owner_id,
        )

    async def _collection_info(
        self,
        qdrant: IndexQdrant,
        semantic: SemanticSettings,
    ) -> tuple[bool, int | None]:
        try:
            size = await qdrant.collection_vector_size(
                semantic.index_collection, semantic.index_vector_name
            )
        except SemanticError as exc:
            if exc.code in MISSING_COLLECTION_CODES:
                return False, None
            if exc.code == "vector_missing":
                raise SemanticError("dimension_mismatch") from None
            raise
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise SemanticError("invalid_response")
        return True, size

    async def _scroll_existing(
        self,
        qdrant: IndexQdrant,
        semantic: SemanticSettings,
        doc_id: int,
    ) -> tuple[bool, list[dict[str, Any]]]:
        try:
            points = await qdrant.scroll_document(
                semantic.index_collection, doc_id
            )
        except SemanticError as exc:
            if exc.code in MISSING_COLLECTION_CODES:
                return False, []
            raise
        if not isinstance(points, list):
            raise SemanticError("invalid_response")
        normalized: list[dict[str, Any]] = []
        for item in points:
            if not isinstance(item, dict):
                raise SemanticError("invalid_response")
            normalized.append(item)
        return True, normalized

    async def _ensure_owner_index(
        self,
        qdrant: IndexQdrant,
        semantic: SemanticSettings,
    ) -> None:
        """Idempotently ensure the owner_id payload index for one collection.

        Successes are cached per indexer instance keyed by backend identity
        and collection; failures are never cached and propagate through the
        existing classified retry path.
        """
        cache_key = (semantic.qdrant_url, semantic.index_collection)
        if cache_key in self._owner_index_ensured:
            return
        await qdrant.ensure_payload_index(
            semantic.index_collection, "owner_id"
        )
        self._owner_index_ensured.add(cache_key)

    async def _embed_chunks(
        self,
        embedder: Embedder,
        chunks: Sequence[Chunk],
        refresh: Callable[[], Awaitable[None]],
    ) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(chunks), MAX_BATCH_SIZE):
            batch = chunks[start : start + MAX_BATCH_SIZE]
            await refresh()
            raw = await embedder.embed([chunk.text for chunk in batch])
            validated = _validated_vectors(raw, len(batch))
            vectors.extend(validated)
            await refresh()
        return vectors

    @staticmethod
    def _point_payload(
        chunk: Chunk,
        snapshot: DocumentSnapshot,
        indexed_at: str,
    ) -> dict[str, Any]:
        return {
            "source": "scribe",
            "document_id": snapshot.document_id,
            "owner_id": snapshot.owner_id,
            "version_id": snapshot.version_id,
            "version_seq": snapshot.version_seq,
            "chunk_key": chunk.key,
            "ordinal": chunk.ordinal,
            "block_ids": list(chunk.block_ids),
            "block_types": list(chunk.block_types),
            "title": snapshot.title,
            "content_hash": chunk.content_hash,
            "text": chunk.text,
            "updated_at": snapshot.updated_at,
            "indexed_at": indexed_at,
        }

    async def _reconcile_full(
        self,
        doc_id: int,
        target_seq: int,
        token: str,
        semantic: SemanticSettings,
        clients: SemanticClients,
    ) -> ReconcileResult:
        lease = self.lease_seconds(semantic)

        async def refresh() -> None:
            await self._refresh_or_raise(doc_id, target_seq, token, lease)

        snapshot = await self._read_snapshot(doc_id)
        if snapshot is None:
            await refresh()
            try:
                await clients.qdrant.delete_document(
                    semantic.index_collection, doc_id
                )
            except SemanticError as exc:
                if exc.code not in MISSING_COLLECTION_CODES:
                    raise
            if not await self._complete(doc_id, target_seq, token, "full"):
                raise ClaimLostError
            return ReconcileResult(
                document_id=doc_id,
                mode="full",
                deleted=1,
                missing_document=True,
            )

        if snapshot.owner_id is None:
            await refresh()
            try:
                await clients.qdrant.delete_document(
                    semantic.index_collection, doc_id
                )
            except SemanticError as exc:
                if exc.code not in MISSING_COLLECTION_CODES:
                    raise
            if not await self._complete(doc_id, target_seq, token, "full"):
                raise ClaimLostError
            return ReconcileResult(
                document_id=doc_id,
                mode="full",
                deleted=1,
            )

        chunks = chunk_blocks(snapshot.blocks, semantic.embedding_model)
        desired_by_id = {
            chunk_point_id(doc_id, chunk.key): chunk for chunk in chunks
        }
        exists, collection_size = await self._collection_info(
            clients.qdrant, semantic
        )
        existing_points: list[dict[str, Any]] = []
        if exists:
            still_exists, existing_points = await self._scroll_existing(
                clients.qdrant, semantic, doc_id
            )
            if not still_exists:
                exists = False
                existing_points = []
        if exists:
            await self._ensure_owner_index(clients.qdrant, semantic)
        existing_by_id: dict[str, dict[str, Any]] = {}
        for item in existing_points:
            point_id = _point_id_of(item)
            if point_id is not None:
                existing_by_id[point_id] = item

        to_embed: list[Chunk] = []
        for point_id, chunk in desired_by_id.items():
            existing = existing_by_id.get(point_id)
            if existing is None:
                to_embed.append(chunk)
                continue
            payload = _payload_of(existing)
            if payload.get("content_hash") != chunk.content_hash:
                to_embed.append(chunk)
                continue
            stored_key = payload.get("chunk_key")
            if stored_key is not None and stored_key != chunk.key:
                to_embed.append(chunk)

        vectors: list[list[float]] = []
        if to_embed:
            vectors = await self._embed_chunks(
                clients.embedder, to_embed, refresh
            )
            if exists:
                if collection_size is None or any(
                    len(vector) != collection_size for vector in vectors
                ):
                    raise SemanticError("dimension_mismatch")
            else:
                dimension = len(vectors[0])
                if any(len(vector) != dimension for vector in vectors):
                    raise SemanticError("invalid_response")
                await refresh()
                await clients.qdrant.create_collection(
                    semantic.index_collection,
                    semantic.index_vector_name,
                    dimension,
                )
                await clients.qdrant.ensure_payload_index(
                    semantic.index_collection, "document_id"
                )
                await clients.qdrant.ensure_payload_index(
                    semantic.index_collection, "owner_id"
                )
                self._owner_index_ensured.add(
                    (semantic.qdrant_url, semantic.index_collection)
                )
                await refresh()
                collection_size = dimension
        del collection_size

        indexed_at = self._now().isoformat()
        upserted_ids: set[str] = set()
        if to_embed:
            points: list[dict[str, Any]] = []
            for chunk, vector in zip(to_embed, vectors, strict=True):
                point_id = chunk_point_id(doc_id, chunk.key)
                upserted_ids.add(point_id)
                points.append(
                    {
                        "id": point_id,
                        "vector": {
                            semantic.index_vector_name: vector,
                        },
                        "payload": self._point_payload(
                            chunk, snapshot, indexed_at
                        ),
                    }
                )
            for start in range(0, len(points), MAX_UPSERT_POINTS):
                batch = points[start : start + MAX_UPSERT_POINTS]
                await refresh()
                await clients.qdrant.upsert(
                    semantic.index_collection, batch
                )
                await refresh()

        desired_ids = set(desired_by_id)
        stale_items = [
            item
            for item in existing_points
            if (_point_id_of(item) or "") not in desired_ids
        ]
        if stale_items:
            stale_ids: list[Any] = [
                item.get("id") for item in stale_items if item.get("id") is not None
            ]
            if stale_ids:
                await refresh()
                await clients.qdrant.delete_points(
                    semantic.index_collection, stale_ids
                )
                await refresh()

        need_metadata = False
        for item in existing_points:
            point_id = _point_id_of(item) or ""
            if point_id not in desired_ids or point_id in upserted_ids:
                continue
            payload = _payload_of(item)
            if (
                payload.get("version_id") != snapshot.version_id
                or payload.get("title") != snapshot.title
                or payload.get("owner_id") != snapshot.owner_id
            ):
                need_metadata = True
                break
        if need_metadata:
            await refresh()
            await clients.qdrant.set_document_payload(
                semantic.index_collection,
                doc_id,
                {
                    "version_id": snapshot.version_id,
                    "version_seq": snapshot.version_seq,
                    "title": snapshot.title,
                    "updated_at": snapshot.updated_at,
                    "owner_id": snapshot.owner_id,
                },
            )
            await refresh()

        if not await self._complete(doc_id, target_seq, token, "full"):
            raise ClaimLostError
        return ReconcileResult(
            document_id=doc_id,
            mode="full",
            chunks=len(chunks),
            embedded=len(to_embed),
            upserted=len(to_embed),
            deleted=len(stale_items),
            metadata_updated=need_metadata,
        )

    async def _reconcile_cleanup(
        self,
        doc_id: int,
        target_seq: int,
        token: str,
        semantic: SemanticSettings,
        clients: SemanticClients,
    ) -> ReconcileResult:
        lease = self.lease_seconds(semantic)

        async def refresh() -> None:
            await self._refresh_or_raise(doc_id, target_seq, token, lease)

        snapshot = await self._read_snapshot(doc_id)
        if snapshot is None:
            await refresh()
            try:
                await clients.qdrant.delete_document(
                    semantic.index_collection, doc_id
                )
            except SemanticError as exc:
                if exc.code not in MISSING_COLLECTION_CODES:
                    raise
            if not await self._complete(doc_id, target_seq, token, "cleanup"):
                raise ClaimLostError
            return ReconcileResult(
                document_id=doc_id,
                mode="cleanup",
                deleted=1,
                missing_document=True,
            )

        if snapshot.owner_id is None:
            await refresh()
            try:
                await clients.qdrant.delete_document(
                    semantic.index_collection, doc_id
                )
            except SemanticError as exc:
                if exc.code not in MISSING_COLLECTION_CODES:
                    raise
            if not await self._complete(doc_id, target_seq, token, "cleanup"):
                raise ClaimLostError
            return ReconcileResult(
                document_id=doc_id,
                mode="cleanup",
                deleted=1,
            )

        chunks = chunk_blocks(snapshot.blocks, semantic.embedding_model)
        desired_by_id = {
            chunk_point_id(doc_id, chunk.key): chunk for chunk in chunks
        }
        exists, existing_points = await self._scroll_existing(
            clients.qdrant, semantic, doc_id
        )
        if not exists:
            if not await self._complete(doc_id, target_seq, token, "cleanup"):
                raise ClaimLostError
            return ReconcileResult(
                document_id=doc_id, mode="cleanup", chunks=len(chunks)
            )

        stale_items: list[dict[str, Any]] = []
        for item in existing_points:
            point_id = _point_id_of(item)
            payload = _payload_of(item)
            chunk = desired_by_id.get(point_id or "")
            if chunk is None:
                stale_items.append(item)
                continue
            if payload.get("content_hash") != chunk.content_hash:
                stale_items.append(item)
                continue
            stored_key = payload.get("chunk_key")
            if stored_key is not None and stored_key != chunk.key:
                stale_items.append(item)
                continue
            if payload.get("title") != snapshot.title:
                stale_items.append(item)
                continue

        if stale_items:
            stale_ids: list[Any] = [
                item.get("id") for item in stale_items if item.get("id") is not None
            ]
            if stale_ids:
                await refresh()
                await clients.qdrant.delete_points(
                    semantic.index_collection, stale_ids
                )
                await refresh()

        if not await self._complete(doc_id, target_seq, token, "cleanup"):
            raise ClaimLostError
        return ReconcileResult(
            document_id=doc_id,
            mode="cleanup",
            chunks=len(chunks),
            deleted=len(stale_items),
        )

semantic_indexer = SemanticIndexer()


__all__ = [
    "DEFAULT_CLAIM_WAIT_INTERVAL_S",
    "DEFAULT_CLAIM_WAIT_TIMEOUT_S",
    "DEFAULT_POLL_INTERVAL_S",
    "MIN_LEASE_SECONDS",
    "MISSING_COLLECTION_CODES",
    "ClaimLostError",
    "ClientsFactory",
    "ClockFn",
    "DocumentSnapshot",
    "Embedder",
    "IndexQdrant",
    "ReconcileResult",
    "SemanticClients",
    "SemanticIndexer",
    "SleepFn",
    "create_semantic_clients",
    "semantic_indexer",
]
