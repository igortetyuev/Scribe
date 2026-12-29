"""Per-document LLM worker queue, startup recovery, and retry handling."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

from sqlalchemy import CursorResult, and_, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from scribe.db import get_sessionmaker, utcnow
from scribe.doc.blocks import Block, export_markdown, reconcile
from scribe.doc.ops import Operation, OpError, apply_ops
from scribe.llm.editor import Editor, EditorOutcome
from scribe.llm.manual_transfer import (
    ManualEditPropagator,
    ManualEditTransfer,
    ManualHunk,
)
from scribe.llm.proofread import (
    DEFAULT_PROOFREAD_MAX_DOC_CHARS,
    EDITABLE_BLOCK_TYPES,
    PROOFREAD_AUTO_TEXT,
    PROOFREAD_TEXT,
    Proofreader,
    ProofreadOutcome,
)
from scribe.models import Document, Edit, Utterance, Version
from scribe.semantic.errors import SemanticError
from scribe.semantic.retrieval import retrieve_reference_context
from scribe.services import documents as documents_service
from scribe.services import settings as settings_service
from scribe.services.costs import CostLimiter, QuotaExceededError
from scribe.services.costs import cost_limiter as _default_cost_limiter
from scribe.services.events import (
    Event,
    Hub,
    utterance_event,
    version_event,
)
from scribe.services.events import hub as default_hub
from scribe.services.reprocess import (
    REPROCESS_TEXT,
    adapt_manual_edit,
    manual_edit_hunks,
)
from scribe.services.settings import (
    EffectiveSettings,
    LlmCredentials,
    LlmSettings,
    SemanticSettings,
)

logger = logging.getLogger(__name__)

MAX_ERROR_DETAIL_CHARS = 500
MAX_ACTIVE_DOCUMENT_WORKERS = 4


class UtteranceStateError(ValueError):
    """An utterance cannot be retried from its current state."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class EditorProtocol(Protocol):
    async def run(
        self,
        blocks: Sequence[Block | Mapping[str, Any]],
        replica: str,
        recent: Sequence[str],
        settings: LlmSettings,
        *,
        title: str | None = None,
        reference_context: Sequence[Mapping[str, Any]] | None = None,
    ) -> EditorOutcome: ...


class ProofreaderProtocol(Protocol):
    async def proofread(
        self,
        blocks: Sequence[Block | Mapping[str, Any]],
        settings: LlmSettings,
        *,
        title: str | None = None,
        max_doc_chars: int = DEFAULT_PROOFREAD_MAX_DOC_CHARS,
    ) -> EditorOutcome | ProofreadOutcome: ...


class ManualTransferProtocol(Protocol):
    async def transfer(
        self,
        blocks: Sequence[Block | Mapping[str, Any]],
        hunks: Sequence[ManualHunk],
        settings: LlmSettings,
        *,
        title: str | None = None,
    ) -> EditorOutcome: ...


class ManualPropagationProtocol(Protocol):
    async def propagate(
        self,
        blocks: Sequence[Block | Mapping[str, Any]],
        hunks: Sequence[ManualHunk],
        settings: LlmSettings,
        *,
        title: str | None = None,
    ) -> EditorOutcome: ...


EditorFactory = Callable[[AsyncSession], EditorProtocol]
RetrieverFn = Callable[..., Awaitable[list[dict[str, Any]]]]
LeaseCheck = Callable[[int], bool]
SleepFn = Callable[[float], Awaitable[Any]]


async def _asyncio_sleep(delay: float) -> None:
    await asyncio.sleep(delay)


@dataclass(slots=True)
class _WorkerContext:
    head_id: int
    blocks: list[Block]
    replica: str
    recent: list[str]
    settings: LlmSettings
    title: str | None
    kind: str
    max_doc_chars: int
    semantic: SemanticSettings
    owner_id: int | None = None
    reference_context: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class _VersionRef:
    id: int
    event: Event


def _safe_detail(detail: str | None, fallback: str) -> str:
    value = detail.strip() if detail else fallback
    if not value:
        value = fallback
    return value.replace("\x00", "")[:MAX_ERROR_DETAIL_CHARS]


def _is_noop(ops: Sequence[Operation | Mapping[str, Any]]) -> bool:
    if len(ops) != 1:
        return False
    only = ops[0]
    if isinstance(only, Mapping):
        return only.get("op") == "noop"
    return getattr(only, "op", None) == "noop"


def _op_id(op: Operation | Mapping[str, Any]) -> str | None:
    if isinstance(op, Mapping):
        value = op.get("id")
        return str(value) if value is not None else None
    return getattr(op, "id", None)


def _proofread_targets_stale(
    current_blocks: Sequence[Block],
    ops: Sequence[Operation | Mapping[str, Any]],
    original_blocks: Sequence[Block],
) -> bool:
    """True when a replace target is missing or its markdown changed since the snapshot."""
    original_md = {block.id: block.md for block in original_blocks}
    current_md = {block.id: block.md for block in current_blocks}
    for op in ops:
        op_id = _op_id(op)
        if op_id is None or op_id not in current_md:
            return True
        if current_md[op_id] != original_md.get(op_id):
            return True
    return False


def _to_editor_outcome(outcome: EditorOutcome | ProofreadOutcome) -> EditorOutcome:
    return EditorOutcome(
        understanding=outcome.understanding,
        reasoning=outcome.reasoning,
        ops=list(outcome.ops),
        attempts=list(outcome.attempts),
        error=outcome.error,
    )


def _merge_outcomes(first: EditorOutcome, second: EditorOutcome) -> EditorOutcome:
    return EditorOutcome(
        understanding=(
            second.understanding
            if second.understanding is not None
            else first.understanding
        ),
        reasoning=second.reasoning if second.reasoning is not None else first.reasoning,
        ops=second.ops,
        attempts=[*first.attempts, *second.attempts],
        error=second.error,
    )


async def _load_edits(session: AsyncSession, utterance_id: int) -> list[Edit]:
    """Edits of the utterance's CURRENT version only."""
    version_id = await session.scalar(
        select(Utterance.version_id).where(Utterance.id == utterance_id)
    )
    if version_id is None:
        return []
    result = await session.execute(
        select(Edit)
        .where(
            Edit.utterance_id == utterance_id,
            Edit.version_id == version_id,
        )
        .order_by(Edit.ord.asc(), Edit.id.asc())
    )
    return list(result.scalars().all())


async def _load_utterance_event(
    session: AsyncSession, utterance_id: int
) -> Event | None:
    utterance = await session.get(Utterance, utterance_id)
    if utterance is None:
        return None
    edits = await _load_edits(session, utterance_id)
    return utterance_event(utterance, edits)


async def try_claim_utterance(session: AsyncSession, utterance_id: int) -> bool:
    """Conditionally claim one pending utterance and commit that claim."""
    result = await session.execute(
        update(Utterance)
        .where(Utterance.id == utterance_id, Utterance.status == "pending")
        .values(status="processing")
        .execution_options(synchronize_session=False)
    )
    rowcount = cast(CursorResult[Any], result).rowcount
    if rowcount != 1:
        await session.rollback()
        return False
    await session.commit()
    return True


async def claim_next_utterance(
    session: AsyncSession, doc_id: int
) -> Utterance | None:
    """Select and atomically claim the lowest-seq pending utterance for a document."""
    while True:
        candidate_id = await session.scalar(
            select(Utterance.id)
            .where(
                Utterance.document_id == doc_id,
                Utterance.status == "pending",
            )
            .order_by(Utterance.seq.asc(), Utterance.id.asc())
            .limit(1)
        )
        if candidate_id is None:
            await session.rollback()
            return None
        if await try_claim_utterance(session, int(candidate_id)):
            utterance = await session.get(
                Utterance, int(candidate_id), populate_existing=True
            )
            if utterance is None:  # pragma: no cover - claimed rows cannot vanish
                await session.rollback()
                return None
            return utterance


class WorkerManager:
    """Registry and lifecycle for one asyncio worker per document."""

    def __init__(
        self,
        *,
        sessionmaker: async_sessionmaker[AsyncSession] | None = None,
        hub: Hub | None = None,
        editor: EditorProtocol | None = None,
        editor_factory: EditorFactory | None = None,
        proofreader: ProofreaderProtocol | None = None,
        manual_transfer: ManualTransferProtocol | None = None,
        manual_propagation: ManualPropagationProtocol | None = None,
        retriever: RetrieverFn | None = None,
        lease_active: LeaseCheck | None = None,
        sleep: SleepFn | None = None,
        lease_poll_interval: float = 0.1,
        failure_backoff_initial: float = 0.5,
        failure_backoff_max: float = 30.0,
        cost_limiter: CostLimiter | None = None,
    ) -> None:
        self._sessionmaker = sessionmaker
        self.hub = hub if hub is not None else default_hub
        self._editor = editor
        self._editor_factory = editor_factory
        self._proofreader = proofreader
        self._manual_transfer = manual_transfer
        self._manual_propagation = manual_propagation
        self._retriever = retriever
        self._lease_active = (
            lease_active
            if lease_active is not None
            else documents_service.is_edit_lease_active
        )
        self._sleep = sleep if sleep is not None else _asyncio_sleep
        self.lease_poll_interval = max(0.001, lease_poll_interval)
        self.failure_backoff_initial = max(0.001, failure_backoff_initial)
        self.failure_backoff_max = max(
            self.failure_backoff_initial, failure_backoff_max
        )
        self._cost_limiter = cost_limiter if cost_limiter is not None else _default_cost_limiter
        self._workers: dict[int, asyncio.Task[None]] = {}
        self._wake_events: dict[int, asyncio.Event] = {}
        self._recovery_tasks: dict[int, asyncio.Task[None]] = {}
        self._failure_counts: dict[int, int] = {}
        self._queued_documents: deque[int] = deque()
        self._queued_document_set: set[int] = set()
        self._started = False
        self._stopping = False

    def _sessions(self) -> async_sessionmaker[AsyncSession]:
        if self._sessionmaker is not None:
            return self._sessionmaker
        return get_sessionmaker()

    @property
    def started(self) -> bool:
        return self._started

    def active_worker_documents(self) -> list[int]:
        return sorted(
            doc_id
            for doc_id, task in self._workers.items()
            if not task.done()
        )

    def _cancel_pending_recovery(self, doc_id: int) -> None:
        task = self._recovery_tasks.get(doc_id)
        if task is None or task.done() or task is asyncio.current_task():
            return
        self._recovery_tasks.pop(doc_id, None)
        task.cancel()

    def _enqueue_document(self, doc_id: int) -> None:
        if doc_id not in self._queued_document_set:
            self._queued_documents.append(doc_id)
            self._queued_document_set.add(doc_id)

    def _start_worker_now(self, doc_id: int) -> None:
        event = self._wake_events.setdefault(doc_id, asyncio.Event())
        event.clear()
        task = asyncio.create_task(
            self._worker_loop(doc_id), name=f"scribe-worker-{doc_id}"
        )
        self._workers[doc_id] = task
        logger.info("worker_started doc_id=%s", doc_id)

    def _promote_workers(self) -> None:
        if self._stopping or not self._started:
            return
        while (
            self._queued_documents
            and len(self.active_worker_documents()) < MAX_ACTIVE_DOCUMENT_WORKERS
        ):
            doc_id = self._queued_documents.popleft()
            self._queued_document_set.discard(doc_id)
            existing = self._workers.get(doc_id)
            if existing is None or existing.done():
                self._start_worker_now(doc_id)

    def start_worker(self, doc_id: int) -> None:
        if self._stopping:
            return
        self._cancel_pending_recovery(doc_id)
        existing = self._workers.get(doc_id)
        if existing is not None and not existing.done():
            self.wake(doc_id)
            return
        self._started = True
        self._enqueue_document(doc_id)
        self._promote_workers()

    def wake(self, doc_id: int) -> None:
        if self._stopping:
            return
        event = self._wake_events.get(doc_id)
        if event is not None:
            event.set()
            return
        if self._started:
            self._cancel_pending_recovery(doc_id)
            self._enqueue_document(doc_id)
            self._promote_workers()

    async def startup(self) -> list[int]:
        self._stopping = False
        doc_ids = await self.recover()
        self._started = True
        for doc_id in doc_ids:
            self.wake(doc_id)
        return doc_ids

    async def shutdown(self) -> None:
        self._stopping = True
        self._started = False
        for event in list(self._wake_events.values()):
            event.set()
        recovery_tasks = list(self._recovery_tasks.values())
        for task in recovery_tasks:
            task.cancel()
        tasks = list(self._workers.values())
        for task in tasks:
            task.cancel()
        pending_tasks = [*tasks, *recovery_tasks]
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)
        self._workers.clear()
        self._wake_events.clear()
        self._recovery_tasks.clear()
        self._failure_counts.clear()
        self._queued_documents.clear()
        self._queued_document_set.clear()
        logger.info(
            "workers_shutdown count=%s restarts=%s",
            len(tasks),
            len(recovery_tasks),
        )

    async def recover(self) -> list[int]:
        """Map collecting/processing to pending and return documents with pending rows."""
        sessions = self._sessions()
        events_to_publish: list[tuple[int, Event]] = []
        async with sessions() as session:
            rows = list(
                (
                    await session.execute(
                        select(Utterance)
                        .where(Utterance.status.in_(("collecting", "processing")))
                        .order_by(Utterance.document_id.asc(), Utterance.seq.asc())
                    )
                )
                .scalars()
                .all()
            )
            for utterance in rows:
                utterance.status = "pending"
                utterance.error_code = None
                utterance.error_detail = None
            if rows:
                await session.commit()
                for utterance in rows:
                    events_to_publish.append(
                        (utterance.document_id, utterance_event(utterance, []))
                    )
            pending_doc_ids = [
                int(doc_id)
                for doc_id in (
                    await session.scalars(
                        select(Utterance.document_id)
                        .where(Utterance.status == "pending")
                        .distinct()
                        .order_by(Utterance.document_id.asc())
                    )
                ).all()
            ]
            await session.rollback()
        for doc_id, event in events_to_publish:
            self.hub.publish(doc_id, event)
        if rows or pending_doc_ids:
            logger.info(
                "worker_recovery recovered=%s pending_documents=%s",
                len(rows),
                len(pending_doc_ids),
            )
        return pending_doc_ids

    async def _recover_document(self, doc_id: int) -> None:
        sessions = self._sessions()
        events_to_publish: list[Event] = []
        async with sessions() as session:
            rows = list(
                (
                    await session.execute(
                        select(Utterance)
                        .where(
                            Utterance.document_id == doc_id,
                            Utterance.status == "processing",
                        )
                        .order_by(Utterance.seq.asc())
                    )
                )
                .scalars()
                .all()
            )
            for utterance in rows:
                utterance.status = "pending"
                utterance.error_code = None
                utterance.error_detail = None
            if rows:
                await session.commit()
                for utterance in rows:
                    events_to_publish.append(utterance_event(utterance, []))
            else:
                await session.rollback()
        for event in events_to_publish:
            self.hub.publish(doc_id, event)

    def _schedule_recovery(self, doc_id: int) -> None:
        if self._stopping:
            return
        failures = self._failure_counts.get(doc_id, 0) + 1
        self._failure_counts[doc_id] = failures
        delay = min(
            self.failure_backoff_max,
            self.failure_backoff_initial * (2 ** min(failures - 1, 20)),
        )
        existing = self._recovery_tasks.get(doc_id)
        if existing is not None and not existing.done():
            self._recovery_tasks.pop(doc_id, None)
            existing.cancel()
        task = asyncio.create_task(
            self._restart_after_failure(doc_id, delay),
            name=f"scribe-worker-recovery-{doc_id}",
        )
        self._recovery_tasks[doc_id] = task
        logger.warning(
            "worker_restart_scheduled doc_id=%s failures=%s delay_ms=%s",
            doc_id,
            failures,
            int(delay * 1000),
        )

    async def _restart_after_failure(self, doc_id: int, delay: float) -> None:
        task = asyncio.current_task()
        try:
            await asyncio.sleep(delay)
            if self._stopping or not self._started:
                return
            self.start_worker(doc_id)
        except asyncio.CancelledError:
            raise
        finally:
            if task is not None and self._recovery_tasks.get(doc_id) is task:
                self._recovery_tasks.pop(doc_id, None)

    async def _worker_loop(self, doc_id: int) -> None:
        task = asyncio.current_task()
        failed = False
        try:
            if not self._stopping:
                await self._recover_document(doc_id)
            while not self._stopping:
                event = self._wake_events.get(doc_id)
                if event is not None:
                    event.clear()
                processed = await self.process_next(doc_id)
                self._failure_counts.pop(doc_id, None)
                if processed:
                    continue
                if self._stopping:
                    break
                event = self._wake_events.get(doc_id)
                if event is None:
                    return
                if event.is_set():
                    continue
                return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            failed = True
            logger.error(
                "worker_loop_error doc_id=%s code=%s", doc_id, type(exc).__name__
            )
        finally:
            if task is not None and self._workers.get(doc_id) is task:
                self._workers.pop(doc_id, None)
                self._wake_events.pop(doc_id, None)
            if failed and not self._stopping:
                self._schedule_recovery(doc_id)
            self._promote_workers()

    async def process_next(self, doc_id: int) -> bool:
        sessions = self._sessions()
        async with sessions() as session:
            utterance = await claim_next_utterance(session, doc_id)
            if utterance is None:
                return False
            utterance_id = utterance.id
            utterance_seq = utterance.seq
            edits = await _load_edits(session, utterance_id)
            claim_event = utterance_event(utterance, edits)
        self.hub.publish(doc_id, claim_event)
        logger.info(
            "utterance_claimed doc_id=%s utterance_id=%s seq=%s",
            doc_id,
            utterance_id,
            utterance_seq,
        )
        await self._process_claimed(doc_id, utterance_id)
        return True

    async def _run_editor(
        self,
        blocks: Sequence[Block],
        replica: str,
        recent: Sequence[str],
        settings: LlmSettings,
        *,
        title: str | None,
        reference_context: Sequence[Mapping[str, Any]] | None = None,
    ) -> EditorOutcome:
        async def _call(editor: EditorProtocol) -> EditorOutcome:
            if reference_context:
                return await editor.run(
                    blocks,
                    replica,
                    recent,
                    settings,
                    title=title,
                    reference_context=reference_context,
                )
            return await editor.run(
                blocks, replica, recent, settings, title=title
            )

        if self._editor is not None:
            return await _call(self._editor)
        if self._editor_factory is not None:
            sessions = self._sessions()
            async with sessions() as session:
                editor = self._editor_factory(session)
                return await _call(editor)
        sessions = self._sessions()
        snapshot_base_url = settings.base_url

        async def _resolve_credentials() -> LlmCredentials:
            async with sessions() as session:
                return await settings_service.resolve_llm_credentials(
                    session, expected_base_url=snapshot_base_url
                )

        editor = Editor(credentials_resolver=_resolve_credentials)
        return await _call(editor)

    async def _run_proofreader(
        self,
        blocks: Sequence[Block],
        context: _WorkerContext,
    ) -> EditorOutcome:
        if self._proofreader is not None:
            injected = await self._proofreader.proofread(
                blocks,
                context.settings,
                title=context.title,
                max_doc_chars=context.max_doc_chars,
            )
            return _to_editor_outcome(injected)
        sessions = self._sessions()
        snapshot_base_url = context.settings.base_url

        async def _resolve_credentials() -> LlmCredentials:
            async with sessions() as session:
                return await settings_service.resolve_llm_credentials(
                    session, expected_base_url=snapshot_base_url
                )

        proofreader = Proofreader(credentials_resolver=_resolve_credentials)
        outcome = await proofreader.proofread(
            blocks,
            context.settings,
            title=context.title,
            max_doc_chars=context.max_doc_chars,
        )
        return _to_editor_outcome(outcome)

    async def _run_transfer(
        self,
        blocks: Sequence[Block],
        hunks: Sequence[ManualHunk],
        settings: LlmSettings,
        title: str | None,
    ) -> EditorOutcome:
        async with self._cost_limiter.llm_operation():
            if self._manual_transfer is not None:
                return await self._manual_transfer.transfer(
                    blocks, hunks, settings, title=title
                )
            sessions = self._sessions()
            snapshot_base_url = settings.base_url

            async def _resolve_credentials() -> LlmCredentials:
                async with sessions() as session:
                    return await settings_service.resolve_llm_credentials(
                        session, expected_base_url=snapshot_base_url
                    )

            transfer = ManualEditTransfer(credentials_resolver=_resolve_credentials)
            return await transfer.transfer(blocks, hunks, settings, title=title)

    async def _run_propagation(
        self,
        blocks: Sequence[Block],
        hunks: Sequence[ManualHunk],
        settings: LlmSettings,
        title: str | None,
    ) -> EditorOutcome:
        async with self._cost_limiter.llm_operation():
            if self._manual_propagation is not None:
                return await self._manual_propagation.propagate(
                    blocks, hunks, settings, title=title
                )
            sessions = self._sessions()
            snapshot_base_url = settings.base_url

            async def _resolve_credentials() -> LlmCredentials:
                async with sessions() as session:
                    return await settings_service.resolve_llm_credentials(
                        session, expected_base_url=snapshot_base_url
                    )

            propagator = ManualEditPropagator(credentials_resolver=_resolve_credentials)
            return await propagator.propagate(blocks, hunks, settings, title=title)

    async def _run_llm(
        self, blocks: Sequence[Block], context: _WorkerContext
    ) -> EditorOutcome:
        async with self._cost_limiter.llm_operation():
            if context.kind == "proofread":
                return await self._run_proofreader(blocks, context)
            return await self._run_editor(
                blocks,
                context.replica,
                context.recent,
                context.settings,
                title=context.title,
                reference_context=context.reference_context,
            )

    @staticmethod
    def _retrieval_configured(semantic: SemanticSettings) -> bool:
        return (
            semantic.enabled
            and semantic.retrieval_enabled
            and any(item.enabled for item in semantic.search_collections)
        )

    async def _retrieve(
        self, doc_id: int, context: _WorkerContext
    ) -> list[dict[str, Any]]:
        if not self._retrieval_configured(context.semantic):
            return []
        try:
            if self._retriever is not None:
                result = await asyncio.wait_for(
                    self._retriever(
                        context.semantic,
                        title=context.title,
                        replica=context.replica,
                        recent=context.recent,
                        blocks=context.blocks,
                        document_id=doc_id,
                        owner_id=context.owner_id,
                    ),
                    timeout=float(context.semantic.embedding_timeout_s),
                )
            else:
                result = await retrieve_reference_context(
                    context.semantic,
                    title=context.title,
                    replica=context.replica,
                    recent=context.recent,
                    blocks=context.blocks,
                    document_id=doc_id,
                    owner_id=context.owner_id,
                )
            return list(result)
        except TimeoutError:
            logger.warning(
                "worker_retrieval_failed doc_id=%s code=timeout", doc_id
            )
            return []
        except Exception as exc:
            code = exc.code if isinstance(exc, SemanticError) else "retrieval_error"
            logger.warning(
                "worker_retrieval_failed doc_id=%s code=%s",
                doc_id,
                code,
            )
            return []

    async def _wait_for_lease(self, doc_id: int) -> None:
        while self._lease_active(doc_id):
            await self._sleep(self.lease_poll_interval)

    async def _load_context(
        self, doc_id: int, utterance_id: int
    ) -> _WorkerContext | None:
        sessions = self._sessions()
        async with sessions() as session:
            doc = await session.get(Document, doc_id)
            if doc is None:
                return None
            utterance = await session.get(Utterance, utterance_id)
            if utterance is None or utterance.document_id != doc_id:
                return None
            if doc.head_version_id is None:
                return None
            head = await session.get(Version, doc.head_version_id)
            if head is None or head.document_id != doc_id:
                return None
            blocks = documents_service.parse_blocks(head.content)
            effective = await settings_service.get_effective_settings(session)
            settings = effective.llm
            recent_limit = settings.context_replicas
            recent_desc: list[str] = []
            if recent_limit > 0:
                recent_rows = await session.execute(
                    select(Utterance.text)
                    .where(
                        Utterance.document_id == doc_id,
                        Utterance.seq < utterance.seq,
                        Utterance.kind == "speech",
                        Utterance.text != "",
                    )
                    .order_by(Utterance.seq.desc())
                    .limit(recent_limit)
                )
                recent_desc = [str(text) for text in recent_rows.scalars().all()]
            recent = list(reversed(recent_desc))
            context = _WorkerContext(
                head_id=head.id,
                blocks=blocks,
                replica=utterance.text,
                recent=recent,
                settings=settings,
                title=doc.title,
                kind=utterance.kind,
                max_doc_chars=effective.proofread.max_doc_chars,
                semantic=effective.semantic,
                owner_id=doc.owner_id,
            )
        return context

    async def _load_head(self, doc_id: int) -> tuple[int, list[Block]] | None:
        sessions = self._sessions()
        async with sessions() as session:
            doc = await session.get(Document, doc_id)
            if doc is None or doc.head_version_id is None:
                return None
            head = await session.get(Version, doc.head_version_id)
            if head is None or head.document_id != doc_id:
                return None
            head_state = (int(head.id), documents_service.parse_blocks(head.content))
        return head_state

    async def _find_version_for_utterance(
        self, doc_id: int, utterance_id: int
    ) -> _VersionRef | None:
        sessions = self._sessions()
        async with sessions() as session:
            version = await session.scalar(
                select(Version).where(
                    Version.document_id == doc_id,
                    Version.utterance_id == utterance_id,
                )
            )
            if version is None:
                return None
            return _VersionRef(id=int(version.id), event=version_event(version))

    async def _mark_failed(
        self,
        doc_id: int,
        utterance_id: int,
        code: str,
        detail: str | None,
        outcome: EditorOutcome | None,
        head_id: int | None,
    ) -> None:
        sessions = self._sessions()
        event: Event | None = None
        async with sessions() as session:
            utterance = await session.get(Utterance, utterance_id)
            if utterance is None or utterance.document_id != doc_id:
                return
            utterance.status = "failed"
            utterance.error_code = code
            utterance.error_detail = _safe_detail(detail, code)
            if outcome is not None:
                if outcome.understanding is not None:
                    utterance.understanding = outcome.understanding
                if outcome.reasoning is not None:
                    utterance.reasoning = outcome.reasoning
                utterance.llm_attempts = list(outcome.attempts)
            if head_id is not None:
                utterance.version_id = head_id
            else:
                doc = await session.get(Document, doc_id)
                if doc is not None:
                    utterance.version_id = doc.head_version_id
            utterance.ended_at = utcnow()
            await session.commit()
            event = await _load_utterance_event(session, utterance_id)
            await session.commit()
        if event is not None:
            self.hub.publish(doc_id, event)
        logger.info(
            "utterance_failed doc_id=%s utterance_id=%s code=%s",
            doc_id,
            utterance_id,
            code,
        )

    async def _mark_noop(
        self,
        doc_id: int,
        utterance_id: int,
        head_id: int | None,
        outcome: EditorOutcome,
    ) -> None:
        sessions = self._sessions()
        event: Event | None = None
        async with sessions() as session:
            utterance = await session.get(Utterance, utterance_id)
            if utterance is None or utterance.document_id != doc_id:
                return
            utterance.status = "noop"
            if head_id is not None:
                utterance.version_id = head_id
            else:
                doc = await session.get(Document, doc_id)
                if doc is not None:
                    utterance.version_id = doc.head_version_id
            utterance.understanding = outcome.understanding
            utterance.reasoning = outcome.reasoning
            utterance.llm_attempts = list(outcome.attempts)
            utterance.error_code = None
            utterance.error_detail = None
            utterance.ended_at = utcnow()
            await session.commit()
            event = await _load_utterance_event(session, utterance_id)
            await session.commit()
        if event is not None:
            self.hub.publish(doc_id, event)
        logger.info(
            "utterance_noop doc_id=%s utterance_id=%s", doc_id, utterance_id
        )

    async def _reconcile_applied(
        self, doc_id: int, utterance_id: int, version_ref: _VersionRef
    ) -> None:
        sessions = self._sessions()
        event: Event | None = None
        async with sessions() as session:
            utterance = await session.get(Utterance, utterance_id)
            if utterance is None or utterance.document_id != doc_id:
                return
            if (
                utterance.status != "applied"
                or utterance.version_id != version_ref.id
            ):
                utterance.status = "applied"
                utterance.version_id = version_ref.id
                utterance.error_code = None
                utterance.error_detail = None
                if utterance.ended_at is None:
                    utterance.ended_at = utcnow()
                await session.commit()
            event = await _load_utterance_event(session, utterance_id)
            await session.commit()
        self.hub.publish(doc_id, version_ref.event)
        if event is not None:
            self.hub.publish(doc_id, event)
        logger.info(
            "utterance_reconciled doc_id=%s utterance_id=%s version_id=%s",
            doc_id,
            utterance_id,
            version_ref.id,
        )

    async def _commit_applied(
        self,
        doc_id: int,
        utterance_id: int,
        expected_head: int,
        new_blocks: Sequence[Block],
        ops: Sequence[Operation | Mapping[str, Any]],
        outcome: EditorOutcome,
    ) -> tuple[Event, Event]:
        sessions = self._sessions()
        async with sessions() as session:
            utterance = await session.get(Utterance, utterance_id)
            if utterance is None or utterance.document_id != doc_id:
                raise documents_service.UtteranceNotFoundError(utterance_id)
            utterance.understanding = outcome.understanding
            utterance.reasoning = outcome.reasoning
            utterance.llm_attempts = list(outcome.attempts)
            utterance.error_code = None
            utterance.error_detail = None
            version = await documents_service.commit_version(
                session,
                doc_id,
                expected_head,
                documents_service.serialize_blocks(new_blocks),
                utterance_id,
                ops,
            )
            version_notification = version_event(version)
            edits = await _load_edits(session, utterance_id)
            utterance_notification = utterance_event(utterance, edits)
        return version_notification, utterance_notification

    async def _mark_editor_exception(
        self,
        doc_id: int,
        utterance_id: int,
        head_id: int | None,
        exc: Exception,
        outcome: EditorOutcome | None = None,
    ) -> None:
        logger.warning(
            "worker_editor_error doc_id=%s utterance_id=%s code=%s",
            doc_id,
            utterance_id,
            type(exc).__name__,
        )
        await self._mark_failed(
            doc_id,
            utterance_id,
            "editor_error",
            type(exc).__name__,
            outcome,
            head_id,
        )

    async def _process_claimed(self, doc_id: int, utterance_id: int) -> None:
        await self._wait_for_lease(doc_id)

        existing = await self._find_version_for_utterance(doc_id, utterance_id)
        if existing is not None:
            await self._reconcile_applied(doc_id, utterance_id, existing)
            return

        sessions = self._sessions()
        async with sessions() as session:
            kind = await session.scalar(
                select(Utterance.kind).where(
                    Utterance.id == utterance_id,
                    Utterance.document_id == doc_id,
                )
            )
        if kind == "reprocess":
            await self._process_reprocess(doc_id, utterance_id)
            return
        if kind == "manual":
            await self._process_replayed_manual(doc_id, utterance_id)
            return
        if kind == "manual_trigger":
            await self._process_manual_trigger(doc_id, utterance_id)
            return
        if kind == "restore":
            await self._process_replayed_restore(doc_id, utterance_id)
            return
        if kind is None:
            return

        context = await self._load_context(doc_id, utterance_id)
        if context is None:
            return

        if context.kind == "speech" and self._retrieval_configured(context.semantic):
            context.reference_context = await self._retrieve(doc_id, context)

        try:
            outcome = await self._run_llm(context.blocks, context)
        except Exception as exc:
            await self._wait_for_lease(doc_id)
            await self._mark_editor_exception(
                doc_id, utterance_id, context.head_id, exc
            )
            return
        await self._wait_for_lease(doc_id)

        if outcome.error is not None:
            await self._mark_failed(
                doc_id,
                utterance_id,
                outcome.error.code,
                outcome.error.detail,
                outcome,
                context.head_id,
            )
            return
        if not outcome.ops:
            await self._mark_failed(
                doc_id,
                utterance_id,
                "llm_invalid_output",
                "empty_operations",
                outcome,
                context.head_id,
            )
            return
        if _is_noop(outcome.ops):
            await self._mark_noop(
                doc_id, utterance_id, context.head_id, outcome
            )
            return

        try:
            new_blocks = apply_ops(context.blocks, outcome.ops)
        except OpError as exc:
            await self._mark_failed(
                doc_id,
                utterance_id,
                "conflict",
                f"operation {exc.index} {exc.code}",
                outcome,
                context.head_id,
            )
            return

        head_id = context.head_id
        blocks = context.blocks
        ops = outcome.ops
        current_outcome = outcome
        rebase_used = False

        while True:
            await self._wait_for_lease(doc_id)
            try:
                version_notification, utterance_notification = (
                    await self._commit_applied(
                        doc_id,
                        utterance_id,
                        head_id,
                        new_blocks,
                        ops,
                        current_outcome,
                    )
                )
            except documents_service.HeadMovedError:
                existing = await self._find_version_for_utterance(
                    doc_id, utterance_id
                )
                if existing is not None:
                    await self._reconcile_applied(
                        doc_id, utterance_id, existing
                    )
                    return
                if rebase_used:
                    await self._mark_failed(
                        doc_id,
                        utterance_id,
                        "conflict",
                        "head_moved_again",
                        current_outcome,
                        head_id,
                    )
                    return
                rebase_used = True
                head_state = await self._load_head(doc_id)
                if head_state is None:
                    return
                head_id, blocks = head_state
                reask = context.kind == "proofread" and _proofread_targets_stale(
                    blocks, ops, context.blocks
                )
                if not reask:
                    try:
                        new_blocks = apply_ops(blocks, ops)
                    except OpError:
                        reask = True
                    else:
                        continue
                if reask:
                    try:
                        second = await self._run_llm(blocks, context)
                    except Exception as exc:
                        await self._wait_for_lease(doc_id)
                        await self._mark_editor_exception(
                            doc_id,
                            utterance_id,
                            head_id,
                            exc,
                            current_outcome,
                        )
                        return
                    await self._wait_for_lease(doc_id)
                    current_outcome = _merge_outcomes(current_outcome, second)
                    if second.error is not None:
                        await self._mark_failed(
                            doc_id,
                            utterance_id,
                            second.error.code,
                            second.error.detail,
                            current_outcome,
                            head_id,
                        )
                        return
                    if not second.ops:
                        await self._mark_failed(
                            doc_id,
                            utterance_id,
                            "llm_invalid_output",
                            "empty_operations",
                            current_outcome,
                            head_id,
                        )
                        return
                    if _is_noop(second.ops):
                        await self._mark_noop(
                            doc_id, utterance_id, head_id, current_outcome
                        )
                        return
                    ops = second.ops
                    try:
                        new_blocks = apply_ops(blocks, ops)
                    except OpError as exc:
                        await self._mark_failed(
                            doc_id,
                            utterance_id,
                            "conflict",
                            f"operation {exc.index} {exc.code}",
                            current_outcome,
                            head_id,
                        )
                        return
                continue
            except IntegrityError:
                existing = await self._find_version_for_utterance(
                    doc_id, utterance_id
                )
                if existing is not None:
                    await self._reconcile_applied(
                        doc_id, utterance_id, existing
                    )
                    return
                await self._mark_failed(
                    doc_id,
                    utterance_id,
                    "commit_integrity",
                    "integrity_error",
                    current_outcome,
                    head_id,
                )
                return
            except (
                documents_service.DocumentNotFoundError,
                documents_service.UtteranceNotFoundError,
            ):
                return
            except Exception as exc:
                existing = await self._find_version_for_utterance(
                    doc_id, utterance_id
                )
                if existing is not None:
                    await self._reconcile_applied(
                        doc_id, utterance_id, existing
                    )
                    return
                logger.warning(
                    "worker_commit_error doc_id=%s utterance_id=%s code=%s",
                    doc_id,
                    utterance_id,
                    type(exc).__name__,
                )
                return
            else:
                self.hub.publish(doc_id, version_notification)
                self.hub.publish(doc_id, utterance_notification)
                logger.info(
                    "utterance_applied doc_id=%s utterance_id=%s version_id=%s ops=%s",
                    doc_id,
                    utterance_id,
                    version_notification.get("id"),
                    len(ops),
                )
                return


    async def _load_replayed_context(
        self, doc_id: int, utterance_id: int
    ) -> _ReplayedContext | None:
        sessions = self._sessions()
        async with sessions() as session:
            utterance = await session.get(Utterance, utterance_id)
            if utterance is None or utterance.document_id != doc_id:
                return None
            doc = await session.get(Document, doc_id)
            if doc is None:
                return None
            old = await session.scalar(
                select(Version)
                .where(
                    Version.document_id == doc_id,
                    Version.origin_utterance_id == utterance_id,
                )
                .order_by(Version.seq.desc())
                .limit(1)
            )
            parent = (
                await session.get(Version, old.parent_id)
                if old is not None and old.parent_id is not None
                else None
            )
            effective = await settings_service.get_effective_settings(session)
            return _ReplayedContext(
                old_seq=int(old.seq) if old is not None else None,
                before=(
                    documents_service.parse_blocks(parent.content)
                    if parent is not None
                    else None
                ),
                after=(
                    documents_service.parse_blocks(old.content)
                    if old is not None
                    else None
                ),
                settings=effective.llm,
                title=doc.title,
            )

    async def _load_manual_trigger_context(
        self, doc_id: int, utterance_id: int
    ) -> _ReplayedContext | None:
        sessions = self._sessions()
        async with sessions() as session:
            trigger = await session.get(Utterance, utterance_id)
            if trigger is None or trigger.document_id != doc_id:
                return None
            doc = await session.get(Document, doc_id)
            if doc is None:
                return None

            source = (
                await session.get(Utterance, trigger.source_utterance_id)
                if trigger.source_utterance_id is not None
                else None
            )
            direct: Version | None = None
            if (
                source is not None
                and source.document_id == doc_id
                and source.kind == "manual"
            ):
                if source.version_id is not None:
                    candidate = await session.get(Version, source.version_id)
                    if (
                        candidate is not None
                        and candidate.document_id == doc_id
                        and (
                            candidate.utterance_id == source.id
                            or candidate.origin_utterance_id == source.id
                        )
                    ):
                        direct = candidate
                if direct is None:
                    direct = await session.scalar(
                        select(Version)
                        .where(
                            Version.document_id == doc_id,
                            Version.origin_utterance_id == source.id,
                        )
                        .order_by(Version.seq.desc())
                        .limit(1)
                    )

            parent = (
                await session.get(Version, direct.parent_id)
                if direct is not None and direct.parent_id is not None
                else None
            )
            effective = await settings_service.get_effective_settings(session)
            return _ReplayedContext(
                old_seq=int(direct.seq) if direct is not None else None,
                before=(
                    documents_service.parse_blocks(parent.content)
                    if parent is not None
                    else ([] if direct is not None else None)
                ),
                after=(
                    documents_service.parse_blocks(direct.content)
                    if direct is not None
                    else None
                ),
                settings=effective.llm,
                title=doc.title,
            )

    async def _load_reprocess_rows(
        self, session: AsyncSession, doc_id: int, before_seq: int
    ) -> list[Utterance]:
        rows = list(
            (
                await session.execute(
                    select(Utterance)
                    .where(
                        Utterance.document_id == doc_id,
                        Utterance.seq < before_seq,
                    )
                    .order_by(Utterance.seq.asc())
                )
            )
            .scalars()
            .all()
        )
        return [
            row
            for row in rows
            if (
                row.kind == "speech"
                and row.text != ""
                and row.status in ("applied", "noop", "failed")
            )
            or (row.kind in ("manual", "restore") and row.status == "applied")
            or (
                row.kind == "manual_trigger"
                and row.status in ("applied", "noop", "failed")
            )
        ]

    async def _process_reprocess(self, doc_id: int, utterance_id: int) -> None:
        """Reset to the initial state and re-queue replayable rows atomically."""
        version_notification: Event | None = None
        requeued_ids: list[int] = []
        for _round in range(5):
            await self._wait_for_lease(doc_id)
            sessions = self._sessions()
            try:
                async with sessions() as session:
                    utterance = await session.get(Utterance, utterance_id)
                    if utterance is None or utterance.document_id != doc_id:
                        return
                    doc = await session.get(Document, doc_id)
                    if doc is None or doc.head_version_id is None:
                        return
                    head = await session.get(Version, doc.head_version_id)
                    if head is None or head.document_id != doc_id:
                        return
                    head_blocks = documents_service.parse_blocks(head.content)
                    replayable = await self._load_reprocess_rows(
                        session, doc_id, utterance.seq
                    )
                    ids = [int(row.id) for row in replayable]
                    if ids:
                        await session.execute(
                            update(Version)
                            .where(Version.utterance_id.in_(ids))
                            .values(
                                origin_utterance_id=Version.utterance_id,
                                utterance_id=None,
                            )
                            .execution_options(synchronize_session=False)
                        )
                        await session.execute(
                            update(Utterance)
                            .where(Utterance.id.in_(ids))
                            .values(
                                status="pending",
                                error_code=None,
                                error_detail=None,
                                understanding=None,
                                reasoning=None,
                                llm_attempts=None,
                                version_id=None,
                                ended_at=None,
                            )
                            .execution_options(synchronize_session=False)
                        )
                    initial = await session.scalar(
                        select(Version).where(
                            Version.document_id == doc_id,
                            Version.seq == 0,
                        )
                    )
                    initial_blocks = (
                        documents_service.parse_blocks(initial.content)
                        if initial is not None
                        else []
                    )
                    try:
                        initial_blocks, ops = reconcile(
                            head_blocks, export_markdown(initial_blocks)
                        )
                    except ValueError:
                        await session.rollback()
                        await self._mark_failed(
                            doc_id,
                            utterance_id,
                            "doc_too_large",
                            "doc_too_large",
                            None,
                            int(head.id),
                        )
                        return
                    speech_count = sum(
                        1 for row in replayable if row.kind == "speech"
                    )
                    manual_count = sum(
                        1 for row in replayable if row.kind == "manual"
                    )
                    restore_count = sum(
                        1 for row in replayable if row.kind == "restore"
                    )
                    utterance.understanding = _reprocess_reset_summary(
                        speech_count, manual_count, restore_count
                    )
                    version = await documents_service.commit_version(
                        session,
                        doc_id,
                        int(head.id),
                        documents_service.serialize_blocks(initial_blocks),
                        utterance_id,
                        ops,
                    )
                    version_notification = version_event(version)
                    requeued_ids = ids
            except documents_service.HeadMovedError:
                existing = await self._find_version_for_utterance(
                    doc_id, utterance_id
                )
                if existing is not None:
                    await self._reconcile_applied(
                        doc_id, utterance_id, existing
                    )
                    return
                continue
            except IntegrityError:
                existing = await self._find_version_for_utterance(
                    doc_id, utterance_id
                )
                if existing is not None:
                    await self._reconcile_applied(
                        doc_id, utterance_id, existing
                    )
                    return
                await self._mark_failed(
                    doc_id,
                    utterance_id,
                    "commit_integrity",
                    "integrity_error",
                    None,
                    None,
                )
                return
            except (
                documents_service.DocumentNotFoundError,
                documents_service.UtteranceNotFoundError,
            ):
                return
            except Exception as exc:
                existing = await self._find_version_for_utterance(
                    doc_id, utterance_id
                )
                if existing is not None:
                    await self._reconcile_applied(
                        doc_id, utterance_id, existing
                    )
                    return
                logger.warning(
                    "worker_commit_error doc_id=%s utterance_id=%s code=%s",
                    doc_id,
                    utterance_id,
                    type(exc).__name__,
                )
                return
            else:
                break
        else:
            await self._mark_failed(
                doc_id,
                utterance_id,
                "conflict",
                "head_moved_again",
                None,
                None,
            )
            return
        if version_notification is not None:
            self.hub.publish(doc_id, version_notification)
        sessions = self._sessions()
        async with sessions() as session:
            reprocess_event = await _load_utterance_event(
                session, utterance_id
            )
            requeued_events: list[Event] = []
            for row_id in requeued_ids:
                event = await _load_utterance_event(session, row_id)
                if event is not None:
                    requeued_events.append(event)
            await session.rollback()
        if reprocess_event is not None:
            self.hub.publish(doc_id, reprocess_event)
        for event in requeued_events:
            self.hub.publish(doc_id, event)
        logger.info(
            "reprocess_done doc_id=%s utterance_id=%s requeued=%s",
            doc_id,
            utterance_id,
            len(requeued_ids),
        )

    async def _process_replayed_manual(
        self, doc_id: int, utterance_id: int
    ) -> None:
        context = await self._load_replayed_context(doc_id, utterance_id)
        if context is None:
            return
        if context.before is None or context.after is None:
            await self._mark_noop(
                doc_id,
                utterance_id,
                None,
                EditorOutcome(understanding="Нет данных исходной правки"),
            )
            return
        before = context.before
        after = context.after
        settings = context.settings
        title = context.title

        async def produce(
            head_id: int, head_blocks: list[Block]
        ) -> _ReplayedDecision:
            return await self._replayed_manual_decision(
                before, after, settings, title, head_blocks
            )

        await self._process_replayed(doc_id, utterance_id, produce)

    async def _manual_trigger_decision(
        self,
        before: list[Block],
        after: list[Block],
        settings: LlmSettings,
        title: str | None,
        head_blocks: list[Block],
    ) -> _ReplayedDecision:
        if export_markdown(before) == export_markdown(after):
            return _ReplayedDecision(
                kind="noop",
                outcome=EditorOutcome(understanding="Правка уже учтена"),
            )
        hunks = manual_edit_hunks(before, after)
        if not hunks:
            return _ReplayedDecision(
                kind="noop",
                outcome=EditorOutcome(understanding="Нет изменений для учёта"),
            )
        try:
            outcome = await self._run_propagation(
                head_blocks, hunks, settings, title
            )
        except Exception as exc:
            logger.warning(
                "worker_propagation_error code=%s", type(exc).__name__
            )
            return _ReplayedDecision(
                kind="fail",
                code="editor_error",
                detail=type(exc).__name__,
            )
        if outcome.error is not None:
            return _ReplayedDecision(
                kind="fail",
                code=outcome.error.code,
                detail=outcome.error.detail,
                outcome=outcome,
            )
        if not outcome.ops:
            return _ReplayedDecision(
                kind="fail",
                code="manual_trigger_failed",
                detail="empty_operations",
                outcome=outcome,
            )
        if _is_noop(outcome.ops):
            return _ReplayedDecision(
                kind="noop",
                outcome=outcome,
            )
        try:
            new_blocks = apply_ops(head_blocks, outcome.ops)
        except OpError as exc:
            return _ReplayedDecision(
                kind="fail",
                code="manual_trigger_failed",
                detail=f"operation {exc.index} {exc.code}",
                outcome=outcome,
            )
        understanding = "Ручная правка учтена в контексте документа"
        if outcome.understanding:
            understanding = f"{understanding}: {outcome.understanding}"
        return _ReplayedDecision(
            kind="commit",
            blocks=new_blocks,
            ops=list(outcome.ops),
            outcome=EditorOutcome(
                understanding=understanding[:1000],
                reasoning=outcome.reasoning,
                attempts=list(outcome.attempts),
            ),
        )

    async def _process_manual_trigger(
        self, doc_id: int, utterance_id: int
    ) -> None:
        context = await self._load_manual_trigger_context(doc_id, utterance_id)
        if context is None:
            return
        if context.before is None or context.after is None:
            await self._mark_noop(
                doc_id,
                utterance_id,
                None,
                EditorOutcome(understanding="Нет данных исходной правки"),
            )
            return
        before = context.before
        after = context.after
        settings = context.settings
        title = context.title

        async def produce(
            head_id: int, head_blocks: list[Block]
        ) -> _ReplayedDecision:
            return await self._manual_trigger_decision(
                before, after, settings, title, head_blocks
            )

        await self._process_replayed(doc_id, utterance_id, produce)

    async def _process_replayed_restore(
        self, doc_id: int, utterance_id: int
    ) -> None:
        context = await self._load_replayed_context(doc_id, utterance_id)
        if context is None:
            return
        if context.old_seq is None or context.after is None:
            await self._mark_noop(
                doc_id,
                utterance_id,
                None,
                EditorOutcome(understanding="Нет данных исходной правки"),
            )
            return
        old_seq = context.old_seq
        after = context.after
        before = context.before
        settings = context.settings
        title = context.title

        async def produce(
            head_id: int, head_blocks: list[Block]
        ) -> _ReplayedDecision:
            target_md = export_markdown(after)
            sessions = self._sessions()
            async with sessions() as session:
                candidates = list(
                    (
                        await session.execute(
                            select(Version)
                            .where(
                                Version.document_id == doc_id,
                                Version.seq < old_seq,
                            )
                            .order_by(Version.seq.desc())
                        )
                    )
                    .scalars()
                    .all()
                )
                match: Version | None = None
                for candidate in candidates:
                    if (
                        export_markdown(
                            documents_service.parse_blocks(candidate.content)
                        )
                        == target_md
                    ):
                        match = candidate
                        break
                if match is not None and match.seq == 0:
                    initial = await session.scalar(
                        select(Version).where(
                            Version.document_id == doc_id,
                            Version.seq == 0,
                        )
                    )
                    if initial is not None:
                        return await self._replayed_commit_decision(
                            head_blocks,
                            documents_service.parse_blocks(initial.content),
                            EditorOutcome(
                                understanding=(
                                    "Восстановлено исходное состояние"
                                )
                            ),
                        )
                elif match is not None:
                    source_id = (
                        match.utterance_id or match.origin_utterance_id
                    )
                    if source_id is not None:
                        source = await session.get(Utterance, int(source_id))
                        if (
                            source is not None
                            and source.kind in (
                                "speech", "manual", "restore", "manual_trigger"
                            )
                            and source.status == "applied"
                            and source.version_id is not None
                        ):
                            source_version = await session.get(
                                Version, source.version_id
                            )
                            if source_version is not None:
                                return await self._replayed_commit_decision(
                                    head_blocks,
                                    documents_service.parse_blocks(
                                        source_version.content
                                    ),
                                    EditorOutcome(
                                        understanding=(
                                            "Восстановлено состояние после "
                                            f"реплики #{source.seq}"
                                        )
                                    ),
                                )
            if before is None:
                return _ReplayedDecision(
                    kind="noop",
                    outcome=EditorOutcome(
                        understanding="Нет данных исходной правки"
                    ),
                )
            return await self._replayed_manual_decision(
                before,
                after,
                settings,
                title,
                head_blocks,
            )

        await self._process_replayed(doc_id, utterance_id, produce)

    async def _replayed_commit_decision(
        self,
        head_blocks: list[Block],
        target_blocks: list[Block],
        outcome: EditorOutcome,
    ) -> _ReplayedDecision:
        try:
            final_blocks, ops = reconcile(
                head_blocks, export_markdown(target_blocks)
            )
        except ValueError:
            return _ReplayedDecision(
                kind="fail",
                code="manual_transfer_failed",
                detail="reconcile_failed",
                outcome=outcome,
            )
        return _ReplayedDecision(
            kind="commit",
            blocks=final_blocks,
            ops=list(ops),
            outcome=outcome,
        )

    async def _replayed_manual_decision(
        self,
        before: list[Block],
        after: list[Block],
        settings: LlmSettings,
        title: str | None,
        head_blocks: list[Block],
    ) -> _ReplayedDecision:
        if export_markdown(before) == export_markdown(after):
            return _ReplayedDecision(
                kind="noop",
                outcome=EditorOutcome(understanding="Правка уже учтена"),
            )
        try:
            adapted, method = adapt_manual_edit(head_blocks, before, after)
        except ValueError:
            return _ReplayedDecision(
                kind="fail",
                code="manual_transfer_failed",
                detail="adapt_failed",
            )
        if adapted is not None:
            understanding = (
                "Правка перенесена без изменений"
                if method == "exact"
                else "Правка перенесена по совпадению текста"
            )
            return await self._replayed_commit_decision(
                head_blocks,
                adapted,
                EditorOutcome(understanding=understanding),
            )
        hunks = manual_edit_hunks(before, after)
        try:
            outcome = await self._run_transfer(
                head_blocks, hunks, settings, title
            )
        except Exception as exc:
            logger.warning(
                "worker_transfer_error code=%s", type(exc).__name__
            )
            return _ReplayedDecision(
                kind="fail",
                code="editor_error",
                detail=type(exc).__name__,
            )
        if outcome.error is not None:
            return _ReplayedDecision(
                kind="fail",
                code=outcome.error.code,
                detail=outcome.error.detail,
                outcome=outcome,
            )
        if not outcome.ops:
            return _ReplayedDecision(
                kind="fail",
                code="manual_transfer_failed",
                detail="empty_operations",
                outcome=outcome,
            )
        if _is_noop(outcome.ops):
            return _ReplayedDecision(
                kind="noop",
                outcome=EditorOutcome(
                    understanding="Правка уже учтена",
                    reasoning=outcome.reasoning,
                    attempts=list(outcome.attempts),
                ),
            )
        try:
            new_blocks = apply_ops(head_blocks, outcome.ops)
        except OpError as exc:
            return _ReplayedDecision(
                kind="fail",
                code="manual_transfer_failed",
                detail=f"operation {exc.index} {exc.code}",
                outcome=outcome,
            )
        understanding = "Правка перенесена через LLM"
        if outcome.understanding:
            understanding = f"{understanding}: {outcome.understanding}"
        return _ReplayedDecision(
            kind="commit",
            blocks=new_blocks,
            ops=list(outcome.ops),
            outcome=EditorOutcome(
                understanding=understanding[:1000],
                reasoning=outcome.reasoning,
                attempts=list(outcome.attempts),
            ),
        )

    async def _process_replayed(
        self,
        doc_id: int,
        utterance_id: int,
        produce: Callable[
            [int, list[Block]], Awaitable[_ReplayedDecision]
        ],
    ) -> None:
        for _round in range(3):
            await self._wait_for_lease(doc_id)
            head_state = await self._load_head(doc_id)
            if head_state is None:
                return
            head_id, head_blocks = head_state
            decision = await produce(head_id, head_blocks)
            if decision.kind == "noop":
                await self._mark_noop(
                    doc_id, utterance_id, head_id, decision.outcome
                )
                return
            if decision.kind == "fail":
                await self._mark_failed(
                    doc_id,
                    utterance_id,
                    decision.code or "conflict",
                    decision.detail,
                    decision.outcome,
                    head_id,
                )
                return
            await self._wait_for_lease(doc_id)
            try:
                version_notification, utterance_notification = (
                    await self._commit_applied(
                        doc_id,
                        utterance_id,
                        head_id,
                        decision.blocks,
                        decision.ops,
                        decision.outcome,
                    )
                )
            except documents_service.HeadMovedError:
                existing = await self._find_version_for_utterance(
                    doc_id, utterance_id
                )
                if existing is not None:
                    await self._reconcile_applied(
                        doc_id, utterance_id, existing
                    )
                    return
                continue
            except IntegrityError:
                existing = await self._find_version_for_utterance(
                    doc_id, utterance_id
                )
                if existing is not None:
                    await self._reconcile_applied(
                        doc_id, utterance_id, existing
                    )
                    return
                await self._mark_failed(
                    doc_id,
                    utterance_id,
                    "commit_integrity",
                    "integrity_error",
                    decision.outcome,
                    head_id,
                )
                return
            except (
                documents_service.DocumentNotFoundError,
                documents_service.UtteranceNotFoundError,
            ):
                return
            except Exception as exc:
                existing = await self._find_version_for_utterance(
                    doc_id, utterance_id
                )
                if existing is not None:
                    await self._reconcile_applied(
                        doc_id, utterance_id, existing
                    )
                    return
                logger.warning(
                    "worker_commit_error doc_id=%s utterance_id=%s code=%s",
                    doc_id,
                    utterance_id,
                    type(exc).__name__,
                )
                return
            else:
                self.hub.publish(doc_id, version_notification)
                self.hub.publish(doc_id, utterance_notification)
                logger.info(
                    "utterance_applied doc_id=%s utterance_id=%s "
                    "version_id=%s ops=%s",
                    doc_id,
                    utterance_id,
                    version_notification.get("id"),
                    len(decision.ops),
                )
                return
        await self._mark_failed(
            doc_id,
            utterance_id,
            "conflict",
            "head_moved_again",
            None,
            None,
        )


worker_manager = WorkerManager()


@dataclass(slots=True)
class _ReplayedContext:
    old_seq: int | None
    before: list[Block] | None
    after: list[Block] | None
    settings: LlmSettings
    title: str | None


@dataclass(slots=True)
class _ReplayedDecision:
    kind: str  # "commit" | "noop" | "fail"
    blocks: list[Block] = field(default_factory=list)
    ops: list[Operation | Mapping[str, Any]] = field(default_factory=list)
    outcome: EditorOutcome = field(default_factory=EditorOutcome)
    code: str | None = None
    detail: str | None = None


def _reprocess_reset_summary(
    speech_count: int, manual_count: int, restore_count: int
) -> str:
    parts = [f"реплик {speech_count}"]
    if manual_count:
        parts.append(f"ручных правок {manual_count}")
    if restore_count:
        parts.append(f"восстановлений {restore_count}")
    return (
        "Документ возвращён к исходному состоянию. "
        f"В очередь поставлено: {', '.join(parts)}."  # noqa: RUF001
    )



async def retry_failed_utterance(
    session: AsyncSession,
    doc_id: int,
    utterance_id: int,
    *,
    manager: WorkerManager | None = None,
    wake: bool = True,
    actor_user_id: int | None = None,
) -> Utterance:
    """Move one failed utterance back to pending, broadcast, and optionally wake."""
    doc = await session.scalar(
        select(Document).where(Document.id == doc_id)
    )
    if doc is None:
        raise documents_service.DocumentNotFoundError(doc_id)
    utterance = await session.scalar(
        select(Utterance).where(
            Utterance.id == utterance_id,
            Utterance.document_id == doc_id,
        )
    )
    if utterance is None:
        raise documents_service.UtteranceNotFoundError(utterance_id)
    if documents_service.is_unapplied_manual_conflict(utterance):
        raise UtteranceStateError("utterance_not_retryable")
    if utterance.status != "failed":
        raise UtteranceStateError("utterance_not_failed")

    # Charge quota before mutating the failed row back to pending.
    active_manager = manager if manager is not None else worker_manager
    limiter = active_manager._cost_limiter
    charged_user_id = _resolve_charged_user_id(actor_user_id, doc.owner_id)

    if utterance.kind in ("speech", "proofread", "manual", "manual_trigger", "restore"):
        limiter.admit_llm(charged_user_id, 1)
    elif utterance.kind == "reprocess":
        # Count replayable rows before this utterance's seq.
        replayable_count = await session.scalar(
            select(func.count())
            .select_from(Utterance)
            .where(
                Utterance.document_id == doc_id,
                Utterance.seq < utterance.seq,
                or_(
                    and_(
                        Utterance.kind == "speech",
                        Utterance.text != "",
                        Utterance.status.in_(("applied", "noop", "failed")),
                    ),
                    and_(
                        Utterance.kind.in_(("manual", "restore")),
                        Utterance.status == "applied",
                    ),
                    and_(
                        Utterance.kind == "manual_trigger",
                        Utterance.status.in_(("applied", "noop", "failed")),
                    ),
                ),
            )
        )
        if replayable_count and replayable_count > 0:
            limiter.admit_llm(charged_user_id, int(replayable_count))
    # Other kinds: charge nothing.

    utterance.status = "pending"
    utterance.error_code = None
    utterance.error_detail = None
    utterance.version_id = None
    utterance.ended_at = None
    await session.commit()
    edits = await _load_edits(session, utterance_id)
    event = utterance_event(utterance, edits)
    await session.commit()

    active_manager.hub.publish(doc_id, event)
    logger.info(
        "utterance_retried doc_id=%s utterance_id=%s", doc_id, utterance_id
    )
    if wake:
        active_manager.wake(doc_id)
    return utterance


async def _prepare_proofread(
    session: AsyncSession, doc_id: int
) -> tuple[int, list[Block], EffectiveSettings, int | None]:
    """Allocate a sequence, read the head and effective settings in one transaction."""
    seq = await documents_service.allocate_utterance_seq(session, doc_id)
    doc = await documents_service.get_document(session, doc_id)
    blocks: list[Block] = []
    if doc.head_version_id is not None:
        head = await session.get(Version, doc.head_version_id)
        if head is not None and head.document_id == doc_id:
            blocks = documents_service.parse_blocks(head.content)
    effective = await settings_service.get_effective_settings(session)
    return seq, blocks, effective, doc.owner_id


def _proofread_document_error(
    blocks: Sequence[Block], max_doc_chars: int
) -> str | None:
    editable_chars = sum(
        len(block.md)
        for block in blocks
        if block.type in EDITABLE_BLOCK_TYPES
    )
    if editable_chars == 0:
        return "document_empty"
    total_chars = sum(len(block.md) for block in blocks)
    if total_chars > max_doc_chars:
        return "doc_too_large"
    return None


async def _has_in_flight_proofread(
    session: AsyncSession, doc_id: int
) -> bool:
    proofread_id = await session.scalar(
        select(Utterance.id)
        .where(
            Utterance.document_id == doc_id,
            Utterance.kind == "proofread",
            Utterance.status.in_(("pending", "processing")),
        )
        .limit(1)
    )
    return proofread_id is not None


async def _proofread_is_up_to_date(
    session: AsyncSession, doc_id: int
) -> bool:
    newest_speech_seq = await session.scalar(
        select(func.max(Utterance.seq)).where(
            Utterance.document_id == doc_id,
            Utterance.kind == "speech",
        )
    )
    threshold = int(newest_speech_seq or 0)
    proofread_id = await session.scalar(
        select(Utterance.id)
        .where(
            Utterance.document_id == doc_id,
            Utterance.kind == "proofread",
            Utterance.status.in_(("pending", "processing", "applied", "noop")),
            Utterance.seq > threshold,
        )
        .limit(1)
    )
    return proofread_id is not None


async def _auto_proofread_skip(
    session: AsyncSession, doc_id: int, reason: str
) -> str:
    await session.rollback()
    logger.info(
        "proofread_auto_skipped doc_id=%s reason=%s", doc_id, reason
    )
    return reason


async def enqueue_text_utterance(
    session: AsyncSession,
    doc_id: int,
    text: str,
    *,
    manager: WorkerManager | None = None,
    hub: Hub | None = None,
    wake: bool = True,
    actor_user_id: int | None = None,
) -> Utterance:
    """Create one pending typed utterance, broadcast, and optionally wake."""
    doc = await session.scalar(
        select(Document).where(Document.id == doc_id)
    )
    if doc is None:
        raise documents_service.DocumentNotFoundError(doc_id)
    clean_text = documents_service.validate_utterance_text(text)

    # Charge quota before allocating/creating the utterance row.
    active_manager = manager if manager is not None else worker_manager
    limiter = active_manager._cost_limiter
    charged_user_id = _resolve_charged_user_id(actor_user_id, doc.owner_id)
    limiter.admit_llm(charged_user_id, 1)

    seq = await documents_service.allocate_utterance_seq(session, doc_id)
    now = utcnow()
    utterance = Utterance(
        document_id=doc_id,
        seq=seq,
        kind="speech",
        status="pending",
        text=clean_text,
        started_at=now,
        ended_at=now,
    )
    session.add(utterance)
    try:
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    event = utterance_event(utterance, [])
    active_hub = hub if hub is not None else active_manager.hub
    active_hub.publish(doc_id, event)
    logger.info(
        "text_utterance_enqueued doc_id=%s utterance_id=%s chars=%s",
        doc_id,
        utterance.id,
        len(clean_text),
    )
    if wake:
        active_manager.wake(doc_id)
    return utterance


async def enqueue_proofread(
    session: AsyncSession,
    doc_id: int,
    *,
    manager: WorkerManager | None = None,
    hub: Hub | None = None,
    wake: bool = True,
    actor_user_id: int | None = None,
) -> Utterance:
    """Create one pending manual proofread utterance, broadcast, and optionally wake."""
    try:
        seq, blocks, effective, owner_id = await _prepare_proofread(session, doc_id)
    except Exception:
        await session.rollback()
        raise
    validation = _proofread_document_error(
        blocks, effective.proofread.max_doc_chars
    )
    if validation is not None:
        await session.rollback()
        raise documents_service.DocumentValidationError(validation)
    if await _has_in_flight_proofread(session, doc_id):
        await session.rollback()
        raise UtteranceStateError("proofread_in_progress")

    # Charge quota after validation passes but before adding the utterance row.
    active_manager = manager if manager is not None else worker_manager
    limiter = active_manager._cost_limiter
    charged_user_id = _resolve_charged_user_id(actor_user_id, owner_id)
    try:
        limiter.admit_llm(charged_user_id, 1)
    except QuotaExceededError:
        await session.rollback()
        raise

    utterance = Utterance(
        document_id=doc_id,
        seq=seq,
        kind="proofread",
        status="pending",
        text=PROOFREAD_TEXT,
        started_at=utcnow(),
    )
    session.add(utterance)
    try:
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    event = utterance_event(utterance, [])
    active_hub = hub if hub is not None else active_manager.hub
    active_hub.publish(doc_id, event)
    logger.info(
        "proofread_enqueued doc_id=%s utterance_id=%s source=manual",
        doc_id,
        utterance.id,
    )
    if wake:
        active_manager.wake(doc_id)
    return utterance


async def enqueue_auto_proofread(
    session: AsyncSession,
    doc_id: int,
    *,
    hub: Hub | None = None,
    wake: bool = False,
) -> str:
    """Create an automatic proofread row or return a log-only skip reason."""
    try:
        seq, blocks, effective, owner_id = await _prepare_proofread(session, doc_id)
    except documents_service.DocumentNotFoundError:
        return await _auto_proofread_skip(
            session, doc_id, "document_not_found"
        )
    except Exception:
        await session.rollback()
        raise
    if effective.proofread.auto_pause_s == 0:
        return await _auto_proofread_skip(session, doc_id, "disabled")
    if await _has_in_flight_proofread(session, doc_id):
        return await _auto_proofread_skip(session, doc_id, "in_progress")
    if await _proofread_is_up_to_date(session, doc_id):
        return await _auto_proofread_skip(session, doc_id, "up_to_date")
    validation = _proofread_document_error(
        blocks, effective.proofread.max_doc_chars
    )
    if validation is not None:
        return await _auto_proofread_skip(session, doc_id, validation)
    if not effective.llm_key.configured or not effective.llm_key.origin_matches:
        return await _auto_proofread_skip(session, doc_id, "llm_key_missing")

    # Charge quota to document owner fallback only after all skip checks pass.
    active_manager = worker_manager
    limiter = active_manager._cost_limiter
    charged_user_id = _resolve_charged_user_id(None, owner_id)
    if not limiter.try_admit_llm(charged_user_id, 1):
        return await _auto_proofread_skip(session, doc_id, "quota_exceeded")

    utterance = Utterance(
        document_id=doc_id,
        seq=seq,
        kind="proofread",
        status="pending",
        text=PROOFREAD_AUTO_TEXT,
        started_at=utcnow(),
    )
    session.add(utterance)
    try:
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    event = utterance_event(utterance, [])
    active_hub = hub if hub is not None else active_manager.hub
    active_hub.publish(doc_id, event)
    logger.info(
        "proofread_enqueued doc_id=%s utterance_id=%s source=auto",
        doc_id,
        utterance.id,
    )
    if wake:
        active_manager.wake(doc_id)
    return "enqueued"


async def enqueue_reprocess(
    session: AsyncSession,
    doc_id: int,
    *,
    manager: WorkerManager | None = None,
    hub: Hub | None = None,
    wake: bool = True,
    actor_user_id: int | None = None,
) -> Utterance:
    """Create one pending reprocess utterance, broadcast, and optionally wake."""
    doc = await session.scalar(
        select(Document).where(Document.id == doc_id)
    )
    if doc is None:
        raise documents_service.DocumentNotFoundError(doc_id)
    busy = await session.scalar(
        select(Utterance.id)
        .where(
            Utterance.document_id == doc_id,
            Utterance.status.in_(("collecting", "pending", "processing")),
        )
        .limit(1)
    )
    if busy is not None:
        await session.rollback()
        raise UtteranceStateError("document_busy")

    # Allocate the reprocess seq before counting so the document row update
    # serializes admission in the same transaction.
    seq = await documents_service.allocate_utterance_seq(session, doc_id)

    # Count replayable rows with Utterance.seq < allocated_seq using the same
    # predicate as _load_reprocess_rows.
    replayable_count = await session.scalar(
        select(func.count())
        .select_from(Utterance)
        .where(
            Utterance.document_id == doc_id,
            Utterance.seq < seq,
            or_(
                and_(
                    Utterance.kind == "speech",
                    Utterance.text != "",
                    Utterance.status.in_(("applied", "noop", "failed")),
                ),
                and_(
                    Utterance.kind.in_(("manual", "restore")),
                    Utterance.status == "applied",
                ),
                and_(
                    Utterance.kind == "manual_trigger",
                    Utterance.status.in_(("applied", "noop", "failed")),
                ),
            ),
        )
    )
    if not replayable_count or replayable_count == 0:
        await session.rollback()
        raise documents_service.DocumentValidationError(
            "nothing_to_reprocess"
        )

    # Charge count units (not merely 1) before creating the reprocess row.
    active_manager = manager if manager is not None else worker_manager
    limiter = active_manager._cost_limiter
    charged_user_id = _resolve_charged_user_id(actor_user_id, doc.owner_id)
    try:
        limiter.admit_llm(charged_user_id, int(replayable_count))
    except QuotaExceededError:
        await session.rollback()
        raise

    utterance = Utterance(
        document_id=doc_id,
        seq=seq,
        kind="reprocess",
        status="pending",
        text=REPROCESS_TEXT,
        started_at=utcnow(),
    )
    session.add(utterance)
    try:
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    event = utterance_event(utterance, [])
    active_hub = hub if hub is not None else active_manager.hub
    active_hub.publish(doc_id, event)
    logger.info(
        "reprocess_enqueued doc_id=%s utterance_id=%s",
        doc_id,
        utterance.id,
    )
    if wake:
        active_manager.wake(doc_id)
    return utterance


def wake_document(doc_id: int, *, manager: WorkerManager | None = None) -> None:
    active_manager = manager if manager is not None else worker_manager
    active_manager.wake(doc_id)


def _resolve_charged_user_id(actor_user_id: int | None, owner_id: int | None) -> int:
    """Resolve the effective charged user id for quota admission.

    Returns actor_user_id when provided, otherwise owner_id, otherwise 0 for
    legacy ownerless rows. Never leaks user ids in errors/logs.
    """
    if actor_user_id is not None:
        return actor_user_id
    if owner_id is not None:
        return owner_id
    return 0


__all__ = [
    "MAX_ACTIVE_DOCUMENT_WORKERS",
    "MAX_ERROR_DETAIL_CHARS",
    "EditorProtocol",
    "ManualPropagationProtocol",
    "ManualTransferProtocol",
    "ProofreaderProtocol",
    "RetrieverFn",
    "UtteranceStateError",
    "WorkerManager",
    "claim_next_utterance",
    "enqueue_auto_proofread",
    "enqueue_proofread",
    "enqueue_reprocess",
    "enqueue_text_utterance",
    "retry_failed_utterance",
    "try_claim_utterance",
    "wake_document",
    "worker_manager",
]
