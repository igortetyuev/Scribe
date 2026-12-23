"""Per-document LLM worker queue, startup recovery, and retry handling."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast

from sqlalchemy import CursorResult, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from scribe.db import get_sessionmaker, utcnow
from scribe.doc.blocks import Block
from scribe.doc.ops import Operation, OpError, apply_ops
from scribe.llm.editor import Editor, EditorOutcome
from scribe.llm.proofread import (
    DEFAULT_PROOFREAD_MAX_DOC_CHARS,
    EDITABLE_BLOCK_TYPES,
    PROOFREAD_AUTO_TEXT,
    PROOFREAD_TEXT,
    Proofreader,
    ProofreadOutcome,
)
from scribe.models import Document, Edit, Utterance, Version
from scribe.services import documents as documents_service
from scribe.services import settings as settings_service
from scribe.services.events import (
    Event,
    Hub,
    utterance_event,
    version_event,
)
from scribe.services.events import hub as default_hub
from scribe.services.settings import EffectiveSettings, LlmCredentials, LlmSettings

logger = logging.getLogger(__name__)

MAX_ERROR_DETAIL_CHARS = 500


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


EditorFactory = Callable[[AsyncSession], EditorProtocol]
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
    result = await session.execute(
        select(Edit)
        .where(Edit.utterance_id == utterance_id)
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
        lease_active: LeaseCheck | None = None,
        sleep: SleepFn | None = None,
        lease_poll_interval: float = 0.1,
        failure_backoff_initial: float = 0.5,
        failure_backoff_max: float = 30.0,
    ) -> None:
        self._sessionmaker = sessionmaker
        self.hub = hub if hub is not None else default_hub
        self._editor = editor
        self._editor_factory = editor_factory
        self._proofreader = proofreader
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
        self._workers: dict[int, asyncio.Task[None]] = {}
        self._wake_events: dict[int, asyncio.Event] = {}
        self._recovery_tasks: dict[int, asyncio.Task[None]] = {}
        self._failure_counts: dict[int, int] = {}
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

    def start_worker(self, doc_id: int) -> None:
        if self._stopping:
            return
        self._cancel_pending_recovery(doc_id)
        existing = self._workers.get(doc_id)
        if existing is not None and not existing.done():
            self.wake(doc_id)
            return
        self._started = True
        event = self._wake_events.setdefault(doc_id, asyncio.Event())
        event.clear()
        task = asyncio.create_task(
            self._worker_loop(doc_id), name=f"scribe-worker-{doc_id}"
        )
        self._workers[doc_id] = task
        logger.info("worker_started doc_id=%s", doc_id)

    def wake(self, doc_id: int) -> None:
        if self._stopping:
            return
        event = self._wake_events.get(doc_id)
        if event is not None:
            event.set()
            return
        if self._started:
            self.start_worker(doc_id)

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
                await event.wait()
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
    ) -> EditorOutcome:
        if self._editor is not None:
            return await self._editor.run(
                blocks, replica, recent, settings, title=title
            )
        if self._editor_factory is not None:
            sessions = self._sessions()
            async with sessions() as session:
                editor = self._editor_factory(session)
                return await editor.run(
                    blocks, replica, recent, settings, title=title
                )
        sessions = self._sessions()
        snapshot_base_url = settings.base_url

        async def _resolve_credentials() -> LlmCredentials:
            async with sessions() as session:
                return await settings_service.resolve_llm_credentials(
                    session, expected_base_url=snapshot_base_url
                )

        editor = Editor(credentials_resolver=_resolve_credentials)
        return await editor.run(blocks, replica, recent, settings, title=title)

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

    async def _run_llm(
        self, blocks: Sequence[Block], context: _WorkerContext
    ) -> EditorOutcome:
        if context.kind == "proofread":
            return await self._run_proofreader(blocks, context)
        return await self._run_editor(
            blocks,
            context.replica,
            context.recent,
            context.settings,
            title=context.title,
        )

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

        context = await self._load_context(doc_id, utterance_id)
        if context is None:
            return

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


worker_manager = WorkerManager()


async def retry_failed_utterance(
    session: AsyncSession,
    doc_id: int,
    utterance_id: int,
    *,
    manager: WorkerManager | None = None,
    wake: bool = True,
) -> Utterance:
    """Move one failed utterance back to pending, broadcast, and optionally wake."""
    doc_exists = await session.scalar(
        select(Document.id).where(Document.id == doc_id)
    )
    if doc_exists is None:
        raise documents_service.DocumentNotFoundError(doc_id)
    utterance = await session.scalar(
        select(Utterance).where(
            Utterance.id == utterance_id,
            Utterance.document_id == doc_id,
        )
    )
    if utterance is None:
        raise documents_service.UtteranceNotFoundError(utterance_id)
    if utterance.status != "failed":
        raise UtteranceStateError("utterance_not_failed")

    utterance.status = "pending"
    utterance.error_code = None
    utterance.error_detail = None
    utterance.version_id = None
    utterance.ended_at = None
    await session.commit()
    edits = await _load_edits(session, utterance_id)
    event = utterance_event(utterance, edits)
    await session.commit()

    active_manager = manager if manager is not None else worker_manager
    active_manager.hub.publish(doc_id, event)
    logger.info(
        "utterance_retried doc_id=%s utterance_id=%s", doc_id, utterance_id
    )
    if wake:
        active_manager.wake(doc_id)
    return utterance


async def _prepare_proofread(
    session: AsyncSession, doc_id: int
) -> tuple[int, list[Block], EffectiveSettings]:
    """Allocate a sequence, read the head and effective settings in one transaction."""
    seq = await documents_service.allocate_utterance_seq(session, doc_id)
    doc = await documents_service.get_document(session, doc_id)
    blocks: list[Block] = []
    if doc.head_version_id is not None:
        head = await session.get(Version, doc.head_version_id)
        if head is not None and head.document_id == doc_id:
            blocks = documents_service.parse_blocks(head.content)
    effective = await settings_service.get_effective_settings(session)
    return seq, blocks, effective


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


async def enqueue_proofread(
    session: AsyncSession,
    doc_id: int,
    *,
    manager: WorkerManager | None = None,
    hub: Hub | None = None,
    wake: bool = True,
) -> Utterance:
    """Create one pending manual proofread utterance, broadcast, and optionally wake."""
    try:
        seq, blocks, effective = await _prepare_proofread(session, doc_id)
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
    active_manager = manager if manager is not None else worker_manager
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
        seq, blocks, effective = await _prepare_proofread(session, doc_id)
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
    active_manager = worker_manager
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


def wake_document(doc_id: int, *, manager: WorkerManager | None = None) -> None:
    active_manager = manager if manager is not None else worker_manager
    active_manager.wake(doc_id)


__all__ = [
    "MAX_ERROR_DETAIL_CHARS",
    "EditorProtocol",
    "ProofreaderProtocol",
    "UtteranceStateError",
    "WorkerManager",
    "claim_next_utterance",
    "enqueue_auto_proofread",
    "enqueue_proofread",
    "retry_failed_utterance",
    "try_claim_utterance",
    "wake_document",
    "worker_manager",
]
