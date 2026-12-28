from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from scribe import db
from scribe.db import Base
from scribe.doc.blocks import Block
from scribe.doc.ops import AppendOp, NoopOp, ReplaceOp
from scribe.llm.editor import EditorOutcome
from scribe.llm.proofread import (
    DEFAULT_PROOFREAD_MAX_DOC_CHARS,
    ProofreadOutcome,
)
from scribe.models import User, Utterance
from scribe.semantic.errors import SemanticError
from scribe.services import documents as documents_service
from scribe.services import sharing as sharing_service
from scribe.services import worker as worker_service
from scribe.services.documents import ManualOpRequest, edit_leases
from scribe.services.events import Hub
from scribe.services.settings import (
    LlmSettings,
    SearchCollection,
    SemanticSettings,
    SemanticUpdate,
    SettingsUpdate,
    update_settings,
)
from scribe.services.worker import WorkerManager

QDRANT_URL = "http://qdrant.example.test:6333"
EMBEDDING_URL = "http://embedding.example.test:11434"
_MISSING = object()
_UNSET_OWNER = object()
TEST_OWNER_USERNAME = "worker-owner"


@pytest.fixture
async def engine(tmp_path: Path) -> AsyncIterator[AsyncEngine]:
    eng = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'worker-semantic.sqlite'}",
        connect_args={"timeout": 30},
    )

    @event.listens_for(eng.sync_engine, "connect")
    def _enable_sqlite_fks(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    db.set_engine(eng)
    try:
        yield eng
    finally:
        await db.dispose_engine()


@pytest.fixture(autouse=True)
def clear_shared_state() -> Any:
    edit_leases.clear()
    yield
    edit_leases.clear()


def _sessions() -> async_sessionmaker[AsyncSession]:
    return db.get_sessionmaker()


async def _enable_semantic(
    sm: async_sessionmaker[AsyncSession],
    *,
    timeout_s: int = 10,
) -> None:
    async with sm() as session:
        await update_settings(
            session,
            SettingsUpdate(
                semantic=SemanticUpdate(
                    enabled=True,
                    retrieval_enabled=True,
                    qdrant_url=QDRANT_URL,
                    embedding_base_url=EMBEDDING_URL,
                    embedding_timeout_s=timeout_s,
                    search_collections=[
                        SearchCollection(
                            collection="docs",
                            vector_name="vec",
                            enabled=True,
                        )
                    ],
                )
            ),
        )


async def _ensure_owner(
    sm: async_sessionmaker[AsyncSession],
    *,
    username: str = TEST_OWNER_USERNAME,
) -> int:
    async with sm() as session:
        user = await session.scalar(
            select(User).where(User.username == username)
        )
        if user is None:
            user = User(username=username, password_hash=None)
            session.add(user)
        await session.commit()
        return int(user.id)


async def _import_document(
    sm: async_sessionmaker[AsyncSession],
    markdown: str = "Alpha\n\nBeta\n",
    title: str = "Semantic doc",
    *,
    owner_id: Any = _UNSET_OWNER,
) -> tuple[int, documents_service.DocumentDetailOut]:
    if owner_id is _UNSET_OWNER:
        owner_id = await _ensure_owner(sm)
    async with sm() as session:
        doc = await documents_service.import_document(
            session,
            filename="doc.md",
            content=markdown,
            title=title,
            owner_id=owner_id,
        )
        detail = await documents_service.get_document_detail_response(session, doc.id)
    return doc.id, detail


async def _enqueue(
    sm: async_sessionmaker[AsyncSession],
    doc_id: int,
    text: str,
    *,
    kind: str = "speech",
    status: str = "pending",
) -> int:
    async with sm() as session:
        seq = await documents_service.allocate_utterance_seq(session, doc_id)
        utterance = Utterance(
            document_id=doc_id,
            seq=seq,
            kind=kind,
            status=status,
            text=text,
        )
        session.add(utterance)
        await session.commit()
        return utterance.id


async def _utterance_status(
    sm: async_sessionmaker[AsyncSession],
    utterance_id: int,
) -> str | None:
    async with sm() as session:
        utterance = await session.get(Utterance, utterance_id)
        return None if utterance is None else utterance.status


async def _detail(
    sm: async_sessionmaker[AsyncSession],
    doc_id: int,
) -> documents_service.DocumentDetailOut:
    async with sm() as session:
        return await documents_service.get_document_detail_response(session, doc_id)


class RetrieverSpy:
    def __init__(
        self,
        result: list[dict[str, Any]] | None = None,
        *,
        error: Exception | None = None,
        delay: float = 0.0,
        on_call: Any = None,
    ) -> None:
        self.result = list(result or [])
        self.error = error
        self.delay = delay
        self.on_call = on_call
        self.calls: list[dict[str, Any]] = []

    async def __call__(
        self,
        semantic: SemanticSettings,
        *,
        title: str | None,
        replica: str,
        recent: Sequence[str],
        blocks: Sequence[Block | Mapping[str, Any]],
        document_id: int,
        owner_id: int | None = None,
    ) -> list[dict[str, Any]]:
        self.calls.append(
            {
                "semantic": semantic,
                "title": title,
                "replica": replica,
                "recent": list(recent),
                "blocks": list(blocks),
                "document_id": document_id,
                "owner_id": owner_id,
            }
        )
        if self.on_call is not None:
            self.on_call()
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return list(self.result)


class LegacyStubEditor:
    def __init__(
        self,
        ops: Sequence[Any] | None = None,
    ) -> None:
        self.ops = list(ops) if ops is not None else [AppendOp(md="Legacy edit")]
        self.calls: list[dict[str, Any]] = []

    async def run(
        self,
        blocks: Sequence[Block | Mapping[str, Any]],
        replica: str,
        recent: Sequence[str],
        settings: LlmSettings,
        *,
        title: str | None = None,
    ) -> EditorOutcome:
        self.calls.append(
            {
                "blocks": list(blocks),
                "replica": replica,
                "recent": list(recent),
                "settings": settings,
                "title": title,
            }
        )
        return EditorOutcome(ops=self.ops, understanding="ok", attempts=["raw"])


class ContextStubEditor:
    def __init__(
        self,
        handler: Any = None,
    ) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    async def run(
        self,
        blocks: Sequence[Block | Mapping[str, Any]],
        replica: str,
        recent: Sequence[str],
        settings: LlmSettings,
        *,
        title: str | None = None,
        reference_context: Any = _MISSING,
    ) -> EditorOutcome:
        call_index = len(self.calls) + 1
        self.calls.append(
            {
                "blocks": list(blocks),
                "replica": replica,
                "recent": list(recent),
                "settings": settings,
                "title": title,
                "reference_context_passed": reference_context is not _MISSING,
                "reference_context": (
                    None if reference_context is _MISSING else list(reference_context)
                ),
            }
        )
        if self.handler is not None:
            result = self.handler(call_index, blocks, replica, recent, settings)
            if isinstance(result, EditorOutcome):
                return result
            return await result
        return EditorOutcome(
            ops=[AppendOp(md="Applied edit")],
            understanding="ok",
            attempts=["raw"],
        )


class StubProofreader:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def proofread(
        self,
        blocks: Sequence[Block | Mapping[str, Any]],
        settings: LlmSettings,
        *,
        title: str | None = None,
        max_doc_chars: int = DEFAULT_PROOFREAD_MAX_DOC_CHARS,
    ) -> ProofreadOutcome:
        self.calls.append(
            {
                "blocks": list(blocks),
                "settings": settings,
                "title": title,
                "max_doc_chars": max_doc_chars,
            }
        )
        return ProofreadOutcome(
            understanding="proofread ok",
            ops=[NoopOp()],
            attempts=["proofread-raw"],
        )


async def test_speech_retrieval_hits_reach_editor_and_run_outside_db_session(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm)
    await _enable_semantic(sm)
    utterance_id = await _enqueue(sm, doc_id, "update beta")
    checkedout_during_retrieval: list[int] = []
    hits = [
        {
            "source": "docs",
            "score": 0.9,
            "title": "Reference",
            "path": "ref.md",
            "document_id": 3,
            "text": "Reference snippet",
        }
    ]

    retriever = RetrieverSpy(
        hits,
        on_call=lambda: checkedout_during_retrieval.append(
            engine.sync_engine.pool.checkedout()
        ),
    )
    editor = ContextStubEditor()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        retriever=retriever,
        lease_poll_interval=0.005,
    )
    try:
        assert await manager.process_next(doc_id) is True
    finally:
        await manager.shutdown()

    assert await _utterance_status(sm, utterance_id) == "applied"
    assert len(retriever.calls) == 1
    call = retriever.calls[0]
    assert call["semantic"].enabled is True
    assert call["title"] == "Semantic doc"
    assert call["replica"] == "update beta"
    assert call["document_id"] == doc_id
    assert call["owner_id"] == await _ensure_owner(sm)
    assert [block.id for block in call["blocks"]] == [
        block["id"] for block in imported.head_version.content["blocks"]
    ]
    assert checkedout_during_retrieval == [0]
    assert len(editor.calls) == 1
    assert editor.calls[0]["reference_context_passed"] is True
    assert editor.calls[0]["reference_context"] == hits
    detail = await _detail(sm, doc_id)
    assert detail.head_version is not None
    assert [block["md"] for block in detail.head_version.content["blocks"]] == [
        "Alpha",
        "Beta",
        "Applied edit",
    ]


async def test_null_owned_document_passes_none_owner_to_retriever(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm, owner_id=None)
    await _enable_semantic(sm)
    utterance_id = await _enqueue(sm, doc_id, "update beta")
    retriever = RetrieverSpy([])
    editor = ContextStubEditor()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        retriever=retriever,
        lease_poll_interval=0.005,
    )
    try:
        assert await manager.process_next(doc_id) is True
    finally:
        await manager.shutdown()

    assert await _utterance_status(sm, utterance_id) == "applied"
    assert len(retriever.calls) == 1
    assert retriever.calls[0]["owner_id"] is None


@pytest.mark.parametrize(
    ("error", "expected_code"),
    [
        (RuntimeError("SECRET_RETRIEVER_FAILURE"), "retrieval_error"),
        (SemanticError("connect_error"), "connect_error"),
    ],
)
async def test_retriever_failure_degrades_to_empty_and_applies_utterance(
    engine: AsyncEngine,
    error: Exception,
    expected_code: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    await _enable_semantic(sm)
    utterance_id = await _enqueue(sm, doc_id, "add despite failure")
    retriever = RetrieverSpy(error=error)
    editor = ContextStubEditor()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        retriever=retriever,
        lease_poll_interval=0.005,
    )
    try:
        assert await manager.process_next(doc_id) is True
    finally:
        await manager.shutdown()

    assert await _utterance_status(sm, utterance_id) == "applied"
    assert len(retriever.calls) == 1
    assert len(editor.calls) == 1
    assert editor.calls[0]["reference_context_passed"] is False
    assert f"worker_retrieval_failed doc_id={doc_id} code={expected_code}" in caplog.text
    assert "SECRET_RETRIEVER_FAILURE" not in caplog.text
    detail = await _detail(sm, doc_id)
    assert detail.head_version is not None
    assert [block["md"] for block in detail.head_version.content["blocks"]] == [
        "Alpha",
        "Beta",
        "Applied edit",
    ]


async def test_retrieval_timeout_degrades_to_empty_and_applies_utterance(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    await _enable_semantic(sm, timeout_s=1)
    utterance_id = await _enqueue(sm, doc_id, "add despite timeout")
    retriever = RetrieverSpy(delay=5.0)
    editor = ContextStubEditor()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        retriever=retriever,
        lease_poll_interval=0.005,
    )
    try:
        assert await manager.process_next(doc_id) is True
    finally:
        await manager.shutdown()

    assert await _utterance_status(sm, utterance_id) == "applied"
    assert len(retriever.calls) == 1
    assert len(editor.calls) == 1
    assert editor.calls[0]["reference_context_passed"] is False


async def test_zero_hits_do_not_pass_reference_context_to_legacy_editor(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    await _enable_semantic(sm)
    utterance_id = await _enqueue(sm, doc_id, "edit with zero hits")
    retriever = RetrieverSpy([])
    editor = LegacyStubEditor(ops=[NoopOp()])
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        retriever=retriever,
        lease_poll_interval=0.005,
    )
    try:
        assert await manager.process_next(doc_id) is True
    finally:
        await manager.shutdown()

    assert await _utterance_status(sm, utterance_id) == "noop"
    assert len(retriever.calls) == 1
    assert len(editor.calls) == 1


async def test_disabled_semantic_never_calls_retriever_and_legacy_editor_works(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, _ = await _import_document(sm)
    utterance_id = await _enqueue(sm, doc_id, "legacy speech")
    retriever = RetrieverSpy([{"source": "docs", "score": 1.0, "text": "unused"}])
    editor = LegacyStubEditor()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        retriever=retriever,
        lease_poll_interval=0.005,
    )
    try:
        assert await manager.process_next(doc_id) is True
    finally:
        await manager.shutdown()

    assert await _utterance_status(sm, utterance_id) == "applied"
    assert retriever.calls == []
    assert len(editor.calls) == 1


async def test_proofread_and_manual_kinds_never_call_retriever(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    await _enable_semantic(sm)
    retriever = RetrieverSpy([{"source": "docs", "score": 1.0, "text": "unused"}])
    proofreader = StubProofreader()
    editor = ContextStubEditor()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        proofreader=proofreader,
        retriever=retriever,
        lease_poll_interval=0.005,
    )
    try:
        proof_doc_id, _ = await _import_document(sm, title="Proofread doc")
        proof_utterance_id = await _enqueue(
            sm,
            proof_doc_id,
            "PROOFREAD",
            kind="proofread",
        )
        assert await manager.process_next(proof_doc_id) is True
        assert await _utterance_status(sm, proof_utterance_id) == "noop"
        assert len(proofreader.calls) == 1

        manual_doc_id, _ = await _import_document(sm, title="Manual doc")
        manual_utterance_id = await _enqueue(
            sm,
            manual_doc_id,
            "manual edit",
            kind="manual",
        )
        assert await manager.process_next(manual_doc_id) is True
        assert await _utterance_status(sm, manual_utterance_id) == "noop"

        trigger_doc_id, _ = await _import_document(sm, title="Trigger doc")
        trigger_utterance_id = await _enqueue(
            sm,
            trigger_doc_id,
            "manual trigger",
            kind="manual_trigger",
        )
        assert await manager.process_next(trigger_doc_id) is True
        assert await _utterance_status(sm, trigger_utterance_id) == "noop"
    finally:
        await manager.shutdown()

    assert retriever.calls == []
    assert editor.calls == []


async def test_speech_rebase_reuses_stored_reference_context(
    engine: AsyncEngine,
) -> None:
    sm = _sessions()
    doc_id, imported = await _import_document(sm, "Alpha\n\nBeta\n")
    await _enable_semantic(sm)
    assert imported.head_version is not None
    blocks = imported.head_version.content["blocks"]
    alpha_id = blocks[0]["id"]
    beta_id = blocks[1]["id"]
    base_version_id = int(imported.head_version_id or 0)
    utterance_id = await _enqueue(sm, doc_id, "replace beta")
    hits = [{"source": "docs", "score": 0.95, "text": "Stored reference"}]
    retriever = RetrieverSpy(hits)

    async def handler(
        call_index: int,
        current_blocks: Sequence[Block | Mapping[str, Any]],
        _replica: str,
        _recent: Sequence[str],
        _settings: LlmSettings,
    ) -> EditorOutcome:
        if call_index == 1:
            async with sm() as session:
                payload = ManualOpRequest.model_validate(
                    {
                        "op": "delete",
                        "id": beta_id,
                        "base_version_id": base_version_id,
                    }
                )
                await documents_service.apply_manual_op(session, doc_id, payload)
            return EditorOutcome(
                ops=[ReplaceOp(id=beta_id, md="Beta LLM")],
                understanding="first",
                attempts=["one"],
            )
        assert [block.id for block in current_blocks] == [alpha_id]
        return EditorOutcome(
            ops=[ReplaceOp(id=alpha_id, md="Alpha reasked")],
            understanding="second",
            attempts=["two"],
        )

    editor = ContextStubEditor(handler=handler)
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        retriever=retriever,
        lease_poll_interval=0.005,
    )
    try:
        assert await manager.process_next(doc_id) is True
    finally:
        await manager.shutdown()

    assert await _utterance_status(sm, utterance_id) == "applied"
    assert len(retriever.calls) == 1
    assert len(editor.calls) == 2
    for call in editor.calls:
        assert call["reference_context_passed"] is True
        assert call["reference_context"] == hits
    detail = await _detail(sm, doc_id)
    assert detail.head_version is not None
    assert [block["md"] for block in detail.head_version.content["blocks"]] == [
        "Alpha reasked"
    ]


async def test_editor_actor_semantic_processing_uses_owner_generated_index_key(
    engine: AsyncEngine,
) -> None:
    """An accepted editor share never changes the generated-index owner key.

    The collaborative actor is the recipient, but semantic retrieval must keep
    passing ``Document.owner_id`` (the owner key), never the recipient id.
    """
    sm = _sessions()
    owner_id = await _ensure_owner(sm)
    recipient_id = await _ensure_owner(sm, username="semantic-editor")
    doc_id, _ = await _import_document(sm, owner_id=owner_id)
    await _enable_semantic(sm)
    async with sm() as session:
        share = await sharing_service.invite(
            session,
            document_id=doc_id,
            owner_id=owner_id,
            recipient_username="semantic-editor",
            permission="edit",
        )
        await sharing_service.accept_share(
            session, share_id=int(share.id), recipient_id=recipient_id
        )
    utterance_id = await _enqueue(sm, doc_id, "editor speech update")
    retriever = RetrieverSpy([])
    editor = ContextStubEditor()
    manager = WorkerManager(
        sessionmaker=sm,
        hub=Hub(),
        editor=editor,
        retriever=retriever,
        lease_poll_interval=0.005,
    )
    try:
        assert await manager.process_next(doc_id) is True
    finally:
        await manager.shutdown()

    assert await _utterance_status(sm, utterance_id) == "applied"
    assert len(retriever.calls) == 1
    call = retriever.calls[0]
    assert call["owner_id"] is not None
    assert call["owner_id"] == owner_id
    assert call["owner_id"] != recipient_id


def test_worker_retrieve_helper_exports_retriever_type() -> None:
    assert worker_service.RetrieverFn is not None
