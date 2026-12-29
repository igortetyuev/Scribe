"""Document CRUD, imports, version commits, manual edits, and edit leases."""

from __future__ import annotations

import copy
import logging
import secrets
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, RootModel, field_validator
from sqlalchemy import CursorResult, delete, func, insert, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from scribe.db import utcnow
from scribe.doc.blocks import (
    Block,
    BlockDocument,
    export_markdown,
    normalize_text,
    parse_markdown,
    parse_text,
    reconcile,
    validate_document_text,
)
from scribe.doc.ops import (
    DeleteOp,
    Operation,
    ReplaceOp,
    apply_ops,
)
from scribe.models import (
    Document,
    DocumentShare,
    Edit,
    Folder,
    SemanticIndexState,
    User,
    Utterance,
    Version,
)
from scribe.semantic import notify as semantic_notify
from scribe.semantic.outbox import mark_document_dirty
from scribe.services import folders as folders_service
from scribe.services.costs import CostLimiter
from scribe.services.costs import cost_limiter as _default_cost_limiter
from scribe.text import contains_surrogate

logger = logging.getLogger(__name__)

EDIT_LEASE_TTL_SECONDS = 30.0
EDIT_LEASE_TOKEN_HEADER = "X-Scribe-Edit-Lease-Token"
MAX_ACTIVE_EDIT_LEASES_PER_DOCUMENT = 32
MAX_EDIT_LEASE_TOKEN_LENGTH = 128
MAX_TITLE_LENGTH = 200
COPY_TITLE_SUFFIX = " (копия)"
MAX_UTTERANCE_CHARS = 20_000
MANUAL_TRIGGER_TEXT = "Учёт ручной правки"
MANUAL_CONFLICT_TEXT = "Ручное редактирование не применено: конфликт версий"
MANUAL_CONFLICT_ERROR_CODE = "conflict"
MANUAL_CONFLICT_ERROR_DETAIL = "manual_edit_not_applied"


class DocumentNotFoundError(LookupError):
    """The requested document does not exist."""


class VersionNotFoundError(LookupError):
    """The requested version does not exist for this document."""


class UtteranceNotFoundError(LookupError):
    """The requested utterance does not exist for this document."""


class HeadMovedError(Exception):
    """A version commit lost the compare-and-swap on the document head."""


class UtteranceDeletionError(Exception):
    """A history utterance cannot be deleted safely."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class DocumentValidationError(ValueError):
    """Validation failure carrying a safe, client-facing error code."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class EditLeaseError(Exception):
    """Edit lease rejection carrying a stable, client-facing error code."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


def _check_controls(value: str, code: str) -> None:
    if contains_surrogate(value):
        raise DocumentValidationError(code)
    for char in value:
        char_code = ord(char)
        if char_code < 0x20 or char_code == 0x7F or 0x80 <= char_code <= 0x9F:
            raise DocumentValidationError(code)


def validate_title(title: str) -> str:
    if len(title) > MAX_TITLE_LENGTH:
        raise DocumentValidationError("title_too_long")
    _check_controls(title, "invalid_title")
    return title


def validate_filename(filename: str) -> str:
    if not filename.strip():
        raise DocumentValidationError("filename_required")
    _check_controls(filename, "invalid_filename")
    return filename


def validate_utterance_text(text: str) -> str:
    try:
        normalized = normalize_text(text)
    except ValueError as exc:
        raise DocumentValidationError("invalid_utterance_text") from exc
    normalized = normalized.strip()
    if not normalized:
        raise DocumentValidationError("utterance_text_required")
    if len(normalized) > MAX_UTTERANCE_CHARS:
        raise DocumentValidationError("utterance_text_too_large")
    return normalized


def title_from_filename(filename: str) -> str:
    validate_filename(filename)
    base = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not base:
        raise DocumentValidationError("filename_required")
    if "." in base:
        stem = base.rsplit(".", 1)[0].strip()
        if stem:
            base = stem
    return validate_title(base[:MAX_TITLE_LENGTH])


def copy_title(title: str | None) -> str | None:
    """Build the copy title, keeping «(копия)» within the title limit."""
    if title is None:
        return None
    candidate = title + COPY_TITLE_SUFFIX
    if len(candidate) > MAX_TITLE_LENGTH:
        candidate = (
            title[: MAX_TITLE_LENGTH - len(COPY_TITLE_SUFFIX)] + COPY_TITLE_SUFFIX
        )
    return candidate


def _text_validation_error(exc: ValueError) -> DocumentValidationError:
    message = str(exc)
    if message.startswith("document_too_large"):
        return DocumentValidationError("document_too_large")
    if message.startswith("block_too_large"):
        return DocumentValidationError("block_too_large")
    return DocumentValidationError("invalid_document_text")


def serialize_blocks(blocks: Sequence[Block]) -> dict[str, Any]:
    return BlockDocument(blocks=list(blocks)).model_dump(by_alias=True, exclude_none=True)


def parse_blocks(content: Mapping[str, Any] | BlockDocument) -> list[Block]:
    if isinstance(content, BlockDocument):
        document = content
    else:
        document = BlockDocument.model_validate(content)
    return list(document.blocks)


def serialize_content(content: Mapping[str, Any] | BlockDocument) -> dict[str, Any]:
    if isinstance(content, BlockDocument):
        document = content
    elif isinstance(content, Mapping):
        document = BlockDocument.model_validate(content)
    else:
        raise DocumentValidationError("invalid_content")
    return document.model_dump(by_alias=True, exclude_none=True)


class DocumentCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    title: str | None = None

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_title(value)


class DocumentPatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    title: str | None = None
    folder_id: int | None = None

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_title(value)


class DocumentImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    filename: str
    content: str
    title: str | None = None

    @field_validator("filename")
    @classmethod
    def _validate_filename(cls, value: str) -> str:
        return validate_filename(value)

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_title(value)


class ManualReplaceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    op: Literal["replace"] = "replace"
    id: str
    md: str
    base_version_id: int = Field(ge=1)


class ManualDeleteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    op: Literal["delete"] = "delete"
    id: str
    base_version_id: int = Field(ge=1)


ManualOperation = Annotated[
    ManualReplaceRequest | ManualDeleteRequest, Field(discriminator="op")
]


class ManualOpRequest(RootModel[ManualOperation]):
    pass


class ContentUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    markdown: str
    base_version_id: int = Field(ge=1)


class RestoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    base_version_id: int | None = Field(default=None, ge=1)


class TextUtteranceCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    text: str


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str | None
    head_version_id: int | None
    folder_id: int | None
    created_at: datetime
    updated_at: datetime
    access: str = "owner"
    owner_username: str | None = None
    share_id: int | None = None


class VersionOut(BaseModel):
    id: int
    document_id: int
    seq: int
    parent_id: int | None
    utterance_id: int | None
    content: dict[str, Any]
    created_at: datetime


class EditOut(BaseModel):
    ord: int
    op: dict[str, Any]


class UtteranceOut(BaseModel):
    id: int
    document_id: int
    seq: int
    kind: str
    status: str
    text: str
    started_at: datetime | None
    ended_at: datetime | None
    understanding: str | None
    reasoning: str | None
    error_code: str | None
    error_detail: str | None
    version_id: int | None
    created_at: datetime
    edits: list[EditOut]


class DocumentDetailOut(DocumentOut):
    head_version: VersionOut | None
    versions: list[VersionOut]
    utterances: list[UtteranceOut]


class LeaseOut(BaseModel):
    document_id: int
    active: bool
    ttl_seconds: float
    lease_token: str


@dataclass(slots=True)
class DocumentAccessMeta:
    """Additive caller-visible access metadata for document responses.

    ``folder_id`` overrides the owner's private folder id with the share
    placement for accepted shared rows. ``folder_id_override`` makes the
    override explicit so a NULL share placement never falls back to (and
    never accidentally exposes) the owner's private ``folder_id``.
    """

    access: str = "owner"
    owner_username: str | None = None
    share_id: int | None = None
    folder_id: int | None = None
    folder_id_override: bool = False


def document_out(doc: Document, meta: DocumentAccessMeta | None = None) -> DocumentOut:
    out = DocumentOut.model_validate(doc)
    if meta is not None:
        out.access = meta.access
        out.owner_username = meta.owner_username
        out.share_id = meta.share_id
        if meta.folder_id_override:
            out.folder_id = meta.folder_id
    return out


def version_out(version: Version) -> VersionOut:
    return VersionOut(
        id=version.id,
        document_id=version.document_id,
        seq=version.seq,
        parent_id=version.parent_id,
        utterance_id=version.utterance_id,
        content=serialize_content(version.content),
        created_at=version.created_at,
    )


def _edit_out(edit: Edit) -> EditOut:
    op = edit.op if isinstance(edit.op, dict) else {}
    return EditOut(ord=edit.ord, op=op)


def is_unapplied_manual_conflict(utterance: Utterance) -> bool:
    """True only for a terminal manual CAS conflict marker."""
    return (
        utterance.kind == "manual"
        and utterance.status == "failed"
        and utterance.error_code == MANUAL_CONFLICT_ERROR_CODE
        and utterance.error_detail == MANUAL_CONFLICT_ERROR_DETAIL
        and utterance.version_id is None
    )


def _utterance_out(utterance: Utterance, edits: list[Edit]) -> UtteranceOut:
    return UtteranceOut(
        id=utterance.id,
        document_id=utterance.document_id,
        seq=utterance.seq,
        kind=utterance.kind,
        status=utterance.status,
        text=utterance.text,
        started_at=utterance.started_at,
        ended_at=utterance.ended_at,
        understanding=utterance.understanding,
        reasoning=utterance.reasoning,
        error_code=utterance.error_code,
        error_detail=utterance.error_detail,
        version_id=utterance.version_id,
        created_at=utterance.created_at,
        edits=[_edit_out(edit) for edit in edits],
    )


@dataclass(slots=True)
class DocumentDetailData:
    document: Document
    head_version: Version | None
    versions: list[Version]
    utterances: list[Utterance]
    edits_by_utterance: dict[int, list[Edit]]


async def list_documents(
    session: AsyncSession, owner_id: int | None = None
) -> list[Document]:
    stmt = select(Document)
    if owner_id is not None:
        stmt = stmt.where(Document.owner_id == owner_id)
    result = await session.execute(
        stmt.order_by(Document.created_at.desc(), Document.id.desc())
    )
    return list(result.scalars().all())


async def list_shared_documents(
    session: AsyncSession, recipient_id: int
) -> list[tuple[Document, DocumentShare, str]]:
    """Accepted shared documents for one recipient, newest-first.

    Pending and declined rows never appear; the owner username is resolved
    through an inner join so NULL-owned legacy rows stay invisible.
    """
    result = await session.execute(
        select(Document, DocumentShare, User.username)
        .join(DocumentShare, DocumentShare.document_id == Document.id)
        .join(User, User.id == Document.owner_id)
        .where(
            DocumentShare.recipient_user_id == recipient_id,
            DocumentShare.status == "accepted",
        )
        .order_by(Document.created_at.desc(), Document.id.desc())
    )
    return list(result.all())


async def ensure_document_exists(session: AsyncSession, doc_id: int) -> None:
    doc_id_value = await session.scalar(select(Document.id).where(Document.id == doc_id))
    if doc_id_value is None:
        raise DocumentNotFoundError(doc_id)


async def get_document(session: AsyncSession, doc_id: int) -> Document:
    doc = await session.get(Document, doc_id)
    if doc is None:
        raise DocumentNotFoundError(doc_id)
    return doc


async def lock_document_row(session: AsyncSession, doc_id: int) -> bool:
    """Lock the document row where the dialect supports FOR UPDATE."""
    result = await session.execute(
        select(Document.id).where(Document.id == doc_id).with_for_update()
    )
    return result.scalar_one_or_none() is not None


async def _get_head_version(session: AsyncSession, doc: Document) -> Version | None:
    if doc.head_version_id is None:
        return None
    version = await session.get(Version, doc.head_version_id)
    if version is None or version.document_id != doc.id:
        raise VersionNotFoundError(doc.head_version_id)
    return version


async def _insert_document(
    session: AsyncSession, title: str | None, owner_id: int | None = None
) -> Document:
    if session.get_bind().dialect.name != "sqlite":
        doc = Document(title=title, owner_id=owner_id)
        session.add(doc)
        await session.flush()
        return doc

    high_water = (
        select(func.max(Document.id).label("document_id"))
        .union_all(
            select(func.max(SemanticIndexState.document_id).label("document_id"))
        )
        .subquery()
    )
    next_id = (
        select(func.coalesce(func.max(high_water.c.document_id), 0) + 1)
        .select_from(high_water)
        .scalar_subquery()
    )
    now = utcnow()
    result = await session.execute(
        insert(Document)
        .values(
            id=next_id,
            title=title,
            owner_id=owner_id,
            next_seq=0,
            next_version_seq=0,
            created_at=now,
            updated_at=now,
        )
        .returning(Document)
    )
    return result.scalar_one()


async def create_document(
    session: AsyncSession, title: str | None, owner_id: int | None = None
) -> Document:
    if title is not None:
        validate_title(title)
    doc = await _insert_document(session, title, owner_id)
    version = Version(
        document_id=doc.id,
        seq=0,
        parent_id=None,
        utterance_id=None,
        content=serialize_blocks([]),
    )
    session.add(version)
    await session.flush()
    doc.head_version_id = version.id
    await session.commit()
    logger.info("document_created id=%s", doc.id)
    return doc


async def copy_document(
    session: AsyncSession,
    doc_id: int,
    owner_id: int | None = None,
    *,
    inherit_folder: bool = True,
) -> Document:
    """Create an independent copy of the source head content in one commit.

    Owner copies inherit the source folder by default. Recipient copies of
    shared documents pass ``inherit_folder=False`` so the copy is placed at
    the recipient private root and never references the owner's folder.
    """
    source = await get_document(session, doc_id)
    head = await _get_head_version(session, source)
    content = (
        copy.deepcopy(serialize_content(head.content))
        if head is not None
        else serialize_blocks([])
    )
    doc = await _insert_document(session, copy_title(source.title), owner_id)
    if inherit_folder:
        doc.folder_id = source.folder_id
    version = Version(
        document_id=doc.id,
        seq=0,
        parent_id=None,
        utterance_id=None,
        content=content,
    )
    session.add(version)
    await session.flush()
    doc.head_version_id = version.id
    dirtied = await mark_document_dirty(
        session, doc.id, create_if_enabled=True
    )
    await session.commit()
    if dirtied:
        semantic_notify.document_changed(doc.id)
    logger.info("document_copied id=%s source_id=%s", doc.id, doc_id)
    return doc


async def update_document_title(
    session: AsyncSession, doc_id: int, title: str | None
) -> Document:
    if title is not None:
        validate_title(title)
    doc = await get_document(session, doc_id)
    doc.title = title
    doc.updated_at = utcnow()
    dirtied = await mark_document_dirty(
        session, doc_id, create_if_enabled=False
    )
    await session.commit()
    if dirtied:
        semantic_notify.document_changed(doc_id)
    logger.info("document_title_updated id=%s", doc_id)
    return doc


async def update_document(
    session: AsyncSession,
    doc_id: int,
    *,
    title: str | None = None,
    folder_id: int | None = None,
    title_provided: bool = False,
    folder_provided: bool = False,
) -> Document:
    """Apply a tri-state document patch in one transaction.

    Folder moves never dirty semantic indexing; title changes keep the
    existing dirty-marking behavior.
    """
    doc = await get_document(session, doc_id)
    if not title_provided and not folder_provided:
        raise DocumentValidationError("empty_patch")
    if folder_provided and folder_id is not None:
        # Validate the move target before any mutation so a rejected patch
        # never partially applies the title. Foreign, missing, and NULL-owned
        # folders are all invalid targets.
        folder_owner_id = await session.scalar(
            select(Folder.owner_id).where(Folder.id == folder_id)
        )
        if folder_owner_id is None or folder_owner_id != doc.owner_id:
            raise DocumentValidationError("invalid_folder")
        # Private documents may not enter the shared subtree. Leaving it is
        # allowed for legacy rows that already violate the invariant.
        if await folders_service.folder_in_shared_subtree(session, folder_id):
            source_shared = await folders_service.folder_in_shared_subtree(
                session, doc.folder_id
            )
            if not source_shared:
                raise DocumentValidationError("shared_folder_boundary")
    dirtied = False
    if title_provided:
        if title is not None:
            validate_title(title)
        doc.title = title
        dirtied = await mark_document_dirty(
            session, doc_id, create_if_enabled=False
        )
    if folder_provided:
        doc.folder_id = folder_id
    doc.updated_at = utcnow()
    await session.commit()
    if dirtied:
        semantic_notify.document_changed(doc_id)
    logger.info("document_updated id=%s", doc_id)
    return doc


async def delete_document(session: AsyncSession, doc_id: int) -> None:
    await get_document(session, doc_id)
    await session.execute(
        update(Document)
        .where(Document.id == doc_id)
        .values(head_version_id=None)
        .execution_options(synchronize_session=False)
    )
    # Remove share placements explicitly so deletion never depends on FK
    # cascade enforcement and leaves no orphan access rows.
    await session.execute(
        delete(DocumentShare)
        .where(DocumentShare.document_id == doc_id)
        .execution_options(synchronize_session=False)
    )
    await session.execute(
        update(Utterance)
        .where(Utterance.document_id == doc_id)
        .values(version_id=None, source_utterance_id=None)
        .execution_options(synchronize_session=False)
    )
    await session.execute(
        update(Version)
        .where(Version.document_id == doc_id)
        .values(utterance_id=None, origin_utterance_id=None)
        .execution_options(synchronize_session=False)
    )
    await session.execute(
        delete(Edit)
        .where(
            Edit.version_id.in_(
                select(Version.id).where(Version.document_id == doc_id)
            )
        )
        .execution_options(synchronize_session=False)
    )
    await session.execute(
        delete(Edit)
        .where(
            Edit.utterance_id.in_(
                select(Utterance.id).where(Utterance.document_id == doc_id)
            )
        )
        .execution_options(synchronize_session=False)
    )
    await session.execute(
        delete(Version)
        .where(Version.document_id == doc_id)
        .execution_options(synchronize_session=False)
    )
    await session.execute(
        delete(Utterance)
        .where(Utterance.document_id == doc_id)
        .execution_options(synchronize_session=False)
    )
    await session.execute(
        delete(Document)
        .where(Document.id == doc_id)
        .execution_options(synchronize_session=False)
    )
    dirtied = await mark_document_dirty(
        session, doc_id, create_if_enabled=False, force=True
    )
    await session.commit()
    if dirtied:
        semantic_notify.document_changed(doc_id)
    clear_edit_leases(doc_id)
    logger.info("document_deleted id=%s", doc_id)


async def allocate_utterance_seq(session: AsyncSession, doc_id: int) -> int:
    result = await session.execute(
        update(Document)
        .where(Document.id == doc_id)
        .values(next_seq=Document.next_seq + 1)
        .returning(Document.next_seq)
        .execution_options(synchronize_session=False)
    )
    seq = result.scalar_one_or_none()
    if seq is None:
        raise DocumentNotFoundError(doc_id)
    return int(seq)


async def allocate_version_seq(session: AsyncSession, doc_id: int) -> int:
    result = await session.execute(
        update(Document)
        .where(Document.id == doc_id)
        .values(next_version_seq=Document.next_version_seq + 1)
        .returning(Document.next_version_seq)
        .execution_options(synchronize_session=False)
    )
    seq = result.scalar_one_or_none()
    if seq is None:
        raise DocumentNotFoundError(doc_id)
    return int(seq)


async def _create_utterance(
    session: AsyncSession,
    doc_id: int,
    *,
    kind: str,
    text: str,
    status: str = "pending",
    version_id: int | None = None,
) -> Utterance:
    seq = await allocate_utterance_seq(session, doc_id)
    now = utcnow()
    utterance = Utterance(
        document_id=doc_id,
        seq=seq,
        kind=kind,
        status=status,
        text=text,
        started_at=now,
        ended_at=now if status == "applied" else None,
        version_id=version_id,
    )
    session.add(utterance)
    await session.flush()
    return utterance


async def _create_manual_trigger(
    session: AsyncSession,
    doc_id: int,
    source_utterance: Utterance,
) -> Utterance:
    trigger = await _create_utterance(
        session,
        doc_id,
        kind="manual_trigger",
        status="pending",
        text=MANUAL_TRIGGER_TEXT,
    )
    trigger.source_utterance_id = source_utterance.id
    await session.flush()
    return trigger


async def record_manual_conflict(session: AsyncSession, doc_id: int) -> Utterance:
    """Commit one fixed-shape terminal conflict marker independently."""
    await session.rollback()
    try:
        seq = await allocate_utterance_seq(session, doc_id)
        now = utcnow()
        utterance = Utterance(
            document_id=doc_id,
            seq=seq,
            kind="manual",
            status="failed",
            text=MANUAL_CONFLICT_TEXT,
            started_at=now,
            ended_at=now,
            error_code=MANUAL_CONFLICT_ERROR_CODE,
            error_detail=MANUAL_CONFLICT_ERROR_DETAIL,
            version_id=None,
        )
        session.add(utterance)
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    logger.info(
        "manual_conflict_recorded doc_id=%s utterance_id=%s",
        doc_id,
        utterance.id,
    )
    return utterance


def _parse_import(filename: str, content: str) -> list[Block]:
    try:
        normalized = validate_document_text(content)
        if filename.lower().endswith(".txt"):
            return parse_text(normalized)
        return parse_markdown(normalized)
    except ValueError as exc:
        if isinstance(exc, DocumentValidationError):
            raise
        raise _text_validation_error(exc) from exc


async def import_document(
    session: AsyncSession,
    *,
    filename: str,
    content: str,
    title: str | None = None,
    owner_id: int | None = None,
) -> Document:
    validate_filename(filename)
    effective_title = title if title is not None else title_from_filename(filename)
    if effective_title is not None:
        validate_title(effective_title)
    blocks = _parse_import(filename, content)

    doc = await _insert_document(session, effective_title, owner_id)

    utterance = await _create_utterance(
        session,
        doc.id,
        kind="import",
        status="pending",
        text=f"Импорт: {filename}",
    )
    version = Version(
        document_id=doc.id,
        seq=0,
        parent_id=None,
        utterance_id=utterance.id,
        content=serialize_blocks(blocks),
    )
    session.add(version)
    await session.flush()

    utterance.status = "applied"
    utterance.version_id = version.id
    utterance.ended_at = utterance.started_at
    doc.head_version_id = version.id
    dirtied = await mark_document_dirty(
        session, doc.id, create_if_enabled=True
    )
    await session.commit()
    if dirtied:
        semantic_notify.document_changed(doc.id)
    logger.info(
        "document_imported id=%s chars=%s blocks=%s",
        doc.id,
        len(content),
        len(blocks),
    )
    return doc


def _op_name(op: Operation | Mapping[str, Any]) -> str:
    if isinstance(op, Mapping):
        return str(op.get("op", ""))
    return str(op.op)


def _op_dict(op: Operation | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(op, Mapping):
        return dict(op)
    return op.model_dump(exclude_none=True)


def summarize_manual_ops(ops: Sequence[Operation | Mapping[str, Any]]) -> str:
    changed = 0
    added = 0
    deleted = 0
    for op in ops:
        name = _op_name(op)
        if name in {"replace", "merge", "split", "move"}:
            changed += 1
        elif name in {"append", "insert_before"}:
            added += 1
        elif name == "delete":
            deleted += 1
    return (
        "Ручное редактирование: "
        f"изменено {changed}, добавлено {added}, удалено {deleted}"
    )


async def commit_version(
    session: AsyncSession,
    doc_id: int,
    expected_head: int | None,
    content: Mapping[str, Any] | BlockDocument,
    utterance_id: int,
    ops: Sequence[Operation | Mapping[str, Any]],
) -> Version:
    """Atomically insert a version, edits, utterance update, and CAS head move."""
    serialized_content = serialize_content(content)

    result = await session.execute(
        select(Document)
        .where(Document.id == doc_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    doc = result.scalar_one_or_none()
    if doc is None:
        raise DocumentNotFoundError(doc_id)

    current_head_id = doc.head_version_id
    parent: Version | None = None
    if current_head_id is not None:
        parent = await session.get(Version, current_head_id)
        if parent is None or parent.document_id != doc_id:
            raise VersionNotFoundError(current_head_id)

    utterance = await session.get(Utterance, utterance_id)
    if utterance is None or utterance.document_id != doc_id:
        raise UtteranceNotFoundError(utterance_id)

    version_seq = await allocate_version_seq(session, doc_id)
    version = Version(
        document_id=doc_id,
        seq=version_seq,
        parent_id=parent.id if parent is not None else None,
        utterance_id=utterance_id,
        content=serialized_content,
    )
    try:
        session.add(version)
        await session.flush()

        for ord_index, operation in enumerate(ops):
            session.add(
                Edit(
                    version_id=version.id,
                    utterance_id=utterance_id,
                    ord=ord_index,
                    op=_op_dict(operation),
                )
            )

        utterance.status = "applied"
        utterance.version_id = version.id
        utterance.ended_at = utcnow()
        await session.flush()
    except IntegrityError:
        await session.rollback()
        current_head = await session.scalar(
            select(Document.head_version_id).where(Document.id == doc_id)
        )
        await session.rollback()
        if current_head != expected_head:
            raise HeadMovedError from None
        raise

    cas = cast(
        CursorResult[Any],
        await session.execute(
            update(Document)
            .where(
                Document.id == doc_id,
                Document.head_version_id.is_not_distinct_from(expected_head),
            )
            .values(head_version_id=version.id, updated_at=utcnow())
            .execution_options(synchronize_session=False)
        ),
    )
    if cas.rowcount != 1:
        await session.rollback()
        logger.info("version_commit_conflict doc_id=%s", doc_id)
        raise HeadMovedError

    dirtied = await mark_document_dirty(
        session, doc_id, create_if_enabled=True
    )
    await session.commit()
    if dirtied:
        semantic_notify.document_changed(doc_id)
    logger.info(
        "version_committed doc_id=%s version_id=%s seq=%s ops=%s",
        doc_id,
        version.id,
        version.seq,
        len(ops),
    )
    return version


async def apply_manual_op(
    session: AsyncSession,
    doc_id: int,
    payload: ManualOpRequest,
    *,
    enqueue_trigger: bool = False,
    actor_user_id: int | None = None,
    cost_limiter: CostLimiter | None = None,
) -> Version:
    request = payload.root
    doc = await get_document(session, doc_id)
    head = await _get_head_version(session, doc)
    if head is None or doc.head_version_id != request.base_version_id:
        raise HeadMovedError

    old_blocks = parse_blocks(head.content)
    if isinstance(request, ManualReplaceRequest):
        operation: Operation = ReplaceOp(id=request.id, md=request.md)
    else:
        operation = DeleteOp(id=request.id)
    new_blocks = apply_ops(old_blocks, [operation])

    trigger_needed = enqueue_trigger and export_markdown(old_blocks) != export_markdown(new_blocks)
    if trigger_needed:
        effective_user_id = actor_user_id if actor_user_id is not None else (doc.owner_id or 0)
        active_limiter = cost_limiter if cost_limiter is not None else _default_cost_limiter
        active_limiter.admit_llm(effective_user_id, units=1)

    summary = summarize_manual_ops([operation])
    utterance = await _create_utterance(
        session,
        doc_id,
        kind="manual",
        status="pending",
        text=summary,
    )
    if trigger_needed:
        await _create_manual_trigger(session, doc_id, utterance)
    return await commit_version(
        session,
        doc_id,
        request.base_version_id,
        serialize_blocks(new_blocks),
        utterance.id,
        [operation],
    )


async def update_document_content(
    session: AsyncSession,
    doc_id: int,
    markdown: str,
    base_version_id: int,
    *,
    enqueue_trigger: bool = False,
    actor_user_id: int | None = None,
    cost_limiter: CostLimiter | None = None,
) -> Version:
    doc = await get_document(session, doc_id)
    head = await _get_head_version(session, doc)
    if head is None or doc.head_version_id != base_version_id:
        raise HeadMovedError

    old_blocks = parse_blocks(head.content)
    try:
        new_blocks, derived_ops = reconcile(old_blocks, markdown)
    except ValueError as exc:
        if isinstance(exc, DocumentValidationError):
            raise
        raise _text_validation_error(exc) from exc

    trigger_needed = enqueue_trigger and export_markdown(old_blocks) != export_markdown(new_blocks)
    if trigger_needed:
        effective_user_id = actor_user_id if actor_user_id is not None else (doc.owner_id or 0)
        active_limiter = cost_limiter if cost_limiter is not None else _default_cost_limiter
        active_limiter.admit_llm(effective_user_id, units=1)

    summary = summarize_manual_ops(derived_ops)
    utterance = await _create_utterance(
        session,
        doc_id,
        kind="manual",
        status="pending",
        text=summary,
    )
    if trigger_needed:
        await _create_manual_trigger(session, doc_id, utterance)
    return await commit_version(
        session,
        doc_id,
        base_version_id,
        serialize_blocks(new_blocks),
        utterance.id,
        derived_ops,
    )


async def get_document_version(
    session: AsyncSession, doc_id: int, version_id: int
) -> Version:
    result = await session.execute(
        select(Version).where(
            Version.id == version_id,
            Version.document_id == doc_id,
        )
    )
    version = result.scalar_one_or_none()
    if version is None:
        raise VersionNotFoundError(version_id)
    return version


async def restore_document_version(
    session: AsyncSession,
    doc_id: int,
    version_id: int,
    base_version_id: int | None,
    *,
    actor_user_id: int | None = None,
    cost_limiter: CostLimiter | None = None,
) -> Version:
    doc = await get_document(session, doc_id)
    selected = await get_document_version(session, doc_id, version_id)
    expected_head = base_version_id if base_version_id is not None else doc.head_version_id
    if base_version_id is not None and doc.head_version_id != base_version_id:
        raise HeadMovedError

    effective_user_id = actor_user_id if actor_user_id is not None else (doc.owner_id or 0)
    active_limiter = cost_limiter if cost_limiter is not None else _default_cost_limiter
    active_limiter.admit_llm(effective_user_id, units=1)

    content = version_out(selected).content
    utterance = await _create_utterance(
        session,
        doc_id,
        kind="restore",
        status="pending",
        text=f"Восстановление версии {selected.seq}",
    )
    return await commit_version(
        session,
        doc_id,
        expected_head,
        content,
        utterance.id,
        [],
    )


async def delete_last_utterance(
    session: AsyncSession, doc_id: int, utterance_id: int
) -> None:
    """Delete the newest terminal utterance and roll back the head it produced."""
    doc_result = await session.execute(
        select(Document)
        .where(Document.id == doc_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    doc = doc_result.scalar_one_or_none()
    if doc is None:
        raise DocumentNotFoundError(doc_id)

    utterance_result = await session.execute(
        select(Utterance)
        .where(
            Utterance.id == utterance_id,
            Utterance.document_id == doc_id,
        )
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    utterance = utterance_result.scalar_one_or_none()
    if utterance is None:
        raise UtteranceNotFoundError(utterance_id)

    max_seq = await session.scalar(
        select(func.max(Utterance.seq)).where(Utterance.document_id == doc_id)
    )
    if max_seq is None or utterance.seq != int(max_seq):
        raise UtteranceDeletionError("utterance_not_last")

    busy_id = await session.scalar(
        select(Utterance.id)
        .where(
            Utterance.document_id == doc_id,
            Utterance.status.in_(("collecting", "pending", "processing")),
        )
        .limit(1)
    )
    if busy_id is not None:
        raise UtteranceDeletionError("document_busy")
    if utterance.kind == "reprocess":
        raise UtteranceDeletionError("utterance_not_deletable")

    produced = await session.scalar(
        select(Version)
        .where(
            Version.document_id == doc_id,
            Version.utterance_id == utterance.id,
        )
        .with_for_update()
    )
    if utterance.status == "applied" and produced is None:
        raise UtteranceDeletionError("utterance_not_deletable")

    now = utcnow()
    if produced is not None:
        if doc.head_version_id != produced.id:
            raise UtteranceDeletionError("utterance_not_deletable")
        child_id = await session.scalar(
            select(Version.id).where(Version.parent_id == produced.id).limit(1)
        )
        if child_id is not None:
            raise UtteranceDeletionError("utterance_not_deletable")

        parent_id = produced.parent_id
        if parent_id is not None:
            parent = await session.get(Version, parent_id)
            if parent is None or parent.document_id != doc_id:
                raise VersionNotFoundError(parent_id)
        elif produced.seq != 0:
            raise UtteranceDeletionError("utterance_not_deletable")

        await session.execute(
            update(Utterance)
            .where(Utterance.version_id == produced.id)
            .values(version_id=None)
            .execution_options(synchronize_session=False)
        )
        await session.execute(
            update(Version)
            .where(Version.id == produced.id)
            .values(utterance_id=None)
            .execution_options(synchronize_session=False)
        )
        await session.execute(
            delete(Edit)
            .where(Edit.version_id == produced.id)
            .execution_options(synchronize_session=False)
        )

        if parent_id is None:
            await session.execute(
                update(Version)
                .where(Version.id == produced.id)
                .values(content=serialize_blocks([]), parent_id=None)
                .execution_options(synchronize_session=False)
            )
            next_head_id = produced.id
        else:
            next_head_id = parent_id

        await session.execute(
            update(Document)
            .where(Document.id == doc_id)
            .values(head_version_id=next_head_id, updated_at=now)
            .execution_options(synchronize_session=False)
        )
        if parent_id is not None:
            await session.execute(
                delete(Version)
                .where(Version.id == produced.id)
                .execution_options(synchronize_session=False)
            )
    else:
        await session.execute(
            update(Document)
            .where(Document.id == doc_id)
            .values(updated_at=now)
            .execution_options(synchronize_session=False)
        )

    await session.execute(
        update(Version)
        .where(Version.origin_utterance_id == utterance.id)
        .values(origin_utterance_id=None)
        .execution_options(synchronize_session=False)
    )
    await session.execute(
        update(Utterance)
        .where(Utterance.source_utterance_id == utterance.id)
        .values(source_utterance_id=None)
        .execution_options(synchronize_session=False)
    )
    await session.execute(
        delete(Edit)
        .where(Edit.utterance_id == utterance.id)
        .execution_options(synchronize_session=False)
    )
    await session.execute(
        delete(Utterance)
        .where(Utterance.id == utterance.id)
        .execution_options(synchronize_session=False)
    )
    dirtied = False
    if produced is not None:
        dirtied = await mark_document_dirty(
            session, doc_id, create_if_enabled=True
        )
    await session.commit()
    if dirtied:
        semantic_notify.document_changed(doc_id)
    logger.info(
        "utterance_deleted doc_id=%s utterance_id=%s version_id=%s",
        doc_id,
        utterance_id,
        produced.id if produced is not None else None,
    )


async def export_document_markdown(
    session: AsyncSession, doc_id: int, version_id: int | None = None
) -> str:
    doc = await get_document(session, doc_id)
    if version_id is None:
        version = await _get_head_version(session, doc)
        if version is None:
            raise VersionNotFoundError(doc.head_version_id or 0)
    else:
        version = await get_document_version(session, doc_id, version_id)
    blocks = parse_blocks(version.content)
    return export_markdown(blocks)


async def load_document_detail(session: AsyncSession, doc_id: int) -> DocumentDetailData:
    doc = await get_document(session, doc_id)
    version_result = await session.execute(
        select(Version).where(Version.document_id == doc_id).order_by(Version.seq.asc())
    )
    versions = list(version_result.scalars().all())
    utterance_result = await session.execute(
        select(Utterance)
        .where(Utterance.document_id == doc_id)
        .order_by(Utterance.seq.asc())
    )
    utterances = list(utterance_result.scalars().all())
    edit_result = await session.execute(
        select(Edit)
        .join(Version, Edit.version_id == Version.id)
        .where(Version.document_id == doc_id)
        .order_by(Edit.utterance_id.asc(), Edit.ord.asc())
    )
    edits_by_utterance: dict[int, list[Edit]] = {}
    for edit in edit_result.scalars().all():
        edits_by_utterance.setdefault(edit.utterance_id, []).append(edit)

    head_version = next(
        (version for version in versions if version.id == doc.head_version_id), None
    )
    return DocumentDetailData(
        document=doc,
        head_version=head_version,
        versions=versions,
        utterances=utterances,
        edits_by_utterance=edits_by_utterance,
    )


def document_detail_out(
    data: DocumentDetailData, meta: DocumentAccessMeta | None = None
) -> DocumentDetailOut:
    doc = data.document
    folder_id = (
        meta.folder_id
        if meta is not None and meta.folder_id_override
        else doc.folder_id
    )
    return DocumentDetailOut(
        id=doc.id,
        title=doc.title,
        head_version_id=doc.head_version_id,
        folder_id=folder_id,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
        access=meta.access if meta is not None else "owner",
        owner_username=meta.owner_username if meta is not None else None,
        share_id=meta.share_id if meta is not None else None,
        head_version=version_out(data.head_version) if data.head_version else None,
        versions=[version_out(version) for version in data.versions],
        utterances=[
            _utterance_out(
                utterance,
                [
                    edit
                    for edit in data.edits_by_utterance.get(utterance.id, [])
                    if utterance.version_id is not None
                    and edit.version_id == utterance.version_id
                ],
            )
            for utterance in data.utterances
        ],
    )


async def get_document_detail_response(
    session: AsyncSession, doc_id: int, meta: DocumentAccessMeta | None = None
) -> DocumentDetailOut:
    return document_detail_out(await load_document_detail(session, doc_id), meta)


def _valid_edit_lease_token(token: str) -> bool:
    return (
        isinstance(token, str)
        and bool(token)
        and len(token) <= MAX_EDIT_LEASE_TOKEN_LENGTH
    )


class EditLease:
    """In-memory per-document token leases with an injectable monotonic clock."""

    def __init__(
        self,
        ttl_seconds: float = EDIT_LEASE_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.clock = clock
        self._leases: dict[int, dict[str, float]] = {}

    def _purge_expired(self, doc_id: int, now: float) -> dict[str, float] | None:
        leases = self._leases.get(doc_id)
        if leases is None:
            return None
        expired = [
            token for token, expires_at in leases.items() if now >= expires_at
        ]
        for token in expired:
            leases.pop(token, None)
        if not leases:
            self._leases.pop(doc_id, None)
            return None
        return leases

    def acquire(self, doc_id: int) -> tuple[str, float]:
        now = self.clock()
        leases = self._purge_expired(doc_id, now)
        if leases is None:
            leases = {}
            self._leases[doc_id] = leases
        if len(leases) >= MAX_ACTIVE_EDIT_LEASES_PER_DOCUMENT:
            raise EditLeaseError("too_many_edit_leases")
        token = secrets.token_urlsafe(32)
        while token in leases:
            token = secrets.token_urlsafe(32)
        leases[token] = now + self.ttl_seconds
        return token, self.ttl_seconds

    def heartbeat(self, doc_id: int, token: str) -> tuple[str, float]:
        if not _valid_edit_lease_token(token):
            raise EditLeaseError("edit_lease_not_active")
        now = self.clock()
        leases = self._purge_expired(doc_id, now)
        if leases is None or token not in leases:
            raise EditLeaseError("edit_lease_not_active")
        leases[token] = now + self.ttl_seconds
        return token, self.ttl_seconds

    def is_active(self, doc_id: int) -> bool:
        return self._purge_expired(doc_id, self.clock()) is not None

    def remaining_seconds(self, doc_id: int, token: str | None = None) -> float:
        now = self.clock()
        leases = self._purge_expired(doc_id, now)
        if leases is None:
            return 0.0
        if token is not None:
            if not _valid_edit_lease_token(token) or token not in leases:
                return 0.0
            return max(0.0, leases[token] - now)
        return max(0.0, max(leases.values()) - now)

    def release(self, doc_id: int, token: str) -> bool:
        if not _valid_edit_lease_token(token):
            return False
        leases = self._purge_expired(doc_id, self.clock())
        if leases is None or leases.pop(token, None) is None:
            return False
        if not leases:
            self._leases.pop(doc_id, None)
        return True

    def clear_document(self, doc_id: int) -> None:
        self._leases.pop(doc_id, None)

    def clear(self) -> None:
        self._leases.clear()


edit_leases = EditLease()


def acquire_edit_lease(doc_id: int) -> tuple[str, float]:
    return edit_leases.acquire(doc_id)


def heartbeat_edit_lease(doc_id: int, token: str) -> tuple[str, float]:
    return edit_leases.heartbeat(doc_id, token)


def release_edit_lease(doc_id: int, token: str) -> bool:
    return edit_leases.release(doc_id, token)


def clear_edit_leases(doc_id: int) -> None:
    edit_leases.clear_document(doc_id)


def is_edit_lease_active(doc_id: int) -> bool:
    return edit_leases.is_active(doc_id)


__all__ = [
    "EDIT_LEASE_TOKEN_HEADER",
    "EDIT_LEASE_TTL_SECONDS",
    "MANUAL_CONFLICT_ERROR_CODE",
    "MANUAL_CONFLICT_ERROR_DETAIL",
    "MANUAL_CONFLICT_TEXT",
    "MANUAL_TRIGGER_TEXT",
    "MAX_ACTIVE_EDIT_LEASES_PER_DOCUMENT",
    "MAX_EDIT_LEASE_TOKEN_LENGTH",
    "ContentUpdateRequest",
    "DocumentAccessMeta",
    "DocumentCreateRequest",
    "DocumentDetailData",
    "DocumentDetailOut",
    "DocumentImportRequest",
    "DocumentNotFoundError",
    "DocumentOut",
    "DocumentPatchRequest",
    "DocumentValidationError",
    "EditLease",
    "EditLeaseError",
    "EditOut",
    "HeadMovedError",
    "LeaseOut",
    "ManualDeleteRequest",
    "ManualOpRequest",
    "ManualReplaceRequest",
    "RestoreRequest",
    "UtteranceDeletionError",
    "UtteranceNotFoundError",
    "UtteranceOut",
    "VersionNotFoundError",
    "VersionOut",
    "acquire_edit_lease",
    "allocate_utterance_seq",
    "apply_manual_op",
    "clear_edit_leases",
    "commit_version",
    "copy_document",
    "copy_title",
    "create_document",
    "delete_document",
    "delete_last_utterance",
    "document_detail_out",
    "document_out",
    "edit_leases",
    "ensure_document_exists",
    "export_document_markdown",
    "get_document",
    "get_document_detail_response",
    "get_document_version",
    "heartbeat_edit_lease",
    "import_document",
    "is_edit_lease_active",
    "is_unapplied_manual_conflict",
    "list_documents",
    "list_shared_documents",
    "load_document_detail",
    "parse_blocks",
    "record_manual_conflict",
    "release_edit_lease",
    "restore_document_version",
    "serialize_blocks",
    "serialize_content",
    "summarize_manual_ops",
    "update_document",
    "update_document_content",
    "update_document_title",
    "version_out",
]
