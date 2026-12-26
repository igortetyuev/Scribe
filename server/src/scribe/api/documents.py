"""Document REST endpoints."""

from __future__ import annotations

import logging
from typing import Annotated, NoReturn

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy.ext.asyncio import AsyncSession

from scribe.api.auth import require_auth, require_document_owner
from scribe.db import get_session
from scribe.doc.ops import OpError
from scribe.models import User
from scribe.services import documents as documents_service
from scribe.services import scribing
from scribe.services import worker as worker_service
from scribe.services.documents import (
    ContentUpdateRequest,
    DocumentCreateRequest,
    DocumentDetailOut,
    DocumentImportRequest,
    DocumentNotFoundError,
    DocumentOut,
    DocumentPatchRequest,
    DocumentValidationError,
    HeadMovedError,
    LeaseOut,
    ManualOpRequest,
    RestoreRequest,
    TextUtteranceCreateRequest,
    UtteranceDeletionError,
    UtteranceNotFoundError,
    VersionNotFoundError,
    VersionOut,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/documents", tags=["documents"])
SessionDep = Annotated[AsyncSession, Depends(get_session)]
CurrentUser = Annotated[User, Depends(require_auth)]


def _raise_http(exc: Exception) -> NoReturn:
    if isinstance(exc, DocumentNotFoundError):
        raise HTTPException(
            status_code=404, detail={"code": "document_not_found"}
        ) from exc
    if isinstance(exc, VersionNotFoundError):
        raise HTTPException(
            status_code=404, detail={"code": "version_not_found"}
        ) from exc
    if isinstance(exc, UtteranceNotFoundError):
        raise HTTPException(
            status_code=404, detail={"code": "utterance_not_found"}
        ) from exc
    if isinstance(exc, HeadMovedError):
        raise HTTPException(status_code=409, detail={"code": "head_moved"}) from exc
    if isinstance(exc, UtteranceDeletionError):
        raise HTTPException(status_code=409, detail={"code": exc.code}) from exc
    if isinstance(exc, worker_service.UtteranceStateError):
        logger.info("utterance_state_error code=%s", exc.code)
        raise HTTPException(status_code=409, detail={"code": exc.code}) from exc
    if isinstance(exc, DocumentValidationError):
        logger.info("document_validation_error code=%s", exc.code)
        raise HTTPException(status_code=422, detail={"code": exc.code}) from exc
    if isinstance(exc, OpError):
        logger.info("manual_op_rejected code=%s index=%s", exc.code, exc.index)
        raise HTTPException(
            status_code=422,
            detail={"code": "invalid_operation", "op_code": exc.code},
        ) from exc
    raise exc


@router.get("", response_model=list[DocumentOut])
async def read_documents(
    session: SessionDep, user: CurrentUser
) -> list[DocumentOut]:
    docs = await documents_service.list_documents(session, owner_id=user.id)
    return [documents_service.document_out(doc) for doc in docs]


@router.post("", response_model=DocumentDetailOut)
async def create_document(
    session: SessionDep,
    user: CurrentUser,
    payload: DocumentCreateRequest | None = None,
) -> DocumentDetailOut:
    try:
        title = payload.title if payload is not None else None
        doc = await documents_service.create_document(
            session, title, owner_id=user.id
        )
        return await documents_service.get_document_detail_response(session, doc.id)
    except Exception as exc:
        _raise_http(exc)


@router.post("/import", response_model=DocumentDetailOut)
async def import_document(
    payload: DocumentImportRequest,
    session: SessionDep,
    user: CurrentUser,
) -> DocumentDetailOut:
    try:
        doc = await documents_service.import_document(
            session,
            filename=payload.filename,
            content=payload.content,
            title=payload.title,
            owner_id=user.id,
        )
        return await documents_service.get_document_detail_response(session, doc.id)
    except Exception as exc:
        _raise_http(exc)


@router.get("/{doc_id}", response_model=DocumentDetailOut)
async def read_document(
    doc_id: int, session: SessionDep, user: CurrentUser
) -> DocumentDetailOut:
    await require_document_owner(session, doc_id, user)
    try:
        return await documents_service.get_document_detail_response(session, doc_id)
    except Exception as exc:
        _raise_http(exc)


@router.patch("/{doc_id}", response_model=DocumentOut)
async def patch_document(
    doc_id: int,
    payload: DocumentPatchRequest,
    session: SessionDep,
    user: CurrentUser,
) -> DocumentOut:
    await require_document_owner(session, doc_id, user)
    try:
        fields = payload.model_fields_set
        doc = await documents_service.update_document(
            session,
            doc_id,
            title=payload.title,
            folder_id=payload.folder_id,
            title_provided="title" in fields,
            folder_provided="folder_id" in fields,
        )
        return documents_service.document_out(doc)
    except Exception as exc:
        _raise_http(exc)


@router.delete("/{doc_id}", status_code=204)
async def delete_document(
    doc_id: int, session: SessionDep, user: CurrentUser
) -> Response:
    await require_document_owner(session, doc_id, user)
    try:
        await documents_service.delete_document(session, doc_id)
    except Exception as exc:
        _raise_http(exc)
    await scribing.close_document(doc_id)
    return Response(status_code=204)


@router.get("/{doc_id}/versions/{version_id}", response_model=VersionOut)
async def read_version(
    doc_id: int,
    version_id: int,
    session: SessionDep,
    user: CurrentUser,
) -> VersionOut:
    await require_document_owner(session, doc_id, user)
    try:
        version = await documents_service.get_document_version(session, doc_id, version_id)
        return documents_service.version_out(version)
    except Exception as exc:
        _raise_http(exc)


@router.get("/{doc_id}/export")
async def export_document(
    doc_id: int,
    session: SessionDep,
    user: CurrentUser,
    version_id: int | None = Query(default=None, ge=1),
) -> Response:
    await require_document_owner(session, doc_id, user)
    try:
        markdown = await documents_service.export_document_markdown(
            session, doc_id, version_id
        )
    except Exception as exc:
        _raise_http(exc)
    return Response(content=markdown, media_type="text/markdown; charset=utf-8")


@router.post("/{doc_id}/manual-op", response_model=DocumentDetailOut)
async def manual_op(
    doc_id: int,
    payload: ManualOpRequest,
    session: SessionDep,
    user: CurrentUser,
) -> DocumentDetailOut:
    await require_document_owner(session, doc_id, user)
    trigger_enqueued = False
    try:
        await documents_service.apply_manual_op(
            session,
            doc_id,
            payload,
            enqueue_trigger=True,
        )
        trigger_enqueued = True
        detail = await documents_service.get_document_detail_response(session, doc_id)
    except Exception as exc:
        _raise_http(exc)
    finally:
        if trigger_enqueued:
            worker_service.wake_document(doc_id)
    return detail


@router.put("/{doc_id}/content", response_model=DocumentDetailOut)
async def put_content(
    doc_id: int,
    payload: ContentUpdateRequest,
    session: SessionDep,
    user: CurrentUser,
) -> DocumentDetailOut:
    await require_document_owner(session, doc_id, user)
    trigger_enqueued = False
    try:
        await documents_service.update_document_content(
            session,
            doc_id,
            payload.markdown,
            payload.base_version_id,
            enqueue_trigger=True,
        )
        trigger_enqueued = True
        detail = await documents_service.get_document_detail_response(session, doc_id)
    except Exception as exc:
        _raise_http(exc)
    finally:
        if trigger_enqueued:
            worker_service.wake_document(doc_id)
    return detail


@router.post("/{doc_id}/restore/{version_id}", response_model=DocumentDetailOut)
async def restore_document(
    doc_id: int,
    version_id: int,
    session: SessionDep,
    user: CurrentUser,
    payload: RestoreRequest | None = None,
) -> DocumentDetailOut:
    await require_document_owner(session, doc_id, user)
    try:
        base_version_id = payload.base_version_id if payload is not None else None
        await documents_service.restore_document_version(
            session, doc_id, version_id, base_version_id
        )
        return await documents_service.get_document_detail_response(session, doc_id)
    except Exception as exc:
        _raise_http(exc)


@router.post("/{doc_id}/copy", response_model=DocumentOut)
async def copy_document(
    doc_id: int, session: SessionDep, user: CurrentUser
) -> DocumentOut:
    await require_document_owner(session, doc_id, user)
    try:
        doc = await documents_service.copy_document(
            session, doc_id, owner_id=user.id
        )
        return documents_service.document_out(doc)
    except Exception as exc:
        _raise_http(exc)


@router.post("/{doc_id}/edit-lease", response_model=LeaseOut)
async def create_edit_lease(
    doc_id: int, session: SessionDep, user: CurrentUser
) -> LeaseOut:
    await require_document_owner(session, doc_id, user)
    ttl = documents_service.acquire_edit_lease(doc_id)
    return LeaseOut(document_id=doc_id, active=True, ttl_seconds=ttl)


@router.delete("/{doc_id}/edit-lease", status_code=204)
async def delete_edit_lease(
    doc_id: int, session: SessionDep, user: CurrentUser
) -> Response:
    await require_document_owner(session, doc_id, user)
    documents_service.release_edit_lease(doc_id)
    return Response(status_code=204)


@router.post("/{doc_id}/proofread", response_model=DocumentDetailOut)
async def proofread_document(
    doc_id: int,
    session: SessionDep,
    user: CurrentUser,
) -> DocumentDetailOut:
    await require_document_owner(session, doc_id, user)
    enqueued = False
    try:
        await worker_service.enqueue_proofread(session, doc_id, wake=False)
        enqueued = True
        detail = await documents_service.get_document_detail_response(session, doc_id)
    except Exception as exc:
        _raise_http(exc)
    finally:
        if enqueued:
            worker_service.wake_document(doc_id)
    return detail


@router.post("/{doc_id}/reprocess", response_model=DocumentDetailOut)
async def reprocess_document(
    doc_id: int,
    session: SessionDep,
    user: CurrentUser,
) -> DocumentDetailOut:
    await require_document_owner(session, doc_id, user)
    enqueued = False
    try:
        await worker_service.enqueue_reprocess(session, doc_id, wake=False)
        enqueued = True
        detail = await documents_service.get_document_detail_response(session, doc_id)
    except Exception as exc:
        _raise_http(exc)
    finally:
        if enqueued:
            worker_service.wake_document(doc_id)
    return detail


@router.post("/{doc_id}/utterances", response_model=DocumentDetailOut)
async def create_text_utterance(
    doc_id: int,
    payload: TextUtteranceCreateRequest,
    session: SessionDep,
    user: CurrentUser,
) -> DocumentDetailOut:
    await require_document_owner(session, doc_id, user)
    enqueued = False
    try:
        await worker_service.enqueue_text_utterance(
            session,
            doc_id,
            payload.text,
            wake=False,
        )
        enqueued = True
        detail = await documents_service.get_document_detail_response(session, doc_id)
    except Exception as exc:
        _raise_http(exc)
    finally:
        if enqueued:
            worker_service.wake_document(doc_id)
    return detail


@router.delete(
    "/{doc_id}/utterances/{utterance_id}",
    response_model=DocumentDetailOut,
)
async def delete_utterance(
    doc_id: int,
    utterance_id: int,
    session: SessionDep,
    user: CurrentUser,
) -> DocumentDetailOut:
    await require_document_owner(session, doc_id, user)
    try:
        await documents_service.delete_last_utterance(session, doc_id, utterance_id)
        return await documents_service.get_document_detail_response(session, doc_id)
    except Exception as exc:
        _raise_http(exc)


@router.post(
    "/{doc_id}/utterances/{utterance_id}/retry",
    response_model=DocumentDetailOut,
)
async def retry_utterance(
    doc_id: int,
    utterance_id: int,
    session: SessionDep,
    user: CurrentUser,
) -> DocumentDetailOut:
    await require_document_owner(session, doc_id, user)
    try:
        await worker_service.retry_failed_utterance(
            session, doc_id, utterance_id, wake=False
        )
        detail = await documents_service.get_document_detail_response(session, doc_id)
    except Exception as exc:
        _raise_http(exc)
    worker_service.wake_document(doc_id)
    return detail
