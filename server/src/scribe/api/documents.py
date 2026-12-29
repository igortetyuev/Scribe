"""Document REST endpoints."""

from __future__ import annotations

import logging
from contextlib import suppress
from typing import Annotated, NoReturn

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy.ext.asyncio import AsyncSession

from scribe.api.auth import (
    DocumentAccess,
    require_auth,
    require_document_edit,
    require_document_owner,
    require_document_view,
)
from scribe.db import get_session
from scribe.doc.ops import OpError
from scribe.models import User
from scribe.services import documents as documents_service
from scribe.services import scribing
from scribe.services import sharing as sharing_service
from scribe.services import worker as worker_service
from scribe.services.costs import QuotaExceededError
from scribe.services.documents import (
    EDIT_LEASE_TOKEN_HEADER,
    ContentUpdateRequest,
    DocumentCreateRequest,
    DocumentDetailOut,
    DocumentImportRequest,
    DocumentNotFoundError,
    DocumentOut,
    DocumentPatchRequest,
    DocumentValidationError,
    EditLeaseError,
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
from scribe.services.events import document_changed_event, utterance_event

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/documents", tags=["documents"])
SessionDep = Annotated[AsyncSession, Depends(get_session)]
CurrentUser = Annotated[User, Depends(require_auth)]


async def _record_manual_conflict(session: AsyncSession, doc_id: int) -> None:
    """Best-effort conflict marker and broadcast; never masks the original 409."""
    try:
        await session.rollback()
        utterance = await documents_service.record_manual_conflict(session, doc_id)
    except Exception as exc:
        with suppress(Exception):
            await session.rollback()
        logger.warning(
            "manual_conflict_record_error doc_id=%s code=%s",
            doc_id,
            type(exc).__name__,
        )
        return
    try:
        worker_service.worker_manager.hub.publish(
            doc_id, utterance_event(utterance, [])
        )
    except Exception as exc:
        logger.warning(
            "manual_conflict_record_error doc_id=%s utterance_id=%s code=%s",
            doc_id,
            utterance.id,
            type(exc).__name__,
        )


def _publish_document_changed(doc_id: int, reason: str) -> None:
    """Best-effort post-commit notification; failure never affects the response."""
    try:
        scribing.scribing_service.hub.publish(
            doc_id, document_changed_event(doc_id, reason)
        )
    except Exception as exc:
        logger.warning(
            "document_changed_publish_failed doc_id=%s reason=%s code=%s",
            doc_id,
            reason,
            type(exc).__name__,
        )


def _raise_http(exc: Exception) -> NoReturn:
    if isinstance(exc, QuotaExceededError):
        raise HTTPException(
            status_code=429, detail={"code": "quota_exceeded"}
        ) from exc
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
    if isinstance(exc, EditLeaseError):
        logger.info("edit_lease_rejected code=%s", exc.code)
        raise HTTPException(status_code=409, detail={"code": exc.code}) from exc
    if isinstance(exc, OpError):
        logger.info("manual_op_rejected code=%s index=%s", exc.code, exc.index)
        raise HTTPException(
            status_code=422,
            detail={"code": "invalid_operation", "op_code": exc.code},
        ) from exc
    if isinstance(exc, sharing_service.SharingValidationError):
        logger.info("sharing_validation_error code=%s", exc.code)
        raise HTTPException(status_code=422, detail={"code": exc.code}) from exc
    if isinstance(exc, sharing_service.SharingConflictError):
        logger.info("sharing_conflict code=%s", exc.code)
        raise HTTPException(status_code=409, detail={"code": exc.code}) from exc
    if isinstance(exc, sharing_service.SharingNotFoundError):
        raise HTTPException(
            status_code=404, detail={"code": "document_not_found"}
        ) from exc
    raise exc


def _access_meta(access: DocumentAccess) -> documents_service.DocumentAccessMeta:
    """Caller-visible metadata for any resolved document access row.

    Owner rows keep the document's own ``folder_id``; shared rows override
    it with the share placement. The override is explicit so a NULL share
    placement never exposes the owner's private ``folder_id``.
    """
    return documents_service.DocumentAccessMeta(
        access=access.access,
        owner_username=access.owner_username,
        share_id=access.share_id,
        folder_id=access.folder_id,
        folder_id_override=access.share_id is not None,
    )


@router.get("", response_model=list[DocumentOut])
async def read_documents(
    session: SessionDep, user: CurrentUser
) -> list[DocumentOut]:
    """Merge owned documents with accepted shared documents, newest-first.

    Pending and declined rows never appear; shared rows carry the caller's
    access level, owner username, share id, and the share placement folder.
    """
    owned = await documents_service.list_documents(session, owner_id=user.id)
    rows = [
        documents_service.document_out(
            doc,
            meta=documents_service.DocumentAccessMeta(
                access="owner", owner_username=user.username
            ),
        )
        for doc in owned
    ]
    shared = await documents_service.list_shared_documents(session, user.id)
    for doc, share, owner_username in shared:
        rows.append(
            documents_service.document_out(
                doc,
                meta=documents_service.DocumentAccessMeta(
                    access=share.permission,
                    owner_username=owner_username,
                    share_id=share.id,
                    folder_id=share.folder_id,
                    folder_id_override=True,
                ),
            )
        )
    rows.sort(key=lambda row: (row.created_at, row.id), reverse=True)
    return rows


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
    access = await require_document_view(session, doc_id, user)
    try:
        return await documents_service.get_document_detail_response(
            session, doc_id, meta=_access_meta(access)
        )
    except Exception as exc:
        _raise_http(exc)


@router.patch("/{doc_id}", response_model=DocumentOut)
async def patch_document(
    doc_id: int,
    payload: DocumentPatchRequest,
    session: SessionDep,
    user: CurrentUser,
) -> DocumentOut:
    access = await require_document_view(session, doc_id, user)
    fields = payload.model_fields_set
    title_provided = "title" in fields
    folder_provided = "folder_id" in fields
    if access.access == "owner":
        committed = False
        try:
            doc = await documents_service.update_document(
                session,
                doc_id,
                title=payload.title,
                folder_id=payload.folder_id,
                title_provided=title_provided,
                folder_provided=folder_provided,
            )
            committed = True
            return documents_service.document_out(doc, meta=_access_meta(access))
        except Exception as exc:
            _raise_http(exc)
        finally:
            if committed:
                _publish_document_changed(doc_id, "metadata")
    # Recipient branching: title-only requires edit and updates the owner
    # document title; folder-only moves the recipient's share placement and
    # never touches documents.folder_id; mixed patches are rejected before
    # either write.
    if title_provided and folder_provided:
        raise HTTPException(
            status_code=422, detail={"code": "mixed_shared_patch_unsupported"}
        )
    if not title_provided and not folder_provided:
        raise HTTPException(status_code=422, detail={"code": "empty_patch"})
    if title_provided:
        # Re-resolve access after acquiring the document row lock so a
        # committed edit->view downgrade or revoke cannot be bypassed by a
        # stale pre-lock authorization decision.
        access = await require_document_edit(session, doc_id, user)
        committed = False
        try:
            doc = await documents_service.update_document(
                session, doc_id, title=payload.title, title_provided=True
            )
            committed = True
            return documents_service.document_out(doc, meta=_access_meta(access))
        except Exception as exc:
            _raise_http(exc)
        finally:
            if committed:
                _publish_document_changed(doc_id, "metadata")
    if payload.folder_id is None:
        raise HTTPException(status_code=422, detail={"code": "invalid_folder"})
    share_id = access.share_id
    if share_id is None:
        # Impossible for accepted shared rows; keep the indistinguishable 404.
        raise HTTPException(
            status_code=404, detail={"code": "document_not_found"}
        )
    try:
        share = await sharing_service.update_share_placement(
            session,
            share_id=share_id,
            recipient_id=user.id,
            folder_id=payload.folder_id,
        )
    except Exception as exc:
        _raise_http(exc)
    doc = await documents_service.get_document(session, doc_id)
    meta = _access_meta(access)
    meta.folder_id = share.folder_id
    return documents_service.document_out(doc, meta=meta)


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
    await require_document_view(session, doc_id, user)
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
    await require_document_view(session, doc_id, user)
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
    access = await require_document_edit(session, doc_id, user)
    committed = False
    trigger_enqueued = False
    try:
        await documents_service.apply_manual_op(
            session,
            doc_id,
            payload,
            enqueue_trigger=True,
            actor_user_id=user.id,
        )
        committed = True
        trigger_enqueued = True
        detail = await documents_service.get_document_detail_response(
            session, doc_id, meta=_access_meta(access)
        )
    except HeadMovedError as exc:
        await _record_manual_conflict(session, doc_id)
        _raise_http(exc)
    except Exception as exc:
        _raise_http(exc)
    finally:
        if committed:
            _publish_document_changed(doc_id, "manual_edit")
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
    access = await require_document_edit(session, doc_id, user)
    committed = False
    trigger_enqueued = False
    try:
        await documents_service.update_document_content(
            session,
            doc_id,
            payload.markdown,
            payload.base_version_id,
            enqueue_trigger=True,
            actor_user_id=user.id,
        )
        committed = True
        trigger_enqueued = True
        detail = await documents_service.get_document_detail_response(
            session, doc_id, meta=_access_meta(access)
        )
    except HeadMovedError as exc:
        await _record_manual_conflict(session, doc_id)
        _raise_http(exc)
    except Exception as exc:
        _raise_http(exc)
    finally:
        if committed:
            _publish_document_changed(doc_id, "manual_edit")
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
    access = await require_document_edit(session, doc_id, user)
    committed = False
    try:
        base_version_id = payload.base_version_id if payload is not None else None
        await documents_service.restore_document_version(
            session, doc_id, version_id, base_version_id, actor_user_id=user.id
        )
        committed = True
        return await documents_service.get_document_detail_response(
            session, doc_id, meta=_access_meta(access)
        )
    except Exception as exc:
        _raise_http(exc)
    finally:
        if committed:
            _publish_document_changed(doc_id, "restore")


@router.post("/{doc_id}/copy", response_model=DocumentOut)
async def copy_document(
    doc_id: int, session: SessionDep, user: CurrentUser
) -> DocumentOut:
    access = await require_document_view(session, doc_id, user)
    try:
        # Recipient copies are recipient-owned, unshared, placed at the
        # recipient private root, and independent of the owner's folder; the
        # response always describes the new caller-owned copy.
        doc = await documents_service.copy_document(
            session,
            doc_id,
            owner_id=user.id,
            inherit_folder=access.access == "owner",
        )
        return documents_service.document_out(
            doc,
            meta=documents_service.DocumentAccessMeta(
                access="owner", owner_username=user.username
            ),
        )
    except Exception as exc:
        _raise_http(exc)


@router.post("/{doc_id}/edit-lease", response_model=LeaseOut)
async def create_edit_lease(
    doc_id: int,
    request: Request,
    session: SessionDep,
    user: CurrentUser,
) -> LeaseOut:
    await require_document_edit(session, doc_id, user)
    token = request.headers.get(EDIT_LEASE_TOKEN_HEADER)
    try:
        if token is None:
            lease_token, ttl = documents_service.acquire_edit_lease(doc_id)
        else:
            lease_token, ttl = documents_service.heartbeat_edit_lease(doc_id, token)
    except Exception as exc:
        _raise_http(exc)
    return LeaseOut(
        document_id=doc_id,
        active=True,
        ttl_seconds=ttl,
        lease_token=lease_token,
    )


@router.delete("/{doc_id}/edit-lease", status_code=204)
async def delete_edit_lease(
    doc_id: int,
    request: Request,
    session: SessionDep,
    user: CurrentUser,
) -> Response:
    await require_document_edit(session, doc_id, user)
    token = request.headers.get(EDIT_LEASE_TOKEN_HEADER)
    try:
        if token is None or not documents_service.release_edit_lease(doc_id, token):
            raise EditLeaseError("edit_lease_not_active")
    except Exception as exc:
        _raise_http(exc)
    return Response(status_code=204)


@router.post("/{doc_id}/proofread", response_model=DocumentDetailOut)
async def proofread_document(
    doc_id: int,
    session: SessionDep,
    user: CurrentUser,
) -> DocumentDetailOut:
    access = await require_document_edit(session, doc_id, user)
    enqueued = False
    try:
        await worker_service.enqueue_proofread(
            session, doc_id, wake=False, actor_user_id=user.id
        )
        enqueued = True
        detail = await documents_service.get_document_detail_response(
            session, doc_id, meta=_access_meta(access)
        )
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
    access = await require_document_edit(session, doc_id, user)
    enqueued = False
    try:
        await worker_service.enqueue_reprocess(
            session, doc_id, wake=False, actor_user_id=user.id
        )
        enqueued = True
        detail = await documents_service.get_document_detail_response(
            session, doc_id, meta=_access_meta(access)
        )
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
    access = await require_document_edit(session, doc_id, user)
    enqueued = False
    try:
        await worker_service.enqueue_text_utterance(
            session,
            doc_id,
            payload.text,
            wake=False,
            actor_user_id=user.id,
        )
        enqueued = True
        detail = await documents_service.get_document_detail_response(
            session, doc_id, meta=_access_meta(access)
        )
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
    access = await require_document_edit(session, doc_id, user)
    committed = False
    try:
        await documents_service.delete_last_utterance(session, doc_id, utterance_id)
        committed = True
        return await documents_service.get_document_detail_response(
            session, doc_id, meta=_access_meta(access)
        )
    except Exception as exc:
        _raise_http(exc)
    finally:
        if committed:
            _publish_document_changed(doc_id, "utterance_delete")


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
    access = await require_document_edit(session, doc_id, user)
    try:
        await worker_service.retry_failed_utterance(
            session, doc_id, utterance_id, wake=False, actor_user_id=user.id
        )
        detail = await documents_service.get_document_detail_response(
            session, doc_id, meta=_access_meta(access)
        )
    except Exception as exc:
        _raise_http(exc)
    worker_service.wake_document(doc_id)
    return detail
