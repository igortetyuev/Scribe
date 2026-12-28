"""Folder REST endpoints."""

from __future__ import annotations

import logging
from typing import Annotated, NoReturn

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy.ext.asyncio import AsyncSession

from scribe.api.auth import require_auth
from scribe.db import get_session
from scribe.models import User
from scribe.services import folders as folders_service
from scribe.services import sharing as sharing_service
from scribe.services.folders import (
    FolderCreateRequest,
    FolderCycleError,
    FolderNotEmptyError,
    FolderNotFoundError,
    FolderOut,
    FolderPatchRequest,
    FolderValidationError,
    SystemFolderError,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/folders", tags=["folders"])
SessionDep = Annotated[AsyncSession, Depends(get_session)]
CurrentUser = Annotated[User, Depends(require_auth)]


def _raise_http(exc: Exception) -> NoReturn:
    if isinstance(exc, FolderNotFoundError):
        raise HTTPException(
            status_code=404, detail={"code": "folder_not_found"}
        ) from exc
    if isinstance(exc, FolderNotEmptyError):
        logger.info("folder_not_empty")
        raise HTTPException(
            status_code=409, detail={"code": "folder_not_empty"}
        ) from exc
    if isinstance(exc, FolderCycleError):
        logger.info("folder_cycle")
        raise HTTPException(status_code=409, detail={"code": "folder_cycle"}) from exc
    if isinstance(exc, SystemFolderError):
        logger.info("system_folder_protected")
        raise HTTPException(
            status_code=409, detail={"code": "system_folder_protected"}
        ) from exc
    if isinstance(exc, FolderValidationError):
        logger.info("folder_validation_error code=%s", exc.code)
        raise HTTPException(status_code=422, detail={"code": exc.code}) from exc
    raise exc


@router.get("", response_model=list[FolderOut])
async def read_folders(
    session: SessionDep, user: CurrentUser
) -> list[FolderOut]:
    await sharing_service.ensure_shared_folder(session, user.id)
    folders = await folders_service.list_folders(session, owner_id=user.id)
    return [folders_service.folder_out(folder) for folder in folders]


@router.post("", response_model=FolderOut)
async def create_folder(
    session: SessionDep,
    user: CurrentUser,
    payload: FolderCreateRequest,
) -> FolderOut:
    try:
        folder = await folders_service.create_folder(
            session,
            name=payload.name,
            parent_id=payload.parent_id,
            owner_id=user.id,
        )
        return folders_service.folder_out(folder)
    except Exception as exc:
        _raise_http(exc)


@router.patch("/{folder_id}", response_model=FolderOut)
async def patch_folder(
    folder_id: int,
    payload: FolderPatchRequest,
    session: SessionDep,
    user: CurrentUser,
) -> FolderOut:
    try:
        fields = payload.model_fields_set
        folder = await folders_service.update_folder(
            session,
            folder_id,
            name=payload.name,
            parent_id=payload.parent_id,
            name_provided="name" in fields,
            parent_provided="parent_id" in fields,
            owner_id=user.id,
        )
        return folders_service.folder_out(folder)
    except Exception as exc:
        _raise_http(exc)


@router.delete("/{folder_id}", status_code=204)
async def delete_folder(
    folder_id: int, session: SessionDep, user: CurrentUser
) -> Response:
    try:
        await folders_service.delete_folder(session, folder_id, owner_id=user.id)
    except Exception as exc:
        _raise_http(exc)
    return Response(status_code=204)