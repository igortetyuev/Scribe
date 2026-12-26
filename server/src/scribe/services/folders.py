"""Folder CRUD with cycle prevention and empty-only deletion."""

from __future__ import annotations

import logging
from datetime import datetime

from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from scribe.db import utcnow
from scribe.models import Document, Folder
from scribe.text import contains_surrogate

logger = logging.getLogger(__name__)

MAX_FOLDER_NAME_LENGTH = 200


class FolderNotFoundError(LookupError):
    """The requested folder does not exist."""


class FolderValidationError(ValueError):
    """Validation failure carrying a safe, client-facing error code."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class FolderNotEmptyError(Exception):
    """A folder containing child folders or documents cannot be deleted."""


class FolderCycleError(Exception):
    """A folder move would create a cycle in the folder tree."""


def _check_controls(value: str) -> None:
    if contains_surrogate(value):
        raise FolderValidationError("invalid_folder_name")
    for char in value:
        char_code = ord(char)
        if char_code < 0x20 or char_code == 0x7F or 0x80 <= char_code <= 0x9F:
            raise FolderValidationError("invalid_folder_name")


def validate_folder_name(name: str) -> str:
    if not name.strip():
        raise FolderValidationError("folder_name_required")
    if len(name) > MAX_FOLDER_NAME_LENGTH:
        raise FolderValidationError("folder_name_too_long")
    _check_controls(name)
    return name


class FolderCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str
    parent_id: int | None = None


class FolderPatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str | None = None
    parent_id: int | None = None


class FolderOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    parent_id: int | None
    created_at: datetime
    updated_at: datetime


def folder_out(folder: Folder) -> FolderOut:
    return FolderOut.model_validate(folder)


async def list_folders(
    session: AsyncSession, owner_id: int | None = None
) -> list[Folder]:
    stmt = select(Folder)
    if owner_id is not None:
        stmt = stmt.where(Folder.owner_id == owner_id)
    result = await session.execute(
        stmt.order_by(Folder.created_at.asc(), Folder.id.asc())
    )
    return list(result.scalars().all())


async def _get_folder(
    session: AsyncSession, folder_id: int, owner_id: int | None = None
) -> Folder:
    folder = await session.get(Folder, folder_id)
    if folder is None:
        raise FolderNotFoundError(folder_id)
    if owner_id is not None and folder.owner_id != owner_id:
        raise FolderNotFoundError(folder_id)
    return folder


async def _ensure_folder_exists(
    session: AsyncSession, folder_id: int, owner_id: int | None = None
) -> None:
    stmt = select(Folder.id).where(Folder.id == folder_id)
    if owner_id is not None:
        stmt = stmt.where(Folder.owner_id == owner_id)
    if await session.scalar(stmt) is None:
        raise FolderValidationError("invalid_folder")


async def _ensure_no_cycle(
    session: AsyncSession,
    folder: Folder,
    parent_id: int,
    owner_id: int | None = None,
) -> None:
    """Reject a move whose target parent is the folder or one of its descendants.

    When an owner is given, traversal stops at folders owned by another user
    so cycle detection never depends on cross-user folders.
    """
    current: int | None = parent_id
    seen: set[int] = set()
    while current is not None:
        if current == folder.id:
            raise FolderCycleError
        if current in seen:
            break
        seen.add(current)
        parent = await session.get(Folder, current)
        if parent is None:
            break
        if owner_id is not None and parent.owner_id != owner_id:
            break
        current = parent.parent_id


async def create_folder(
    session: AsyncSession,
    *,
    name: str,
    parent_id: int | None = None,
    owner_id: int | None = None,
) -> Folder:
    validate_folder_name(name)
    if parent_id is not None:
        await _ensure_folder_exists(session, parent_id, owner_id=owner_id)
    folder = Folder(name=name, parent_id=parent_id, owner_id=owner_id)
    session.add(folder)
    await session.flush()
    await session.commit()
    logger.info("folder_created id=%s", folder.id)
    return folder


async def update_folder(
    session: AsyncSession,
    folder_id: int,
    *,
    name: str | None = None,
    parent_id: int | None = None,
    name_provided: bool = False,
    parent_provided: bool = False,
    owner_id: int | None = None,
) -> Folder:
    folder = await _get_folder(session, folder_id, owner_id=owner_id)
    if not name_provided and not parent_provided:
        raise FolderValidationError("empty_patch")
    if name_provided:
        if name is None:
            raise FolderValidationError("folder_name_required")
        validate_folder_name(name)
        folder.name = name
    if parent_provided:
        if parent_id is not None:
            await _ensure_folder_exists(session, parent_id, owner_id=owner_id)
            if parent_id == folder.id:
                raise FolderCycleError
            await _ensure_no_cycle(session, folder, parent_id, owner_id=owner_id)
        folder.parent_id = parent_id
    folder.updated_at = utcnow()
    await session.commit()
    logger.info("folder_updated id=%s", folder.id)
    return folder


async def delete_folder(
    session: AsyncSession, folder_id: int, owner_id: int | None = None
) -> None:
    folder = await _get_folder(session, folder_id, owner_id=owner_id)
    child_folder_id = await session.scalar(
        select(Folder.id).where(Folder.parent_id == folder_id).limit(1)
    )
    if child_folder_id is not None:
        raise FolderNotEmptyError
    child_document_id = await session.scalar(
        select(Document.id).where(Document.folder_id == folder_id).limit(1)
    )
    if child_document_id is not None:
        raise FolderNotEmptyError
    await session.delete(folder)
    await session.commit()
    logger.info("folder_deleted id=%s", folder_id)


__all__ = [
    "MAX_FOLDER_NAME_LENGTH",
    "FolderCreateRequest",
    "FolderCycleError",
    "FolderNotEmptyError",
    "FolderNotFoundError",
    "FolderOut",
    "FolderPatchRequest",
    "FolderValidationError",
    "create_folder",
    "delete_folder",
    "folder_out",
    "list_folders",
    "update_folder",
    "validate_folder_name",
]