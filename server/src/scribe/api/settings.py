from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from scribe.crypto import SecretKeyNotConfiguredError
from scribe.db import get_session
from scribe.egress import EGRESS_BLOCKED_CODE, EgressBlockedError
from scribe.services.settings import (
    EffectiveSettings,
    KeyStatus,
    LlmKeyRequest,
    SettingsUpdate,
    delete_llm_key,
    get_effective_settings,
    set_llm_key,
    update_settings,
)

router = APIRouter(prefix="/api/settings", tags=["settings"])

SessionDep = Annotated[AsyncSession, Depends(get_session)]


@router.get("", response_model=EffectiveSettings)
async def read_settings(session: SessionDep) -> EffectiveSettings:
    return await get_effective_settings(session)


@router.put("", response_model=EffectiveSettings)
async def write_settings(
    payload: SettingsUpdate,
    session: SessionDep,
) -> EffectiveSettings:
    try:
        return await update_settings(session, payload)
    except EgressBlockedError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": EGRESS_BLOCKED_CODE},
        ) from exc
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc


@router.put("/llm-key", response_model=KeyStatus)
async def put_llm_key(
    payload: LlmKeyRequest,
    session: SessionDep,
) -> KeyStatus:
    try:
        return await set_llm_key(session, payload.api_key)
    except SecretKeyNotConfiguredError as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "secret_key_not_configured"},
        ) from exc


@router.delete("/llm-key", response_model=KeyStatus)
async def remove_llm_key(session: SessionDep) -> KeyStatus:
    return await delete_llm_key(session)
