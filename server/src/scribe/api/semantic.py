from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from scribe.api.auth import require_admin
from scribe.db import get_session
from scribe.models import User
from scribe.semantic import check as semantic_check

router = APIRouter(prefix="/api/semantic", tags=["semantic"])

SessionDep = Annotated[AsyncSession, Depends(get_session)]


class SemanticCheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str | None = Field(default=None, max_length=500)


@router.post("/check")
async def check_semantic(
    session: SessionDep,
    user: Annotated[User, Depends(require_admin)],
    payload: Annotated[SemanticCheckRequest | None, Body()] = None,
) -> dict[str, Any]:
    query = payload.query if payload is not None else None
    return await semantic_check.run_semantic_check(
        session, query=query, owner_id=user.id
    )


@router.get("/status")
async def semantic_status(session: SessionDep) -> dict[str, Any]:
    return await semantic_check.get_semantic_status(session)
