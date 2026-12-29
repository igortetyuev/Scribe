"""Per-document live audio WebSocket endpoint."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import cast

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from scribe.api.auth import COOKIE_NAME
from scribe.services import scribing, sharing
from scribe.services.auth import validate_session_no_touch
from scribe.services.scribing import (
    MAX_BINARY_FRAME_BYTES,
    MAX_TEXT_FRAME_BYTES,
    SocketLike,
    origin_allowed,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/documents", tags=["scribe-ws"])


async def _revalidate_session(
    service: scribing.ScribingService,
    connection: scribing.ConnectionState,
    user_id: int,
    token: str,
) -> None:
    """Periodically re-check the session; close 4401/1011 on failure.

    Never logs token/cookie material; only error class and connection ids.
    """
    try:
        while not connection.closed:
            await asyncio.sleep(service.session_revalidation_interval)
            if connection.closed:
                break
            try:
                async with service._sessions_factory()() as session:
                    user = await validate_session_no_touch(session, token)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "ws_revalidation_error doc_id=%s connection_id=%s code=%s",
                    connection.doc_id,
                    connection.id,
                    type(exc).__name__,
                )
                await connection.close(1011)
                return
            if user is None or user.id != user_id:
                await connection.close(4401)
                return
            try:
                access = await service.document_access(connection.doc_id, user_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "ws_revalidation_error doc_id=%s connection_id=%s code=%s",
                    connection.doc_id,
                    connection.id,
                    type(exc).__name__,
                )
                await connection.close(1011)
                return
            if access is None:
                await connection.close(4404)
                return
            can_edit = access in {sharing.ACCESS_OWNER, sharing.PERMISSION_EDIT}
            if can_edit:
                connection.can_edit = True
            elif connection.can_edit:
                connection.can_edit = False
                await service.finalize_connection_recording(connection)
    except asyncio.CancelledError:
        raise


@router.websocket("/{doc_id}/ws")
async def scribe_document_ws(websocket: WebSocket, doc_id: int) -> None:
    service = scribing.scribing_service

    # Origin first: bad origins close 4403 before any auth/resource probing.
    origin = websocket.headers.get("origin")
    host = websocket.headers.get("host")
    if not origin_allowed(origin, host):
        logger.info("ws_origin_rejected doc_id=%s", doc_id)
        await websocket.close(code=4403)
        return

    # Cookie session before accept; missing/malformed/unknown/expired/revoked
    # closes 4401. Token material is never logged.
    token = websocket.cookies.get(COOKIE_NAME)
    if not token:
        await websocket.close(code=4401)
        return
    try:
        user = await service.validate_session_token(token)
    except Exception as exc:
        logger.warning(
            "ws_auth_error doc_id=%s code=%s",
            doc_id,
            type(exc).__name__,
        )
        with contextlib.suppress(Exception):
            await websocket.close(code=1011)
        return
    if user is None:
        await websocket.close(code=4401)
        return

    # Access resolution before accept; missing, foreign-owned, NULL-owned,
    # pending, and declined documents close identically 4404. No admin bypass.
    try:
        access = await service.document_access(doc_id, user.id)
    except Exception as exc:
        logger.warning(
            "ws_document_check_error doc_id=%s code=%s",
            doc_id,
            type(exc).__name__,
        )
        with contextlib.suppress(Exception):
            await websocket.close(code=1011)
        return
    if access is None:
        await websocket.close(code=4404)
        return
    can_edit = access in {sharing.ACCESS_OWNER, sharing.PERMISSION_EDIT}

    await websocket.accept()
    connection = await service.register_connection(
        doc_id, cast(SocketLike, websocket), user.id, can_edit
    )
    revalidation_task: asyncio.Task[None] | None = None
    if not connection.closed:
        revalidation_task = asyncio.create_task(
            _revalidate_session(service, connection, user.id, token),
            name=f"scribe-ws-revalidate-{doc_id}-{connection.id}",
        )
    try:
        while not connection.closed:
            receive_task = asyncio.create_task(websocket.receive())
            closed_task = asyncio.create_task(connection.closed_event.wait())
            done, pending = await asyncio.wait(
                {receive_task, closed_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            if connection.closed:
                if receive_task in done:
                    with contextlib.suppress(Exception):
                        receive_task.result()
                break
            if receive_task not in done:
                continue
            try:
                message = receive_task.result()
            except WebSocketDisconnect:
                break
            except Exception:
                break
            message_type = message.get("type")
            if message_type == "websocket.disconnect":
                break
            if message_type != "websocket.receive":
                continue
            binary_data = message.get("bytes")
            text_data = message.get("text")
            if binary_data is not None:
                if not isinstance(binary_data, (bytes, bytearray)):
                    continue
                raw_bytes = bytes(binary_data)
                if len(raw_bytes) > MAX_BINARY_FRAME_BYTES:
                    await connection.close(1009)
                    break
                if len(raw_bytes) % 2 != 0:
                    await connection.close(1003)
                    break
                close_code = await service.handle_binary(connection, raw_bytes)
                if close_code is not None:
                    await connection.close(close_code)
                    break
            elif text_data is not None:
                if not isinstance(text_data, str):
                    continue
                if len(text_data.encode("utf-8")) > MAX_TEXT_FRAME_BYTES:
                    await connection.close(1009)
                    break
                await service.handle_text_frame(connection, text_data)
    except asyncio.CancelledError:
        pass
    finally:
        if revalidation_task is not None:
            revalidation_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await revalidation_task
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await service.handle_disconnect(connection)