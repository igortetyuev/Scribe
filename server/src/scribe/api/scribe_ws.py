"""Per-document live audio WebSocket endpoint."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import cast

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from scribe.services import scribing
from scribe.services.scribing import (
    MAX_BINARY_FRAME_BYTES,
    MAX_TEXT_FRAME_BYTES,
    SocketLike,
    origin_allowed,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/documents", tags=["scribe-ws"])


@router.websocket("/{doc_id}/ws")
async def scribe_document_ws(websocket: WebSocket, doc_id: int) -> None:
    service = scribing.scribing_service
    try:
        exists = await service.document_exists(doc_id)
    except Exception as exc:
        logger.warning(
            "ws_document_check_error doc_id=%s code=%s",
            doc_id,
            type(exc).__name__,
        )
        with contextlib.suppress(Exception):
            await websocket.close(code=1011)
        return
    if not exists:
        await websocket.close(code=4404)
        return

    origin = websocket.headers.get("origin")
    host = websocket.headers.get("host")
    if not origin_allowed(origin, host):
        logger.info("ws_origin_rejected doc_id=%s", doc_id)
        await websocket.close(code=4403)
        return

    await websocket.accept()
    connection = await service.register_connection(
        doc_id, cast(SocketLike, websocket)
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
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await service.handle_disconnect(connection)
