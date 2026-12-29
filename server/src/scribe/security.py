"""Pure-ASGI security middlewares: TrustedHost, CSRF/content-type, body limit."""

from collections.abc import Sequence
from typing import Any, ClassVar

from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from scribe.origin import origin_allowed

MAX_BODY_BYTES = 4 * 1024 * 1024


def _json_error(status_code: int, code: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": {"code": code}})


class TrustedHostMiddleware:
    """Reject requests whose Host header is not in the configured allowlist."""

    def __init__(self, app: ASGIApp, allowed_hosts: Sequence[str]) -> None:
        self.app = app
        self.allowed_hosts = [
            self._normalize_pattern(item) for item in allowed_hosts if item.strip()
        ]

    @staticmethod
    def _normalize_pattern(value: str) -> str:
        host = value.strip().lower()
        if host.startswith("[") and host.endswith("]"):
            host = host[1:-1]
        return host

    @staticmethod
    def _extract_host(raw_host: str) -> str | None:
        raw = raw_host.strip().lower()
        if not raw:
            return None
        if raw.startswith("["):
            end = raw.find("]")
            if end == -1:
                return None
            return raw[1:end]
        if raw.count(":") == 1:
            return raw.split(":", 1)[0]
        return raw

    def _is_allowed(self, host: str) -> bool:
        for pattern in self.allowed_hosts:
            if pattern == "*" or host == pattern:
                return True
            if pattern.startswith("*.") and host.endswith(pattern[1:]):
                return True
        return False

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return
        raw_host = Headers(scope=scope).get("host", "")
        host = self._extract_host(raw_host)
        if host is None or not self._is_allowed(host):
            if scope["type"] == "http":
                response = _json_error(400, "invalid_host")
                await response(scope, receive, send)
            else:
                await send({"type": "websocket.close", "code": 1008})
            return
        await self.app(scope, receive, send)


class CsrfMiddleware:
    """Require X-Scribe: 1 on non-GET and JSON content-type on body-writing methods."""

    _BODY_METHODS: ClassVar[frozenset[str]] = frozenset({"POST", "PUT", "PATCH"})

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        method = str(scope["method"]).upper()
        if method != "GET":
            headers = Headers(scope=scope)
            if headers.get("x-scribe") != "1":
                response = _json_error(403, "csrf_required")
                await response(scope, receive, send)
                return
            origin = headers.get("origin")
            if origin is not None:
                host = headers.get("host")
                if not origin_allowed(origin, host):
                    response = _json_error(403, "origin_rejected")
                    await response(scope, receive, send)
                    return
            has_body = bool(headers.get("content-length", "").strip()) or bool(
                headers.get("transfer-encoding")
            )
            if method in self._BODY_METHODS or (method == "DELETE" and has_body):
                content_type = headers.get("content-type", "")
                media_type = content_type.split(";", 1)[0].strip().lower()
                if media_type != "application/json":
                    response = _json_error(415, "unsupported_media_type")
                    await response(scope, receive, send)
                    return
        await self.app(scope, receive, send)


class _BodyTooLargeError(HTTPException):
    def __init__(self) -> None:
        detail: Any = {"code": "body_too_large"}
        super().__init__(status_code=413, detail=detail)


class BodySizeLimitMiddleware:
    """Enforce 4 MiB limit both from Content-Length and streamed body bytes."""

    def __init__(self, app: ASGIApp, max_bytes: int = MAX_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        declared = headers.get("content-length")
        if declared is not None:
            try:
                length = int(declared)
            except ValueError:
                length = -1
            if length > self.max_bytes:
                response = _json_error(413, "body_too_large")
                await response(scope, receive, send)
                return

        seen = 0
        response_started = False

        async def limited_receive() -> Message:
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                body: Any = message.get("body", b"")
                seen += len(body)
                if seen > self.max_bytes:
                    raise _BodyTooLargeError
            return message

        async def send_wrapper(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, send_wrapper)
        except _BodyTooLargeError:
            if not response_started:
                response = _json_error(413, "body_too_large")
                await response(scope, receive, send)
