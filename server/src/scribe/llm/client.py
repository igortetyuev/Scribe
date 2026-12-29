"""OpenAI-compatible chat-completions JSON client with typed retries/errors."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from scribe.egress import EGRESS_BLOCKED_CODE, EgressBlockedError, assert_egress_allowed
from scribe.services.settings import LLM_SUFFIXES, normalize_base_url

logger = logging.getLogger(__name__)

CHAT_COMPLETIONS_PATH = "/chat/completions"
MAX_RESPONSE_BYTES = 1024 * 1024
MAX_ERROR_BODY_BYTES = 16 * 1024
MAX_RETRIES = 2
RETRY_DELAYS = (1.0, 4.0)
MAX_RETRY_AFTER_S = 30.0
DEFAULT_MODEL = "deepseek-v4-pro"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_TOKENS = 8192
DEFAULT_TIMEOUT_S = 60.0
MAX_CAPABILITY_CACHE_ENTRIES = 256

_STRUCTURED_OUTPUT_MODES = ("json_object", "json_schema", "none")
_MODE_RANK = {mode: rank for rank, mode in enumerate(_STRUCTURED_OUTPUT_MODES)}
_SAFE_ERROR_TOKEN_RE = re.compile(
    r"^[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]*)*$"
)
_RESPONSE_FORMAT_TEXT_RE = re.compile(
    r"\bresponse_format\b|\bjson_schema\b|\bstructured\s+output\b",
    re.IGNORECASE,
)
_RESPONSE_FORMAT_NEGATIVE_RE = re.compile(
    r"\b(?:unsupported|not[\s_-]+support(?:ed)?|unknown|unexpected|unrecognized"
    r"|additional|extra|invalid)\b",
    re.IGNORECASE,
)
_RESPONSE_FORMAT_CODES = frozenset(
    {"unsupported_response_format", "invalid_response_format"}
)
_structured_output_capability_cache: dict[tuple[str, str], str] = {}

SleepFn = Callable[[float], Awaitable[object]]


class LlmError(Exception):
    """Typed LLM failure carrying a stable code and sanitized metadata."""

    def __init__(
        self,
        code: str,
        retryable: bool = False,
        *,
        status_code: int | None = None,
        detail: str = "",
        contract_retryable: bool = False,
    ) -> None:
        super().__init__(code if not detail else f"{code}: {detail}")
        self.code = code
        self.retryable = retryable
        self.status_code = status_code
        self.detail = detail
        self.contract_retryable = contract_retryable


@dataclass(frozen=True, slots=True)
class StructuredOutput:
    name: str
    schema: dict[str, Any]
    strict: bool = False


@dataclass(frozen=True, slots=True)
class ChatResult:
    content: str | None
    reasoning: str | None = None
    finish_reason: str | None = None


class _RetryableFailureError(Exception):
    def __init__(self, error: LlmError, *, delay: float | None = None) -> None:
        super().__init__(error.code)
        self.error = error
        self.delay = delay


class _ResponseFormatUnsupportedError(Exception):
    def __init__(self, error: LlmError) -> None:
        super().__init__(error.code)
        self.error = error


@dataclass(frozen=True, slots=True)
class _ErrorDiagnostics:
    code: str | None = None
    param: str | None = None
    unsupported_response_format: bool = False


def reset_structured_output_capability_cache() -> None:
    _structured_output_capability_cache.clear()


def _set_structured_output_capability(key: tuple[str, str], mode: str) -> None:
    if (
        key not in _structured_output_capability_cache
        and len(_structured_output_capability_cache) >= MAX_CAPABILITY_CACHE_ENTRIES
    ):
        oldest = next(iter(_structured_output_capability_cache))
        _structured_output_capability_cache.pop(oldest)
    _structured_output_capability_cache[key] = mode


def _safe_error_token(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    if len(value) > 64 or _SAFE_ERROR_TOKEN_RE.fullmatch(value) is None:
        return None
    return value


def _has_response_format_text_signal(text: str) -> bool:
    return (
        _RESPONSE_FORMAT_TEXT_RE.search(text) is not None
        and _RESPONSE_FORMAT_NEGATIVE_RE.search(text) is not None
    )


def _detail_rejects_response_format(detail: object) -> bool:
    if isinstance(detail, str):
        return _has_response_format_text_signal(detail)
    if not isinstance(detail, list):
        return False
    for item in detail:
        if not isinstance(item, dict):
            continue
        loc = item.get("loc")
        if not isinstance(loc, list):
            continue
        if any(part == "response_format" for part in loc if isinstance(part, str)):
            return True
    return False


def _error_dict_signal(
    error: dict[str, Any], status: int
) -> tuple[str | None, str | None, bool]:
    code = _safe_error_token(error.get("code"))
    param = _safe_error_token(error.get("param"))
    unsupported = False
    if status in {400, 422}:
        message = error.get("message")
        unsupported = (
            code is not None and code.lower() in _RESPONSE_FORMAT_CODES
        ) or (
            param is not None
            and (param == "response_format" or param.startswith("response_format."))
        ) or (
            isinstance(message, str) and _has_response_format_text_signal(message)
        )
    return code, param, unsupported


def _parse_error_diagnostics(status: int, raw: bytes) -> _ErrorDiagnostics:
    if not raw:
        return _ErrorDiagnostics()
    text = raw.decode("utf-8", errors="replace")
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return _ErrorDiagnostics(
            unsupported_response_format=(
                status in {400, 422} and _has_response_format_text_signal(text)
            )
        )
    if not isinstance(payload, dict):
        return _ErrorDiagnostics()
    error = payload.get("error")
    if not isinstance(error, dict):
        detail = payload.get("detail")
        if isinstance(detail, dict):
            nested_error = detail.get("error")
            if isinstance(nested_error, dict):
                error = nested_error
    code: str | None = None
    param: str | None = None
    unsupported = False
    if isinstance(error, dict):
        code, param, unsupported = _error_dict_signal(error, status)
    elif status in {400, 422}:
        error_text = payload.get("error")
        unsupported = _detail_rejects_response_format(payload.get("detail")) or (
            isinstance(error_text, str) and _has_response_format_text_signal(error_text)
        )
    return _ErrorDiagnostics(
        code=code,
        param=param,
        unsupported_response_format=unsupported,
    )


def _parse_retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        try:
            parsed = parsedate_to_datetime(raw)
        except (TypeError, ValueError, OverflowError):
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        seconds = (parsed - datetime.now(UTC)).total_seconds()
    if not math.isfinite(seconds):
        return None
    if seconds < 0:
        return 0.0
    return min(seconds, MAX_RETRY_AFTER_S)


def _http_status_error(
    status: int,
    *,
    retry_after: float | None,
    diagnostics: _ErrorDiagnostics,
) -> Exception:
    if status in {401, 403}:
        return LlmError(
            "llm_auth",
            retryable=False,
            status_code=status,
            detail=f"http_{status}",
        )
    if status in {400, 404, 422}:
        detail = f"http_{status}"
        if diagnostics.code is not None:
            detail = f"{detail} {diagnostics.code}"
        if diagnostics.param is not None:
            detail = f"{detail} {diagnostics.param}"
        return LlmError(
            "llm_bad_request",
            retryable=False,
            status_code=status,
            detail=detail,
        )
    if status == 429:
        return _RetryableFailureError(
            LlmError(
                "llm_unavailable",
                retryable=True,
                status_code=status,
                detail="rate_limited",
            ),
            delay=retry_after,
        )
    if status in {500, 502, 503}:
        return _RetryableFailureError(
            LlmError(
                "llm_unavailable",
                retryable=True,
                status_code=status,
                detail=f"http_{status}",
            )
        )
    return LlmError(
        f"llm_http_{status}",
        retryable=False,
        status_code=status,
        detail=f"http_{status}",
    )


def _protocol_error(
    status_code: int,
    detail: str,
    *,
    contract_retryable: bool,
) -> LlmError:
    return LlmError(
        "llm_protocol",
        retryable=False,
        status_code=status_code,
        detail=detail,
        contract_retryable=contract_retryable,
    )


class LlmClient:
    """Async OpenAI-compatible ``/chat/completions`` JSON client."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        model: str = DEFAULT_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: SleepFn | None = None,
        structured_output: StructuredOutput | None = None,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self._base_url = normalize_base_url(
            base_url,
            required=True,
            strip_suffixes=LLM_SUFFIXES,
        )
        self._api_key = api_key
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._timeout_s = timeout_s
        self._transport = transport
        self._sleep = sleep if sleep is not None else asyncio.sleep
        self._structured_output = structured_output

    def _timeout(self, timeout_s: float | None) -> httpx.Timeout:
        effective = self._timeout_s if timeout_s is None else timeout_s
        return httpx.Timeout(effective, connect=min(10.0, effective))

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None,
        max_tokens: int | None,
        mode: str,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
        }
        if mode == "json_object":
            payload["response_format"] = {"type": "json_object"}
        elif mode == "json_schema":
            structured = self._structured_output
            assert structured is not None  # pragma: no cover - mode filtered
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": structured.name,
                    "schema": structured.schema,
                    "strict": structured.strict,
                },
            }
        payload["temperature"] = (
            self._temperature if temperature is None else temperature
        )
        payload["max_tokens"] = (
            self._max_tokens if max_tokens is None else max_tokens
        )
        return payload

    async def _run_mode(
        self,
        payload: dict[str, Any],
        *,
        timeout_s: float | None,
    ) -> ChatResult:
        last_error: LlmError | None = None
        for attempt in range(MAX_RETRIES + 1):
            try:
                return await self._attempt(payload, timeout_s=timeout_s)
            except _RetryableFailureError as failure:
                last_error = failure.error
                if attempt >= MAX_RETRIES:
                    raise failure.error from None
                delay = (
                    failure.delay
                    if failure.delay is not None
                    else RETRY_DELAYS[attempt]
                )
                logger.warning(
                    "llm_request_retry code=%s status=%s attempt=%d",
                    last_error.code,
                    last_error.status_code,
                    attempt + 1,
                )
                await self._sleep(delay)
        assert last_error is not None  # pragma: no cover - loop always returns/raises
        raise last_error

    async def chat_json(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> ChatResult:
        if not self._api_key.strip():
            raise LlmError("llm_key_missing", retryable=False, detail="key_unavailable")

        available_modes = [
            mode
            for mode in _STRUCTURED_OUTPUT_MODES
            if mode != "json_schema" or self._structured_output is not None
        ]
        cache_key = (self._base_url, self._model)
        cached_mode = _structured_output_capability_cache.get(cache_key)
        if cached_mode in available_modes:
            modes = available_modes[available_modes.index(cached_mode):]
        else:
            start_rank = _MODE_RANK.get(cached_mode or "json_object", 0)
            modes = [
                mode for mode in available_modes if _MODE_RANK[mode] >= start_rank
            ]
            if not modes:
                modes = [available_modes[-1]]

        for mode_index, mode in enumerate(modes):
            payload = self._build_payload(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                mode=mode,
            )
            try:
                return await self._run_mode(payload, timeout_s=timeout_s)
            except _ResponseFormatUnsupportedError as failure:
                if mode_index + 1 >= len(modes):
                    raise failure.error from None
                next_mode = modes[mode_index + 1]
                _set_structured_output_capability(cache_key, next_mode)
                logger.warning(
                    "llm_response_format_fallback from=%s to=%s status=%s",
                    mode,
                    next_mode,
                    failure.error.status_code,
                )
        raise LlmError(  # pragma: no cover - modes always return/raise
            "llm_protocol",
            retryable=False,
            detail="no_response_format_mode",
        )

    async def _attempt(
        self,
        payload: dict[str, Any],
        *,
        timeout_s: float | None,
    ) -> ChatResult:
        url = f"{self._base_url}{CHAT_COMPLETIONS_PATH}"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        try:
            await assert_egress_allowed(url)
        except EgressBlockedError as exc:
            raise LlmError(EGRESS_BLOCKED_CODE, retryable=False) from exc
        try:
            async with (
                httpx.AsyncClient(
                    timeout=self._timeout(timeout_s),
                    transport=self._transport,
                    follow_redirects=False,
                ) as http,
                http.stream("POST", url, json=payload, headers=headers) as response,
            ):
                status = response.status_code
                if not 200 <= status < 300:
                    retry_after = _parse_retry_after(response.headers.get("retry-after"))
                    error_body = bytearray()
                    try:
                        async for chunk in response.aiter_bytes():
                            remaining = MAX_ERROR_BODY_BYTES - len(error_body)
                            if remaining > 0:
                                error_body.extend(chunk[:remaining])
                            if len(error_body) >= MAX_ERROR_BODY_BYTES:
                                break
                    except Exception:
                        error_body = bytearray()
                    diagnostics = _parse_error_diagnostics(
                        status, bytes(error_body)
                    )
                    error = _http_status_error(
                        status,
                        retry_after=retry_after,
                        diagnostics=diagnostics,
                    )
                    if (
                        diagnostics.unsupported_response_format
                        and isinstance(error, LlmError)
                    ):
                        raise _ResponseFormatUnsupportedError(error)
                    raise error

                raw = bytearray()
                too_large = False
                async for chunk in response.aiter_bytes():
                    raw.extend(chunk)
                    if len(raw) > MAX_RESPONSE_BYTES:
                        too_large = True
                        break
                if too_large:
                    raise _protocol_error(
                        status,
                        "response_too_large",
                        contract_retryable=False,
                    )
        except (_RetryableFailureError, _ResponseFormatUnsupportedError, LlmError):
            raise
        except httpx.TimeoutException:
            raise _RetryableFailureError(
                LlmError(
                    "llm_unavailable",
                    retryable=True,
                    detail="timeout",
                )
            ) from None
        except (httpx.HTTPError, OSError):
            raise _RetryableFailureError(
                LlmError(
                    "llm_unavailable",
                    retryable=True,
                    detail="transport",
                )
            ) from None

        return _decode_chat_response(bytes(raw), status)


def _decode_chat_response(raw: bytes, status: int) -> ChatResult:
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise _protocol_error(status, "invalid_json", contract_retryable=True) from None
    if not isinstance(payload, dict):
        raise _protocol_error(status, "not_object", contract_retryable=True)
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise _protocol_error(status, "missing_choices", contract_retryable=True)
    choice = choices[0]
    if not isinstance(choice, dict):
        raise _protocol_error(status, "missing_choices", contract_retryable=True)
    message = choice.get("message")
    if not isinstance(message, dict):
        raise _protocol_error(status, "missing_message", contract_retryable=True)

    content = message.get("content")
    if content is not None and not isinstance(content, str):
        raise _protocol_error(status, "invalid_content", contract_retryable=True)
    reasoning_raw = message.get("reasoning_content")
    reasoning = reasoning_raw if isinstance(reasoning_raw, str) else None
    finish_raw = choice.get("finish_reason")
    finish_reason = finish_raw if isinstance(finish_raw, str) else None
    return ChatResult(
        content=content,
        reasoning=reasoning,
        finish_reason=finish_reason,
    )


async def chat_json(
    messages: list[dict[str, Any]],
    *,
    base_url: str,
    api_key: str,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    transport: httpx.AsyncBaseTransport | None = None,
    sleep: SleepFn | None = None,
    structured_output: StructuredOutput | None = None,
) -> ChatResult:
    client = LlmClient(
        base_url,
        api_key,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
        transport=transport,
        sleep=sleep,
        structured_output=structured_output,
    )
    return await client.chat_json(messages)
