import json
import logging
import socket
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

import scribe.llm.client as client_module
from scribe.llm.client import (
    MAX_CAPABILITY_CACHE_ENTRIES,
    MAX_ERROR_BODY_BYTES,
    MAX_RESPONSE_BYTES,
    ChatResult,
    LlmClient,
    LlmError,
    StructuredOutput,
    chat_json,
)


def _ok(
    content: str | None = '{"understanding":"ok","operations":[]}',
    *,
    reasoning: str | None = None,
    finish_reason: str | None = "stop",
) -> httpx.Response:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ]
        },
    )


class SleepRecorder:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


def _client(
    handler: Callable[[httpx.Request], Any],
    sleep: SleepRecorder | None = None,
    **kwargs: Any,
) -> tuple[LlmClient, SleepRecorder]:
    recorder = sleep if sleep is not None else SleepRecorder()
    client = LlmClient(
        kwargs.pop("base_url", "https://llm.example.com/v1"),
        kwargs.pop("api_key", "sk-test-client-key"),
        transport=httpx.MockTransport(handler),
        sleep=recorder,
        **kwargs,
    )
    return client, recorder


async def test_request_shape_and_result_reasoning() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _ok(
            '{"understanding":"ok","operations":[]}',
            reasoning="hidden chain",
            finish_reason="stop",
        )

    client, _ = _client(
        handler,
        model="test-model",
        temperature=0.7,
        max_tokens=123,
        timeout_s=5,
    )
    result = await client.chat_json([{"role": "user", "content": "hello"}])

    assert isinstance(result, ChatResult)
    assert result.content == '{"understanding":"ok","operations":[]}'
    assert result.reasoning == "hidden chain"
    assert result.finish_reason == "stop"
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert str(request.url) == "https://llm.example.com/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer sk-test-client-key"
    assert request.headers["content-type"] == "application/json"
    body = json.loads(request.content)
    assert body["model"] == "test-model"
    assert body["messages"] == [{"role": "user", "content": "hello"}]
    assert body["response_format"] == {"type": "json_object"}
    assert body["temperature"] == 0.7
    assert body["max_tokens"] == 123


async def test_empty_and_null_content_return_result_fields() -> None:
    async def empty_handler(request: httpx.Request) -> httpx.Response:
        return _ok("")

    async def null_handler(request: httpx.Request) -> httpx.Response:
        return _ok(None, finish_reason="length")

    empty_client, _ = _client(empty_handler)
    empty = await empty_client.chat_json([{"role": "user", "content": "x"}])
    assert empty.content == ""
    assert empty.reasoning is None

    null_client, _ = _client(null_handler)
    null = await null_client.chat_json([{"role": "user", "content": "x"}])
    assert null.content is None
    assert null.finish_reason == "length"


@pytest.mark.parametrize(
    "error_factory",
    [
        lambda request: httpx.ConnectError("boom", request=request),
        lambda request: httpx.ReadTimeout("slow", request=request),
    ],
)
async def test_connect_error_and_timeout_retry_three_attempts(
    error_factory: Callable[[httpx.Request], Exception],
) -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise error_factory(request)

    client, sleep = _client(handler)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    error = exc_info.value
    assert error.code == "llm_unavailable"
    assert error.retryable is True
    assert calls == 3
    assert sleep.calls == [1.0, 4.0]
    assert "sk-test-client-key" not in str(error)


async def test_429_honors_retry_after_and_retries() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "2"})
        return _ok()

    client, sleep = _client(handler)
    result = await client.chat_json([{"role": "user", "content": "x"}])
    assert result.content is not None
    assert calls == 2
    assert sleep.calls == [2.0]


async def test_429_retry_after_is_capped_at_30s_and_retries_twice() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, headers={"Retry-After": "120"})

    client, sleep = _client(handler)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])
    assert exc_info.value.code == "llm_unavailable"
    assert calls == 3
    assert sleep.calls == [30.0, 30.0]


@pytest.mark.parametrize("status", [500, 502, 503])
async def test_retryable_5xx_status_retried_then_success(status: int) -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(status)
        return _ok()

    client, sleep = _client(handler)
    await client.chat_json([{"role": "user", "content": "x"}])
    assert calls == 2
    assert sleep.calls == [1.0]


async def test_retryable_5xx_exhausts_three_attempts() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503)

    client, sleep = _client(handler)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])
    assert exc_info.value.code == "llm_unavailable"
    assert calls == 3
    assert sleep.calls == [1.0, 4.0]


@pytest.mark.parametrize(
    ("status", "expected_code"),
    [
        (401, "llm_auth"),
        (403, "llm_auth"),
        (400, "llm_bad_request"),
        (404, "llm_bad_request"),
        (422, "llm_bad_request"),
        (418, "llm_http_418"),
        (302, "llm_http_302"),
        (409, "llm_http_409"),
    ],
)
async def test_non_retryable_status_classification(
    status: int,
    expected_code: str,
) -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status)

    client, sleep = _client(handler)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])
    assert exc_info.value.code == expected_code
    assert exc_info.value.retryable is False
    assert calls == 1
    assert sleep.calls == []


@pytest.mark.parametrize("status", [501, 504, 507, 599])
async def test_other_5xx_classified_http_code_without_retry(status: int) -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status)

    client, sleep = _client(handler)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])
    error = exc_info.value
    assert error.code == f"llm_http_{status}"
    assert error.retryable is False
    assert error.status_code == status
    assert calls == 1
    assert sleep.calls == []


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"not json at all"),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={}),
    ],
)
async def test_200_protocol_errors_are_contract_retryable(
    response: httpx.Response,
) -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return response

    client, sleep = _client(handler)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])
    assert exc_info.value.code == "llm_protocol"
    assert exc_info.value.contract_retryable is True
    assert exc_info.value.retryable is False
    assert calls == 1
    assert sleep.calls == []


async def test_body_over_1mb_is_protocol_error_without_retry() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, content=b"x" * (MAX_RESPONSE_BYTES + 1))

    client, sleep = _client(handler)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])
    assert exc_info.value.code == "llm_protocol"
    assert exc_info.value.detail == "response_too_large"
    assert exc_info.value.contract_retryable is False
    assert calls == 1
    assert sleep.calls == []


async def test_empty_api_key_makes_no_http_call() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _ok()

    client, _ = _client(handler, api_key="")
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])
    assert exc_info.value.code == "llm_key_missing"
    assert calls == 0

TEST_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {"ok": {"type": "boolean"}},
    "required": ["ok"],
}
TEST_STRUCTURED = StructuredOutput(name="test_reply", schema=TEST_SCHEMA)


def _error_body(
    *,
    code: str | None = "unsupported_response_format",
    param: str | None = "response_format.type",
    message: str = "response_format.type is not supported",
) -> dict[str, Any]:
    error: dict[str, Any] = {
        "type": "invalid_request_error",
        "message": message,
    }
    if code is not None:
        error["code"] = code
    if param is not None:
        error["param"] = param
    return {"error": error}


class _TrackedStream(httpx.AsyncByteStream):
    def __init__(self, data: bytes, *, chunk_size: int = 1024) -> None:
        self._data = data
        self._chunk_size = chunk_size
        self.emitted = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for start in range(0, len(self._data), self._chunk_size):
            chunk = self._data[start : start + self._chunk_size]
            self.emitted += len(chunk)
            yield chunk

    async def aclose(self) -> None:
        return None


class _FailingBodyStream(httpx.AsyncByteStream):
    def __init__(self, error: Exception) -> None:
        self._error = error

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b'{"error":'
        raise self._error

    async def aclose(self) -> None:
        return None


@pytest.mark.parametrize("status", [400, 422])
async def test_unsupported_response_format_falls_back_to_json_schema(
    status: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    requests: list[httpx.Request] = []
    secret_message = "SECRET_ERROR_MESSAGE response_format.type is not supported"

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = json.loads(request.content)
        if body["response_format"]["type"] == "json_object":
            return httpx.Response(status, json=_error_body(message=secret_message))
        return _ok()

    client, sleep = _client(
        handler,
        model="giga-model",
        temperature=0.4,
        max_tokens=321,
        structured_output=TEST_STRUCTURED,
    )
    with caplog.at_level(logging.INFO):
        result = await client.chat_json(
            [{"role": "user", "content": "hello secret prompt"}]
        )

    assert result.content is not None
    assert len(requests) == 2
    first = json.loads(requests[0].content)
    second = json.loads(requests[1].content)
    assert first["response_format"] == {"type": "json_object"}
    assert second["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "test_reply",
            "schema": TEST_SCHEMA,
            "strict": False,
        },
    }
    for field in ("model", "messages", "temperature", "max_tokens"):
        assert first[field] == second[field]
    assert sleep.calls == []
    assert "llm_response_format_fallback from=json_object to=json_schema status=" in (
        caplog.text
    )
    assert "hello secret prompt" not in caplog.text
    assert secret_message not in caplog.text


async def test_unsupported_json_object_then_json_schema_omits_response_format() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = json.loads(request.content)
        if "response_format" in body:
            return httpx.Response(400, json=_error_body())
        return _ok()

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    result = await client.chat_json([{"role": "user", "content": "x"}])

    assert result.content is not None
    assert len(requests) == 3
    bodies = [json.loads(request.content) for request in requests]
    assert bodies[0]["response_format"]["type"] == "json_object"
    assert bodies[1]["response_format"]["type"] == "json_schema"
    assert "response_format" not in bodies[2]
    assert sleep.calls == []


async def test_unsupported_response_format_in_all_modes_is_terminal() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(400, json=_error_body())

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    error = exc_info.value
    assert error.code == "llm_bad_request"
    assert error.retryable is False
    assert error.status_code == 400
    assert error.detail == "http_400 unsupported_response_format response_format.type"
    assert len(requests) == 3
    assert sleep.calls == []


@pytest.mark.parametrize(
    ("body", "expected_detail"),
    [
        (
            {
                "error": {
                    "code": "invalid_request_error",
                    "param": "max_tokens",
                    "message": "max_tokens is too large",
                }
            },
            "http_400 invalid_request_error max_tokens",
        ),
        (
            {
                "error": {
                    "code": "model_not_found",
                    "param": "model",
                    "message": "model does not exist",
                }
            },
            "http_400 model_not_found model",
        ),
    ],
)
async def test_non_format_400_errors_do_not_fallback(
    body: dict[str, Any],
    expected_detail: str,
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(400, json=body)

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    assert exc_info.value.code == "llm_bad_request"
    assert exc_info.value.detail == expected_detail
    assert len(requests) == 1
    assert sleep.calls == []


async def test_response_format_param_and_unsupported_message_without_code_falls_back() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "response_format.type is not supported",
                        "param": "response_format.type",
                    }
                },
            )
        return _ok()

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    result = await client.chat_json([{"role": "user", "content": "x"}])

    assert result.content is not None
    assert len(requests) == 2
    assert json.loads(requests[1].content)["response_format"]["type"] == "json_schema"
    assert sleep.calls == []


@pytest.mark.parametrize("status", [400, 422])
async def test_invalid_response_format_code_falls_back(status: int) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                status,
                json={
                    "error": {
                        "code": "invalid_response_format",
                        "message": "bad response_format",
                    }
                },
            )
        return _ok()

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    result = await client.chat_json([{"role": "user", "content": "x"}])

    assert result.content is not None
    assert len(requests) == 2
    assert json.loads(requests[1].content)["response_format"]["type"] == "json_schema"
    assert sleep.calls == []


async def test_response_format_param_without_unsupported_wording_falls_back() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "code": "invalid_request_error",
                        "param": "response_format",
                        "message": "schema anyOf is invalid",
                    }
                },
            )
        return _ok()

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    result = await client.chat_json([{"role": "user", "content": "x"}])

    assert result.content is not None
    assert len(requests) == 2
    assert json.loads(requests[1].content)["response_format"]["type"] == "json_schema"
    assert sleep.calls == []


async def test_nested_response_format_param_falls_back() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "param": "response_format.json_schema.schema",
                        "message": "invalid schema",
                    }
                },
            )
        return _ok()

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    result = await client.chat_json([{"role": "user", "content": "x"}])

    assert result.content is not None
    assert len(requests) == 2
    assert json.loads(requests[1].content)["response_format"]["type"] == "json_schema"
    assert sleep.calls == []


async def test_fastapi_detail_list_with_response_format_loc_falls_back() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                422,
                json={
                    "detail": [
                        {
                            "loc": ["body", "response_format"],
                            "msg": "field required",
                            "type": "missing",
                        }
                    ]
                },
            )
        return _ok()

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    result = await client.chat_json([{"role": "user", "content": "x"}])

    assert result.content is not None
    assert len(requests) == 2
    assert json.loads(requests[1].content)["response_format"]["type"] == "json_schema"
    assert sleep.calls == []


@pytest.mark.parametrize(
    "content",
    [
        json.dumps({"detail": "response_format is not supported"}).encode(),
        json.dumps({"error": "unknown field response_format"}).encode(),
        b"response_format is not supported",
    ],
)
async def test_textual_response_format_rejection_falls_back(content: bytes) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(400, content=content)
        return _ok()

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    result = await client.chat_json([{"role": "user", "content": "x"}])

    assert result.content is not None
    assert len(requests) == 2
    assert json.loads(requests[1].content)["response_format"]["type"] == "json_schema"
    assert sleep.calls == []


@pytest.mark.parametrize(
    "text",
    [
        "json_schema is not supported",
        "structured output is invalid",
        "json_schema unexpected field",
    ],
)
async def test_json_schema_and_structured_output_text_rejection_falls_back(
    text: str,
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(400, content=text.encode())
        return _ok()

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    result = await client.chat_json([{"role": "user", "content": "x"}])

    assert result.content is not None
    assert len(requests) == 2
    assert sleep.calls == []


async def test_textual_fallback_redacts_provider_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "SECRET response_format is not supported sk-test-client-key"

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, content=secret.encode())

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    with caplog.at_level(logging.DEBUG), pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    error = exc_info.value
    assert error.code == "llm_bad_request"
    assert secret not in str(error)
    assert "sk-test-client-key" not in str(error)
    assert secret not in caplog.text
    assert "sk-test-client-key" not in caplog.text
    assert sleep.calls == []


async def test_messages_param_with_unsupported_wording_does_not_fallback() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            400,
            json={
                "error": {
                    "code": "invalid_request_error",
                    "param": "messages",
                    "message": "unsupported content type",
                }
            },
        )

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    assert exc_info.value.code == "llm_bad_request"
    assert exc_info.value.detail == "http_400 invalid_request_error messages"
    assert len(requests) == 1
    assert sleep.calls == []


async def test_generic_invalid_request_does_not_fallback() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            400,
            json={
                "error": {
                    "code": "invalid_request_error",
                    "message": "bad request",
                }
            },
        )

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    assert exc_info.value.code == "llm_bad_request"
    assert exc_info.value.detail == "http_400 invalid_request_error"
    assert len(requests) == 1
    assert sleep.calls == []


@pytest.mark.parametrize(
    "content",
    [
        b"response_format accepted",
        b"invalid request",
        b"the request was processed",
    ],
)
async def test_text_without_negative_response_format_signal_does_not_fallback(
    content: bytes,
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(400, content=content)

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    assert exc_info.value.code == "llm_bad_request"
    assert exc_info.value.detail == "http_400"
    assert len(requests) == 1
    assert sleep.calls == []


async def test_error_message_without_negative_keyword_pair_does_not_fallback() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            400,
            json={"error": {"message": "response_format type accepted"}},
        )

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    assert exc_info.value.code == "llm_bad_request"
    assert exc_info.value.detail == "http_400"
    assert len(requests) == 1
    assert sleep.calls == []


async def test_error_message_with_keyword_and_negative_falls_back() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                400,
                json={"error": {"message": "response_format is not supported"}},
            )
        return _ok()

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    result = await client.chat_json([{"role": "user", "content": "x"}])

    assert result.content is not None
    assert len(requests) == 2
    assert json.loads(requests[1].content)["response_format"]["type"] == "json_schema"
    assert sleep.calls == []


async def test_nested_detail_error_gpt2giga_shape_falls_back() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                400,
                json={
                    "detail": {
                        "error": {
                            "message": (
                                "GigaChat does not support response_format."
                                "type='json_object'. Use response_format."
                                "type='json_schema' with a schema."
                            ),
                            "type": "invalid_request_error",
                            "param": "response_format.type",
                            "code": "unsupported_response_format",
                        }
                    }
                },
            )
        return _ok()

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    result = await client.chat_json([{"role": "user", "content": "x"}])

    assert result.content is not None
    assert len(requests) == 2
    assert json.loads(requests[1].content)["response_format"]["type"] == "json_schema"
    assert sleep.calls == []


async def test_nested_detail_error_param_only_falls_back() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                400,
                json={
                    "detail": {
                        "error": {
                            "message": "bad request",
                            "param": "response_format.type",
                        }
                    }
                },
            )
        return _ok()

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    result = await client.chat_json([{"role": "user", "content": "x"}])

    assert result.content is not None
    assert len(requests) == 2
    assert json.loads(requests[1].content)["response_format"]["type"] == "json_schema"
    assert sleep.calls == []


async def test_nested_detail_error_non_format_param_does_not_fallback() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            400,
            json={
                "detail": {
                    "error": {
                        "message": "bad request",
                        "param": "model",
                        "code": "model_not_found",
                    }
                }
            },
        )

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    error = exc_info.value
    assert error.code == "llm_bad_request"
    assert error.detail == "http_400 model_not_found model"
    assert len(requests) == 1
    assert sleep.calls == []


async def test_nested_detail_error_redacts_provider_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "SECRET GigaChat message sk-test-client-key"

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "detail": {
                    "error": {
                        "message": secret,
                        "param": "response_format.type",
                        "code": "unsupported_response_format",
                    }
                }
            },
        )

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    with caplog.at_level(logging.DEBUG), pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    error = exc_info.value
    assert error.code == "llm_bad_request"
    assert secret not in str(error)
    assert "sk-test-client-key" not in str(error)
    assert secret not in caplog.text
    assert "sk-test-client-key" not in caplog.text
    assert sleep.calls == []


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"<html><body>Bad Request</body></html>",
    ],
)
async def test_empty_html_or_fastapi_error_body_has_status_only_detail(
    content: bytes,
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(400, content=content)

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    assert exc_info.value.code == "llm_bad_request"
    assert exc_info.value.detail == "http_400"
    assert len(requests) == 1
    assert sleep.calls == []


@pytest.mark.parametrize(
    ("body", "expected_detail"),
    [
        (
            {
                "error": {
                    "code": "unsupported format / sk-test-client-key@example.com",
                    "param": "max_tokens",
                    "message": "bad request",
                }
            },
            "http_400 max_tokens",
        ),
        (
            {
                "error": {
                    "code": "invalid_request_error",
                    "param": "model sk-test-client-key/secret",
                    "message": "bad request",
                }
            },
            "http_400 invalid_request_error",
        ),
    ],
)
async def test_unsafe_error_tokens_are_dropped_from_detail(
    body: dict[str, Any],
    expected_detail: str,
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(400, json=body)

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    error = exc_info.value
    assert error.code == "llm_bad_request"
    assert error.detail == expected_detail
    assert "sk-test" not in error.detail
    assert "unsupported format" not in error.detail
    assert len(requests) == 1
    assert sleep.calls == []


async def test_error_body_read_is_capped_at_16_kib() -> None:
    total = MAX_ERROR_BODY_BYTES + 8192
    data = (
        b'{"error":{"message":"'
        + b"x" * total
        + b'","code":"unsupported_response_format"}}'
    )
    stream = _TrackedStream(data)
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(400, stream=stream)

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    error = exc_info.value
    assert error.code == "llm_bad_request"
    assert error.status_code == 400
    assert error.detail == "http_400"
    assert stream.emitted == MAX_ERROR_BODY_BYTES
    assert len(requests) == 1
    assert sleep.calls == []


@pytest.mark.parametrize("status", [401, 403])
async def test_auth_errors_do_not_fallback_even_with_unsupported_format_body(
    status: int,
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, json=_error_body())

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    error = exc_info.value
    assert error.code == "llm_auth"
    assert error.detail == f"http_{status}"
    assert len(requests) == 1
    assert sleep.calls == []


async def test_404_does_not_fallback_even_with_unsupported_format_body() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            404,
            json=_error_body(code="model_not_found", param="model"),
        )

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    error = exc_info.value
    assert error.code == "llm_bad_request"
    assert error.detail == "http_404 model_not_found model"
    assert len(requests) == 1
    assert sleep.calls == []


@pytest.mark.parametrize(
    ("status", "expected_detail"),
    [
        (429, "rate_limited"),
        (500, "http_500"),
        (502, "http_502"),
        (503, "http_503"),
    ],
)
async def test_retryable_statuses_do_not_fallback_with_unsupported_format_body(
    status: int,
    expected_detail: str,
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, json=_error_body())

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    error = exc_info.value
    assert error.code == "llm_unavailable"
    assert error.detail == expected_detail
    assert len(requests) == 3
    assert sleep.calls == [1.0, 4.0]
    assert all(
        json.loads(request.content)["response_format"]["type"] == "json_object"
        for request in requests
    )


@pytest.mark.parametrize(
    "read_error",
    [
        httpx.ReadTimeout("slow"),
        httpx.ReadError("broken"),
    ],
)
async def test_error_body_read_failure_preserves_status_classification(
    read_error: Exception,
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(400, stream=_FailingBodyStream(read_error))

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    error = exc_info.value
    assert error.code == "llm_bad_request"
    assert error.detail == "http_400"
    assert len(requests) == 1
    assert sleep.calls == []


async def test_transient_503_inside_json_schema_mode_retries_normally() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(400, json=_error_body())
        if len(requests) in {2, 3}:
            return httpx.Response(503)
        return _ok()

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    result = await client.chat_json([{"role": "user", "content": "x"}])

    assert result.content is not None
    assert len(requests) == 4
    formats = [
        json.loads(request.content)["response_format"]["type"] for request in requests
    ]
    assert formats == [
        "json_object",
        "json_schema",
        "json_schema",
        "json_schema",
    ]
    assert sleep.calls == [1.0, 4.0]


async def test_capability_cache_hit_and_key_isolation() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = json.loads(request.content)
        if body["response_format"]["type"] == "json_object":
            return httpx.Response(400, json=_error_body())
        return _ok()

    async def call(base_url: str, model: str) -> None:
        client, sleep = _client(
            handler,
            base_url=base_url,
            model=model,
            structured_output=TEST_STRUCTURED,
        )
        result = await client.chat_json([{"role": "user", "content": "x"}])
        assert result.content is not None
        assert sleep.calls == []

    await call("https://GIGA.example.com/v1/", "giga-model")
    assert len(requests) == 2
    assert [
        json.loads(request.content)["response_format"]["type"]
        for request in requests
    ] == ["json_object", "json_schema"]

    await call("https://giga.example.com/v1/chat/completions", "giga-model")
    assert len(requests) == 3
    assert json.loads(requests[2].content)["response_format"]["type"] == "json_schema"

    await call("https://other.example.com/v1", "giga-model")
    assert len(requests) == 5
    assert [
        json.loads(request.content)["response_format"]["type"]
        for request in requests[3:]
    ] == ["json_object", "json_schema"]

    await call("https://giga.example.com/v1", "other-model")
    assert len(requests) == 7
    assert [
        json.loads(request.content)["response_format"]["type"]
        for request in requests[5:]
    ] == ["json_object", "json_schema"]


async def test_no_schema_client_fallback_is_json_object_then_none() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = json.loads(request.content)
        if "response_format" in body:
            return httpx.Response(400, json=_error_body())
        return _ok()

    client, sleep = _client(handler)
    result = await client.chat_json([{"role": "user", "content": "x"}])

    assert result.content is not None
    assert len(requests) == 2
    assert json.loads(requests[0].content)["response_format"] == {
        "type": "json_object"
    }
    assert "response_format" not in json.loads(requests[1].content)
    assert sleep.calls == []


async def test_module_chat_json_forwards_structured_output() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = json.loads(request.content)
        if body["response_format"]["type"] == "json_object":
            return httpx.Response(400, json=_error_body())
        return _ok()

    recorder = SleepRecorder()
    result = await chat_json(
        [{"role": "user", "content": "x"}],
        base_url="https://llm.example.com/v1",
        api_key="sk-test-client-key",
        transport=httpx.MockTransport(handler),
        sleep=recorder,
        structured_output=TEST_STRUCTURED,
    )
    assert result.content is not None
    assert len(requests) == 2
    assert json.loads(requests[1].content)["response_format"]["type"] == "json_schema"
    assert recorder.calls == []


async def test_error_detail_and_logs_redact_message_body_and_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_message = "SECRET_ERROR_MESSAGE prompt text sk-test-client-key"
    body = {
        "error": {
            "message": secret_message,
            "code": "invalid_request_error",
            "param": "max_tokens",
        }
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json=body)

    client, sleep = _client(handler, structured_output=TEST_STRUCTURED)
    with caplog.at_level(logging.DEBUG), pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    error = exc_info.value
    assert error.detail == "http_400 invalid_request_error max_tokens"
    assert secret_message not in str(error)
    assert "sk-test-client-key" not in str(error)
    assert secret_message not in caplog.text
    assert "sk-test-client-key" not in caplog.text
    assert sleep.calls == []

async def test_capability_cache_eviction_is_bounded_and_rediscovers() -> None:
    requests: list[tuple[str, str | None]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        response_format = body.get("response_format")
        mode = (
            response_format.get("type")
            if isinstance(response_format, dict)
            else None
        )
        requests.append((request.url.host, mode))
        if mode == "json_object":
            return httpx.Response(400, json=_error_body())
        return _ok()

    async def call(index: int) -> None:
        client, sleep = _client(
            handler,
            base_url=f"https://endpoint-{index}.example.com/v1",
            model=f"model-{index}",
            structured_output=TEST_STRUCTURED,
        )
        result = await client.chat_json([{"role": "user", "content": "x"}])
        assert result.content is not None
        assert sleep.calls == []

    for index in range(MAX_CAPABILITY_CACHE_ENTRIES + 1):
        await call(index)

    cache = client_module._structured_output_capability_cache
    assert len(cache) == MAX_CAPABILITY_CACHE_ENTRIES
    evicted_index = next(
        index
        for index in range(MAX_CAPABILITY_CACHE_ENTRIES + 1)
        if (
            f"https://endpoint-{index}.example.com/v1",
            f"model-{index}",
        )
        not in cache
    )

    before_rediscovery = len(requests)
    await call(evicted_index)
    rediscovery = requests[before_rediscovery:]
    assert rediscovery == [
        (f"endpoint-{evicted_index}.example.com", "json_object"),
        (f"endpoint-{evicted_index}.example.com", "json_schema"),
    ]
    assert len(cache) == MAX_CAPABILITY_CACHE_ENTRIES

    before_cache_hit = len(requests)
    await call(evicted_index)
    cache_hit = requests[before_cache_hit:]
    assert cache_hit == [
        (f"endpoint-{evicted_index}.example.com", "json_schema"),
    ]
    assert len(cache) == MAX_CAPABILITY_CACHE_ENTRIES


async def test_llm_egress_idna_trailing_dot_canonical_target_zero_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The exact httpx canonical host is resolved and blocked before transport."""
    transport_calls = 0
    resolver_inputs: list[tuple[str, int]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal transport_calls
        transport_calls += 1
        raise AssertionError("transport should not be called")

    async def fake_resolve(host: str, port: int) -> list[tuple[object, ...]]:
        resolver_inputs.append((host, port))
        answer = "192.168.2.10" if host == "xn--fa-hia.de." else "9.9.9.9"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (answer, port))]

    monkeypatch.setattr("scribe.egress._resolve_host", fake_resolve)
    client, sleep = _client(handler, base_url="http://faß.de./v1")
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    assert exc_info.value.code == "base_url_egress_blocked"
    assert exc_info.value.retryable is False
    assert resolver_inputs == [("xn--fa-hia.de.", 80)]
    assert transport_calls == 0
    assert sleep.calls == []


async def test_llm_egress_private_literal_zero_transport() -> None:
    """Private non-approved literal IP is blocked before any transport call."""
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise AssertionError("transport should not be called")

    client, sleep = _client(handler, base_url="http://192.168.2.1/v1")
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    error = exc_info.value
    assert error.code == "base_url_egress_blocked"
    assert error.retryable is False
    assert calls == 0
    assert sleep.calls == []


async def test_llm_egress_validates_each_retry_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Egress validation is per outbound attempt, not constructor-only."""
    validation_calls = 0
    transport_calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal transport_calls
        transport_calls += 1
        raise httpx.ConnectError("boom", request=request)

    original_assert = client_module.assert_egress_allowed

    async def spy_assert(url: str) -> None:
        nonlocal validation_calls
        validation_calls += 1
        await original_assert(url)

    monkeypatch.setattr(client_module, "assert_egress_allowed", spy_assert)

    client, sleep = _client(handler)
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    error = exc_info.value
    assert error.code == "llm_unavailable"
    assert error.retryable is True
    assert validation_calls == 3
    assert transport_calls == 3
    assert sleep.calls == [1.0, 4.0]


async def test_llm_redirect_not_followed() -> None:
    """Redirect responses are not followed; exactly one request is made."""
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            302,
            headers={"Location": "http://192.168.1.100/v1/chat/completions"},
        )

    client, sleep = _client(handler, base_url="http://127.0.0.1/v1")
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    error = exc_info.value
    assert error.code == "llm_http_302"
    assert error.retryable is False
    assert len(requests) == 1
    assert sleep.calls == []


async def test_llm_egress_loopback_allowed_preserves_auth_classification() -> None:
    """Approved loopback URL preserves auth error classification, not egress."""
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(401)

    client, sleep = _client(handler, base_url="http://127.0.0.1/v1")
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    error = exc_info.value
    assert error.code == "llm_auth"
    assert error.retryable is False
    assert len(requests) == 1
    assert sleep.calls == []


async def test_llm_egress_resolver_failure_zero_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hostname resolution failure blocks before any transport call."""
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise AssertionError("transport should not be called")

    async def fail_resolve(host: str, port: int) -> list[tuple[object, ...]]:
        raise OSError("resolution failed")

    monkeypatch.setattr("scribe.egress._resolve_host", fail_resolve)
    client, sleep = _client(handler, base_url="http://blocked-resolver.test/v1")
    with pytest.raises(LlmError) as exc_info:
        await client.chat_json([{"role": "user", "content": "x"}])

    assert exc_info.value.code == "base_url_egress_blocked"
    assert exc_info.value.retryable is False
    assert calls == 0
    assert sleep.calls == []
