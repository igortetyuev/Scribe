import json
from collections.abc import Callable, Sequence
from typing import Any

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from scribe.doc.blocks import Block
from scribe.doc.ops import (
    AppendOp,
    DeleteOp,
    InsertBeforeOp,
    MergeOp,
    MoveOp,
    NoopOp,
    ReplaceOp,
    SplitOp,
)
from scribe.llm.client import MAX_RESPONSE_BYTES
from scribe.llm.editor import (
    EDITOR_REPLY_SCHEMA,
    EDITOR_STRUCTURED_OUTPUT,
    MAX_ATTEMPT_CHARS,
    MAX_INPUT_DOC_CHARS,
    MAX_UNDERSTANDING_CHARS,
    PROTOCOL_SUFFIX,
    Editor,
    EditorOutcome,
    build_system_prompt,
)
from scribe.services.settings import (
    LlmCredentials,
    LlmSettings,
    LlmUpdate,
    SettingsUpdate,
    set_llm_key,
    update_settings,
)

BLOCK_A = "baaaaaaa"
BLOCK_B = "baaaaaab"
FAKE_CREDENTIALS = LlmCredentials(
    api_key="sk-test-editor-key",
    source="env",
    origin_matches=True,
    error_code=None,
)


def _blocks() -> list[Block]:
    return [
        Block(id=BLOCK_A, type="paragraph", md="First paragraph"),
        Block(id=BLOCK_B, type="paragraph", md="Second paragraph"),
    ]


def _reply(
    operations: Sequence[dict[str, Any]],
    *,
    understanding: str = "Понял реплику",
    reasoning: str | None = None,
    finish_reason: str | None = "stop",
) -> httpx.Response:
    content = json.dumps(
        {"understanding": understanding, "operations": list(operations)},
        ensure_ascii=False,
    )
    return _content_reply(content, reasoning=reasoning, finish_reason=finish_reason)


def _content_reply(
    content: str | None,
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


def _editor(
    handler: Callable[[httpx.Request], Any],
    *,
    credentials: LlmCredentials = FAKE_CREDENTIALS,
    sleep: SleepRecorder | None = None,
    resolver_calls: list[int] | None = None,
) -> tuple[Editor, SleepRecorder]:
    recorder = sleep if sleep is not None else SleepRecorder()

    async def resolver() -> LlmCredentials:
        if resolver_calls is not None:
            resolver_calls.append(1)
        return credentials

    editor = Editor(
        credentials_resolver=resolver,
        transport=httpx.MockTransport(handler),
        sleep=recorder,
    )
    return editor, recorder


async def _run(
    handler: Callable[[httpx.Request], Any],
    *,
    blocks: Sequence[Block] | None = None,
    replica: str = "Добавь вывод",
    recent: Sequence[str] = (),
    settings: LlmSettings | None = None,
    title: str | None = "Test title",
    sleep: SleepRecorder | None = None,
) -> tuple[EditorOutcome, list[httpx.Request], SleepRecorder]:
    requests: list[httpx.Request] = []

    async def recording_handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        result = handler(request)
        if isinstance(result, httpx.Response):
            return result
        return await result

    editor, recorder = _editor(recording_handler, sleep=sleep)
    outcome = await editor.run(
        _blocks() if blocks is None else blocks,
        replica,
        recent,
        settings or LlmSettings(),
        title=title,
    )
    return outcome, requests, recorder


def _request_messages(request: httpx.Request) -> list[dict[str, Any]]:
    body = json.loads(request.content)
    messages: list[dict[str, Any]] = body["messages"]
    return messages


def _request_payload(request: httpx.Request) -> dict[str, Any]:
    messages = _request_messages(request)
    return json.loads(messages[1]["content"])


async def test_no_key_returns_key_missing_with_zero_http_calls(
    session: AsyncSession,
) -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _reply([])

    editor = Editor(session=session, transport=httpx.MockTransport(handler))
    outcome = await editor.run(_blocks(), "replica", [], LlmSettings())
    assert outcome.error is not None
    assert outcome.error.code == "llm_key_missing"
    assert outcome.attempts == []
    assert calls == 0


async def test_origin_mismatch_returns_key_missing_with_zero_http_calls(
    session: AsyncSession,
) -> None:
    await set_llm_key(session, "sk-test-origin-key")
    await update_settings(
        session,
        SettingsUpdate(llm=LlmUpdate(base_url="https://other.example.com")),
    )
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _reply([])

    editor = Editor(session=session, transport=httpx.MockTransport(handler))
    outcome = await editor.run(
        _blocks(),
        "replica",
        [],
        LlmSettings(base_url="https://other.example.com"),
    )
    assert outcome.error is not None
    assert outcome.error.code == "llm_key_missing"
    assert outcome.attempts == []
    assert calls == 0


async def test_built_in_session_bound_to_snapshot_origin_blocks_race(
    session: AsyncSession,
) -> None:
    origin_a = "https://api.deepseek.com"
    origin_b = "https://attacker.example"
    await set_llm_key(session, "sk-editor-snapshot-key")
    await update_settings(
        session,
        SettingsUpdate(llm=LlmUpdate(base_url=origin_b)),
    )
    snapshot_b = LlmSettings(base_url=origin_b)
    await update_settings(
        session,
        SettingsUpdate(llm=LlmUpdate(base_url=origin_a)),
    )
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _reply([{"op": "noop"}])

    editor = Editor(session=session, transport=httpx.MockTransport(handler))
    outcome = await editor.run(_blocks(), "replica", [], snapshot_b)
    assert outcome.error is not None
    assert outcome.error.code == "llm_key_missing"
    assert calls == 0


async def test_matching_snapshot_origin_sends_expected_bearer_key(
    session: AsyncSession,
) -> None:
    fake_key = "sk-editor-matching-key"
    await set_llm_key(session, fake_key)
    captured: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return _reply([{"op": "noop"}])

    editor = Editor(session=session, transport=httpx.MockTransport(handler))
    outcome = await editor.run(_blocks(), "replica", [], LlmSettings())
    assert outcome.error is None
    assert len(captured) == 1
    assert captured[0].headers["authorization"] == f"Bearer {fake_key}"


def _surrogate_reply(
    operations: Sequence[dict[str, Any]],
    *,
    understanding: str,
    reasoning: str | None = None,
) -> httpx.Response:
    content = json.dumps(
        {"understanding": understanding, "operations": list(operations)},
        ensure_ascii=False,
    )
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    envelope = json.dumps(
        {
            "choices": [
                {"message": message, "finish_reason": "stop"}
            ]
        },
        ensure_ascii=True,
    )
    return httpx.Response(200, content=envelope.encode("ascii"))


@pytest.mark.parametrize(
    ("understanding", "operations"),
    [
        ("ok " + chr(0xD800), [{"op": "noop"}]),
        (
            "ok",
            [{"op": "append", "md": "bad " + chr(0xD800)}],
        ),
    ],
)
async def test_surrogate_contract_output_retries_and_fails_safely(
    understanding: str, operations: list[dict[str, Any]]
) -> None:
    surrogate = chr(0xD800)

    async def handler(request: httpx.Request) -> httpx.Response:
        return _surrogate_reply(
            operations,
            understanding=understanding,
            reasoning="reason " + surrogate,
        )

    outcome, requests, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert outcome.ops == []
    assert outcome.understanding is None
    assert len(requests) == 2
    assert len(outcome.attempts) == 2
    assert all(surrogate not in attempt for attempt in outcome.attempts)
    assert all("\ufffd" in attempt for attempt in outcome.attempts)
    assert outcome.reasoning is not None
    assert surrogate not in outcome.reasoning
    assert "\ufffd" in outcome.reasoning
    assert surrogate not in outcome.error.detail


async def test_astral_unicode_operation_markdown_is_accepted() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply(
            [{"op": "append", "md": "Astral 😀 🧪 🚀"}],
            understanding="Понял 😀",
        )

    outcome, requests, _ = await _run(handler)
    assert outcome.error is None
    assert outcome.understanding == "Понял 😀"
    assert outcome.ops[0].md == "Astral 😀 🧪 🚀"
    assert len(requests) == 1


async def test_doc_too_large_makes_no_http_call_or_resolver_call() -> None:
    blocks = [
        Block(id=BLOCK_A, type="paragraph", md="x" * (MAX_INPUT_DOC_CHARS + 1))
    ]
    calls = 0
    resolver_calls: list[int] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _reply([])

    editor, _ = _editor(handler, resolver_calls=resolver_calls)
    outcome = await editor.run(blocks, "replica", [], LlmSettings())
    assert outcome.error is not None
    assert outcome.error.code == "doc_too_large"
    assert outcome.attempts == []
    assert calls == 0
    assert resolver_calls == []


async def test_success_payload_prompt_suffix_and_reasoning() -> None:
    captured: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return _reply(
            [{"op": "append", "md": "New conclusion"}],
            understanding="Понял",
            reasoning="internal reasoning",
        )

    settings = LlmSettings(
        system_prompt="Custom user-editable prompt",
        context_replicas=2,
    )
    outcome, requests, _ = await _run(
        handler,
        replica="Добавь вывод",
        recent=["old-1", "old-2", "old-3"],
        settings=settings,
        title="My title",
    )

    assert outcome.error is None
    assert outcome.understanding == "Понял"
    assert outcome.reasoning == "internal reasoning"
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "append"
    assert len(outcome.attempts) == 1
    assert len(requests) == 1

    messages = _request_messages(requests[0])
    assert messages[0]["role"] == "system"
    system_prompt = messages[0]["content"]
    assert system_prompt.startswith("Custom user-editable prompt")
    assert system_prompt.endswith(PROTOCOL_SUFFIX)
    assert PROTOCOL_SUFFIX in system_prompt

    payload = _request_payload(requests[0])
    assert set(payload) == {"document", "recent_replicas", "replica"}
    assert payload["document"]["title"] == "My title"
    assert payload["document"]["blocks"] == [
        {"id": BLOCK_A, "type": "paragraph", "md": "First paragraph"},
        {"id": BLOCK_B, "type": "paragraph", "md": "Second paragraph"},
    ]
    assert payload["recent_replicas"] == ["old-2", "old-3"]
    assert payload["replica"] == "Добавь вывод"


def test_protocol_suffix_specifies_full_contract() -> None:
    expected_tokens = [
        "JSON",
        '"understanding"',
        '"operations"',
        "noop",
        "append",
        "insert_before",
        "replace",
        "delete",
        "merge",
        "split",
        "move",
        "server block ids",
        "50",
        "no markdown fences",
        "no explanatory text",
        "speech-recognition",
        "never invent content",
        "as heard",
        "only to text produced from this replica",
    ]
    lowered = PROTOCOL_SUFFIX.lower()
    for token in expected_tokens:
        assert token.lower() in lowered
    assert build_system_prompt("custom").endswith(PROTOCOL_SUFFIX)
    assert build_system_prompt("custom") == f"custom\n\n{PROTOCOL_SUFFIX}"


async def test_recent_replicas_capped_at_three_by_default() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply([{"op": "noop"}])

    outcome, requests, _ = await _run(
        handler,
        recent=["r1", "r2", "r3", "r4", "r5"],
        settings=LlmSettings(context_replicas=3),
    )
    assert outcome.error is None
    payload = _request_payload(requests[0])
    assert payload["recent_replicas"] == ["r3", "r4", "r5"]


@pytest.mark.parametrize(
    "error_factory",
    [
        lambda request: httpx.ConnectError("boom", request=request),
        lambda request: httpx.ReadTimeout("slow", request=request),
    ],
)
async def test_connect_error_and_timeout_are_unavailable_with_three_attempts(
    error_factory: Callable[[httpx.Request], Exception],
) -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise error_factory(request)

    sleep = SleepRecorder()
    outcome, requests, _ = await _run(handler, sleep=sleep)
    assert outcome.error is not None
    assert outcome.error.code == "llm_unavailable"
    assert outcome.attempts == []
    assert calls == 3
    assert len(requests) == 3
    assert sleep.calls == [1.0, 4.0]


async def test_429_retry_after_waits_and_retries() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "2"})
        return _reply([{"op": "noop"}])

    sleep = SleepRecorder()
    outcome, requests, _ = await _run(handler, sleep=sleep)
    assert outcome.error is None
    assert outcome.ops[0].op == "noop"
    assert len(requests) == 2
    assert sleep.calls == [2.0]


async def test_non_retryable_http_error_has_no_contract_retry() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401)

    outcome, requests, sleep = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_auth"
    assert len(requests) == 1
    assert calls == 1
    assert sleep.calls == []


@pytest.mark.parametrize(
    "first_response",
    [
        httpx.Response(200, content=b"not a json envelope"),
        httpx.Response(200, json={"choices": []}),
    ],
)
async def test_protocol_error_gets_one_contract_retry(
    first_response: httpx.Response,
) -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return first_response
        return _reply([{"op": "append", "md": "Recovered"}])

    outcome, requests, _ = await _run(handler)
    assert outcome.error is None
    assert outcome.ops[0].op == "append"
    assert len(requests) == 2
    second_messages = _request_messages(requests[1])
    assert second_messages[-1]["role"] == "user"
    assert second_messages[-1]["content"].startswith("Ответ отклонён:")
    assert second_messages[-1]["content"].endswith("Верни исправленный JSON.")


async def test_protocol_error_twice_stores_two_attempts() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, content=b"not a json envelope")

    outcome, requests, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_protocol"
    assert len(requests) == 2
    assert len(outcome.attempts) == 2


async def test_body_over_1mb_protocol_error_has_no_retry() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, content=b"x" * (MAX_RESPONSE_BYTES + 1))

    outcome, requests, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_protocol"
    assert outcome.error.detail == "response_too_large"
    assert len(requests) == 1
    assert calls == 1


@pytest.mark.parametrize(
    "first_response",
    [
        _content_reply(""),
        _content_reply(None),
        _content_reply(
            '{"understanding":"x","operations":[]}',
            finish_reason="length",
        ),
    ],
)
async def test_empty_null_or_length_is_invalid_output_with_one_retry(
    first_response: httpx.Response,
) -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return first_response
        return _reply([{"op": "noop"}])

    outcome, requests, _ = await _run(handler)
    assert outcome.error is None
    assert outcome.ops[0].op == "noop"
    assert len(requests) == 2
    last_message = _request_messages(requests[1])[-1]
    assert last_message["role"] == "user"
    assert last_message["content"].startswith("Ответ отклонён:")
    assert last_message["content"].endswith("Верни исправленный JSON.")


@pytest.mark.parametrize("first_content", ["", None])
async def test_empty_or_null_content_twice_fails_invalid_output(
    first_content: str | None,
) -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _content_reply(first_content)

    outcome, requests, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert len(requests) == 2
    assert len(outcome.attempts) == 2


async def test_invalid_json_then_valid_is_applied() -> None:
    calls = 0
    invalid_raw = '{"understanding": "oops", "operations": ['

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _content_reply(invalid_raw)
        return _reply([{"op": "replace", "id": BLOCK_A, "md": "Updated"}])

    outcome, requests, _ = await _run(handler)
    assert outcome.error is None
    assert outcome.understanding == "Понял реплику"
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "replace"
    assert outcome.attempts == [invalid_raw, outcome.attempts[1]]
    assert len(outcome.attempts) == 2
    assert len(requests) == 2
    retry_messages = _request_messages(requests[1])
    assert retry_messages[-2] == {"role": "assistant", "content": invalid_raw}
    assert retry_messages[-1]["role"] == "user"
    assert retry_messages[-1]["content"].startswith("Ответ отклонён:")
    assert retry_messages[-1]["content"].endswith("Верни исправленный JSON.")


async def test_unknown_id_twice_fails_document_unchanged_two_attempts() -> None:
    blocks = _blocks()
    before = [block.model_dump() for block in blocks]
    unknown_op = [{"op": "replace", "id": "bzzzzzzz", "md": "Nope"}]
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _reply(unknown_op, understanding="Should not commit")

    outcome, requests, _ = await _run(handler, blocks=blocks)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "unknown_id" in outcome.error.detail
    assert outcome.ops == []
    assert outcome.understanding is None
    assert len(outcome.attempts) == 2
    assert len(requests) == 2
    assert [block.model_dump() for block in blocks] == before


async def test_over_50_ops_is_invalid_output_with_one_retry() -> None:
    calls = 0
    too_many = [{"op": "noop"} for _ in range(51)]

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _reply(too_many)

    outcome, requests, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert len(requests) == 2
    assert len(outcome.attempts) == 2


async def test_over_50_ops_then_valid_recovers() -> None:
    calls = 0
    too_many = [{"op": "noop"} for _ in range(51)]

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _reply(too_many)
        return _reply([{"op": "noop"}])

    outcome, requests, _ = await _run(handler)
    assert outcome.error is None
    assert outcome.ops[0].op == "noop"
    assert len(requests) == 2


async def test_understanding_over_1000_chars_is_truncated() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply([{"op": "noop"}], understanding="x" * 1500)

    outcome, requests, _ = await _run(handler)
    assert outcome.error is None
    assert outcome.understanding is not None
    assert len(outcome.understanding) == MAX_UNDERSTANDING_CHARS
    assert len(requests) == 1


async def test_attempts_are_truncated_to_32kb() -> None:
    huge_invalid = "{" + "x" * (MAX_ATTEMPT_CHARS + 5000)

    async def handler(request: httpx.Request) -> httpx.Response:
        return _content_reply(huge_invalid)

    outcome, _, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert len(outcome.attempts) == 2
    assert all(len(attempt) <= MAX_ATTEMPT_CHARS for attempt in outcome.attempts)
    assert outcome.attempts[0] == huge_invalid[:MAX_ATTEMPT_CHARS]


async def test_unknown_op_is_invalid_output_and_dry_run_fails_safely() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _reply([{"op": "explode"}])

    outcome, requests, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert outcome.ops == []
    assert len(requests) == 2
    assert len(outcome.attempts) == 2


async def test_missing_operations_field_is_invalid_output() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _content_reply('{"understanding":"only understanding"}')

    outcome, requests, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert len(requests) == 2


async def test_empty_operations_then_valid_recovers() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _reply([])
        return _reply([{"op": "noop"}])

    outcome, requests, _ = await _run(handler)
    assert outcome.error is None
    assert outcome.ops[0].op == "noop"
    assert len(outcome.attempts) == 2
    assert len(requests) == 2
    retry_messages = _request_messages(requests[1])
    assert retry_messages[-2]["role"] == "assistant"
    assert retry_messages[-1]["role"] == "user"
    assert retry_messages[-1]["content"].startswith("Ответ отклонён:")
    assert retry_messages[-1]["content"].endswith("Верни исправленный JSON.")


async def test_empty_operations_twice_fails_document_unchanged() -> None:
    blocks = _blocks()
    before = [block.model_dump() for block in blocks]

    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply([], understanding="No operations returned")

    outcome, requests, _ = await _run(handler, blocks=blocks)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert outcome.ops == []
    assert outcome.understanding is None
    assert len(outcome.attempts) == 2
    assert len(requests) == 2
    assert [block.model_dump() for block in blocks] == before

def test_editor_structured_output_schema_matches_operation_union() -> None:
    assert EDITOR_STRUCTURED_OUTPUT.name == "editor_reply"
    assert EDITOR_STRUCTURED_OUTPUT.schema is EDITOR_REPLY_SCHEMA
    assert EDITOR_STRUCTURED_OUTPUT.strict is False

    schema = EDITOR_REPLY_SCHEMA
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {"understanding", "operations"}
    assert set(schema["required"]) == {"understanding", "operations"}
    assert schema["properties"]["understanding"] == {"type": "string"}

    operations_schema = schema["properties"]["operations"]
    assert operations_schema["type"] == "array"
    assert "minItems" not in operations_schema
    assert "maxItems" not in operations_schema
    branches = operations_schema["items"]["anyOf"]
    expected_classes = {
        "noop": NoopOp,
        "append": AppendOp,
        "insert_before": InsertBeforeOp,
        "replace": ReplaceOp,
        "delete": DeleteOp,
        "merge": MergeOp,
        "split": SplitOp,
        "move": MoveOp,
    }
    branch_by_op: dict[str, dict[str, Any]] = {}
    for branch in branches:
        op_values = branch["properties"]["op"]["enum"]
        assert len(op_values) == 1
        op_name = op_values[0]
        assert op_name not in branch_by_op
        branch_by_op[op_name] = branch
    assert set(branch_by_op) == set(expected_classes)

    for op_name, op_cls in expected_classes.items():
        branch = branch_by_op[op_name]
        assert branch["type"] == "object"
        assert branch["additionalProperties"] is False
        assert set(branch["properties"]) == set(op_cls.model_fields)
        optional_fields = {
            name
            for name, field_info in op_cls.model_fields.items()
            if name != "op" and not field_info.is_required()
        }
        assert set(branch.get("required", [])) == (
            set(op_cls.model_fields) - optional_fields
        )
        for name in optional_fields:
            assert {"type": "null"} in branch["properties"][name]["anyOf"]
        assert "minItems" not in branch["properties"].get("ids", {})
        assert "minItems" not in branch["properties"].get("parts", {})


async def test_editor_gpt2giga_fallback_and_corrective_attempt_independence() -> None:
    calls = 0
    invalid_raw = '{"understanding": "oops", "operations": ['

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "code": "unsupported_response_format",
                        "param": "response_format.type",
                        "message": "response_format.type is not supported",
                    }
                },
            )
        if calls == 2:
            return _content_reply(invalid_raw)
        return _reply([{"op": "noop"}])

    outcome, requests, sleep = await _run(handler)

    assert outcome.error is None
    assert outcome.ops[0].op == "noop"
    assert len(outcome.attempts) == 2
    assert outcome.attempts[0] == invalid_raw
    assert len(requests) == 3
    assert calls == 3

    first = json.loads(requests[0].content)
    second = json.loads(requests[1].content)
    third = json.loads(requests[2].content)
    assert first["response_format"] == {"type": "json_object"}
    expected_schema_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "editor_reply",
            "schema": EDITOR_REPLY_SCHEMA,
            "strict": False,
        },
    }
    assert second["response_format"] == expected_schema_format
    assert third["response_format"] == expected_schema_format
    assert first["messages"] == second["messages"]
    for field in ("model", "temperature", "max_tokens"):
        assert first[field] == second[field] == third[field]
    assert _request_messages(requests[2])[-1]["role"] == "user"
    assert _request_messages(requests[2])[-1]["content"].startswith("Ответ отклонён:")
    assert sleep.calls == []
