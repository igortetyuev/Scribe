import asyncio
import json
import logging
import random
import threading
from collections.abc import Callable, Sequence
from typing import Any

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

import scribe.llm.proofread as proofread_module
from scribe.doc.blocks import (
    Block,
    export_markdown,
    parse_markdown,
    parse_markdown_with_env,
)
from scribe.llm.editor import (
    EDITOR_REPLY_SCHEMA,
    MAX_INPUT_DOC_CHARS,
    PROTOCOL_SUFFIX,
    build_system_prompt,
)
from scribe.llm.proofread import (
    DEFAULT_PROOFREAD_MAX_DOC_CHARS,
    EDITABLE_BLOCK_TYPES,
    MAX_TOPIC_CHARS,
    MAX_UNCERTAIN_ITEMS,
    PROOFREAD_AUTO_TEXT,
    PROOFREAD_REPLY_SCHEMA,
    PROOFREAD_STRUCTURED_OUTPUT,
    PROOFREAD_SYSTEM_PROMPT,
    PROOFREAD_TEXT,
    Proofreader,
    ProofreadOutcome,
    build_proofread_payload,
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
    api_key="sk-test-proofread-key",
    source="env",
    origin_matches=True,
    error_code=None,
)


def _blocks() -> list[Block]:
    return [
        Block(id=BLOCK_A, type="paragraph", md="Первый абзац"),
        Block(id=BLOCK_B, type="paragraph", md="Второй абзац"),
    ]


def _reply(
    operations: Sequence[dict[str, Any]],
    *,
    topic: str = "Технический документ",
    understanding: str = "Понял документ",
    uncertain: Sequence[str] = (),
    finish_reason: str | None = "stop",
) -> httpx.Response:
    content = json.dumps(
        {
            "topic": topic,
            "understanding": understanding,
            "uncertain": list(uncertain),
            "operations": list(operations),
        },
        ensure_ascii=False,
    )
    return _content_reply(content, finish_reason=finish_reason)


def _content_reply(
    content: str | None,
    *,
    finish_reason: str | None = "stop",
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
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


def _proofreader(
    handler: Callable[[httpx.Request], Any],
    *,
    credentials: LlmCredentials = FAKE_CREDENTIALS,
    sleep: SleepRecorder | None = None,
    resolver_calls: list[int] | None = None,
) -> tuple[Proofreader, SleepRecorder]:
    recorder = sleep if sleep is not None else SleepRecorder()

    async def resolver() -> LlmCredentials:
        if resolver_calls is not None:
            resolver_calls.append(1)
        return credentials

    proofreader = Proofreader(
        credentials_resolver=resolver,
        transport=httpx.MockTransport(handler),
        sleep=recorder,
    )
    return proofreader, recorder


async def _run(
    handler: Callable[[httpx.Request], Any],
    *,
    blocks: Sequence[Block] | None = None,
    settings: LlmSettings | None = None,
    title: str | None = "Test title",
    max_doc_chars: int = DEFAULT_PROOFREAD_MAX_DOC_CHARS,
    sleep: SleepRecorder | None = None,
) -> tuple[ProofreadOutcome, list[httpx.Request], SleepRecorder]:
    requests: list[httpx.Request] = []

    async def recording_handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        result = handler(request)
        if isinstance(result, httpx.Response):
            return result
        return await result

    proofreader, recorder = _proofreader(recording_handler, sleep=sleep)
    outcome = await proofreader.proofread(
        _blocks() if blocks is None else blocks,
        settings or LlmSettings(),
        title=title,
        max_doc_chars=max_doc_chars,
    )
    return outcome, requests, recorder


def _request_messages(request: httpx.Request) -> list[dict[str, Any]]:
    body = json.loads(request.content)
    messages: list[dict[str, Any]] = body["messages"]
    return messages


def _request_payload(request: httpx.Request) -> dict[str, Any]:
    messages = _request_messages(request)
    return json.loads(messages[1]["content"])


def _surrogate_reply(
    operations: Sequence[dict[str, Any]],
    *,
    topic: str,
    understanding: str = "Понял документ",
) -> httpx.Response:
    content = json.dumps(
        {
            "topic": topic,
            "understanding": understanding,
            "uncertain": [],
            "operations": list(operations),
        },
        ensure_ascii=False,
    )
    envelope = json.dumps(
        {
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ]
        },
        ensure_ascii=True,
    )
    return httpx.Response(200, content=envelope.encode("ascii"))


# --- A1: default cap -------------------------------------------------------


async def test_a1_doc_too_large_default_cap_no_resolver_or_http() -> None:
    blocks = [
        Block(id=BLOCK_A, type="paragraph", md="x" * (DEFAULT_PROOFREAD_MAX_DOC_CHARS + 1))
    ]
    calls = 0
    resolver_calls: list[int] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _reply([{"op": "noop"}])

    proofreader, _ = _proofreader(handler, resolver_calls=resolver_calls)
    outcome = await proofreader.proofread(blocks, LlmSettings())
    assert outcome.error is not None
    assert outcome.error.code == "doc_too_large"
    assert outcome.attempts == []
    assert calls == 0
    assert resolver_calls == []


# --- A2: non-editable-only document ----------------------------------------


async def test_a2_non_editable_only_document_is_noop_without_http() -> None:
    blocks = [
        Block(id=BLOCK_A, type="code", md="print('hello')"),
        Block(id=BLOCK_B, type="rule", md="---"),
    ]
    calls = 0
    resolver_calls: list[int] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _reply([{"op": "noop"}])

    proofreader, _ = _proofreader(handler, resolver_calls=resolver_calls)
    outcome = await proofreader.proofread(blocks, LlmSettings())
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "noop"
    assert calls == 0
    assert resolver_calls == []


# --- A3: missing key / origin mismatch -------------------------------------


async def test_a3_no_key_returns_key_missing_with_zero_http_calls(
    session: AsyncSession,
) -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _reply([{"op": "noop"}])

    proofreader = Proofreader(session=session, transport=httpx.MockTransport(handler))
    outcome = await proofreader.proofread(_blocks(), LlmSettings())
    assert outcome.error is not None
    assert outcome.error.code == "llm_key_missing"
    assert outcome.attempts == []
    assert calls == 0


async def test_a3_origin_mismatch_returns_key_missing_with_zero_http_calls(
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
        return _reply([{"op": "noop"}])

    proofreader = Proofreader(session=session, transport=httpx.MockTransport(handler))
    outcome = await proofreader.proofread(
        _blocks(),
        LlmSettings(base_url="https://other.example.com"),
    )
    assert outcome.error is not None
    assert outcome.error.code == "llm_key_missing"
    assert outcome.attempts == []
    assert calls == 0


# --- A4: exact noop reply ---------------------------------------------------


async def test_a4_exact_noop_reply_is_noop() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply([{"op": "noop"}])

    outcome, requests, _ = await _run(handler)
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "noop"
    assert outcome.understanding is not None
    assert outcome.understanding.startswith("Тема:")
    assert len(requests) == 1


# --- A5: valid term fix -----------------------------------------------------


async def test_a5_term_fix_in_paragraph_accepted() -> None:
    blocks = [
        Block(id=BLOCK_A, type="paragraph", md="Используем кубернетис для деплоя.")
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply(
            [{"op": "replace", "id": BLOCK_A, "md": "Используем Kubernetes для деплоя."}],
            topic="DevOps-инфраструктура",
        )

    outcome, requests, _ = await _run(handler, blocks=blocks)
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "replace"
    assert outcome.ops[0].md == "Используем Kubernetes для деплоя."
    assert outcome.topic == "DevOps-инфраструктура"
    assert outcome.understanding is not None
    assert outcome.understanding.startswith("Тема:")
    assert len(requests) == 1


# --- A6: structural ops are invalid -----------------------------------------


@pytest.mark.parametrize(
    "op",
    [
        {"op": "append", "md": "New text"},
        {"op": "delete", "id": BLOCK_A},
        {"op": "merge", "ids": [BLOCK_A, BLOCK_B], "md": "Merged"},
        {"op": "split", "id": BLOCK_A, "parts": ["One", "Two"]},
        {"op": "move", "id": BLOCK_A, "before_id": BLOCK_B},
        {"op": "insert_before", "before_id": BLOCK_B, "md": "New"},
    ],
)
async def test_a6_structural_op_is_invalid(op: dict[str, Any]) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply([op])

    outcome, requests, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert outcome.ops == []
    assert len(requests) == 2
    assert len(outcome.attempts) == 2


# --- A7: noop mixed with replace --------------------------------------------


async def test_a7_noop_mixed_with_replace_is_invalid() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply(
            [
                {"op": "noop"},
                {"op": "replace", "id": BLOCK_A, "md": "Первый абзац!"},
            ]
        )

    outcome, requests, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert len(requests) == 2


# --- A8: duplicate / unknown ids --------------------------------------------


async def test_a8_duplicate_id_is_invalid() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply(
            [
                {"op": "replace", "id": BLOCK_A, "md": "Первый абзац!"},
                {"op": "replace", "id": BLOCK_A, "md": "Первый абзац?"},
            ]
        )

    outcome, requests, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "duplicate_id" in outcome.error.detail
    assert len(requests) == 2


async def test_a8_unknown_id_is_invalid() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply([{"op": "replace", "id": "bzzzzzzz", "md": "Nope"}])

    outcome, requests, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "unknown_id" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


# --- A9: replace on non-editable block --------------------------------------


async def test_a9_replace_on_code_block_is_invalid() -> None:
    blocks = [
        Block(id=BLOCK_A, type="code", md="print('hello')"),
        Block(id=BLOCK_B, type="paragraph", md="Пояснение"),
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply([{"op": "replace", "id": BLOCK_A, "md": "print('hi')"}])

    outcome, requests, _ = await _run(handler, blocks=blocks)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "not_editable" in outcome.error.detail
    assert len(requests) == 2


# --- A10: type / heading-level change ---------------------------------------


async def test_a10_paragraph_to_heading_is_invalid() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply([{"op": "replace", "id": BLOCK_A, "md": "# Заголовок"}])

    outcome, requests, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "type_change" in outcome.error.detail
    assert len(requests) == 2


async def test_a10_heading_level_change_is_invalid() -> None:
    blocks = [Block(id=BLOCK_A, type="heading", level=2, md="## Раздел")]

    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply([{"op": "replace", "id": BLOCK_A, "md": "### Раздел"}])

    outcome, requests, _ = await _run(handler, blocks=blocks)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "level_change" in outcome.error.detail
    assert len(requests) == 2


# --- A11: replacement parses to multiple blocks ------------------------------


async def test_a11_multi_block_replacement_is_invalid() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply(
            [{"op": "replace", "id": BLOCK_A, "md": "Один абзац\n\nВторой абзац"}]  # noqa: RUF001
        )

    outcome, requests, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "structure_mismatch" in outcome.error.detail
    assert len(requests) == 2


# --- A12: digit runs ----------------------------------------------------------


async def test_a12_digit_run_changed_is_invalid() -> None:
    blocks = [Block(id=BLOCK_A, type="paragraph", md="Версия 25 вышла.")]

    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply([{"op": "replace", "id": BLOCK_A, "md": "Версия 26 вышла."}])

    outcome, requests, _ = await _run(handler, blocks=blocks)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert len(requests) == 2


async def test_a12_digit_run_removed_is_invalid() -> None:
    blocks = [Block(id=BLOCK_A, type="paragraph", md="Версия 25 вышла.")]

    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply([{"op": "replace", "id": BLOCK_A, "md": "Версия вышла."}])

    outcome, requests, _ = await _run(handler, blocks=blocks)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert len(requests) == 2


# --- A13: URLs and inline code ------------------------------------------------


async def test_a13_url_altered_is_invalid() -> None:
    blocks = [
        Block(id=BLOCK_A, type="paragraph", md="См. https://example.com/docs")
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply(
            [{"op": "replace", "id": BLOCK_A, "md": "См. https://example.com/docz"}]
        )

    outcome, requests, _ = await _run(handler, blocks=blocks)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert len(requests) == 2


async def test_a13_inline_code_altered_is_invalid() -> None:
    blocks = [
        Block(id=BLOCK_A, type="paragraph", md="Используй `kubectl apply`")
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply(
            [{"op": "replace", "id": BLOCK_A, "md": "Используй `kubectl applyy`"}]
        )

    outcome, requests, _ = await _run(handler, blocks=blocks)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert len(requests) == 2


# --- A14: edit budget ----------------------------------------------------------


async def test_a14_rewrite_beyond_edit_budget_is_invalid() -> None:
    blocks = [Block(id=BLOCK_A, type="paragraph", md="слово " * 50)]
    assert len(blocks[0].md) == 300

    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply([{"op": "replace", "id": BLOCK_A, "md": "другое " * 50}])

    outcome, requests, _ = await _run(handler, blocks=blocks)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "edit_budget" in outcome.error.detail
    assert len(requests) == 2


# --- A15: minimum budget for short blocks --------------------------------------


async def test_a15_short_block_term_fix_accepted() -> None:
    blocks = [Block(id=BLOCK_A, type="paragraph", md="кубернетис")]
    assert len(blocks[0].md) == 10

    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply([{"op": "replace", "id": BLOCK_A, "md": "Kubernetes"}])

    outcome, requests, _ = await _run(handler, blocks=blocks)
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].md == "Kubernetes"
    assert len(requests) == 1


# --- A16: length tolerance -------------------------------------------------------


async def test_a16_length_growth_beyond_both_limits_is_invalid() -> None:
    blocks = [Block(id=BLOCK_A, type="paragraph", md="x" * 200)]

    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply([{"op": "replace", "id": BLOCK_A, "md": "x" * 261}])

    outcome, requests, _ = await _run(handler, blocks=blocks)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "length_delta" in outcome.error.detail
    assert len(requests) == 2


# --- A17: identical replacements dropped ------------------------------------------


async def test_a17_identical_replacement_dropped_to_noop() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply(
            [
                {"op": "replace", "id": BLOCK_A, "md": "Первый абзац"},
                {"op": "replace", "id": BLOCK_B, "md": "Второй абзац"},
            ]
        )

    outcome, requests, _ = await _run(handler)
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "noop"
    assert len(requests) == 1


async def test_a17_identical_dropped_real_kept() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply(
            [
                {"op": "replace", "id": BLOCK_A, "md": "Первый абзац"},
                {"op": "replace", "id": BLOCK_B, "md": "Второй абзац!"},
            ]
        )

    outcome, requests, _ = await _run(handler)
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "replace"
    assert outcome.ops[0].id == BLOCK_B
    assert len(requests) == 1


@pytest.mark.parametrize(
    "new_md",
    ["one\ntwo\n", "one\r\ntwo", "\ufeffone\ntwo"],
)
async def test_a17_canonical_equivalent_replacement_dropped_to_noop(
    new_md: str,
) -> None:
    blocks = [Block(id=BLOCK_A, type="paragraph", md="one\ntwo")]

    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply([{"op": "replace", "id": BLOCK_A, "md": new_md}])

    outcome, requests, _ = await _run(handler, blocks=blocks)
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "noop"
    assert len(requests) == 1


async def test_a17_real_correction_with_noncanonical_input_keeps_one_replace() -> None:
    blocks = [Block(id=BLOCK_A, type="paragraph", md="one\ntwo")]

    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply(
            [
                {
                    "op": "replace",
                    "id": BLOCK_A,
                    "md": "\ufeffone\nthree\r\n",
                }
            ]
        )

    outcome, requests, _ = await _run(handler, blocks=blocks)
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "replace"
    assert outcome.ops[0].md == "one\nthree"
    assert len(requests) == 1


# --- A18: schema extras / missing topic ---------------------------------------------


async def test_a18_extra_key_is_invalid() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        content = json.dumps(
            {
                "topic": "Тема",
                "understanding": "Понял",
                "uncertain": [],
                "operations": [{"op": "noop"}],
                "extra": 1,
            },
            ensure_ascii=False,
        )
        return _content_reply(content)

    outcome, requests, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert len(requests) == 2


async def test_a18_missing_topic_is_invalid() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        content = json.dumps(
            {
                "understanding": "Понял",
                "uncertain": [],
                "operations": [{"op": "noop"}],
            },
            ensure_ascii=False,
        )
        return _content_reply(content)

    outcome, requests, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert len(requests) == 2


# --- A19: oversized topic / uncertain truncated ---------------------------------------


async def test_a19_oversized_topic_and_uncertain_truncated_accepted() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply(
            [{"op": "noop"}],
            topic="т" * 500,
            uncertain=[f"сомнение {i}" for i in range(30)],
        )

    outcome, requests, _ = await _run(handler)
    assert outcome.error is None
    assert outcome.topic is not None
    assert len(outcome.topic) == MAX_TOPIC_CHARS
    assert len(outcome.uncertain) == MAX_UNCERTAIN_ITEMS
    assert len(requests) == 1


# --- A20: finish_reason=length / empty / non-JSON ----------------------------------------


@pytest.mark.parametrize(
    "first_response",
    [
        _content_reply(
            json.dumps(
                {
                    "topic": "Т",  # noqa: RUF001
                    "understanding": "П",
                    "uncertain": [],
                    "operations": [{"op": "noop"}],
                },
                ensure_ascii=False,
            ),
            finish_reason="length",
        ),
        _content_reply(""),
        _content_reply(None),
        _content_reply("not json at all"),
    ],
)
async def test_a20_malformed_output_invalid_with_one_retry(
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


# --- A21: first invalid, second valid ------------------------------------------------------


async def test_a21_first_invalid_second_valid_two_attempts() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _reply([{"op": "replace", "id": "bzzzzzzz", "md": "Nope"}])
        return _reply([{"op": "replace", "id": BLOCK_A, "md": "Первый абзац!"}])

    outcome, requests, _ = await _run(handler)
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "replace"
    assert len(outcome.attempts) == 2
    assert len(requests) == 2


# --- A22: 51 operations ------------------------------------------------------------------------


async def test_a22_51_ops_is_invalid() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply([{"op": "noop"} for _ in range(51)])

    outcome, requests, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert len(requests) == 2
    assert len(outcome.attempts) == 2


# --- A23: surrogates ------------------------------------------------------------------------------


async def test_a23_surrogate_in_replacement_md_is_invalid() -> None:
    surrogate = chr(0xD800)

    async def handler(request: httpx.Request) -> httpx.Response:
        return _surrogate_reply(
            [{"op": "replace", "id": BLOCK_A, "md": "bad " + surrogate}],
            topic="ok",
        )

    outcome, requests, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert outcome.ops == []
    assert len(requests) == 2
    assert len(outcome.attempts) == 2
    assert all(surrogate not in attempt for attempt in outcome.attempts)
    assert surrogate not in (outcome.error.detail or "")


async def test_a23_surrogate_in_topic_is_invalid() -> None:
    surrogate = chr(0xD800)

    async def handler(request: httpx.Request) -> httpx.Response:
        return _surrogate_reply([{"op": "noop"}], topic="ok " + surrogate)

    outcome, requests, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert len(requests) == 2


# --- A24: transport / HTTP classifications


async def test_a24_429_retry_after_waits_and_retries() -> None:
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


async def test_a24_5xx_is_unavailable_without_contract_retry() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503)

    outcome, requests, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_unavailable"
    assert len(requests) == 3
    assert calls == 3


async def test_a24_401_is_auth_without_contract_retry() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401)

    outcome, requests, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_auth"
    assert len(requests) == 1
    assert calls == 1


async def test_a24_400_is_bad_request_without_contract_retry() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400)

    outcome, requests, _ = await _run(handler)
    assert outcome.error is not None
    assert outcome.error.code == "llm_bad_request"
    assert len(requests) == 1
    assert calls == 1


# --- A25: fixed prompt independent of user settings


async def test_a25_custom_system_prompt_does_not_change_proofread_prompt() -> None:
    captured: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return _reply([{"op": "noop"}])

    settings = LlmSettings(system_prompt="Совсем другой пользовательский промпт")
    outcome, requests, _ = await _run(handler, settings=settings)
    assert outcome.error is None
    messages = _request_messages(requests[0])
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == PROOFREAD_SYSTEM_PROMPT
    assert "Совсем другой пользовательский промпт" not in messages[0]["content"]


# --- payload shape


async def test_payload_has_no_replicas_and_correct_editable_flags() -> None:
    blocks = [
        Block(id="baaaaaaa", type="heading", level=1, md="# Заголовок"),
        Block(id="baaaaaab", type="paragraph", md="Абзац"),
        Block(id="baaaaaac", type="list", md="- пункт"),
        Block(id="baaaaaad", type="table", md="| a | b |\n| - | - |\n| 1 | 2 |"),
        Block(id="baaaaaae", type="quote", md="> цитата"),
        Block(id="baaaaaaf", type="code", md="x = 1"),
        Block(id="baaaaaag", type="rule", md="---"),
        Block(id="baaaaaah", type="html", md="<div>html</div>"),
        Block(id="baaaaaai", type="raw", md="[ref]: /url"),
    ]
    captured: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return _reply([{"op": "noop"}])

    outcome, requests, _ = await _run(handler, blocks=blocks, title="Мой документ")
    assert outcome.error is None
    payload = _request_payload(requests[0])
    assert set(payload) == {"document"}
    assert "replica" not in payload
    assert "recent_replicas" not in payload
    assert payload["document"]["title"] == "Мой документ"
    sent_blocks = payload["document"]["blocks"]
    assert [item["id"] for item in sent_blocks] == [block.id for block in blocks]
    for item, block in zip(sent_blocks, blocks, strict=True):
        assert item["type"] == block.type
        assert item["md"] == block.md
        assert item["editable"] == (block.type in EDITABLE_BLOCK_TYPES)
    assert [item["editable"] for item in sent_blocks] == [
        True,
        True,
        True,
        True,
        True,
        False,
        False,
        False,
        False,
    ]


def test_build_proofread_payload_shape() -> None:
    blocks = [Block(id=BLOCK_A, type="code", md="x = 1")]
    payload = build_proofread_payload(blocks, title=None)
    assert payload == {
        "document": {
            "title": None,
            "blocks": [
                {"id": BLOCK_A, "type": "code", "md": "x = 1", "editable": False}
            ],
        }
    }


# --- logging hygiene


async def test_caplog_contains_no_document_text_prompt_or_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_text = "УникальныйСекретныйТекстДокумента"
    blocks = [Block(id=BLOCK_A, type="paragraph", md=secret_text)]
    captured: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return _reply([{"op": "noop"}])

    with caplog.at_level(logging.DEBUG):
        outcome, _, _ = await _run(handler, blocks=blocks)
    assert outcome.error is None
    log_text = caplog.text
    assert secret_text not in log_text
    assert "кубернетис" not in log_text
    assert FAKE_CREDENTIALS.api_key is not None
    assert FAKE_CREDENTIALS.api_key not in log_text
    assert "Ты — вычитчик документов" not in log_text
    assert PROOFREAD_SYSTEM_PROMPT not in log_text


# --- A26: configurable max_doc_chars boundary


async def test_a26_max_doc_chars_1000_boundary() -> None:
    too_large_blocks = [
        Block(id=BLOCK_A, type="paragraph", md="x" * 1001)
    ]
    ok_blocks = [Block(id=BLOCK_A, type="paragraph", md="x" * 1000)]
    calls = 0
    resolver_calls: list[int] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _reply([{"op": "noop"}])

    proofreader, _ = _proofreader(handler, resolver_calls=resolver_calls)
    outcome = await proofreader.proofread(
        too_large_blocks, LlmSettings(), max_doc_chars=1000
    )
    assert outcome.error is not None
    assert outcome.error.code == "doc_too_large"
    assert calls == 0
    assert resolver_calls == []

    outcome = await proofreader.proofread(
        ok_blocks, LlmSettings(), max_doc_chars=1000
    )
    assert outcome.error is None
    assert calls == 1


# --- A27: hard clamp at MAX_INPUT_DOC_CHARS


async def test_a27_max_doc_chars_clamped_to_hard_ceiling() -> None:
    too_large_blocks = [
        Block(id=BLOCK_A, type="paragraph", md="x" * (MAX_INPUT_DOC_CHARS + 1))
    ]
    ok_blocks = [Block(id=BLOCK_A, type="paragraph", md="x" * MAX_INPUT_DOC_CHARS)]
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _reply([{"op": "noop"}])

    proofreader, _ = _proofreader(handler)
    outcome = await proofreader.proofread(
        too_large_blocks, LlmSettings(), max_doc_chars=500_000
    )
    assert outcome.error is not None
    assert outcome.error.code == "doc_too_large"
    assert calls == 0

    outcome = await proofreader.proofread(
        ok_blocks, LlmSettings(), max_doc_chars=500_000
    )
    assert outcome.error is None
    assert calls == 1


# --- release fixes F-PR-001 / F-PR-002 / F-PR-003 / F-PR-007


async def _replace_result(
    old_md: str,
    new_md: str,
    *,
    block_type: str = "paragraph",
) -> tuple[ProofreadOutcome, list[httpx.Request], SleepRecorder]:
    blocks = [Block(id=BLOCK_A, type=block_type, md=old_md)]

    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply([{"op": "replace", "id": BLOCK_A, "md": new_md}])

    return await _run(handler, blocks=blocks)


@pytest.mark.parametrize(
    ("block_type", "old_md", "new_md"),
    [
        (
            "list",
            "- Первый пункт\n  - Вложенный пункт",
            "- Первый пункт\n- Вложенный пункт",
        ),
        (
            "list",
            "- Первый пункт\n- Второй пункт\n- Третий пункт",
            "- Первый пункт\n- Третий пункт",
        ),
        (
            "list",
            "- Первый пункт\n- Второй пункт",
            "+ Первый пункт\n+ Второй пункт",
        ),
        (
            "list",
            "1. Первый пункт\n2. Второй пункт",
            "1) Первый пункт\n2) Второй пункт",
        ),
        (
            "list",
            "1. Первый пункт\n2. Второй пункт",
            "- Первый пункт\n- Второй пункт",
        ),
        (
            "list",
            "1. Первый пункт\n2. Второй пункт",
            "3. Первый пункт\n4. Второй пункт",
        ),
        (
            "list",
            "- Первый пункт\n- Второй пункт",
            "- Первый пункт\n\n- Второй пункт",
        ),
        (
            "table",
            "| Имя | Роль |\n| --- | --- |\n| Иван | Админ |\n| Пётр | Гость |",
            "| Имя | Роль |\n| --- | --- |\n| Иван | Админ |",
        ),
        (
            "table",
            "| Имя | Роль |\n| --- | --- |\n| Иван | Админ |",
            "| Имя |\n| --- |\n| Иван |",
        ),
        (
            "quote",
            "> Внешняя цитата\n> > Вложенная цитата",
            "> Внешняя цитата\n> Вложенная цитата",
        ),
        (
            "quote",
            "> Внешняя цитата",
            "> > Внешняя цитата",
        ),
        (
            "paragraph",
            "Обычный **важный** текст.",
            "Обычный важный текст.",
        ),
    ],
)
async def test_fpr001_structure_change_is_rejected(
    block_type: str,
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(
        old_md, new_md, block_type=block_type
    )
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "structure_change" in outcome.error.detail
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("old_md", "new_md"),
    [
        (
            "![alt text](https://example.com/x.png)",
            "![*alt text*](https://example.com/x.png)",
        ),
        (
            "![*alt text*](https://example.com/x.png)",
            "![alt text](https://example.com/x.png)",
        ),
    ],
)
async def test_fpr001_image_alt_inline_structure_change_rejected(
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(old_md, new_md)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "structure_change" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


async def test_fpr001_image_alt_text_correction_with_unchanged_destination_accepted() -> None:
    old_md = "![кубернетис схема](https://example.com/x.png)"
    new_md = "![Kubernetes схема](https://example.com/x.png)"
    outcome, requests, _ = await _replace_result(old_md, new_md)
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "replace"
    assert outcome.ops[0].md == new_md
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("block_type", "old_md", "new_md"),
    [
        (
            "list",
            "- Первый кубернетис\n  - Вложенный кубернетис",
            "- Первый Kubernetes\n  - Вложенный Kubernetes",
        ),
        (
            "list",
            "1. Первый кубернетис\n2. Второй кубернетис",
            "1. Первый Kubernetes\n2. Второй Kubernetes",
        ),
        (
            "table",
            "| Термин | Значение |\n| --- | --- |\n| кубернетис | система |",
            "| Термин | Значение |\n| --- | --- |\n| Kubernetes | система |",
        ),
        (
            "quote",
            "> Внешняя цитата\n> > кубернетис внутри",
            "> Внешняя цитата\n> > Kubernetes внутри",
        ),
        ("quote", "> кубернетис", "> Kubernetes"),
    ],
)
async def test_fpr001_text_correction_in_unchanged_structure_accepted(
    block_type: str,
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(
        old_md, new_md, block_type=block_type
    )
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "replace"
    assert outcome.ops[0].md == new_md
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("old_md", "new_md"),
    [
        (
            "См. HTTPS://Example.COM/Docs для деталей.",
            "См. HTTPS://Example.COM/Docz для деталей.",
        ),
        (
            "См. FtP://Files.Example.org/Path для деталей.",
            "См. FtP://Files.Example.org/path для деталей.",
        ),
        (
            "См. HTTPS://Example.COM/Docs для деталей.",
            "См. https://Example.COM/Docs для деталей.",
        ),
    ],
)
async def test_fpr002_mixed_case_bare_url_mutation_rejected(
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(old_md, new_md)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("old_md", "new_md"),
    [
        (
            "См. [документацию](https://Example.COM/docs) для деталей.",
            "См. [документацию](https://Example.COM/docz) для деталей.",
        ),
        (
            "См. [документацию](/docs/path) для деталей.",
            "См. [документацию](/docz/path) для деталей.",
        ),
        (
            "См. <HTTPS://Example.COM/Docs> для деталей.",
            "См. <HTTPS://Example.COM/Docz> для деталей.",
        ),
        (
            "![схема](/img/diagram.png)",
            "![схема](/img/diagram2.png)",
        ),
    ],
)
async def test_fpr002_markdown_link_destination_mutation_rejected(
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(old_md, new_md)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert len(requests) == 2


async def test_fpr002_multiline_inline_code_mutation_rejected() -> None:
    old_md = "Используй `kubectl apply\n--namespace prod` сейчас."
    new_md = "Используй `kubectl apply\n--namespace stage` сейчас."
    outcome, requests, _ = await _replace_result(old_md, new_md)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("old_md", "new_md"),
    [
        ("Код ``a ` b`` готов.", "Код ``a ` c`` готов."),
        ("Код `` `x` `` и `y`", "Код `` `z` `` и `y`"),
    ],
)
async def test_fpr002_multi_backtick_code_mutation_rejected(
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(old_md, new_md)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("block_type", "old_md", "new_md", "expected_detail"),
    [
        (
            "list",
            "- Alpha\n- Beta",
            "- Beta\n- Alpha",
            "structure_change",
        ),
        (
            "list",
            "- Parent\n  - Alpha\n  - Beta",
            "- Parent\n  - Beta\n  - Alpha",
            "structure_change",
        ),
        (
            "table",
            "| A | B |\n| - | - |\n| 1 | x |\n| 2 | y |",
            "| A | B |\n| - | - |\n| 2 | y |\n| 1 | x |",
            "protected_tokens",
        ),
        (
            "table",
            "| A | B |\n| - | - |\n| 1 | x |",
            "| B | A |\n| - | - |\n| x | 1 |",
            "structure_change",
        ),
        (
            "quote",
            "> Outer one\n> > Inner one",
            "> Inner one\n> > Outer one",
            "structure_change",
        ),
    ],
)
async def test_fpr001_positional_reorder_rejected(
    block_type: str,
    old_md: str,
    new_md: str,
    expected_detail: str,
) -> None:
    outcome, requests, _ = await _replace_result(
        old_md, new_md, block_type=block_type
    )
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert expected_detail in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("old_md", "new_md"),
    [
        (
            "Use [alpha](https://a.example) and [beta](https://b.example).",
            "Use [alpha](https://b.example) and [beta](https://a.example).",
        ),
        (
            "See https://a.example then https://b.example.",
            "See https://b.example then https://a.example.",
        ),
        (
            "![a](/a.png) ![b](/b.png)",
            "![a](/b.png) ![b](/a.png)",
        ),
        (
            "<https://a.example> <https://b.example>",
            "<https://b.example> <https://a.example>",
        ),
        (
            "Run `kubectl get` then `kubectl delete`.",
            "Run `kubectl delete` then `kubectl get`.",
        ),
    ],
)
async def test_fpr002_protected_token_reordering_rejected(
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(old_md, new_md)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("old_md", "new_md"),
    [
        (
            "Используй `kubectl apply\n--namespace prod` сейчас.",
            "Используй `kubectl apply --namespace prod` сейчас.",
        ),
        ("Код: ` code ` готов.", "Код: `code` готов."),
        ("Код: `` code `` готов.", "Код: ``code`` готов."),
    ],
)
async def test_fpr002_code_span_source_exactness_rejected(
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(old_md, new_md)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


async def test_fpr002_multi_backtick_delimiter_change_rejected() -> None:
    old_md = "Код ``code`` готов."
    new_md = "Код `code` готов."
    outcome, requests, _ = await _replace_result(old_md, new_md)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "structure_change" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


async def test_fpr001_kubernetes_term_correction_still_accepted() -> None:
    old_md = "Используем кубернетис для деплоя."
    new_md = "Используем Kubernetes для деплоя."
    outcome, requests, _ = await _replace_result(old_md, new_md)
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "replace"
    assert outcome.ops[0].md == new_md
    assert len(requests) == 1


async def test_fpr002_punctuation_and_term_correction_outside_protected_accepted() -> None:
    old_md = "См. HTTPS://Example.COM/Docs, затем кубернетис и `kubectl get`."
    new_md = "См. HTTPS://Example.COM/Docs, затем Kubernetes и `kubectl get`!"
    outcome, requests, _ = await _replace_result(old_md, new_md)
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "replace"
    assert outcome.ops[0].md == new_md
    assert len(requests) == 1


async def test_fpr002_punctuation_not_touching_protected_spans_accepted() -> None:
    old_md = "Запусти `kubectl get` затем проверь результат"
    new_md = "Запусти `kubectl get`, затем проверь результат!"
    outcome, requests, _ = await _replace_result(old_md, new_md)
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "replace"
    assert outcome.ops[0].md == new_md
    assert len(requests) == 1


async def test_fpr002_text_correction_outside_unchanged_link_accepted() -> None:
    old_md = "Смотри [документацию](/docs) внимательно"
    new_md = "Смотри [документацию](/docs) внимательно!"
    outcome, requests, _ = await _replace_result(old_md, new_md)
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "replace"
    assert outcome.ops[0].md == new_md
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("block_type", "old_md", "new_md"),
    [
        (
            "list",
            "- Alpha red fax\n- Alpha red boxe",
            "- Alpha red box\n- Alpha red fox",
        ),
        (
            "table",
            "| A |\n| --- |\n| Alpha red fax |\n| Alpha red boxe |",
            "| A |\n| --- |\n| Alpha red box |\n| Alpha red fox |",
        ),
        (
            "quote",
            "> Alpha red fax\n>\n> Alpha red boxe",
            "> Alpha red box\n>\n> Alpha red fox",
        ),
        (
            "quote",
            "> Alpha red fax\n> > Alpha red boxe",
            "> Alpha red box\n> > Alpha red fox",
        ),
    ],
)
async def test_fpr001_correction_plus_slot_swap_rejected(
    block_type: str,
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(
        old_md, new_md, block_type=block_type
    )
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "structure_change" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("block_type", "old_md", "new_md"),
    [
        (
            "list",
            "- Alpha red boxe\n- Alpha red fax",
            "- Alpha red box\n- Alpha red fox",
        ),
        (
            "table",
            "| A |\n| --- |\n| Alpha red boxe |\n| Alpha red fax |",
            "| A |\n| --- |\n| Alpha red box |\n| Alpha red fox |",
        ),
        (
            "quote",
            "> Alpha red boxe\n>\n> Alpha red fax",
            "> Alpha red box\n>\n> Alpha red fox",
        ),
        (
            "quote",
            "> Alpha red boxe\n> > Alpha red fax",
            "> Alpha red box\n> > Alpha red fox",
        ),
    ],
)
async def test_fpr001_similar_in_place_slot_corrections_accepted(
    block_type: str,
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(
        old_md, new_md, block_type=block_type
    )
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "replace"
    assert outcome.ops[0].md == new_md
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("old_md", "new_md"),
    [
        (
            "See [x](https://a.example) end.",
            "See [x]() https://a.example https://a.example end.",
        ),
        (
            "See ![x](https://a.example) end.",
            "See ![x]() https://a.example https://a.example end.",
        ),
    ],
)
async def test_fpr002_inline_destination_emptied_with_duplicate_url_rejected(
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(old_md, new_md)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "structure_change" in outcome.error.detail
    assert "protected_tokens" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("old_md", "new_md"),
    [
        (
            "> Visible text\n>\n> [ref]: /docs",
            "> Visible text\n>\n> [ref]: /evil",
        ),
        (
            "> Visible text\n>\n> [ref]: /docs",
            "> Visible text",
        ),
        (
            "> > Visible\n> >\n> > [ref]: /docs",
            "> > Visible\n> >\n> > [ref]: /evil",
        ),
        (
            "> > Visible\n> >\n> > [ref]: /docs",
            "> > Visible",
        ),
    ],
)
async def test_fpr002_nested_quote_reference_mutation_or_deletion_rejected(
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(
        old_md, new_md, block_type="quote"
    )
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("old_md", "new_md"),
    [
        (
            "- item\n\n  [ref]: /docs",
            "- item\n\n  [ref]: /evil",
        ),
        (
            "- item\n\n  [ref]: /docs",
            "- item",
        ),
        (
            "- item\n  - nested\n\n    [ref]: /docs",
            "- item\n  - nested\n\n    [ref]: /evil",
        ),
        (
            "- item\n  - nested\n\n    [ref]: /docs",
            "- item\n  - nested",
        ),
    ],
)
async def test_fpr002_nested_list_reference_mutation_or_deletion_rejected(
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(
        old_md, new_md, block_type="list"
    )
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("block_type", "old_md", "new_md"),
    [
        (
            "quote",
            '> Visible text\n>\n> [ref]: /docs\n>   "Title line"',
            '> Visible text\n>\n> [ref]: /evil\n>   "Title line"',
        ),
        (
            "quote",
            '> Visible text\n>\n> [ref]: /docs\n>   "Title line"',
            '> Visible text\n>\n> [ref]: /docs\n>   "Other title"',
        ),
        (
            "quote",
            '> Visible text\n>\n> [ref]: /docs\n>   "Title line"',
            "> Visible text\n>\n> [ref]: /docs",
        ),
        (
            "list",
            '- item\n\n  [ref]: /docs\n    "List title"',
            '- item\n\n  [ref]: /evil\n    "List title"',
        ),
        (
            "list",
            '- item\n\n  [ref]: /docs\n    "List title"',
            '- item\n\n  [ref]: /docs\n    "Other title"',
        ),
        (
            "list",
            '- item\n\n  [ref]: /docs\n    "List title"',
            "- item\n\n  [ref]: /docs",
        ),
    ],
)
async def test_fpr002_multiline_reference_mutation_or_continuation_deletion_rejected(
    block_type: str,
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(
        old_md, new_md, block_type=block_type
    )
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("old_md", "new_md"),
    [
        (
            "> Visible\n>\n> [ref]: /one\n> [ref]: /two",
            "> Visible\n>\n> [ref]: /two\n> [ref]: /one",
        ),
        (
            "> Visible\n>\n> [ref]: /one\n> [ref]: /two",
            "> Visible\n>\n> [ref]: /one\n> [ref]: /evil",
        ),
        (
            "> Visible\n>\n> [ref]: /one\n> [ref]: /two",
            "> Visible\n>\n> [ref]: /one",
        ),
    ],
)
async def test_fpr002_duplicate_reference_reorder_mutation_or_deletion_rejected(
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(
        old_md, new_md, block_type="quote"
    )
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("block_type", "old_md", "new_md"),
    [
        (
            "quote",
            "> Visible\n>\n> [ref]: docs/guide",
            "> Visible\n>\n> [ref]: docs/evil",
        ),
        (
            "list",
            "- item\n\n  [ref]: docs/guide",
            "- item\n\n  [ref]: docs/evil",
        ),
    ],
)
async def test_fpr002_relative_reference_destination_mutation_rejected(
    block_type: str,
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(
        old_md, new_md, block_type=block_type
    )
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


async def test_fpr002_cross_block_reference_defining_block_rewrite_rejected() -> None:
    document_md = (
        "See [documentation][ref].\n\n"
        "> Visible text\n>\n> [ref]: /docs"
    )
    blocks = parse_markdown(document_md)
    _, tokens, _ = parse_markdown_with_env(export_markdown(blocks))
    hrefs = [
        str(child.attrGet("href"))
        for token in tokens
        for child in (token.children or ())
        if child.type == "link_open"
    ]
    assert hrefs == ["/docs"]
    quote_block = next(block for block in blocks if block.type == "quote")
    new_quote_md = quote_block.md.replace("/docs", "/evil")

    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply(
            [{"op": "replace", "id": quote_block.id, "md": new_quote_md}]
        )

    outcome, requests, _ = await _run(handler, blocks=blocks)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("block_type", "old_md", "new_md"),
    [
        (
            "list",
            "- mysql\n- json",
            "- JSON\n- MySQL",
        ),
        (
            "table",
            "| A |\n| --- |\n| mysql |\n| json |",
            "| A |\n| --- |\n| JSON |\n| MySQL |",
        ),
        (
            "quote",
            "> mysql\n>\n> json",
            "> JSON\n>\n> MySQL",
        ),
    ],
)
async def test_fpr001_case_corrected_slot_swap_rejected(
    block_type: str,
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(
        old_md, new_md, block_type=block_type
    )
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "structure_change" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("old_md", "new_md"),
    [
        (
            "- mysql\n- json\n- html",
            "- JSON\n- HTML\n- MySQL",
        ),
        (
            "- my sequel\n- pie torch\n- cube control",
            "- PyTorch\n- kubectl\n- MySQL",
        ),
    ],
)
async def test_fpr001_slot_rotation_rejected(
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(
        old_md, new_md, block_type="list"
    )
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "structure_change" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("block_type", "old_md", "new_md"),
    [
        (
            "list",
            "- mysql\n- json",
            "- MySQL\n- JSON",
        ),
        (
            "table",
            "| A |\n| --- |\n| mysql |\n| json |",
            "| A |\n| --- |\n| MySQL |\n| JSON |",
        ),
        (
            "quote",
            "> mysql\n>\n> json",
            "> MySQL\n>\n> JSON",
        ),
        (
            "list",
            "- my sequel\n- pie torch\n- cube control",
            "- MySQL\n- PyTorch\n- kubectl",
        ),
    ],
)
async def test_fpr001_similar_in_place_case_and_speech_corrections_accepted(
    block_type: str,
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(
        old_md, new_md, block_type=block_type
    )
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "replace"
    assert outcome.ops[0].md == new_md
    assert len(requests) == 1


# Multi-slot expansion guard: when two or more text slots change together,
# simultaneous content expansion makes reordering ambiguous. Each changed slot
# must stay a local correction: no gained alphanumeric word tokens, and
# normalized length may grow by at most +2 chars (small punctuation/case
# allowances) and, once above +2 chars, by no more than 20%. The bounds are
# intentionally tight and conservative for short proofreading corrections.
@pytest.mark.parametrize(
    ("block_type", "old_md", "new_md"),
    [
        (
            "list",
            "- mysql\n- json",
            "- JSON format\n- MySQL database",
        ),
        (
            "table",
            "| A |\n| --- |\n| mysql |\n| json |",
            "| A |\n| --- |\n| JSON format |\n| MySQL database |",
        ),
        (
            "quote",
            "> mysql\n>\n> json",
            "> JSON format\n>\n> MySQL database",
        ),
    ],
)
async def test_fpr001_multi_slot_expansion_hiding_swap_rejected(
    block_type: str,
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(
        old_md, new_md, block_type=block_type
    )
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "structure_change" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("old_md", "new_md"),
    [
        (
            "- mysql\n- json\n- html",
            "- JSON format\n- HTML database\n- MySQL server",
        ),
        (
            "- my sequel\n- pie torch\n- cube control",
            "- MySQL support\n- PyTorch framework\n- kubectl utility",
        ),
    ],
)
async def test_fpr001_slot_rotation_with_expansion_rejected(
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(
        old_md, new_md, block_type="list"
    )
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "structure_change" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("old_md", "new_md"),
    [
        (
            "- my sequel\n- pie torch",
            "- MySQL database\n- PyTorch framework",
        ),
        (
            "- Alpha red fax\n- Beta red boxe",
            "- Alpha red format\n- Beta red database",
        ),
    ],
)
async def test_fpr001_mixed_case_speech_correction_with_expansion_rejected(
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(
        old_md, new_md, block_type="list"
    )
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "structure_change" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("old_md", "new_md"),
    [
        (
            "- json\n- html",
            "- jsonification\n- HTML",
        ),
        (
            "- mysql\n- json",
            "- MySQL database\n- JSON",
        ),
        (
            "- mysql\n- json",
            "- MySQL\u200b format\n- JSON",
        ),
        (
            "- mysql\n- json",
            "- my\u200bsqlformat\n- JSON",
        ),
    ],
)
async def test_fpr001_multi_slot_single_expansion_or_unicode_rewrite_rejected(
    old_md: str,
    new_md: str,
) -> None:
    # One expanding slot among changed slots is still ambiguous, a single
    # longer token must not hide growth, and Unicode Cf characters are removed
    # during comparison so zero-width insertion cannot bypass the bounds.
    outcome, requests, _ = await _replace_result(
        old_md, new_md, block_type="list"
    )
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "structure_change" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("block_type", "old_md", "new_md"),
    [
        (
            "list",
            "- mysql\n- json",
            "- MySQL\n- JSON",
        ),
        (
            "table",
            "| A |\n| --- |\n| mysql |\n| json |",
            "| A |\n| --- |\n| MySQL |\n| JSON |",
        ),
        (
            "quote",
            "> mysql\n>\n> json",
            "> MySQL\n>\n> JSON",
        ),
        (
            "list",
            "- my sequel\n- pie torch\n- cube control",
            "- MySQL\n- PyTorch\n- kubectl",
        ),
        (
            "list",
            "- Первый кубернетис\n  - Вложенный кубернетис",
            "- Первый Kubernetes\n  - Вложенный Kubernetes",
        ),
        (
            "table",
            "| Термин | Значение |\n| --- | --- |\n| кубернетис | система |",
            "| Термин | Значение |\n| --- | --- |\n| Kubernetes | система |",
        ),
        (
            "quote",
            "> Внешняя цитата\n> > кубернетис внутри",
            "> Внешняя цитата\n> > Kubernetes внутри",
        ),
    ],
)
async def test_fpr001_multi_slot_guard_preserves_in_place_corrections(
    block_type: str,
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(
        old_md, new_md, block_type=block_type
    )
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "replace"
    assert outcome.ops[0].md == new_md
    assert len(requests) == 1


async def test_fpr001_single_slot_expansion_is_not_blanket_banned() -> None:
    # A single changed slot cannot encode a slot swap by itself; the guard is
    # deliberately scoped to multi-slot changes.
    outcome, requests, _ = await _replace_result(
        "mysql", "MySQL database", block_type="paragraph"
    )
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "replace"
    assert outcome.ops[0].md == "MySQL database"
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("block_type", "old_md", "new_md"),
    [
        (
            "list",
            "- Alpha\n- Beta",
            "- Alpha,\n- Beta.",
        ),
        (
            "table",
            "| A |\n| --- |\n| Alpha |\n| Beta |",
            "| A |\n| --- |\n| Alpha, |\n| Beta. |",
        ),
        (
            "quote",
            "> Alpha\n>\n> Beta",
            "> Alpha,\n>\n> Beta.",
        ),
    ],
)
async def test_fpr001_multi_slot_punctuation_only_edits_accepted(
    block_type: str,
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(
        old_md, new_md, block_type=block_type
    )
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "replace"
    assert outcome.ops[0].md == new_md
    assert len(requests) == 1


def test_fpr001_multi_slot_expansion_guard_exact_bounds() -> None:
    # +2 normalized chars is allowed even when it exceeds 20% of a short slot.
    assert not proofread_module._multi_slot_expansion_inadmissible(
        "- alpha\n- beta", "- alpha!!\n- beta!!"
    )
    # > +2 chars AND > +20% is rejected.
    assert proofread_module._multi_slot_expansion_inadmissible(
        "- alpha\n- beta", "- alphaXXX\n- Beta"
    )
    # At a larger slot, > +2 chars exactly at the 20% boundary is allowed.
    assert not proofread_module._multi_slot_expansion_inadmissible(
        "- abcdefghijklmno\n- beta",
        "- abcdefghijklmnoXYZ\n- beta!",
    )


@pytest.mark.parametrize(
    ("old_md", "new_md"),
    [
        (
            "pre [x](a\\ b`c`d) post",
            "pre [x](a\\ b`evil`d) post",
        ),
        (
            "pre [x](a\\ https://a.example/d) post",
            "pre [x](a\\ https://a.example/e) post",
        ),
        (
            "pre [x](a\\ 123) post",
            "pre [x](a\\ 124) post",
        ),
        (
            "pre [outer [inner](a\\ 123) tail](b\\ https://a.example/d) post",
            "pre [outer [inner](a\\ 124) tail](b\\ https://a.example/e) post",
        ),
        (
            "pre [outer [inner](a\\ b`c`d) tail](x) post",
            "pre [outer [inner](a\\ b`evil`d) tail](x) post",
        ),
        (
            "pre [x](a(b) post",
            "pre [x](a(c) post",
        ),
    ],
)
async def test_fpr002_invalid_link_like_cannot_hide_protected_content(
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(old_md, new_md)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("old_md", "new_md"),
    [
        (
            "See [x](</a b>).",
            "See [x](/a%20b).",
        ),
        (
            "See [x](/a%25).",
            "See [x](/a%).",
        ),
        (
            "<http://a%60b%60>",
            "<http://a`b`>",
        ),
        (
            "![x](</a b>)",
            "![x](/a%20b)",
        ),
    ],
)
async def test_fpr002_raw_destination_and_autolink_source_rewrites_rejected(
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(old_md, new_md)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("old_md", "new_md"),
    [
        (
            "Call 123 then https://a.example end",
            "Call https://a.example then 123 end",
        ),
        (
            "Run 123 then `cmd` end",
            "Run `cmd` then 123 end",
        ),
    ],
)
async def test_fpr002_digit_vs_protected_reordering_rejected(
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(old_md, new_md)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("old_md", "new_md"),
    [
        (
            "https://a.example/bang!",
            "https://a.example/bang",
        ),
        (
            "https://a.example/bang,",
            "https://a.example/bang",
        ),
        (
            "https://a.example/bang:",
            "https://a.example/bang",
        ),
        (
            "https://a.example/bang!",
            "https://a.example/bang?",
        ),
        (
            "См. https://a.example/bang! дальше",
            "См. https://a.example/bang. дальше",
        ),
    ],
)
async def test_fpr002_bare_url_trailing_punctuation_is_protected_conservatively(
    old_md: str,
    new_md: str,
) -> None:
    # Punctuation immediately adjacent to a bare URL is intentionally kept
    # inside the exact protected URL span. Correcting that punctuation in the
    # same replacement is rejected rather than risking URL mutation.
    outcome, requests, _ = await _replace_result(old_md, new_md)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("old_md", "new_md"),
    [
        (
            "See example.com/docs end",
            "See example.com/evil end",
        ),
        (
            "See example.com/docs end",
            "See example.net/docs end",
        ),
        (
            "See //example.com/docs end",
            "See //example.com/evil end",
        ),
        (
            "See sub.example.co.uk/path end",
            "See sub.example.co.uk/other end",
        ),
        (
            "See localhost:8080/api end",
            "See localhost:8080/evil end",
        ),
        (
            "See 127.0.0.1:8000/api end",
            "See 127.0.0.1:8000/evil end",
        ),
        (
            "See example.com. End",
            "See example.net. End",
        ),
        (
            "See example.com/docs, end",
            "See example.com/evil, end",
        ),
        (
            "See [x](example.com/docs",
            "See [x](example.com/evil",
        ),
        (
            "pre [x](a\\ example.com/docs) post",
            "pre [x](a\\ example.com/evil) post",
        ),
    ],
)
async def test_fpr002_bare_domain_mutation_rejected(
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(old_md, new_md)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("old_md", "new_md"),
    [
        (
            "Call 123 then example.com end",
            "Call example.com then 123 end",
        ),
        (
            "Run `cmd` then example.com end",
            "Run example.com then `cmd` end",
        ),
        (
            "See example.com then `cmd` end",
            "See `cmd` then example.com end",
        ),
        (
            "See example.com then https://a.example end",
            "See https://a.example then example.com end",
        ),
    ],
)
async def test_fpr002_bare_domain_protected_event_reordering_rejected(
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(old_md, new_md)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("old_md", "new_md"),
    [
        (
            "See example.com for кубернетис details",
            "See example.com for Kubernetes details.",
        ),
        (
            "Use sub.example.co.uk/path then кубернетис",
            "Use sub.example.co.uk/path then Kubernetes!",
        ),
        (
            "Open localhost:8080 then кубернетис now",
            "Open localhost:8080 then Kubernetes now!",
        ),
        (
            "Use e.g. this кубернетис case",
            "Use e.g. this Kubernetes case!",
        ),
        (
            "См. т.е. пример кубернетис",  # noqa: RUF001
            "См. т.е. пример Kubernetes!",  # noqa: RUF001
        ),
    ],
)
async def test_fpr002_ordinary_correction_outside_unchanged_domain_accepted(
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(old_md, new_md)
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "replace"
    assert outcome.ops[0].md == new_md
    assert len(requests) == 1


async def test_fpr002_bare_domain_trailing_punctuation_is_protected_conservatively() -> None:
    # Like absolute URLs, punctuation adjacent to a bare domain-like token is
    # kept inside the protected span. Rejecting a punctuation edit there is the
    # conservative tradeoff that prevents host/path boundary ambiguity.
    outcome, requests, _ = await _replace_result(
        "See example.com. Next", "See example.com, Next"
    )
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


def test_fpr002_bare_domain_scanner_source_order_and_abbreviations() -> None:
    protected = proofread_module._protected_tokens(
        "123 example.com/docs sub.example.co.uk/path localhost:8080 456"
    )
    assert protected.bare_urls == (
        "example.com/docs",
        "sub.example.co.uk/path",
        "localhost:8080",
    )
    assert protected.inline_events == (
        (
            ("digit", "123"),
            ("domain", "example.com/docs"),
            ("domain", "sub.example.co.uk/path"),
            ("domain", "localhost:8080"),
            ("digit", "456"),
        ),
    )
    abbreviations = proofread_module._protected_tokens(
        "Use e.g. this, i.e. that, т.е. так, U.S. and Ph.D."  # noqa: RUF001
    )
    assert abbreviations.bare_urls == ()
    assert abbreviations.inline_events == ((),)


def test_fpr002_autolink_scanner_agrees_with_markdown_it() -> None:
    md = "See <http://a`b`> end."
    tokens = proofread_module.parse_markdown_tokens(md)
    inline = next(token for token in tokens if token.type == "inline")
    children = inline.children or []
    assert "code_inline" not in [child.type for child in children]
    links = [child for child in children if child.type == "link_open"]
    assert len(links) == 1
    assert links[0].markup == "autolink"
    protected = proofread_module._protected_tokens(md)
    assert protected.inline_code == ()
    assert protected.bare_urls == ()
    assert protected.destinations == (str(links[0].attrGet("href")),)
    assert protected.digits == ()
    assert proofread_module._protected_inline_tokens(md) == ((), (), ())


async def test_fpr002_autolink_with_backticks_edit_is_consistent() -> None:
    old_md = "See <http://a`b`> end."
    accepted_md = "See <http://a`b`> finish."
    outcome, requests, _ = await _replace_result(old_md, accepted_md)
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "replace"
    assert outcome.ops[0].md == accepted_md
    assert len(requests) == 1

    rejected_md = "See <http://a`c`> end."
    outcome, requests, _ = await _replace_result(old_md, rejected_md)
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "structure_change" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


@pytest.mark.parametrize(
    ("block_type", "old_md", "new_md"),
    [
        (
            "quote",
            "> Use `kubectl apply` now.",
            "> Use `kubectl delete` now.",
        ),
        (
            "list",
            "- item\n\n  Use `kubectl apply` now.",
            "- item\n\n  Use `kubectl delete` now.",
        ),
        (
            "quote",
            "> Use `kubectl apply\n> --namespace prod` now.",
            "> Use `kubectl apply\n> --namespace stage` now.",
        ),
    ],
)
async def test_fpr002_nested_inline_code_exact_slice_rejected(
    block_type: str,
    old_md: str,
    new_md: str,
) -> None:
    outcome, requests, _ = await _replace_result(
        old_md, new_md, block_type=block_type
    )
    assert outcome.error is not None
    assert outcome.error.code == "llm_invalid_output"
    assert "protected_tokens" in outcome.error.detail or "structure_change" in outcome.error.detail
    assert outcome.ops == []
    assert len(requests) == 2


def test_fpr002_inline_code_scanner_edge_cases() -> None:
    escaped = proofread_module._protected_tokens(
        "\\`not code\\` and `a` then `b`"
    )
    assert escaped.inline_code == ("`a`", "`b`")
    unclosed = proofread_module._protected_tokens(
        "Unclosed `run and ``double"
    )
    assert unclosed.inline_code == ()
    multiline = proofread_module._protected_tokens(
        "Use `line one\nline two` end."
    )
    assert multiline.inline_code == ("`line one\nline two`",)
    invalid_autolink = proofread_module._protected_tokens(
        "<javascript:a`b`>"
    )
    assert invalid_autolink.inline_code == ("`b`",)
    assert invalid_autolink.destinations == ()


async def test_fpr003_validation_off_event_loop_while_async_work_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = random.Random(2024)
    alphabet = "абвгдежзийклмнопрстуфхцчшщъыьэюя "
    old_md = (
        "Начало "
        + "".join(rng.choice(alphabet) for _ in range(16_000))
        + " конец."
    )
    new_md = old_md[:-1] + "!"
    blocks = [Block(id=BLOCK_A, type="paragraph", md=old_md)]

    async def handler(request: httpx.Request) -> httpx.Response:
        return _reply([{"op": "replace", "id": BLOCK_A, "md": new_md}])

    started = threading.Event()
    release = threading.Event()
    loop_thread = threading.get_ident()
    real_validate = proofread_module._validate_proofread_reply

    def gated_validate(result: Any, block_list: Any) -> Any:
        assert threading.get_ident() != loop_thread
        started.set()
        if not release.wait(timeout=10):
            raise AssertionError("test did not release validation")
        return real_validate(result, block_list)

    monkeypatch.setattr(
        proofread_module, "_validate_proofread_reply", gated_validate
    )
    proofreader, _ = _proofreader(handler)
    task = asyncio.create_task(proofreader.proofread(blocks, LlmSettings()))

    async def wait_for_validation() -> None:
        while not started.is_set() and not task.done():
            await asyncio.sleep(0)

    await asyncio.wait_for(wait_for_validation(), timeout=10)
    if task.done():
        release.set()
        outcome = await task
        pytest.fail(f"validation did not start in worker thread: {outcome!r}")

    marker: list[str] = []

    async def other_async_work() -> None:
        marker.append("ran")

    await asyncio.create_task(other_async_work())
    assert marker == ["ran"]
    release.set()
    outcome = await asyncio.wait_for(task, timeout=10)
    assert outcome.error is None
    assert len(outcome.ops) == 1
    assert outcome.ops[0].op == "replace"
    assert outcome.ops[0].md == new_md


# --- constants


def test_row_text_constants() -> None:
    assert PROOFREAD_TEXT == "Вычитка документа"
    assert PROOFREAD_AUTO_TEXT == "Автовычитка документа"


def test_proofread_prompt_covers_contract_requirements() -> None:
    lowered = PROOFREAD_SYSTEM_PROMPT.lower()
    for token in [
        "noop",
        "replace",
        "topic",
        "understanding",
        "uncertain",
        "50",
        "editable=false",
        "не переводи",
        "url",
        "числа",
        "распознавания речи",
        "надиктован",
        "омофон",
        "сходные по звучанию",
        "уверенно",
    ]:
        assert token in lowered


# --- A28 (editor side): protocol suffix recognition clause


def test_a28_protocol_suffix_recognition_clause_with_custom_prompt() -> None:
    composed = build_system_prompt("Мой промпт")
    assert composed.endswith(PROTOCOL_SUFFIX)
    lowered = PROTOCOL_SUFFIX.lower()
    assert "speech-recognition" in lowered
    assert "never invent content" in lowered
    assert "as heard" in lowered
    assert "only to text produced from this replica" in lowered
    assert "only to text produced from this replica" in composed.lower()

# --- structured output schema and transport fallback


def test_proofread_structured_output_schema_differs_from_editor() -> None:
    assert PROOFREAD_STRUCTURED_OUTPUT.name == "proofread_reply"
    assert PROOFREAD_STRUCTURED_OUTPUT.schema is PROOFREAD_REPLY_SCHEMA
    assert PROOFREAD_STRUCTURED_OUTPUT.strict is False
    assert PROOFREAD_REPLY_SCHEMA != EDITOR_REPLY_SCHEMA

    schema = PROOFREAD_REPLY_SCHEMA
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {
        "topic",
        "understanding",
        "uncertain",
        "operations",
    }
    assert set(schema["required"]) == {"topic", "understanding", "operations"}
    assert schema["properties"]["topic"] == {"type": "string"}
    assert schema["properties"]["understanding"] == {"type": "string"}
    assert schema["properties"]["uncertain"] == {
        "type": "array",
        "items": {"type": "string"},
    }

    operations_schema = schema["properties"]["operations"]
    assert operations_schema["type"] == "array"
    assert "minItems" not in operations_schema
    assert "maxItems" not in operations_schema
    branches = operations_schema["items"]["anyOf"]
    op_values = [branch["properties"]["op"]["enum"] for branch in branches]
    assert op_values == [["noop"], ["replace"]]
    for branch in branches:
        assert branch["type"] == "object"
        assert branch["additionalProperties"] is False
        assert "op" in branch["required"]
    replace_branch = branches[1]
    assert set(replace_branch["properties"]) == {"op", "id", "md"}
    assert set(replace_branch["required"]) == {"op", "id", "md"}


async def test_proofread_gpt2giga_fallback_uses_proofread_schema() -> None:
    calls = 0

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
        return _reply([{"op": "noop"}])

    outcome, requests, sleep = await _run(handler)

    assert outcome.error is None
    assert outcome.ops[0].op == "noop"
    assert len(outcome.attempts) == 1
    assert len(requests) == 2
    first = json.loads(requests[0].content)
    second = json.loads(requests[1].content)
    assert first["response_format"] == {"type": "json_object"}
    assert second["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "proofread_reply",
            "schema": PROOFREAD_REPLY_SCHEMA,
            "strict": False,
        },
    }
    assert first["messages"] == second["messages"]
    for field in ("model", "temperature", "max_tokens"):
        assert first[field] == second[field]
    assert sleep.calls == []


async def test_proofread_fallback_preserves_corrective_attempt_count() -> None:
    calls = 0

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
            return _reply([{"op": "replace", "id": "bzzzzzzz", "md": "Nope"}])
        return _reply([{"op": "noop"}])

    outcome, requests, sleep = await _run(handler)

    assert outcome.error is None
    assert outcome.ops[0].op == "noop"
    assert len(outcome.attempts) == 2
    assert len(requests) == 3
    assert calls == 3
    for request in requests[1:]:
        body = json.loads(request.content)
        assert body["response_format"] == {
            "type": "json_schema",
            "json_schema": {
                "name": "proofread_reply",
                "schema": PROOFREAD_REPLY_SCHEMA,
                "strict": False,
            },
        }
    retry_messages = _request_messages(requests[2])
    assert retry_messages[-1]["role"] == "user"
    assert retry_messages[-1]["content"].startswith("Ответ отклонён:")
    assert sleep.calls == []
