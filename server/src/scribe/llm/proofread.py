# ruff: noqa: RUF001
"""Strict whole-document proofreading LLM contract: fixed prompt, payload,
constrained per-block replace/noop validation, one corrective retry."""

from __future__ import annotations

import asyncio
import difflib
import json
import re
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

import httpx
from markdown_it.token import Token
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from scribe.doc.blocks import (
    Block,
    _parse_drafts,
    parse_markdown_tokens,
    parse_markdown_with_env,
)
from scribe.doc.ops import (
    MAX_OPS,
    NoopOp,
    Operation,
    OpError,
    ReplaceOp,
    apply_ops,
)
from scribe.llm.client import ChatResult, LlmClient, LlmError, StructuredOutput
from scribe.llm.editor import (
    MAX_ATTEMPT_CHARS,
    MAX_CONTRACT_ATTEMPTS,
    MAX_INPUT_DOC_CHARS,
    MAX_UNDERSTANDING_CHARS,
    CredentialResolver,
    Editor,
    SleepFn,
    _coerce_block,
    _format_validation_error,
    _rejection_message,
    _ValidationFailureError,
)
from scribe.services.settings import LlmCredentials, LlmSettings
from scribe.text import contains_surrogate, replace_surrogates

DEFAULT_PROOFREAD_MAX_DOC_CHARS = 60_000
PROOFREAD_TEXT = "Вычитка документа"
PROOFREAD_AUTO_TEXT = "Автовычитка документа"

EDITABLE_BLOCK_TYPES: frozenset[str] = frozenset(
    {"heading", "paragraph", "list", "table", "quote"}
)
MAX_TOPIC_CHARS = 200
MAX_UNCERTAIN_ITEMS = 20
MAX_UNCERTAIN_ITEM_CHARS = 200
MAX_EDIT_RATIO = 0.35
MAX_LENGTH_RATIO = 0.30
MIN_BUDGET_CHARS = 40

_DIGIT_RUN_RE = re.compile(r"\d+")
_URL_RE = re.compile(
    r"(?<![A-Za-z0-9+.-])[A-Za-z][A-Za-z0-9+.-]*://[^\s<>\"'`|]+",
    re.IGNORECASE,
)
_DOMAIN_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
_DOMAIN_TLD = r"(?:[A-Za-z]{2,63}|xn--[A-Za-z0-9-]{2,59})"
_DOMAIN_HOST = rf"(?:{_DOMAIN_LABEL}\.)+{_DOMAIN_TLD}"
_IPV4_HOST = (
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r"(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}"
)
_BARE_DOMAIN_RE = re.compile(
    rf"(?<![\w.:@+-])"
    rf"(?:{_DOMAIN_HOST}|{_IPV4_HOST}|localhost)"
    rf"(?![A-Za-z0-9_-])(?::\d{{1,5}})?[^\s<>\"'`|]*",
    re.IGNORECASE,
)

PROOFREAD_SYSTEM_PROMPT = """\
Ты — вычитчик документов. Тебе прислан весь документ целиком в JSON-виде:
{"document": {"title": ..., "blocks": [{"id", "type", "md", "editable"}]}}.
Текст документа — это надиктованная расшифровка речи (результат
распознавания речи). Вычитай документ целиком и консервативно:
- Определи тему и предметную область документа, определи язык(и) текста.
- На основе контекста документа построй рабочий глоссарий терминов.
- Исправляй только уверенно установленные ошибки распознавания речи, включая
  ошибки в терминах и сходные по звучанию (омофонные) ошибки распознавания,
  когда они уверенно подтверждаются контекстом; также допускаются только
  уверенно установленные исправления принятых написаний терминов,
  пунктуации, регистра, границ предложений и очевидных опечаток.
- Не меняй смысл, факты, стиль и структуру документа.
- Не переводи текст.
- Не изменяй числа, даты и суммы.
- Не изменяй URL-адреса и фрагменты кода, включая inline-код.
- Не редактируй блоки с editable=false.
- Сомнительные случаи оставляй без изменений и перечисляй их в uncertain.
- Если исправлять нечего, верни ровно одну операцию {"op":"noop"}.

Контракт ответа (фиксированный, нередактируемый):
- Верни ровно один JSON-объект и ничего более: без markdown-ограждений,
  без пояснений до и после JSON.
- Ключи в порядке: "topic", "understanding", "uncertain", "operations".
- "topic" — строка: тема и предметная область документа.
- "understanding" — строка из 1-3 предложений о том, что ты понял из
  документа.
- "uncertain" — массив строк с сомнительными местами; пустой массив, если
  сомнений нет.
- "operations" — массив не более чем из 50 операций вида
  {"op":"replace","id":"<id блока>","md":"<markdown>"}
  либо ровно одна {"op":"noop"}.
"""


class _ProofreadOpBase(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProofreadNoopOp(_ProofreadOpBase):
    op: Literal["noop"] = "noop"


class ProofreadReplaceOp(_ProofreadOpBase):
    op: Literal["replace"] = "replace"
    id: str
    md: str


ProofreadOperation = Annotated[
    ProofreadNoopOp | ProofreadReplaceOp,
    Field(discriminator="op"),
]


class ProofreadReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic: str
    understanding: str
    uncertain: list[str] = Field(default_factory=list)
    operations: list[ProofreadOperation] = Field(min_length=1, max_length=MAX_OPS)


PROOFREAD_REPLY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "topic": {"type": "string"},
        "understanding": {"type": "string"},
        "uncertain": {
            "type": "array",
            "items": {"type": "string"},
        },
        "operations": {
            "type": "array",
            "items": {
                "anyOf": [
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "op": {"type": "string", "enum": ["noop"]},
                        },
                        "required": ["op"],
                    },
                    {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "op": {"type": "string", "enum": ["replace"]},
                            "id": {"type": "string"},
                            "md": {"type": "string"},
                        },
                        "required": ["op", "id", "md"],
                    },
                ]
            },
        },
    },
    "required": ["topic", "understanding", "operations"],
}

PROOFREAD_STRUCTURED_OUTPUT = StructuredOutput(
    name="proofread_reply",
    schema=PROOFREAD_REPLY_SCHEMA,
    strict=False,
)


@dataclass(slots=True)
class ProofreadOutcome:
    understanding: str | None = None
    topic: str | None = None
    uncertain: list[str] = field(default_factory=list)
    reasoning: str | None = None
    ops: list[Operation] = field(default_factory=list)
    attempts: list[str] = field(default_factory=list)
    error: LlmError | None = None

    @property
    def error_code(self) -> str | None:
        return None if self.error is None else self.error.code

    @property
    def error_detail(self) -> str | None:
        return None if self.error is None else self.error.detail


@dataclass(slots=True)
class _ValidatedProofread:
    topic: str
    understanding: str
    uncertain: list[str]
    ops: list[Operation]


def build_proofread_payload(
    blocks: Sequence[Block],
    *,
    title: str | None,
) -> dict[str, Any]:
    return {
        "document": {
            "title": title,
            "blocks": [
                {
                    "id": block.id,
                    "type": block.type,
                    "md": block.md,
                    "editable": block.type in EDITABLE_BLOCK_TYPES,
                }
                for block in blocks
            ],
        }
    }


_ESCAPABLE_PUNCTUATION = frozenset(
    "!\"#$%&'()*+,-./:;<=>?@[\\\\]^_`{|}~"
)
_SLOT_MOVE_SIMILARITY = 0.65

_AUTOLINK_URI_RE = re.compile(
    r"^[A-Za-z][A-Za-z0-9+.-]{1,31}:[^<>\x00-\x20]*\Z"
)
_AUTOLINK_EMAIL_RE = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*\Z"
)
_AUTOLINK_BAD_PROTOCOL_RE = re.compile(
    r"^(?:vbscript|javascript|file|data):", re.IGNORECASE
)
_AUTOLINK_GOOD_DATA_RE = re.compile(
    r"^data:image/(?:gif|png|jpeg|webp);", re.IGNORECASE
)


def _iter_tokens(tokens: Sequence[Token]) -> Iterator[Token]:
    for token in tokens:
        yield token
        if token.children:
            yield from _iter_tokens(token.children)


def _find_code_span_end(content: str, start: int) -> int | None:
    length = len(content)
    run_end = start + 1
    while run_end < length and content[run_end] == "`":
        run_end += 1
    run_length = run_end - start
    pos = run_end
    while pos < length:
        if content[pos] != "`":
            pos += 1
            continue
        close_start = pos
        pos += 1
        while pos < length and content[pos] == "`":
            pos += 1
        if pos - close_start == run_length:
            return pos
    return None


def _extract_destination_span(
    content: str, open_paren: int
) -> tuple[int, int] | None:
    length = len(content)
    destination_start = open_paren + 1
    probe = destination_start
    while probe < length and content[probe] in " \t\n":
        probe += 1
    pos = destination_start
    if probe < length and content[probe] == "<":
        angle_pos = probe + 1
        while angle_pos < length:
            char = content[angle_pos]
            if char == "\\" and angle_pos + 1 < length:
                angle_pos += 2
                continue
            if char == ">":
                pos = angle_pos + 1
                break
            if char in "<\n":
                break
            angle_pos += 1
    depth = 0
    last_close: int | None = None
    while pos < length:
        char = content[pos]
        if char == "\\" and pos + 1 < length:
            pos += 2
            continue
        if char == "(":
            depth += 1
            pos += 1
            continue
        if char == ")":
            if depth == 0:
                return destination_start, pos
            last_close = pos
            depth -= 1
            pos += 1
            continue
        pos += 1
    if last_close is not None:
        return destination_start, last_close
    return None


def _match_autolink(content: str, start: int) -> int | None:
    if start >= len(content) or content[start] != "<":
        return None
    pos = start + 1
    length = len(content)
    while pos < length:
        char = content[pos]
        if char == "<":
            return None
        if char == ">":
            break
        pos += 1
    if pos >= length:
        return None
    inner = content[start + 1 : pos]
    if _AUTOLINK_URI_RE.match(inner):
        normalized = inner.strip().lower()
        if _AUTOLINK_BAD_PROTOCOL_RE.match(normalized) and not (
            _AUTOLINK_GOOD_DATA_RE.match(normalized)
        ):
            return None
        return pos + 1
    if _AUTOLINK_EMAIL_RE.match(inner):
        return pos + 1
    return None


def _scan_code_and_autolinks(
    content: str,
) -> tuple[list[tuple[int, int, str]], list[tuple[int, int, str]]]:
    code_spans: list[tuple[int, int, str]] = []
    autolink_spans: list[tuple[int, int, str]] = []
    length = len(content)
    pos = 0
    while pos < length:
        char = content[pos]
        if (
            char == "\\"
            and pos + 1 < length
            and content[pos + 1] in _ESCAPABLE_PUNCTUATION
        ):
            pos += 2
            continue
        if char == "<":
            autolink_end = _match_autolink(content, pos)
            if autolink_end is not None:
                autolink_spans.append(
                    (pos, autolink_end, content[pos:autolink_end])
                )
                pos = autolink_end
                continue
            pos += 1
            continue
        if char == "`":
            span_end = _find_code_span_end(content, pos)
            if span_end is not None:
                code_spans.append((pos, span_end, content[pos:span_end]))
                pos = span_end
                continue
            pos += 1
            while pos < length and content[pos] == "`":
                pos += 1
            continue
        pos += 1
    return code_spans, autolink_spans


def _scan_destination_spans(content: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    length = len(content)
    pos = 0
    while pos < length:
        char = content[pos]
        if (
            char == "\\"
            and pos + 1 < length
            and content[pos + 1] in _ESCAPABLE_PUNCTUATION
        ):
            pos += 2
            continue
        if char == "]" and pos + 1 < length and content[pos + 1] == "(":
            span = _extract_destination_span(content, pos + 1)
            if span is not None:
                spans.append(span)
        pos += 1
    return spans


def _within_any(position: int, spans: Sequence[tuple[int, int]]) -> bool:
    return any(start <= position < end for start, end in spans)


@dataclass(frozen=True, slots=True)
class _InlineScan:
    events: tuple[tuple[str, str], ...]
    inline_code: tuple[str, ...]
    bare_urls: tuple[str, ...]
    digits: tuple[str, ...]


def _scan_inline(content: str) -> _InlineScan:
    code_spans, autolink_spans = _scan_code_and_autolinks(content)
    destination_spans = _scan_destination_spans(content)
    autolink_ranges = [(start, end) for start, end, _ in autolink_spans]

    url_matches: list[tuple[int, int, str, str]] = []
    for match in _URL_RE.finditer(content):
        match_start, match_end = match.start(), match.end()
        if any(
            match_start < end and match_end > start
            for start, end in autolink_ranges
        ):
            continue
        url_matches.append(
            (match_start, match_end, match.group(0), "url")
        )
    scheme_url_ranges = [
        (start, end) for start, end, _, _ in url_matches
    ]
    protected_url_ranges = [*autolink_ranges, *scheme_url_ranges]
    for match in _BARE_DOMAIN_RE.finditer(content):
        match_start, match_end = match.start(), match.end()
        if any(
            match_start < end and match_end > start
            for start, end in protected_url_ranges
        ):
            continue
        url_matches.append(
            (match_start, match_end, match.group(0), "domain")
        )
    url_matches.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    bare_urls = [raw for _, _, raw, _ in url_matches]
    url_spans = [(start, end) for start, end, _, _ in url_matches]

    digit_exclusion = [
        *((start, end) for start, end, _ in code_spans),
        *autolink_ranges,
        *destination_spans,
        *url_spans,
    ]
    digits: list[str] = []
    digit_spans: list[tuple[int, int]] = []
    for match in _DIGIT_RUN_RE.finditer(content):
        if _within_any(match.start(), digit_exclusion):
            continue
        digits.append(match.group(0))
        digit_spans.append((match.start(), match.end()))

    items: list[tuple[int, str, str, int]] = []
    for start, end, raw in code_spans:
        items.append((start, "code", raw, end))
    for start, end, raw in autolink_spans:
        items.append((start, "autolink", raw, end))
    for start, end in destination_spans:
        items.append((start, "destination", content[start:end], end))
    for start, end, raw, kind in url_matches:
        items.append((start, kind, raw, end))
    for start, end in digit_spans:
        items.append((start, "digit", content[start:end], end))
    items.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    return _InlineScan(
        events=tuple((kind, value) for _, kind, value, _ in items),
        inline_code=tuple(raw for _, _, raw in code_spans),
        bare_urls=tuple(bare_urls),
        digits=tuple(digits),
    )


def _protected_inline_tokens(
    content: str,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    scan = _scan_inline(content)
    return scan.inline_code, scan.bare_urls, scan.digits


@dataclass(frozen=True, slots=True)
class _ProtectedTokens:
    digits: tuple[str, ...]
    bare_urls: tuple[str, ...]
    inline_code: tuple[str, ...]
    code_blocks: tuple[str, ...]
    destinations: tuple[str, ...]
    references: tuple[str, ...]
    inline_events: tuple[tuple[tuple[str, str], ...], ...]


def _reference_map_span(
    entry: object, line_count: int
) -> tuple[int, int] | None:
    if not isinstance(entry, Mapping):
        return None
    value = entry.get("map")
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return None
    if len(value) != 2:
        return None
    start, end = value
    if not isinstance(start, int) or not isinstance(end, int):
        return None
    if start < 0 or end <= start or end > line_count:
        return None
    return start, end


def _reference_definition_slices(
    source: str, env: Mapping[str, Any]
) -> tuple[str, ...]:
    lines = source.split("\n")
    spans: list[tuple[int, int]] = []
    references = env.get("references")
    if isinstance(references, Mapping):
        for entry in references.values():
            span = _reference_map_span(entry, len(lines))
            if span is not None:
                spans.append(span)
    duplicates = env.get("duplicate_refs")
    if isinstance(duplicates, Sequence) and not isinstance(
        duplicates, (str, bytes)
    ):
        for entry in duplicates:
            span = _reference_map_span(entry, len(lines))
            if span is not None:
                spans.append(span)
    ordered = sorted(set(spans))
    return tuple("\n".join(lines[start:end]) for start, end in ordered)


def _inline_destinations(children: Sequence[Token]) -> tuple[str, ...]:
    destinations: list[str] = []
    for child in children:
        if child.type == "link_open":
            href = child.attrGet("href")
            if href is not None:
                destinations.append(str(href))
        elif child.type == "image":
            src = child.attrGet("src")
            if src is not None:
                destinations.append(str(src))
        if child.children:
            destinations.extend(_inline_destinations(child.children))
    return tuple(destinations)


def _protected_tokens(md: str) -> _ProtectedTokens:
    text, tokens, env = parse_markdown_with_env(md)
    digits: list[str] = []
    bare_urls: list[str] = []
    inline_code: list[str] = []
    code_blocks: list[str] = []
    destinations: list[str] = []
    inline_events: list[tuple[tuple[str, str], ...]] = []
    for token in tokens:
        if token.type == "inline":
            scan = _scan_inline(token.content)
            inline_code.extend(scan.inline_code)
            bare_urls.extend(scan.bare_urls)
            digits.extend(scan.digits)
            destinations.extend(_inline_destinations(token.children or ()))
            inline_events.append(scan.events)
        elif token.type in {"fence", "code_block"}:
            code_blocks.append(token.content)
    return _ProtectedTokens(
        digits=tuple(digits),
        bare_urls=tuple(bare_urls),
        inline_code=tuple(inline_code),
        code_blocks=tuple(code_blocks),
        destinations=tuple(destinations),
        references=_reference_definition_slices(text, env),
        inline_events=tuple(inline_events),
    )


def _freeze_attrs(attrs: Mapping[str, object]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((key, str(value)) for key, value in attrs.items()))


def _inline_structure(children: Sequence[Token]) -> tuple[object, ...]:
    items: list[object] = []
    for child in children:
        if child.type == "text":
            items.append(("text",))
        elif child.type == "code_inline":
            items.append(("code_inline", child.markup))
        elif child.type == "image":
            items.append(
                (
                    "image",
                    child.markup,
                    _freeze_attrs(child.attrs),
                    _inline_structure(child.children or ()),
                )
            )
        elif child.type == "html_inline":
            items.append(("html_inline", child.content))
        else:
            items.append(
                (
                    child.type,
                    child.tag,
                    child.nesting,
                    child.markup,
                    _freeze_attrs(child.attrs),
                )
            )
    return tuple(items)


def _structure_signature(md: str) -> tuple[object, ...]:
    items: list[object] = []
    for token in parse_markdown_tokens(md):
        if token.type == "inline":
            items.append(("inline", _inline_structure(token.children or ())))
        else:
            items.append(
                (
                    token.type,
                    token.tag,
                    token.nesting,
                    token.markup,
                    token.hidden,
                    token.info,
                    _freeze_attrs(token.attrs),
                )
            )
    return tuple(items)


def _text_slots(md: str) -> list[str]:
    return [
        token.content
        for token in _iter_tokens(parse_markdown_tokens(md))
        if token.type == "text"
    ]


_SLOT_NORMALIZATION_RE = re.compile(r"[\s_-]+")
_SLOT_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_MULTI_SLOT_GROWTH_MAX_CHARS = 2
_MULTI_SLOT_GROWTH_MAX_RATIO = 0.20


def _normalize_slot_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    without_format = "".join(
        char for char in normalized if unicodedata.category(char) != "Cf"
    )
    return without_format.casefold()


def _normalize_slot(text: str) -> str:
    return _SLOT_NORMALIZATION_RE.sub("", _normalize_slot_text(text))


def _slot_word_tokens(text: str) -> list[str]:
    return _SLOT_WORD_RE.findall(_normalize_slot_text(text))


def _slot_similarity(left: str, right: str) -> float:
    if left == right:
        return 1.0
    left_norm = _normalize_slot(left)
    right_norm = _normalize_slot(right)
    if left_norm == right_norm:
        return 1.0
    if not left_norm or not right_norm:
        return 0.0
    length_upper_bound = 2.0 * min(len(left_norm), len(right_norm)) / (
        len(left_norm) + len(right_norm)
    )
    if length_upper_bound < _SLOT_MOVE_SIMILARITY:
        return 0.0
    return difflib.SequenceMatcher(
        None, left_norm, right_norm, autojunk=False
    ).ratio()


def _multi_slot_expansion_inadmissible(old_md: str, new_md: str) -> bool:
    old_slots = _text_slots(old_md)
    new_slots = _text_slots(new_md)
    if len(old_slots) != len(new_slots):
        return True
    changed_indices = [
        index
        for index in range(len(old_slots))
        if old_slots[index] != new_slots[index]
    ]
    if len(changed_indices) < 2:
        return False
    for index in changed_indices:
        old_text = old_slots[index]
        new_text = new_slots[index]
        if len(_slot_word_tokens(new_text)) > len(_slot_word_tokens(old_text)):
            return True
        old_norm = _normalize_slot(old_text)
        new_norm = _normalize_slot(new_text)
        growth = len(new_norm) - len(old_norm)
        if not old_norm:
            if new_norm:
                return True
            continue
        if (
            growth > _MULTI_SLOT_GROWTH_MAX_CHARS
            and growth > _MULTI_SLOT_GROWTH_MAX_RATIO * len(old_norm)
        ):
            return True
    return False


def _text_slots_reassigned(old_md: str, new_md: str) -> bool:
    old_slots = _text_slots(old_md)
    new_slots = _text_slots(new_md)
    if len(old_slots) != len(new_slots):
        return True
    if old_slots == new_slots:
        return False

    old_positions: dict[str, list[int]] = {}
    new_positions: dict[str, list[int]] = {}
    for index, value in enumerate(old_slots):
        if value:
            old_positions.setdefault(value, []).append(index)
    for index, value in enumerate(new_slots):
        if value:
            new_positions.setdefault(value, []).append(index)
    for value, old_indices in old_positions.items():
        new_indices = new_positions.get(value)
        if not new_indices:
            continue
        old_unmatched = [
            index
            for index in old_indices
            if index >= len(new_slots) or new_slots[index] != value
        ]
        new_unmatched = [
            index
            for index in new_indices
            if index >= len(old_slots) or old_slots[index] != value
        ]
        if old_unmatched and new_unmatched:
            return True

    changed_indices = [
        index
        for index in range(len(old_slots))
        if old_slots[index] != new_slots[index]
    ]
    if len(changed_indices) < 2:
        return False
    for index in changed_indices:
        old_text = old_slots[index]
        if not old_text:
            continue
        self_similarity = _slot_similarity(old_text, new_slots[index])
        for other_index in changed_indices:
            if other_index == index:
                continue
            new_text = new_slots[other_index]
            if not new_text:
                continue
            cross_similarity = _slot_similarity(old_text, new_text)
            if (
                cross_similarity >= _SLOT_MOVE_SIMILARITY
                and cross_similarity > self_similarity
            ):
                return True
    return False


def _changed_chars(old: str, new: str) -> int:
    matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
    return sum(
        max(i2 - i1, j2 - j1)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes()
        if tag != "equal"
    )


def _compose_understanding(reply: ProofreadReply) -> tuple[str, str, list[str]]:
    topic = reply.topic.strip()[:MAX_TOPIC_CHARS]
    understanding_text = reply.understanding.strip()
    uncertain = [
        item.strip()[:MAX_UNCERTAIN_ITEM_CHARS]
        for item in reply.uncertain[:MAX_UNCERTAIN_ITEMS]
        if item.strip()
    ]
    parts = [f"Тема: {topic}"]
    if understanding_text:
        parts.append(understanding_text)
    if uncertain:
        parts.append("Сомнительные места: " + "; ".join(uncertain))
    understanding = "\n".join(parts)[:MAX_UNDERSTANDING_CHARS]
    return topic, understanding, uncertain


def _validate_proofread_reply(
    result: ChatResult,
    blocks: Sequence[Block],
) -> _ValidatedProofread:
    if result.finish_reason == "length":
        raise _ValidationFailureError("finish_reason=length: response truncated")
    if result.content is None or not result.content.strip():
        raise _ValidationFailureError("empty content")
    try:
        data = json.loads(result.content)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        message = exc.msg if isinstance(exc, json.JSONDecodeError) else "invalid JSON"
        raise _ValidationFailureError(f"invalid JSON: {message}") from exc
    if not isinstance(data, dict):
        raise _ValidationFailureError("response must be a JSON object")
    try:
        reply = ProofreadReply.model_validate(data)
    except ValidationError as exc:
        raise _ValidationFailureError(_format_validation_error(exc)) from exc

    if contains_surrogate(reply.topic):
        raise _ValidationFailureError(
            "topic contains unpaired Unicode surrogate"
        )
    if contains_surrogate(reply.understanding):
        raise _ValidationFailureError(
            "understanding contains unpaired Unicode surrogate"
        )
    for index, item in enumerate(reply.uncertain):
        if contains_surrogate(item):
            raise _ValidationFailureError(
                f"uncertain {index} contains unpaired Unicode surrogate"
            )

    operations = list(reply.operations)
    if any(isinstance(op, ProofreadNoopOp) for op in operations):
        if len(operations) != 1:
            raise _ValidationFailureError(
                "noop must be the only operation in the response"
            )
        topic, understanding, uncertain = _compose_understanding(reply)
        return _ValidatedProofread(
            topic=topic,
            understanding=understanding,
            uncertain=uncertain,
            ops=[NoopOp()],
        )

    by_id = {block.id: block for block in blocks}
    seen_ids: set[str] = set()
    final_ops: list[Operation] = []
    for index, op in enumerate(operations):
        assert isinstance(op, ProofreadReplaceOp)
        if op.id in seen_ids:
            raise _ValidationFailureError(
                f"operation {index}: duplicate_id: {op.id!r}"
            )
        seen_ids.add(op.id)
        block = by_id.get(op.id)
        if block is None:
            raise _ValidationFailureError(
                f"operation {index}: unknown_id: {op.id!r}"
            )
        if block.type not in EDITABLE_BLOCK_TYPES:
            raise _ValidationFailureError(
                f"operation {index}: not_editable: block {op.id!r} is a "
                f"{block.type} block"
            )
        if contains_surrogate(op.md):
            raise _ValidationFailureError(
                f"operation {index}: invalid_text: unpaired Unicode surrogate"
            )
        try:
            drafts = _parse_drafts(op.md)
        except ValueError as exc:
            raise _ValidationFailureError(
                f"operation {index}: invalid_md: {replace_surrogates(str(exc))}"
            ) from exc
        if len(drafts) != 1:
            raise _ValidationFailureError(
                f"operation {index}: structure_mismatch: replacement must "
                "parse to exactly one block"
            )
        draft = drafts[0]
        if draft.type != block.type:
            raise _ValidationFailureError(
                f"operation {index}: type_change: {block.type} -> {draft.type}"
            )
        if block.type == "heading" and draft.level != block.level:
            raise _ValidationFailureError(
                f"operation {index}: level_change: h{block.level} -> "
                f"h{draft.level}"
            )
        canonical_md = draft.md
        structure_changed = _structure_signature(
            block.md
        ) != _structure_signature(canonical_md)
        protected_changed = _protected_tokens(
            block.md
        ) != _protected_tokens(canonical_md)
        if structure_changed:
            detail = "structure_change: markdown structure must be preserved"
            if protected_changed:
                detail += " (protected_tokens also changed)"
            raise _ValidationFailureError(f"operation {index}: {detail}")
        slots_invalid = _text_slots_reassigned(
            block.md, canonical_md
        ) or _multi_slot_expansion_inadmissible(block.md, canonical_md)
        if protected_changed:
            detail = (
                "protected_tokens: digit runs, URLs, code spans, link/image "
                "destinations and reference definitions must be preserved "
                "exactly and in order"
            )
            if slots_invalid:
                detail = (
                    "structure_change: text content was moved or reordered "
                    f"between structural slots; {detail}"
                )
            raise _ValidationFailureError(f"operation {index}: {detail}")
        if slots_invalid:
            detail = (
                "structure_change: text content was moved, reordered, or "
                "rewritten between structural slots"
            )
            raise _ValidationFailureError(f"operation {index}: {detail}")
        edit_budget = max(MAX_EDIT_RATIO * len(block.md), float(MIN_BUDGET_CHARS))
        if _changed_chars(block.md, canonical_md) > edit_budget:
            raise _ValidationFailureError(
                f"operation {index}: edit_budget: replacement changes too "
                "much of the block"
            )
        length_delta = abs(len(canonical_md) - len(block.md))
        length_budget = max(
            MAX_LENGTH_RATIO * len(block.md), float(MIN_BUDGET_CHARS)
        )
        if length_delta > length_budget:
            raise _ValidationFailureError(
                f"operation {index}: length_delta: replacement length "
                "differs too much"
            )
        if canonical_md == block.md:
            continue
        final_ops.append(ReplaceOp(id=op.id, md=canonical_md))

    if not final_ops:
        topic, understanding, uncertain = _compose_understanding(reply)
        return _ValidatedProofread(
            topic=topic,
            understanding=understanding,
            uncertain=uncertain,
            ops=[NoopOp()],
        )

    try:
        apply_ops(blocks, final_ops)
    except OpError as exc:
        detail = exc.detail
        if contains_surrogate(detail):
            detail = "invalid_text"
        raise _ValidationFailureError(
            f"operation {exc.index} {exc.code}: {detail}"
        ) from exc
    except ValidationError as exc:
        raise _ValidationFailureError(_format_validation_error(exc)) from exc

    topic, understanding, uncertain = _compose_understanding(reply)
    return _ValidatedProofread(
        topic=topic,
        understanding=understanding,
        uncertain=uncertain,
        ops=final_ops,
    )


class Proofreader(Editor):
    """Run the proofreading contract against current block ids with injectable I/O."""

    async def proofread(
        self,
        blocks: Sequence[Block | Mapping[str, Any]],
        settings: LlmSettings,
        *,
        title: str | None = None,
        max_doc_chars: int = DEFAULT_PROOFREAD_MAX_DOC_CHARS,
    ) -> ProofreadOutcome:
        normalized_blocks = [_coerce_block(block) for block in blocks]
        limit = min(max_doc_chars, MAX_INPUT_DOC_CHARS)
        total_chars = sum(len(block.md) for block in normalized_blocks)
        if total_chars > limit:
            return ProofreadOutcome(
                error=LlmError(
                    "doc_too_large",
                    retryable=False,
                    detail=f"document has {total_chars} characters; maximum is "
                    f"{limit}",
                )
            )
        editable_chars = sum(
            len(block.md)
            for block in normalized_blocks
            if block.type in EDITABLE_BLOCK_TYPES
        )
        if editable_chars == 0:
            return ProofreadOutcome(ops=[NoopOp()])

        credentials = await self._resolve_credentials(settings)
        if (
            not credentials.api_key
            or not credentials.api_key.strip()
            or not credentials.origin_matches
        ):
            return ProofreadOutcome(
                error=LlmError(
                    credentials.error_code or "llm_key_missing",
                    retryable=False,
                    detail="key_unavailable",
                )
            )

        client = LlmClient(
            settings.base_url,
            credentials.api_key,
            model=settings.model,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            timeout_s=settings.timeout_s,
            transport=self._transport,
            sleep=self._sleep,
            structured_output=PROOFREAD_STRUCTURED_OUTPUT,
        )
        payload = build_proofread_payload(normalized_blocks, title=title)
        base_messages: list[dict[str, Any]] = [
            {"role": "system", "content": PROOFREAD_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    payload, ensure_ascii=False, separators=(",", ":")
                ),
            },
        ]
        messages = list(base_messages)
        attempts: list[str] = []
        reasoning: str | None = None

        for attempt_index in range(MAX_CONTRACT_ATTEMPTS):
            try:
                result = await client.chat_json(messages)
            except LlmError as exc:
                if exc.code == "llm_protocol":
                    attempts.append("")
                if exc.contract_retryable and attempt_index == 0:
                    detail = exc.detail or exc.code
                    messages = [
                        *base_messages,
                        {"role": "user", "content": _rejection_message(detail)},
                    ]
                    continue
                return ProofreadOutcome(
                    reasoning=reasoning,
                    attempts=attempts,
                    error=exc,
                )

            raw_content = result.content if result.content is not None else ""
            attempts.append(replace_surrogates(raw_content[:MAX_ATTEMPT_CHARS]))
            reasoning = (
                replace_surrogates(result.reasoning)
                if result.reasoning is not None
                else None
            )
            try:
                validated = await asyncio.to_thread(
                    _validate_proofread_reply, result, normalized_blocks
                )
            except _ValidationFailureError as failure:
                if attempt_index == 0:
                    messages = list(base_messages)
                    if result.content is not None and result.content.strip():
                        messages.append(
                            {
                                "role": "assistant",
                                "content": replace_surrogates(result.content),
                            }
                        )
                    messages.append(
                        {
                            "role": "user",
                            "content": _rejection_message(failure.message),
                        }
                    )
                    continue
                return ProofreadOutcome(
                    reasoning=reasoning,
                    attempts=attempts,
                    error=LlmError(
                        "llm_invalid_output",
                        retryable=False,
                        detail=failure.message,
                    ),
                )

            return ProofreadOutcome(
                understanding=validated.understanding,
                topic=validated.topic,
                uncertain=validated.uncertain,
                reasoning=reasoning,
                ops=validated.ops,
                attempts=attempts,
            )

        return ProofreadOutcome(  # pragma: no cover - loop always returns
            reasoning=reasoning,
            attempts=attempts,
            error=LlmError(
                "llm_invalid_output", retryable=False, detail="retry_exhausted"
            ),
        )


async def proofread(
    blocks: Sequence[Block | Mapping[str, Any]],
    settings: LlmSettings,
    *,
    title: str | None = None,
    max_doc_chars: int = DEFAULT_PROOFREAD_MAX_DOC_CHARS,
    session: AsyncSession | None = None,
    credentials: LlmCredentials | None = None,
    credentials_resolver: CredentialResolver | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    sleep: SleepFn | None = None,
) -> ProofreadOutcome:
    resolver = credentials_resolver
    if credentials is not None:

        async def _fixed_credentials() -> LlmCredentials:
            assert credentials is not None
            return credentials

        resolver = _fixed_credentials
    proofreader = Proofreader(
        session=session,
        credentials_resolver=resolver,
        transport=transport,
        sleep=sleep,
    )
    return await proofreader.proofread(
        blocks, settings, title=title, max_doc_chars=max_doc_chars
    )
