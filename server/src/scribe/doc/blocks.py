from __future__ import annotations

import difflib
import re
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from markdown_it import MarkdownIt
from markdown_it.token import Token
from pydantic import BaseModel, ConfigDict, Field

from scribe.text import contains_surrogate

if TYPE_CHECKING:
    from scribe.doc.ops import Operation

MAX_BLOCK_MD = 50_000
MAX_DOCUMENT_CHARS = 1_000_000

BLOCK_ID_PATTERN = re.compile(r"^b[a-z2-7]{7}$")
_BLOCK_ID_ALPHABET = "abcdefghijklmnopqrstuvwxyz234567"
_BLOCK_ID_LENGTH = 7

BlockType = Literal[
    "heading",
    "paragraph",
    "list",
    "table",
    "code",
    "quote",
    "html",
    "rule",
    "raw",
]
ALLOWED_BLOCK_TYPES: tuple[str, ...] = (
    "heading",
    "paragraph",
    "list",
    "table",
    "code",
    "quote",
    "html",
    "rule",
    "raw",
)


class Block(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^b[a-z2-7]{7}$")
    type: BlockType
    level: int | None = Field(default=None, ge=1, le=6)
    md: str


class BlockDocument(BaseModel):
    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)

    schema_version: Literal[1] = Field(default=1, alias="schema")
    blocks: list[Block] = Field(default_factory=list)


# Convenient alias matching the prose in the design document.
Document = BlockDocument


@dataclass(frozen=True)
class _DraftBlock:
    type: BlockType
    md: str
    level: int | None = None


_MARKDOWN = MarkdownIt("commonmark").enable(["table", "strikethrough"])


def parse_markdown_with_env(
    source: str,
) -> tuple[str, list[Token], dict[str, Any]]:
    """Parse Markdown and return normalized source, tokens and parser env."""
    text = validate_document_text(source)
    env: dict[str, Any] = {}
    tokens = _MARKDOWN.parse(text, env)
    return text, tokens, env


def parse_markdown_tokens(source: str) -> list[Token]:
    """Parse Markdown with the project's CommonMark configuration."""
    _, tokens, _ = parse_markdown_with_env(source)
    return tokens


def normalize_text(text: str) -> str:
    """Validate and canonicalize decoded document text.

    A single leading BOM is removed, CR/CRLF are normalized to LF, and NUL or
    other disallowed control characters are rejected.
    """
    if not isinstance(text, str):
        raise ValueError("text_must_be_str")
    if contains_surrogate(text):
        raise ValueError("unpaired Unicode surrogate is not allowed")
    if text.startswith("\ufeff"):
        text = text[1:]
    for char in text:
        code = ord(char)
        if code == 0:
            raise ValueError("NUL character is not allowed")
        if char in "\t\n\r":
            continue
        if code < 0x20 or code == 0x7F or 0x80 <= code <= 0x9F:
            raise ValueError(f"disallowed control character U+{code:04X}")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def validate_document_text(text: str) -> str:
    normalized = normalize_text(text)
    if len(normalized) > MAX_DOCUMENT_CHARS:
        raise ValueError(
            f"document_too_large: {len(normalized)} characters exceeds {MAX_DOCUMENT_CHARS}"
        )
    return normalized


def generate_block_id(existing: set[str] | None = None) -> str:
    """Generate a server-side block id matching ``^b[a-z2-7]{7}$``."""
    while True:
        candidate = "b" + "".join(
            secrets.choice(_BLOCK_ID_ALPHABET) for _ in range(_BLOCK_ID_LENGTH)
        )
        if existing is None or candidate not in existing:
            return candidate


# Backwards/ergonomic alias for callers that prefer "new".
new_block_id = generate_block_id


def _unique_block_id(used: set[str]) -> str:
    candidate = generate_block_id(used)
    used.add(candidate)
    return candidate


def _is_blank(line: str) -> bool:
    return not line.strip()


def _block_type_for_token(token: Token) -> tuple[BlockType, int | None]:
    token_type = token.type
    if token_type == "heading_open":
        tag = token.tag or "h1"
        level_text = tag[1:] if tag.startswith("h") else "1"
        level = int(level_text) if level_text.isdigit() else 1
        return "heading", max(1, min(6, level))
    if token_type == "paragraph_open":
        return "paragraph", None
    if token_type in {"bullet_list_open", "ordered_list_open"}:
        return "list", None
    if token_type == "table_open":
        return "table", None
    if token_type in {"fence", "code_block"}:
        return "code", None
    if token_type == "blockquote_open":
        return "quote", None
    if token_type == "html_block":
        return "html", None
    if token_type == "hr":
        return "rule", None
    return "raw", None


def _parse_drafts(source: str) -> list[_DraftBlock]:
    text = validate_document_text(source)
    if not text.strip():
        return []

    lines = text.split("\n")
    tokens = _MARKDOWN.parse(text)

    covered: list[tuple[int, int, BlockType, int | None]] = []
    for token in tokens:
        if token.level != 0 or token.map is None:
            continue
        if token.nesting == -1:
            continue
        start, end = token.map
        if start < 0 or end < start:
            continue
        if token.nesting == 1 or token.nesting == 0:
            block_type, level = _block_type_for_token(token)
            covered.append((start, min(end, len(lines)), block_type, level))

    # Top-level tokens are in source order and do not overlap. Keep only valid
    # ranges and compute covered lines separately for uncovered-raw detection.
    draft_items: list[tuple[int, _DraftBlock]] = []
    covered_line = [False] * len(lines)
    for start, end, block_type, level in covered:
        if end <= start:
            continue
        for line_index in range(start, end):
            covered_line[line_index] = True
        canonical_end = end
        while canonical_end > start and _is_blank(lines[canonical_end - 1]):
            canonical_end -= 1
        if canonical_end <= start:
            continue
        md = "\n".join(lines[start:canonical_end])
        if md.strip():
            draft_items.append(
                (start, _DraftBlock(type=block_type, md=md, level=level))
            )

    # Any non-blank line not represented by a top-level token becomes its own
    # raw block. This preserves link reference definitions, front-matter, etc.
    for line_index, line in enumerate(lines):
        if not covered_line[line_index] and not _is_blank(line):
            draft_items.append(
                (line_index, _DraftBlock(type="raw", md=line, level=None))
            )

    draft_items.sort(key=lambda item: item[0])
    drafts = [draft for _, draft in draft_items]

    for draft in drafts:
        if len(draft.md) > MAX_BLOCK_MD:
            raise ValueError(
                f"block_too_large: block has {len(draft.md)} characters "
                f"(max {MAX_BLOCK_MD})"
            )
    return drafts


def _materialize(draft: _DraftBlock, block_id: str) -> Block:
    return Block(
        id=block_id,
        type=draft.type,
        level=draft.level if draft.type == "heading" else None,
        md=draft.md,
    )


def parse_markdown(text: str) -> list[Block]:
    """Parse markdown into server-id blocks, preserving every nonblank line."""
    drafts = _parse_drafts(text)
    used: set[str] = set()
    return [_materialize(draft, _unique_block_id(used)) for draft in drafts]


def parse_text(text: str) -> list[Block]:
    """Import plain text as blank-line-separated paragraphs."""
    normalized = validate_document_text(text)
    if not normalized.strip():
        return []

    paragraphs: list[str] = []
    current: list[str] = []
    for line in normalized.split("\n"):
        if _is_blank(line):
            if current:
                paragraphs.append("\n".join(current))
                current = []
        else:
            current.append(line)
    if current:
        paragraphs.append("\n".join(current))

    blocks: list[Block] = []
    used: set[str] = set()
    for paragraph in paragraphs:
        for draft in _parse_drafts(paragraph):
            blocks.append(_materialize(draft, _unique_block_id(used)))
    return blocks


def _as_block(value: Block | Mapping[str, Any]) -> Block:
    if isinstance(value, Block):
        return value
    return Block.model_validate(value)


def export_markdown(blocks: Sequence[Block | Mapping[str, Any]]) -> str:
    """Export blocks to markdown with normalized blank-line separators."""
    normalized_blocks = [_as_block(block) for block in blocks]
    return "\n\n".join(block.md.rstrip("\n") for block in normalized_blocks) + "\n"


def reconcile(
    old_blocks: Sequence[Block | Mapping[str, Any]], markdown: str
) -> tuple[list[Block], list[Operation]]:
    """Reconcile a full markdown edit against old blocks using difflib.

    Unchanged blocks keep ids. Replacement hunks pair by position and reuse old
    ids; inserted blocks receive new ids; deleted blocks are dropped. The
    returned derived operations describe the change against ``old_blocks``.
    """
    from scribe.doc.ops import (
        AppendOp,
        DeleteOp,
        InsertBeforeOp,
        ReplaceOp,
    )

    old = [_as_block(block) for block in old_blocks]
    new_drafts = _parse_drafts(markdown)

    used_ids: set[str] = {block.id for block in old}
    matcher = difflib.SequenceMatcher(
        a=[block.md for block in old],
        b=[draft.md for draft in new_drafts],
        autojunk=False,
    )
    opcodes = matcher.get_opcodes()

    result: list[Block | None] = [None] * len(new_drafts)
    preserved_source: dict[int, str] = {}

    # First pass: assign ids/result blocks for every new position. This runs
    # before deriving ops so insertion anchors can see later preserved blocks.
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            for offset in range(j2 - j1):
                old_block = old[i1 + offset]
                draft = new_drafts[j1 + offset]
                result[j1 + offset] = _materialize(draft, old_block.id)
                preserved_source[j1 + offset] = old_block.id
        elif tag == "insert":
            for j in range(j1, j2):
                draft = new_drafts[j]
                block_id = _unique_block_id(used_ids)
                result[j] = _materialize(draft, block_id)
        elif tag == "replace":
            paired = min(i2 - i1, j2 - j1)
            for offset in range(paired):
                old_block = old[i1 + offset]
                draft = new_drafts[j1 + offset]
                result[j1 + offset] = _materialize(draft, old_block.id)
                preserved_source[j1 + offset] = old_block.id
            for j in range(j1 + paired, j2):
                draft = new_drafts[j]
                block_id = _unique_block_id(used_ids)
                result[j] = _materialize(draft, block_id)

    derived: list[Operation] = []
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            continue
        if tag == "delete":
            for old_block in old[i1:i2]:
                derived.append(DeleteOp(id=old_block.id))
        elif tag == "insert":
            anchor = _next_preserved_anchor(preserved_source, j2, len(new_drafts))
            for j in range(j1, j2):
                draft = new_drafts[j]
                if anchor is None:
                    derived.append(AppendOp(md=draft.md))
                else:
                    derived.append(InsertBeforeOp(before_id=anchor, md=draft.md))
        elif tag == "replace":
            paired = min(i2 - i1, j2 - j1)
            for offset in range(paired):
                old_block = old[i1 + offset]
                draft = new_drafts[j1 + offset]
                if draft.md != old_block.md:
                    derived.append(ReplaceOp(id=old_block.id, md=draft.md))
            for old_block in old[i1 + paired : i2]:
                derived.append(DeleteOp(id=old_block.id))
            extra_start = j1 + paired
            anchor = _next_preserved_anchor(preserved_source, j2, len(new_drafts))
            for j in range(extra_start, j2):
                draft = new_drafts[j]
                if anchor is None:
                    derived.append(AppendOp(md=draft.md))
                else:
                    derived.append(InsertBeforeOp(before_id=anchor, md=draft.md))

    final_blocks = [block for block in result if block is not None]
    return final_blocks, derived

def _next_preserved_anchor(
    preserved_source: Mapping[int, str], start: int, length: int
) -> str | None:
    for index in range(start, length):
        if index in preserved_source:
            return preserved_source[index]
    return None
