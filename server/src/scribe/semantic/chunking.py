"""Deterministic Markdown block chunking for semantic indexing."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from scribe.doc.blocks import Block

MAX_CHUNK_CHARS = 1500
SCRIBE_SEMANTIC_NAMESPACE = uuid.UUID("6d2f0f5a-6c5b-5e37-9c5e-6a6f2f4d8b21")


@dataclass(frozen=True, slots=True)
class Chunk:
    key: str
    ordinal: int
    text: str
    block_ids: tuple[str, ...]
    block_types: tuple[str, ...]
    content_hash: str


@dataclass(frozen=True, slots=True)
class _ChunkBlock:
    id: str
    type: str
    md: str
    level: int | None = None


def _as_chunk_block(value: Block | Mapping[str, Any]) -> _ChunkBlock:
    if isinstance(value, Block):
        return _ChunkBlock(value.id, value.type, value.md, value.level)
    return _ChunkBlock(
        str(value.get("id", "")),
        str(value.get("type", "")),
        str(value.get("md", "")),
        value.get("level") if isinstance(value.get("level"), int) else None,
    )


def chunk_content_hash(embedding_model: str, text: str) -> str:
    payload = f"{embedding_model}\n{text}".encode()
    return hashlib.sha256(payload).hexdigest()


def chunk_point_id(document_id: int, key: str) -> str:
    return str(uuid.uuid5(SCRIBE_SEMANTIC_NAMESPACE, f"{document_id}:{key}"))


point_id = chunk_point_id


def _split_oversize_text(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split text on whitespace into windows no longer than ``limit`` chars."""
    tokens = text.split()
    if not tokens:
        return []
    windows: list[str] = []
    current = ""
    for token in tokens:
        if len(token) > limit:
            if current:
                windows.append(current)
                current = ""
            for start in range(0, len(token), limit):
                piece = token[start : start + limit]
                if len(piece) == limit:
                    windows.append(piece)
                else:
                    current = piece
            continue
        candidate = token if not current else f"{current} {token}"
        if len(candidate) <= limit:
            current = candidate
        else:
            if current:
                windows.append(current)
            current = token
    if current:
        windows.append(current)
    return windows


def chunk_blocks(
    blocks: Sequence[Block | Mapping[str, Any]],
    embedding_model: str = "bge-m3",
) -> list[Chunk]:
    """Return deterministic non-empty chunks derived from document blocks."""
    normalized = [_as_chunk_block(block) for block in blocks]
    drafts: list[tuple[str, str, list[str], list[str]]] = []

    current_key: str | None = None
    current_parts: list[str] = []
    current_ids: list[str] = []
    current_types: list[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current_key, current_parts, current_ids, current_types, current_len
        if current_key is not None:
            text = "\n\n".join(current_parts)
            if text.strip():
                drafts.append(
                    (current_key, text, list(current_ids), list(current_types))
                )
        current_key = None
        current_parts = []
        current_ids = []
        current_types = []
        current_len = 0

    def append_piece(key: str, text: str, block: _ChunkBlock) -> None:
        nonlocal current_key, current_parts, current_ids, current_types, current_len
        if not text.strip():
            return
        current_key = key
        current_parts = [text]
        current_ids = [block.id]
        current_types = [block.type]
        current_len = len(text)

    for block in normalized:
        if not block.md.strip():
            continue
        is_heading = block.type == "heading"
        if is_heading:
            flush()
        if len(block.md) > MAX_CHUNK_CHARS:
            flush()
            windows = _split_oversize_text(block.md)
            for index, window in enumerate(windows):
                if not window.strip():
                    continue
                drafts.append(
                    (
                        f"{block.id}~{index}",
                        window,
                        [block.id],
                        [block.type],
                    )
                )
            continue

        if current_key is None:
            append_piece(block.id, block.md, block)
            continue

        candidate_len = current_len + 2 + len(block.md)
        if candidate_len > MAX_CHUNK_CHARS:
            flush()
            append_piece(block.id, block.md, block)
            continue

        current_parts.append(block.md)
        current_ids.append(block.id)
        current_types.append(block.type)
        current_len = candidate_len

    flush()

    chunks: list[Chunk] = []
    for key, text, block_ids, block_types in drafts:
        if not text.strip():
            continue
        chunks.append(
            Chunk(
                key=key,
                ordinal=len(chunks),
                text=text,
                block_ids=tuple(block_ids),
                block_types=tuple(block_types),
                content_hash=chunk_content_hash(embedding_model, text),
            )
        )
    return chunks


__all__ = [
    "MAX_CHUNK_CHARS",
    "SCRIBE_SEMANTIC_NAMESPACE",
    "Chunk",
    "chunk_blocks",
    "chunk_content_hash",
    "chunk_point_id",
    "point_id",
]
