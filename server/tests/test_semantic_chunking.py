from __future__ import annotations

import hashlib
import uuid

from scribe.doc.blocks import Block
from scribe.semantic.chunking import (
    MAX_CHUNK_CHARS,
    SCRIBE_SEMANTIC_NAMESPACE,
    chunk_blocks,
    chunk_point_id,
)


def _block(
    block_id: str,
    md: str,
    block_type: str = "paragraph",
    level: int | None = None,
) -> Block:
    return Block(id=block_id, type=block_type, md=md, level=level)  # type: ignore[arg-type]


def test_headings_start_new_chunks_and_keep_stable_keys() -> None:
    blocks = [
        _block("baaaaaaa", "# One", "heading", 1),
        _block("baaaaaab", "Alpha"),
        _block("baaaaaac", "# Two", "heading", 1),
        _block("baaaaaad", "Beta"),
    ]
    chunks = chunk_blocks(blocks, "bge-m3")
    assert [chunk.key for chunk in chunks] == ["baaaaaaa", "baaaaaac"]
    assert [chunk.ordinal for chunk in chunks] == [0, 1]
    assert chunks[0].text == "# One\n\nAlpha"
    assert chunks[1].text == "# Two\n\nBeta"
    assert chunks[0].block_ids == ("baaaaaaa", "baaaaaab")
    assert chunks[0].block_types == ("heading", "paragraph")


def test_size_cap_starts_new_chunk_before_overflow() -> None:
    blocks = [
        _block("baaaaaaa", "a" * 900),
        _block("baaaaaab", "b" * 900),
        _block("baaaaaac", "c" * 900),
    ]
    chunks = chunk_blocks(blocks, "model")
    assert all(len(chunk.text) <= MAX_CHUNK_CHARS for chunk in chunks)
    assert [chunk.key for chunk in chunks] == ["baaaaaaa", "baaaaaab", "baaaaaac"]
    assert [chunk.ordinal for chunk in chunks] == [0, 1, 2]


def test_oversize_block_is_split_on_whitespace_with_stable_suffixes() -> None:
    words = [f"word{index:03d}" for index in range(500)]
    long_text = " ".join(words)
    chunks = chunk_blocks([_block("bzzzzzzz", long_text)], "bge-m3")
    assert len(chunks) > 1
    assert [chunk.key for chunk in chunks] == [
        f"bzzzzzzz~{index}" for index in range(len(chunks))
    ]
    assert all(len(chunk.text) <= MAX_CHUNK_CHARS for chunk in chunks)
    assert all(chunk.block_ids == ("bzzzzzzz",) for chunk in chunks)
    joined_words = " ".join(chunk.text for chunk in chunks).split()
    assert joined_words == words


def test_whitespace_only_blocks_and_documents_are_skipped() -> None:
    assert chunk_blocks([], "m") == []
    assert chunk_blocks([_block("baaaaaaa", "   \n\t ") ], "m") == []
    chunks = chunk_blocks(
        [
            _block("baaaaaaa", "  "),
            _block("baaaaaab", "Real"),
            _block("baaaaaac", "   "),
        ],
        "m",
    )
    assert [chunk.key for chunk in chunks] == ["baaaaaab"]
    assert chunks[0].text == "Real"


def test_content_hash_covers_model_and_exact_text() -> None:
    blocks = [_block("baaaaaaa", "Exact text")]
    first = chunk_blocks(blocks, "model-a")[0]
    assert first.content_hash == hashlib.sha256(
        b"model-a\nExact text"
    ).hexdigest()
    second = chunk_blocks(blocks, "model-b")[0]
    assert second.key == first.key
    assert second.content_hash != first.content_hash


def test_point_ids_are_deterministic_uuid5_per_document_and_key() -> None:
    first = chunk_point_id(42, "baaaaaaa")
    again = chunk_point_id(42, "baaaaaaa")
    other_doc = chunk_point_id(43, "baaaaaaa")
    other_key = chunk_point_id(42, "baaaaaab")
    assert first == again
    assert first != other_doc != other_key
    parsed = uuid.UUID(first)
    assert parsed.version == 5
    assert parsed == uuid.uuid5(SCRIBE_SEMANTIC_NAMESPACE, "42:baaaaaaa")


def test_chunking_is_deterministic() -> None:
    blocks = [
        _block("baaaaaaa", "# H", "heading", 1),
        _block("baaaaaab", "Body"),
    ]
    assert chunk_blocks(blocks, "m") == chunk_blocks(blocks, "m")
