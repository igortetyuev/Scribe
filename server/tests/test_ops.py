from collections.abc import Iterator

import pytest
from pydantic import ValidationError

from scribe.doc import ops as ops_module
from scribe.doc.blocks import (
    BLOCK_ID_PATTERN,
    MAX_BLOCK_MD,
    MAX_DOCUMENT_CHARS,
    Block,
)
from scribe.doc.ops import (
    AppendOp,
    DeleteOp,
    InsertBeforeOp,
    MergeOp,
    MoveOp,
    NoopOp,
    Operations,
    OpError,
    ReplaceOp,
    SplitOp,
    apply_ops,
)

_ALPHABET = "abcdefghijklmnopqrstuvwxyz234567"


def _id(index: int) -> str:
    return "baaaaaa" + _ALPHABET[index % len(_ALPHABET)]


def _block(
    index: int,
    md: str,
    block_type: str = "paragraph",
    level: int | None = None,
) -> Block:
    return Block(
        id=_id(index),
        type=block_type,  # type: ignore[arg-type]
        level=level,
        md=md,
    )


def _paragraphs(*mds: str) -> list[Block]:
    return [_block(index, md) for index, md in enumerate(mds)]


def _md_list(blocks: list[Block]) -> list[str]:
    return [block.md for block in blocks]


def _assert_op_error(
    blocks: list[Block],
    ops: list[object],
    *,
    code: str,
    index: int = 0,
) -> OpError:
    with pytest.raises(OpError) as exc_info:
        apply_ops(blocks, ops)  # type: ignore[arg-type]
    error = exc_info.value
    assert error.index == index
    assert error.code == code
    assert error.detail
    return error


def test_noop_alone_returns_unchanged_copy() -> None:
    blocks = _paragraphs("a", "b")
    result = apply_ops(blocks, [NoopOp()])
    assert result == blocks
    assert result is not blocks
    assert result[0] is not blocks[0]


def test_noop_mixed_with_other_ops_errors_atomically() -> None:
    blocks = _paragraphs("a", "b")
    error = _assert_op_error(
        blocks,
        [
            ReplaceOp(id=_id(0), md="changed"),
            NoopOp(),
        ],
        code="noop_mixed",
        index=1,
    )
    assert "noop" in error.detail
    assert _md_list(blocks) == ["a", "b"]


def test_append_without_section_adds_at_end() -> None:
    blocks = _paragraphs("a", "b")
    result = apply_ops(blocks, [AppendOp(md="c")])
    assert _md_list(result) == ["a", "b", "c"]
    assert result[2].type == "paragraph"
    assert BLOCK_ID_PATTERN.fullmatch(result[2].id)
    assert result[2].id not in {b.id for b in blocks}


def test_append_with_section_inserts_after_section_including_subsections() -> None:
    blocks = [
        _block(0, "# H1", "heading", 1),
        _block(1, "## H2", "heading", 2),
        _block(2, "body"),
        _block(3, "# Next H1", "heading", 1),
        _block(4, "tail"),
    ]
    result = apply_ops(
        blocks,
        [AppendOp(md="appended", section_id=_id(0))],
    )
    assert _md_list(result) == [
        "# H1",
        "## H2",
        "body",
        "appended",
        "# Next H1",
        "tail",
    ]
    # Appending to the nested section also stops at the next H1, after body.
    nested = apply_ops(blocks, [AppendOp(md="nested", section_id=_id(1))])
    assert _md_list(nested)[:5] == ["# H1", "## H2", "body", "nested", "# Next H1"]
    last = apply_ops(blocks, [AppendOp(md="last", section_id=_id(3))])
    assert _md_list(last) == ["# H1", "## H2", "body", "# Next H1", "tail", "last"]


def test_append_section_errors() -> None:
    blocks = [
        _block(0, "# H1", "heading", 1),
        _block(1, "body"),
    ]
    _assert_op_error(
        blocks,
        [AppendOp(md="x", section_id=_id(1))],
        code="not_heading",
    )
    _assert_op_error(
        blocks,
        [AppendOp(md="x", section_id=_id(9))],
        code="unknown_id",
    )


def test_insert_before_inserts_single_and_multiple_blocks_in_order() -> None:
    blocks = _paragraphs("a", "b")
    result = apply_ops(
        blocks,
        [InsertBeforeOp(before_id=_id(1), md="x")],
    )
    assert _md_list(result) == ["a", "x", "b"]
    assert result[1].id not in {b.id for b in blocks}

    multi = apply_ops(
        blocks,
        [InsertBeforeOp(before_id=_id(0), md="x\n\ny")],
    )
    assert _md_list(multi) == ["x", "y", "a", "b"]
    assert len({b.id for b in multi}) == len(multi)


def test_replace_single_keeps_id_and_recomputes_type() -> None:
    blocks = _paragraphs("old")
    result = apply_ops(blocks, [ReplaceOp(id=_id(0), md="## New Heading")])
    assert len(result) == 1
    assert result[0].id == _id(0)
    assert result[0].type == "heading"
    assert result[0].level == 2
    assert result[0].md == "## New Heading"


def test_replace_multiblock_keeps_first_id_and_adds_unique_ids() -> None:
    blocks = _paragraphs("old", "tail")
    result = apply_ops(blocks, [ReplaceOp(id=_id(0), md="one\n\ntwo")])
    assert _md_list(result) == ["one", "two", "tail"]
    assert result[0].id == _id(0)
    assert result[1].id not in {_id(0), _id(1), result[0].id}
    assert BLOCK_ID_PATTERN.fullmatch(result[1].id)
    assert result[2].id == _id(1)


def test_delete_removes_block_and_unknown_id_errors() -> None:
    blocks = _paragraphs("a", "b")
    result = apply_ops(blocks, [DeleteOp(id=_id(0))])
    assert _md_list(result) == ["b"]
    _assert_op_error(blocks, [DeleteOp(id=_id(9))], code="unknown_id")


def test_merge_uses_first_id_in_document_order_and_keeps_id() -> None:
    blocks = _paragraphs("a", "b", "c")
    # ids are provided in reverse document order; a is still first in the doc.
    result = apply_ops(
        blocks,
        [MergeOp(ids=[_id(2), _id(0)], md="merged")],
    )
    assert _md_list(result) == ["merged", "b"]
    assert result[0].id == _id(0)
    assert result[1].id == _id(1)


def test_merge_validation_errors() -> None:
    blocks = _paragraphs("a", "b")
    _assert_op_error(
        blocks,
        [MergeOp(ids=[_id(0)], md="merged")],
        code="too_few",
    )
    _assert_op_error(
        blocks,
        [MergeOp(ids=[_id(0), _id(9)], md="merged")],
        code="unknown_id",
    )
    _assert_op_error(
        blocks,
        [MergeOp(ids=[_id(0), _id(0)], md="merged")],
        code="duplicate_id",
    )


def test_merge_multiblock_md_keeps_first_and_allocates_extra() -> None:
    blocks = _paragraphs("a", "b")
    result = apply_ops(
        blocks,
        [MergeOp(ids=[_id(0), _id(1)], md="first\n\nsecond")],
    )
    assert _md_list(result) == ["first", "second"]
    assert result[0].id == _id(0)
    assert result[1].id not in {_id(0), _id(1)}


def test_split_keeps_first_part_id_and_allocates_rest() -> None:
    blocks = _paragraphs("a", "tail")
    result = apply_ops(
        blocks,
        [SplitOp(id=_id(0), parts=["one", "two\n\nthree"])],
    )
    assert _md_list(result) == ["one", "two", "three", "tail"]
    assert result[0].id == _id(0)
    assert len({b.id for b in result}) == 4
    assert result[3].id == _id(1)


def test_split_validation_errors() -> None:
    blocks = _paragraphs("a")
    _assert_op_error(
        blocks,
        [SplitOp(id=_id(0), parts=["only"])],
        code="too_few",
    )
    _assert_op_error(
        blocks,
        [SplitOp(id=_id(9), parts=["a", "b"])],
        code="unknown_id",
    )
    _assert_op_error(
        blocks,
        [SplitOp(id=_id(0), parts=["a", "  "])],
        code="empty_md",
    )


def test_move_before_id_section_id_and_end() -> None:
    blocks = [
        _block(0, "# H1", "heading", 1),
        _block(1, "a"),
        _block(2, "b"),
        _block(3, "# H2", "heading", 1),
        _block(4, "c"),
    ]
    before = apply_ops(blocks, [MoveOp(id=_id(4), before_id=_id(1))])
    assert _md_list(before) == ["# H1", "c", "a", "b", "# H2"]
    assert before[1].id == _id(4)

    to_section = apply_ops(blocks, [MoveOp(id=_id(4), section_id=_id(0))])
    assert _md_list(to_section) == ["# H1", "a", "b", "c", "# H2"]
    assert to_section[3].id == _id(4)

    to_end = apply_ops(blocks, [MoveOp(id=_id(1))])
    assert _md_list(to_end) == ["# H1", "b", "# H2", "c", "a"]
    assert to_end[-1].id == _id(1)


def test_move_validation_errors() -> None:
    blocks = [
        _block(0, "# H1", "heading", 1),
        _block(1, "a"),
    ]
    _assert_op_error(
        blocks,
        [MoveOp(id=_id(1), before_id=_id(0), section_id=_id(0))],
        code="conflicting_targets",
    )
    _assert_op_error(
        blocks,
        [MoveOp(id=_id(1), before_id=_id(1))],
        code="self_target",
    )
    _assert_op_error(
        blocks,
        [MoveOp(id=_id(0), section_id=_id(0))],
        code="self_target",
    )
    _assert_op_error(
        blocks,
        [MoveOp(id=_id(9))],
        code="unknown_id",
    )
    _assert_op_error(
        blocks,
        [MoveOp(id=_id(1), before_id=_id(9))],
        code="unknown_id",
    )
    _assert_op_error(
        blocks,
        [MoveOp(id=_id(1), section_id=_id(1))],
        code="self_target",
    )
    blocks_with_paragraph = [
        _block(0, "# H1", "heading", 1),
        _block(1, "a"),
        _block(2, "b"),
    ]
    _assert_op_error(
        blocks_with_paragraph,
        [MoveOp(id=_id(2), section_id=_id(1))],
        code="not_heading",
    )


def test_move_section_target_must_be_heading() -> None:
    blocks = _paragraphs("a", "b")
    _assert_op_error(
        blocks,
        [MoveOp(id=_id(0), section_id=_id(1))],
        code="not_heading",
    )


def test_invalid_md_inputs_on_every_md_operation() -> None:
    blocks = _paragraphs("a", "b")
    for operation in [
        AppendOp(md=""),
        AppendOp(md="   \n"),
        InsertBeforeOp(before_id=_id(0), md=""),
        ReplaceOp(id=_id(0), md=""),
        MergeOp(ids=[_id(0), _id(1)], md=""),
    ]:
        _assert_op_error(blocks, [operation], code="empty_md")
    _assert_op_error(
        blocks,
        [AppendOp(md="a\x00b")],
        code="invalid_md",
    )
    _assert_op_error(
        blocks,
        [AppendOp(md="x" * (MAX_BLOCK_MD + 1))],
        code="md_too_long",
    )


def test_document_character_limit_is_enforced_atomically() -> None:
    block_md = "a" * MAX_BLOCK_MD
    blocks = [
        Block(id=_id(index), type="paragraph", md=block_md)
        for index in range(MAX_DOCUMENT_CHARS // MAX_BLOCK_MD)
    ]
    assert sum(len(b.md) for b in blocks) == MAX_DOCUMENT_CHARS
    _assert_op_error(
        blocks,
        [AppendOp(md="x")],
        code="document_too_large",
    )
    assert blocks == [
        Block(id=_id(index), type="paragraph", md=block_md)
        for index in range(MAX_DOCUMENT_CHARS // MAX_BLOCK_MD)
    ]


def test_failure_in_final_op_leaves_original_unchanged() -> None:
    blocks = _paragraphs("a", "b")
    snapshot = [block.model_dump() for block in blocks]
    ops = [
        ReplaceOp(id=_id(0), md="changed"),
        DeleteOp(id=_id(1)),
        AppendOp(md="x", section_id=_id(9)),
    ]
    _assert_op_error(blocks, ops, code="unknown_id", index=2)
    assert [block.model_dump() for block in blocks] == snapshot
    assert _md_list(blocks) == ["a", "b"]


def test_ops_apply_against_previous_op_state() -> None:
    blocks = _paragraphs("a", "b")
    result = apply_ops(
        blocks,
        [
            ReplaceOp(id=_id(0), md="changed"),
            DeleteOp(id=_id(1)),
            AppendOp(md="tail"),
        ],
    )
    assert _md_list(result) == ["changed", "tail"]


def test_created_blocks_cannot_be_referenced_in_same_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ids: Iterator[str] = iter(["bzzzzzzz"])
    monkeypatch.setattr(ops_module, "generate_block_id", lambda existing=None: next(ids))
    blocks = _paragraphs("a")
    ops = [
        ReplaceOp(id=_id(0), md="one\n\ntwo"),
        ReplaceOp(id="bzzzzzzz", md="x"),
    ]
    _assert_op_error(blocks, ops, code="unknown_id", index=1)


def test_51_ops_is_schema_error_and_50_is_allowed_by_schema() -> None:
    raw = [{"op": "noop"} for _ in range(51)]
    with pytest.raises(ValidationError):
        Operations.model_validate(raw)
    with pytest.raises(ValidationError):
        apply_ops([], raw)  # type: ignore[arg-type]
    Operations.model_validate(raw[:50])


def test_schema_rejects_unknown_op_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        Operations.model_validate([{"op": "explode"}])
    with pytest.raises(ValidationError):
        Operations.model_validate([{"op": "delete", "id": _id(0), "extra": 1}])
    with pytest.raises(ValidationError):
        Operations.model_validate([{"id": _id(0)}])


def test_apply_ops_accepts_mappings() -> None:
    blocks = [{"id": _id(0), "type": "paragraph", "md": "old"}]
    result = apply_ops(
        blocks,
        [{"op": "replace", "id": _id(0), "md": "new"}],
    )
    assert len(result) == 1
    assert result[0].id == _id(0)
    assert result[0].md == "new"
