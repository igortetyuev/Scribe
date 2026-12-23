from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, NoReturn

from pydantic import BaseModel, ConfigDict, Field, RootModel

from scribe.doc.blocks import (
    MAX_BLOCK_MD,
    MAX_DOCUMENT_CHARS,
    Block,
    _as_block,
    _DraftBlock,
    _materialize,
    _parse_drafts,
    generate_block_id,
)

MAX_OPS = 50


class OpError(Exception):
    """Actionable edit-operation failure tied to a batch index."""

    def __init__(self, index: int, code: str, detail: str) -> None:
        self.index = index
        self.code = code
        self.detail = detail
        super().__init__(f"op {index}: {code}: {detail}")


class _OperationBase(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoopOp(_OperationBase):
    op: Literal["noop"] = "noop"


class AppendOp(_OperationBase):
    op: Literal["append"] = "append"
    md: str
    section_id: str | None = None


class InsertBeforeOp(_OperationBase):
    op: Literal["insert_before"] = "insert_before"
    before_id: str
    md: str


class ReplaceOp(_OperationBase):
    op: Literal["replace"] = "replace"
    id: str
    md: str


class DeleteOp(_OperationBase):
    op: Literal["delete"] = "delete"
    id: str


class MergeOp(_OperationBase):
    op: Literal["merge"] = "merge"
    ids: list[str]
    md: str


class SplitOp(_OperationBase):
    op: Literal["split"] = "split"
    id: str
    parts: list[str]


class MoveOp(_OperationBase):
    op: Literal["move"] = "move"
    id: str
    before_id: str | None = None
    section_id: str | None = None


Operation = Annotated[
    NoopOp
    | AppendOp
    | InsertBeforeOp
    | ReplaceOp
    | DeleteOp
    | MergeOp
    | SplitOp
    | MoveOp,
    Field(discriminator="op"),
]


class Operations(RootModel[list[Operation]]):
    root: Annotated[list[Operation], Field(max_length=MAX_OPS)]


# Ergonomic aliases for callers constructing/validating an op batch.
OperationBatch = Operations
OperationList = Operations
OpsList = Operations

# Short class aliases mirroring the op names in the design document.
Noop = NoopOp
Append = AppendOp
InsertBefore = InsertBeforeOp
Replace = ReplaceOp
Delete = DeleteOp
Merge = MergeOp
Split = SplitOp
Move = MoveOp


def _fail(index: int, code: str, detail: str) -> NoReturn:
    raise OpError(index, code, detail)


def _parse_op_md(index: int, md: str) -> list[_DraftBlock]:
    if len(md) > MAX_BLOCK_MD:
        _fail(
            index,
            "md_too_long",
            f"md has {len(md)} characters; maximum is {MAX_BLOCK_MD}",
        )
    try:
        drafts = _parse_drafts(md)
    except ValueError as exc:
        _fail(index, "invalid_md", str(exc))
    if not drafts:
        _fail(index, "empty_md", "md must parse into at least one block")
    return drafts


def _check_document_size(index: int, blocks: Sequence[Block]) -> None:
    total = sum(len(block.md) for block in blocks)
    if total > MAX_DOCUMENT_CHARS:
        _fail(
            index,
            "document_too_large",
            f"document has {total} characters; maximum is {MAX_DOCUMENT_CHARS}",
        )


def _section_end(blocks: Sequence[Block], heading_index: int) -> int:
    heading = blocks[heading_index]
    level = heading.level if heading.level is not None else 1
    end = heading_index + 1
    while end < len(blocks):
        candidate = blocks[end]
        if (
            candidate.type == "heading"
            and candidate.level is not None
            and candidate.level <= level
        ):
            break
        end += 1
    return end


def apply_ops(
    blocks: Sequence[Block | Mapping[str, Any]],
    ops: Sequence[Operation | Mapping[str, Any]] | Operations,
) -> list[Block]:
    """Apply operations in order atomically.

    Returns a new block list. The input sequence and its block objects are never
    mutated. Any failure raises :class:`OpError` and leaves the input unchanged.
    """
    current = [_as_block(block).model_copy(deep=True) for block in blocks]
    if isinstance(ops, Operations):
        operation_list = list(ops.root)
    else:
        operation_list = list(Operations.model_validate(list(ops)).root)

    if len(operation_list) > 1:
        for op_index, operation in enumerate(operation_list):
            if isinstance(operation, NoopOp):
                _fail(
                    op_index,
                    "noop_mixed",
                    "noop must be the only operation in the response",
                )

    if not operation_list:
        return current

    referenceable_ids = {block.id for block in current}
    used_ids = set(referenceable_ids)

    def new_id() -> str:
        candidate = generate_block_id(used_ids)
        used_ids.add(candidate)
        return candidate

    def lookup(op_index: int, block_id: str) -> int:
        if block_id not in referenceable_ids:
            _fail(
                op_index,
                "unknown_id",
                f"block id {block_id!r} does not exist (ids created in this "
                "response cannot be referenced)",
            )
        for position, block in enumerate(current):
            if block.id == block_id:
                return position
        _fail(
            op_index,
            "unknown_id",
            f"block id {block_id!r} does not exist at this point in the batch",
        )

    def materialize(drafts: Sequence[_DraftBlock], keep_id: str | None = None) -> list[Block]:
        result: list[Block] = []
        for draft_index, draft in enumerate(drafts):
            block_id = (
                keep_id
                if draft_index == 0 and keep_id is not None
                else new_id()
            )
            result.append(_materialize(draft, block_id))
        return result

    for op_index, operation in enumerate(operation_list):
        if isinstance(operation, NoopOp):
            continue

        if isinstance(operation, AppendOp):
            insert_at = len(current)
            if operation.section_id is not None:
                append_section_index = lookup(op_index, operation.section_id)
                heading = current[append_section_index]
                if heading.type != "heading":
                    _fail(
                        op_index,
                        "not_heading",
                        f"section_id {operation.section_id!r} is a "
                        f"{heading.type} block, not a heading",
                    )
                insert_at = _section_end(current, append_section_index)
            drafts = _parse_op_md(op_index, operation.md)
            current[insert_at:insert_at] = materialize(drafts)

        elif isinstance(operation, InsertBeforeOp):
            target_index = lookup(op_index, operation.before_id)
            drafts = _parse_op_md(op_index, operation.md)
            current[target_index:target_index] = materialize(drafts)

        elif isinstance(operation, ReplaceOp):
            target_index = lookup(op_index, operation.id)
            drafts = _parse_op_md(op_index, operation.md)
            current[target_index : target_index + 1] = materialize(drafts, keep_id=operation.id)

        elif isinstance(operation, DeleteOp):
            target_index = lookup(op_index, operation.id)
            del current[target_index]

        elif isinstance(operation, MergeOp):
            if len(operation.ids) < 2:
                _fail(
                    op_index,
                    "too_few",
                    f"merge requires at least 2 ids, got {len(operation.ids)}",
                )
            if len(set(operation.ids)) != len(operation.ids):
                _fail(
                    op_index,
                    "duplicate_id",
                    "merge ids must be distinct",
                )
            indices = [lookup(op_index, block_id) for block_id in operation.ids]
            drafts = _parse_op_md(op_index, operation.md)
            first_index = min(indices)
            keep_id = current[first_index].id
            replacement = materialize(drafts, keep_id=keep_id)
            removed = set(indices)
            current = [
                block for index, block in enumerate(current) if index not in removed
            ]
            current[first_index:first_index] = replacement

        elif isinstance(operation, SplitOp):
            target_index = lookup(op_index, operation.id)
            if len(operation.parts) < 2:
                _fail(
                    op_index,
                    "too_few",
                    f"split requires at least 2 parts, got {len(operation.parts)}",
                )
            replacement = []
            for part_index, part in enumerate(operation.parts):
                drafts = _parse_op_md(op_index, part)
                split_keep_id = operation.id if part_index == 0 else None
                replacement.extend(materialize(drafts, keep_id=split_keep_id))
            current[target_index : target_index + 1] = replacement

        elif isinstance(operation, MoveOp):
            source_index = lookup(op_index, operation.id)
            if operation.before_id is not None and operation.section_id is not None:
                _fail(
                    op_index,
                    "conflicting_targets",
                    "move accepts at most one of before_id or section_id",
                )
            if operation.before_id == operation.id:
                _fail(
                    op_index,
                    "self_target",
                    f"move target before_id cannot be the moved block {operation.id!r}",
                )
            if operation.section_id == operation.id:
                _fail(
                    op_index,
                    "self_target",
                    f"move target section_id cannot be the moved block {operation.id!r}",
                )
            move_before_index: int | None = None
            move_section_index: int | None = None
            if operation.before_id is not None:
                move_before_index = lookup(op_index, operation.before_id)
            if operation.section_id is not None:
                move_section_index = lookup(op_index, operation.section_id)
                section_block = current[move_section_index]
                if section_block.type != "heading":
                    _fail(
                        op_index,
                        "not_heading",
                        f"section_id {operation.section_id!r} is a "
                        f"{section_block.type} block, not a heading",
                    )

            moved = current.pop(source_index)
            if move_before_index is not None:
                assert operation.before_id is not None
                target_index = next(
                    index
                    for index, block in enumerate(current)
                    if block.id == operation.before_id
                )
                current.insert(target_index, moved)
            elif move_section_index is not None:
                assert operation.section_id is not None
                heading_index = next(
                    index
                    for index, block in enumerate(current)
                    if block.id == operation.section_id
                )
                insert_at = _section_end(current, heading_index)
                current.insert(insert_at, moved)
            else:
                current.append(moved)

        else:  # pragma: no cover - discriminated union prevents this
            _fail(op_index, "unknown_op", f"unsupported operation {operation!r}")

        _check_document_size(op_index, current)

    return current
