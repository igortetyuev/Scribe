"""Reprocess helpers: deterministic manual-edit adaptation for replays."""

from __future__ import annotations

import difflib
from collections.abc import Sequence

from scribe.doc.blocks import Block, export_markdown, reconcile
from scribe.llm.manual_transfer import ManualHunk

REPROCESS_TEXT = "Повторная обработка"


def manual_edit_hunks(
    before: Sequence[Block], after: Sequence[Block]
) -> list[ManualHunk]:
    """Contiguous before/after differences of a manual edit, with context."""
    before_mds = [block.md for block in before]
    after_mds = [block.md for block in after]
    matcher = difflib.SequenceMatcher(
        a=before_mds, b=after_mds, autojunk=False
    )
    hunks: list[ManualHunk] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        hunks.append(
            ManualHunk(
                before=before_mds[i1:i2],
                after=after_mds[j1:j2],
                context_before=before_mds[i1 - 1] if i1 > 0 else None,
                context_after=(
                    before_mds[i2] if i2 < len(before_mds) else None
                ),
            )
        )
    return hunks


def _find_replace_positions(
    state_mds: Sequence[str], before: list[str]
) -> list[int]:
    size = len(before)
    positions: list[int] = []
    for k in range(0, len(state_mds) - size + 1):
        if list(state_mds[k : k + size]) == before:
            positions.append(k)
    return positions


def _find_insert_positions(state_mds: Sequence[str], hunk: ManualHunk) -> list[int]:
    positions: list[int] = []
    for k in range(0, len(state_mds) + 1):
        if hunk.context_before is not None:
            if k == 0 or state_mds[k - 1] != hunk.context_before:
                continue
        elif k != 0:
            continue
        if hunk.context_after is not None:
            if k >= len(state_mds) or state_mds[k] != hunk.context_after:
                continue
        elif k != len(state_mds):
            continue
        positions.append(k)
    return positions


def _map_hunks(
    state_mds: Sequence[str], hunks: Sequence[ManualHunk]
) -> list[tuple[int, int, list[str]]] | None:
    """Map every hunk to a state range; None when mapping is not unique."""
    mapped: list[tuple[int, int, list[str]]] = []
    for hunk in hunks:
        if hunk.before:
            positions = _find_replace_positions(state_mds, hunk.before)
        else:
            positions = _find_insert_positions(state_mds, hunk)
        if len(positions) != 1:
            return None
        start = positions[0]
        mapped.append((start, start + len(hunk.before), hunk.after))
    ranges = sorted((start, end) for start, end, _ in mapped)
    for index in range(1, len(ranges)):
        if ranges[index][0] < ranges[index - 1][1]:
            return None
    return mapped


def _apply_mapped_hunks(
    state: Sequence[Block],
    mapped: Sequence[tuple[int, int, list[str]]],
) -> list[Block]:
    mds = [block.md for block in state]
    for start, end, after in sorted(mapped, key=lambda item: item[0], reverse=True):
        mds[start:end] = after
    markdown = "\n\n".join(md.rstrip("\n") for md in mds) + "\n"
    return reconcile(state, markdown)[0]


def adapt_manual_edit(
    state: Sequence[Block],
    before: Sequence[Block],
    after: Sequence[Block],
) -> tuple[list[Block] | None, str]:
    """Adapt a manual edit onto state.

    Returns ``(blocks, method)`` where method is ``exact`` (state still equals
    the edit's parent, apply the stored after-content), ``mapped`` (edit hunks
    relocated deterministically onto unique anchors), or ``none`` (caller must
    fall back to the LLM transfer; ``blocks`` is None).
    """
    if export_markdown(state) == export_markdown(before):
        return reconcile(state, export_markdown(after))[0], "exact"
    hunks = manual_edit_hunks(before, after)
    mapped = _map_hunks([block.md for block in state], hunks)
    if mapped is not None:
        return _apply_mapped_hunks(state, mapped), "mapped"
    return None, "none"


__all__ = [
    "REPROCESS_TEXT",
    "adapt_manual_edit",
    "manual_edit_hunks",
]
