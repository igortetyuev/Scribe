# ruff: noqa: RUF001
"""Manual-edit transfer and semantic propagation of user edits."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from scribe.doc.blocks import Block
from scribe.llm.editor import (
    OPERATION_SCHEMAS_TEXT,
    CredentialResolver,
    Editor,
    EditorOutcome,
    SleepFn,
)
from scribe.services.settings import LlmSettings

MANUAL_TRANSFER_SYSTEM_PROMPT = f"""\
Ты переносишь ручную правку пользователя на новую редакцию документа.
Документ надиктован голосом и заново собран из тех же реплик, поэтому его
текст может отличаться от того, к которому пользователь применял правку:
другие формулировки, порядок, разбиение на блоки.
Тебе прислан JSON:
{{"document": {{"title": ..., "blocks": [{{"id", "type", "md"}}]}},
 "manual_edit": {{"hunks": [{{"before": [...], "after": [...],
   "context_before": ..., "context_after": ...}}]}}}}
before — markdown блоков до правки, after — после правки; пустой before
означает вставку, пустой after — удаление. context_before/context_after —
markdown соседних блоков до и после изменённого места (или null).
- Пойми намерение каждой правки: что пользователь исправил, добавил,
  удалил или переставил.
- Найди в document соответствующие места по смыслу и перенеси на них то же
  намерение, сохраняя формулировки пользователя из after там, где они
  относятся к найденному месту.
- Меняй только то, что относится к правке; остальной текст не трогай.
- Если намерение правки уже отражено в document, верни ровно одну операцию
  {{"op":"noop"}}.
- Если для правки в document нет соответствующего места, не выдумывай его и
  пропусти эту правку.

RESPONSE CONTRACT (fixed, non-editable):
- Reply with exactly one JSON object and nothing else. No markdown fences,
  no explanatory text before or after the JSON.
- Key order: "understanding" first, then "operations".
- "understanding" is a string of 1-3 sentences describing the intent of the
  manual edit and where you applied it.
- "operations" is an array of at most 50 edit operations applied in order.
- Use only server block ids from document.blocks. Never invent ids and never
  reference an id created by an earlier operation in the same response.
{OPERATION_SCHEMAS_TEXT}\
- If no edit is needed, use exactly one {{"op":"noop"}} operation and nothing
  else in operations.
"""


@dataclass(frozen=True, slots=True)
class ManualHunk:
    """One contiguous difference between the before/after of a manual edit."""

    before: list[str]
    after: list[str]
    context_before: str | None
    context_after: str | None


def _as_block(block: Block | Mapping[str, Any]) -> Block:
    if isinstance(block, Block):
        return block
    return Block.model_validate(block)


def build_transfer_payload(
    blocks: Sequence[Block | Mapping[str, Any]],
    hunks: Sequence[ManualHunk],
    *,
    title: str | None,
) -> dict[str, Any]:
    return {
        "document": {
            "title": title,
            "blocks": [
                {"id": block.id, "type": block.type, "md": block.md}
                for block in (_as_block(block) for block in blocks)
            ],
        },
        "manual_edit": {
            "hunks": [
                {
                    "before": hunk.before,
                    "after": hunk.after,
                    "context_before": hunk.context_before,
                    "context_after": hunk.context_after,
                }
                for hunk in hunks
            ]
        },
    }


MANUAL_PROPAGATION_SYSTEM_PROMPT = f"""\
Ты — главный редактор живого документа. Пользователь вручную изменил текст
документа. Эта правка является авторитетным уточнением смысла; в текущем
document она может быть уже отражена полностью или частично.
Тебе прислан JSON:
{{"document": {{"title": ..., "blocks": [{{"id", "type", "md"}}]}},
 "manual_edit": {{"hunks": [{{"before": [...], "after": [...],
   "context_before": ..., "context_after": ...}}]}}}}
before — markdown блоков до ручной правки, after — после неё; пустой before
означает вставку, пустой after — удаление. context_before/context_after —
markdown соседних блоков до и после изменённого места (или null).

Задача:
- Пойми намерение каждой правки: что именно пользователь исправил, добавил,
  удалил или переставил. Формулировки пользователя в after авторитетны; не
  переформулируй их без необходимости и не отменяй эту правку.
- Если сама правка ещё не отражена в document, примени её в подходящем месте,
  сохраняя формулировки пользователя. Если уже отражена, не дублируй текст.
  При удалении отсутствие удалённого текста и является отражением правки;
  не восстанавливай удалённое.
- Используй правку как новое уточнение контекста всего документа. Распространи
  её прямые следствия: унифицируй названия, термины, обозначения и ссылки;
  исправь логические цепочки, причинно-следственные связи, нумерацию, выводы,
  заголовки и структуру, если они стали неверными из-за этой правки.
- Меняй только то, что действительно следует из правки. Не переписывай
  незатронутые факты и не удаляй детали, которые остаются верными.
- Если правка и все её необходимые следствия уже отражены в document, верни
  ровно одну операцию {{"op":"noop"}}.

RESPONSE CONTRACT (fixed, non-editable):
- Reply with exactly one JSON object and nothing else. No markdown fences,
  no explanatory text before or after the JSON.
- Key order: "understanding" first, then "operations".
- "understanding" is a string of 1-3 sentences describing the intent of the
  manual edit and which contextual consequences you applied.
- "operations" is an array of at most 50 edit operations applied in order.
- Use only server block ids from document.blocks. Never invent ids and never
  reference an id created by an earlier operation in the same response.
{OPERATION_SCHEMAS_TEXT}\
- If no edit is needed, use exactly one {{"op":"noop"}} operation and nothing
  else in operations.
"""


class ManualEditTransfer:
    """Re-apply a manual edit on a rebuilt document via the editor contract."""

    def __init__(
        self,
        session: AsyncSession | None = None,
        *,
        credentials_resolver: CredentialResolver | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: SleepFn | None = None,
    ) -> None:
        self._editor = Editor(
            session=session,
            credentials_resolver=credentials_resolver,
            transport=transport,
            sleep=sleep,
        )

    async def transfer(
        self,
        blocks: Sequence[Block | Mapping[str, Any]],
        hunks: Sequence[ManualHunk],
        settings: LlmSettings,
        *,
        title: str | None = None,
    ) -> EditorOutcome:
        payload = build_transfer_payload(blocks, hunks, title=title)
        return await self._editor.run_contract(
            blocks,
            settings,
            system_prompt=MANUAL_TRANSFER_SYSTEM_PROMPT,
            payload=payload,
        )


class ManualEditPropagator:
    """Propagate the semantic consequences of a manual edit through a document."""

    def __init__(
        self,
        session: AsyncSession | None = None,
        *,
        credentials_resolver: CredentialResolver | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: SleepFn | None = None,
    ) -> None:
        self._editor = Editor(
            session=session,
            credentials_resolver=credentials_resolver,
            transport=transport,
            sleep=sleep,
        )

    async def propagate(
        self,
        blocks: Sequence[Block | Mapping[str, Any]],
        hunks: Sequence[ManualHunk],
        settings: LlmSettings,
        *,
        title: str | None = None,
    ) -> EditorOutcome:
        payload = build_transfer_payload(blocks, hunks, title=title)
        return await self._editor.run_contract(
            blocks,
            settings,
            system_prompt=MANUAL_PROPAGATION_SYSTEM_PROMPT,
            payload=payload,
        )
