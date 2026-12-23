import type { EditOut, UtteranceOut } from '../types'

export interface ThoughtBlockProps {
  utterance: UtteranceOut
}

interface DescribedOperation {
  label: string
  detail?: string
}

function stringValue(value: unknown): string | null {
  return typeof value === 'string' && value.length > 0 ? value : null
}

function describeOperation(op: Record<string, unknown>): DescribedOperation {
  const name = typeof op.op === 'string' ? op.op : 'unknown'
  const id = stringValue(op.id)
  const beforeId = stringValue(op.before_id)
  const sectionId = stringValue(op.section_id)
  const md = stringValue(op.md)

  switch (name) {
    case 'noop':
      return { label: 'Без изменений' }
    case 'append':
      return {
        label: sectionId
          ? `Добавить в конец раздела ${sectionId}`
          : 'Добавить в конец документа',
        detail: md ?? undefined,
      }
    case 'insert_before':
      return {
        label: beforeId
          ? `Вставить перед блоком ${beforeId}`
          : 'Вставить блок',
        detail: md ?? undefined,
      }
    case 'replace':
      return {
        label: id ? `Заменить блок ${id}` : 'Заменить блок',
        detail: md ?? undefined,
      }
    case 'delete':
      return { label: id ? `Удалить блок ${id}` : 'Удалить блок' }
    case 'merge': {
      const ids = Array.isArray(op.ids)
        ? op.ids.filter((value): value is string => typeof value === 'string')
        : []
      return {
        label:
          ids.length > 0
            ? `Объединить блоки ${ids.join(', ')}`
            : 'Объединить блоки',
        detail: md ?? undefined,
      }
    }
    case 'split': {
      const parts = Array.isArray(op.parts)
        ? op.parts.filter((value): value is string => typeof value === 'string')
        : []
      return {
        label: id
          ? `Разделить блок ${id} на ${parts.length || 2} частей`
          : 'Разделить блок',
        detail: parts.length > 0 ? parts.join('\n---\n') : undefined,
      }
    }
    case 'move':
      return {
        label:
          id && beforeId
            ? `Переместить блок ${id} перед ${beforeId}`
            : id && sectionId
              ? `Переместить блок ${id} в раздел ${sectionId}`
              : 'Переместить блок',
      }
    default: {
      const knownFields: Record<string, unknown> = {}
      for (const [key, value] of Object.entries(op)) {
        if (key !== 'op') {
          knownFields[key] = value
        }
      }
      return {
        label: `Операция ${name}`,
        detail:
          Object.keys(knownFields).length > 0
            ? JSON.stringify(knownFields, null, 2)
            : undefined,
      }
    }
  }
}

function OperationItem({ edit }: { edit: EditOut }) {
  const described = describeOperation(edit.op)
  return (
    <li className="thought-block__operation">
      <div className="thought-block__operation-label">
        <span className="thought-block__operation-ord">{edit.ord + 1}.</span>{' '}
        {described.label}
      </div>
      {described.detail && (
        <pre className="thought-block__operation-detail">
          {described.detail}
        </pre>
      )}
    </li>
  )
}

export function ThoughtBlock({ utterance }: ThoughtBlockProps) {
  const edits = [...utterance.edits].sort((a, b) => a.ord - b.ord)
  const summaryParts: string[] = []
  if (utterance.understanding) {
    summaryParts.push('понимание')
  }
  if (utterance.reasoning) {
    summaryParts.push('рассуждение')
  }
  if (edits.length > 0) {
    summaryParts.push(`операций: ${edits.length}`)
  }
  const summary =
    summaryParts.length > 0
      ? `Ход обработки: ${summaryParts.join(', ')}`
      : 'Ход обработки'

  return (
    <details className="thought-block">
      <summary className="thought-block__summary">{summary}</summary>
      <div className="thought-block__body">
        {utterance.understanding && (
          <section className="thought-block__section">
            <h4>Понимание</h4>
            <pre className="thought-block__text">
              {utterance.understanding}
            </pre>
          </section>
        )}
        {utterance.reasoning && (
          <section className="thought-block__section">
            <h4>Рассуждение</h4>
            <pre className="thought-block__text">{utterance.reasoning}</pre>
          </section>
        )}
        <section className="thought-block__section">
          <h4>Операции</h4>
          {edits.length > 0 ? (
            <ol className="thought-block__operations">
              {edits.map((edit) => (
                <OperationItem key={`${edit.ord}-${edit.op.op ?? ''}`} edit={edit} />
              ))}
            </ol>
          ) : (
            <p className="muted">Операций нет.</p>
          )}
        </section>
      </div>
    </details>
  )
}
