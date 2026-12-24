import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import { ReplicaItem } from '../src/components/ReplicaItem'
import { ReplicaPane } from '../src/components/ReplicaPane'
import type { DocumentDetailOut, UtteranceOut } from '../src/types'

function makeUtterance(
  overrides: Partial<UtteranceOut> = {},
): UtteranceOut {
  return {
    id: 1,
    document_id: 1,
    seq: 1,
    kind: 'speech',
    status: 'applied',
    text: 'Текст реплики',
    started_at: null,
    ended_at: null,
    understanding: null,
    reasoning: null,
    error_code: null,
    error_detail: null,
    version_id: null,
    created_at: '2026-01-01T10:00:00Z',
    edits: [],
    ...overrides,
  }
}

function makeDocument(): DocumentDetailOut {
  return {
    id: 1,
    title: 'Документ',
    head_version_id: null,
    created_at: '2026-01-01T10:00:00Z',
    updated_at: '2026-01-01T10:00:00Z',
    head_version: null,
    versions: [],
    utterances: [],
  }
}

describe('ReplicaItem delete action', () => {
  it('renders the trash icon button when the row is deletable', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaItem, {
        utterance: makeUtterance(),
        selected: false,
        deletable: true,
        onSelect: () => undefined,
        onDelete: () => undefined,
      }),
    )

    expect(markup).toContain('replica-item__delete')
    expect(markup).toContain('aria-label="Удалить последний шаг истории 1"')
    expect(markup).toContain('title="Удалить последний шаг истории"')
  })

  it('renders the delete error below the row', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaItem, {
        utterance: makeUtterance(),
        selected: false,
        deletable: true,
        deleteError: 'Нельзя удалить шаг.',
        onSelect: () => undefined,
        onDelete: () => undefined,
      }),
    )

    expect(markup).toContain('role="alert"')
    expect(markup).toContain('Нельзя удалить шаг.')
  })
})

describe('ReplicaPane delete action visibility', () => {
  it('shows the delete button only on the latest settled utterance', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaPane, {
        document: makeDocument(),
        utterances: [
          makeUtterance({ id: 1, seq: 1, text: 'Первый шаг' }),
          makeUtterance({ id: 2, seq: 2, text: 'Последний шаг' }),
        ],
        selectedUtteranceId: null,
      }),
    )

    expect(markup).not.toContain('aria-label="Удалить последний шаг истории 1"')
    expect(markup).toContain('aria-label="Удалить последний шаг истории 2"')
  })

  it('hides the delete button while any utterance is busy', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaPane, {
        document: makeDocument(),
        utterances: [
          makeUtterance({ id: 1, seq: 1, status: 'processing' }),
          makeUtterance({ id: 2, seq: 2, status: 'applied' }),
        ],
        selectedUtteranceId: null,
      }),
    )

    expect(markup).not.toContain('replica-item__delete')
  })
})
