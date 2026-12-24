import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import { ReplicaItem } from '../src/components/ReplicaItem'
import {
  ReplicaPane,
  ReprocessAction,
} from '../src/components/ReplicaPane'
import {
  REPROCESS_FALLBACK_ERROR,
  describeReprocessError,
  isDocumentBusy,
} from '../src/lib/reprocess'
import type {
  DocumentDetailOut,
  UtteranceOut,
} from '../src/types'

function makeUtterance(
  overrides: Partial<UtteranceOut> = {},
): UtteranceOut {
  return {
    id: 1,
    document_id: 1,
    seq: 1,
    kind: 'reprocess',
    status: 'pending',
    text: 'Повторная обработка',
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

function actionsRowMarkup(markup: string): string {
  const match = markup.match(
    /<div class="record-controls__actions">(.+?)<\/div>/,
  )
  expect(match).not.toBeNull()
  return match?.[1] ?? ''
}

function reprocessButtonMarkup(markup: string): string {
  const match = markup.match(
    /<button[^>]*reprocess-action__button[^>]*>[\s\S]*?<\/button>/,
  )
  expect(match).not.toBeNull()
  return match?.[0] ?? ''
}

describe('isDocumentBusy', () => {
  it('returns false for an empty utterance list', () => {
    expect(isDocumentBusy([])).toBe(false)
  })

  it('covers every kind and status combination', () => {
    const kinds = [
      'speech',
      'manual',
      'import',
      'restore',
      'proofread',
      'reprocess',
      'unknown',
    ]
    const statuses = [
      'collecting',
      'pending',
      'processing',
      'applied',
      'noop',
      'failed',
      'unknown',
    ]
    const busy = new Set(['collecting', 'pending', 'processing'])
    for (const kind of kinds) {
      for (const status of statuses) {
        expect(
          isDocumentBusy([{ kind, status }]),
          `${kind}/${status}`,
        ).toBe(busy.has(status))
      }
    }
  })

  it('returns true when any row is collecting, pending, or processing', () => {
    for (const status of ['collecting', 'pending', 'processing']) {
      expect(
        isDocumentBusy([
          makeUtterance({ id: 1, status: 'applied' }),
          makeUtterance({ id: 2, kind: 'speech', status }),
        ]),
        status,
      ).toBe(true)
    }
  })

  it('returns false when every row is settled', () => {
    expect(
      isDocumentBusy([
        makeUtterance({ id: 1, kind: 'speech', status: 'applied' }),
        makeUtterance({ id: 2, kind: 'reprocess', status: 'failed' }),
        makeUtterance({ id: 3, kind: 'proofread', status: 'noop' }),
      ]),
    ).toBe(false)
  })
})

describe('describeReprocessError', () => {
  it('maps document_busy safely', () => {
    const message = describeReprocessError('document_busy')
    expect(message).toContain('Документ занят')
    expect(message).not.toContain('document_busy')
  })

  it('maps nothing_to_reprocess safely', () => {
    const message = describeReprocessError('nothing_to_reprocess')
    expect(message).toContain('нет реплик')
  })

  it('falls back safely for unknown, empty, and inherited codes', () => {
    for (const code of [
      null,
      undefined,
      '',
      'mystery_code',
      'reprocess_in_progress',
      'toString',
    ]) {
      const message = describeReprocessError(code)
      expect(message).toBe(REPROCESS_FALLBACK_ERROR)
      if (code) {
        expect(message).not.toContain(code)
      }
    }
  })
})

describe('ReprocessAction', () => {
  it('renders the approved icon button label and title', () => {
    const markup = renderToStaticMarkup(
      createElement(ReprocessAction, {
        disabled: true,
        pending: true,
        onReprocess: () => undefined,
      }),
    )
    const button = reprocessButtonMarkup(markup)
    expect(button).toContain('disabled=""')
    expect(button).toContain('aria-busy="true"')
    expect(button).toContain('Повторная обработка: заново обработать все реплики')
    expect(button).toContain('aria-label="Повторная обработка"')
    expect(button).not.toContain('>Повторная обработка<')
  })

  it('renders an enabled button when idle', () => {
    const markup = renderToStaticMarkup(
      createElement(ReprocessAction, {
        disabled: false,
        pending: false,
        onReprocess: () => undefined,
      }),
    )
    const button = reprocessButtonMarkup(markup)
    expect(button).not.toContain('disabled')
    expect(button).not.toContain('aria-busy')
  })
})

describe('ReplicaPane action row', () => {
  it('renders record, proofread, and reprocess buttons in one row', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaPane, {
        document: makeDocument(),
        utterances: [],
        selectedUtteranceId: null,
      }),
    )
    const row = actionsRowMarkup(markup)
    const startLabel = 'aria-label="Начать запись"'
    const proofreadLabel = 'aria-label="Вычитать документ"'
    const reprocessLabel = 'aria-label="Повторная обработка"'
    expect(row).toContain(startLabel)
    expect(row).toContain(proofreadLabel)
    expect(row).toContain(reprocessLabel)
    expect(row.indexOf(startLabel)).toBeLessThan(row.indexOf(proofreadLabel))
    expect(row.indexOf(proofreadLabel)).toBeLessThan(row.indexOf(reprocessLabel))
  })

  it('disables the reprocess button while any row is busy', () => {
    for (const status of ['collecting', 'pending', 'processing']) {
      const markup = renderToStaticMarkup(
        createElement(ReplicaPane, {
          document: makeDocument(),
          utterances: [
            makeUtterance({ kind: 'speech', status }),
          ],
          selectedUtteranceId: null,
        }),
      )
      expect(
        reprocessButtonMarkup(actionsRowMarkup(markup)),
        status,
      ).toContain('disabled')
    }
  })

  it('keeps the button enabled when every row is settled', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaPane, {
        document: makeDocument(),
        utterances: [
          makeUtterance({
            id: 1,
            kind: 'reprocess',
            status: 'failed',
          }),
          makeUtterance({
            id: 2,
            kind: 'speech',
            status: 'applied',
          }),
        ],
        selectedUtteranceId: null,
      }),
    )
    expect(
      reprocessButtonMarkup(actionsRowMarkup(markup)),
    ).not.toContain('disabled')
  })
})

describe('ReplicaItem reprocess rows', () => {
  it('renders the reprocess kind label and row text', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaItem, {
        utterance: makeUtterance({
          kind: 'reprocess',
          status: 'pending',
          text: 'Повторная обработка',
        }),
        selected: false,
        onSelect: () => undefined,
      }),
    )
    expect(markup).toContain('Повторная обработка')
    expect(markup).toContain('⟳ повторная обработка')
  })

  it('renders the reset summary in the thought block', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaItem, {
        utterance: makeUtterance({
          kind: 'reprocess',
          status: 'applied',
          understanding:
            'Документ возвращён к исходному состоянию. В очередь поставлено: реплик 3.',
        }),
        selected: false,
        onSelect: () => undefined,
      }),
    )
    expect(markup).toContain('реплик 3')
  })

  it('renders the manual_transfer_failed failure message', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaItem, {
        utterance: makeUtterance({
          kind: 'manual',
          status: 'failed',
          error_code: 'manual_transfer_failed',
        }),
        selected: false,
        onSelect: () => undefined,
      }),
    )
    expect(markup).toContain('Не удалось перенести ручную правку.')
  })
})
