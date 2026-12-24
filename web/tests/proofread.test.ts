import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import { ReplicaItem } from '../src/components/ReplicaItem'
import {
  ProofreadAction,
  ReplicaPane,
} from '../src/components/ReplicaPane'
import {
  PROOFREAD_FALLBACK_ERROR,
  describeProofreadError,
  isProofreadInFlight,
} from '../src/lib/proofread'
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
    kind: 'proofread',
    status: 'pending',
    text: 'Вычитка документа',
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

function proofreadButtonMarkup(markup: string): string {
  const match = markup.match(
    /<button[^>]*>Вычитать документ<\/button>/,
  )
  expect(match).not.toBeNull()
  return match?.[0] ?? ''
}

describe('isProofreadInFlight', () => {
  it('returns false for an empty utterance list', () => {
    expect(isProofreadInFlight([])).toBe(false)
  })

  it('covers every kind and status combination', () => {
    const kinds = [
      'speech',
      'manual',
      'import',
      'restore',
      'proofread',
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
    for (const kind of kinds) {
      for (const status of statuses) {
        const expected =
          kind === 'proofread' &&
          (status === 'pending' || status === 'processing')
        expect(
          isProofreadInFlight([{ kind, status }]),
          `${kind}/${status}`,
        ).toBe(expected)
      }
    }
  })

  it('ignores pending and processing speech rows while recording', () => {
    const utterances = [
      makeUtterance({ id: 1, kind: 'speech', status: 'processing' }),
      makeUtterance({ id: 2, kind: 'speech', status: 'pending' }),
      makeUtterance({ id: 3, kind: 'proofread', status: 'failed' }),
      makeUtterance({ id: 4, kind: 'proofread', status: 'applied' }),
      makeUtterance({ id: 5, kind: 'proofread', status: 'noop' }),
    ]
    expect(isProofreadInFlight(utterances)).toBe(false)
  })

  it('returns true when one proofread row is pending or processing', () => {
    expect(
      isProofreadInFlight([
        makeUtterance({ id: 1, status: 'applied' }),
        makeUtterance({ id: 2, status: 'pending' }),
      ]),
    ).toBe(true)
    expect(
      isProofreadInFlight([
        makeUtterance({ id: 1, status: 'failed' }),
        makeUtterance({ id: 2, status: 'processing' }),
      ]),
    ).toBe(true)
  })
})

describe('describeProofreadError', () => {
  it('maps proofread_in_progress safely', () => {
    const message = describeProofreadError('proofread_in_progress')
    expect(message.toLowerCase()).toContain('вычитка уже выполняется')
  })

  it('maps document_empty safely', () => {
    const message = describeProofreadError('document_empty')
    expect(message.toLowerCase()).toContain('нет текста')
  })

  it('maps doc_too_large and hints at raising the limit in settings', () => {
    const message = describeProofreadError('doc_too_large')
    expect(message).toContain('Документ слишком большой для вычитки.')
    expect(message.toLowerCase()).toContain('настройк')
  })

  it('falls back safely for unknown, empty, and inherited codes', () => {
    for (const code of [null, undefined, '', 'mystery_code', 'toString']) {
      const message = describeProofreadError(code)
      expect(message).toBe(PROOFREAD_FALLBACK_ERROR)
      if (code) {
        expect(message).not.toContain(code)
      }
    }
  })
})

describe('ProofreadAction', () => {
  it('renders the approved button text and inline error', () => {
    const markup = renderToStaticMarkup(
      createElement(ProofreadAction, {
        disabled: true,
        pending: true,
        error: 'Документ слишком большой для вычитки. Увеличьте лимит в настройках.',
        onProofread: () => undefined,
      }),
    )
    const button = proofreadButtonMarkup(markup)
    expect(button).toContain('disabled=""')
    expect(button).toContain('aria-busy="true"')
    expect(markup).toContain('role="alert"')
    expect(markup).toContain('Увеличьте лимит в настройках.')
  })

  it('renders an enabled button without an error when idle', () => {
    const markup = renderToStaticMarkup(
      createElement(ProofreadAction, {
        disabled: false,
        pending: false,
        error: null,
        onProofread: () => undefined,
      }),
    )
    const button = proofreadButtonMarkup(markup)
    expect(button).not.toContain('disabled')
    expect(button).not.toContain('aria-busy')
    expect(markup).not.toContain('role="alert"')
  })
})

describe('ReplicaPane proofread action', () => {
  it('disables the button while a proofread row is pending or processing', () => {
    for (const status of ['pending', 'processing']) {
      const markup = renderToStaticMarkup(
        createElement(ReplicaPane, {
          document: makeDocument(),
          utterances: [makeUtterance({ status })],
          selectedUtteranceId: null,
        }),
      )
      expect(proofreadButtonMarkup(markup)).toContain('disabled')
    }
  })

  it('keeps the button enabled during recording and for settled proofread rows', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaPane, {
        document: makeDocument(),
        utterances: [
          makeUtterance({
            id: 1,
            kind: 'speech',
            status: 'processing',
            text: 'Идёт запись',
          }),
          makeUtterance({
            id: 2,
            kind: 'proofread',
            status: 'failed',
            error_code: 'doc_too_large',
          }),
          makeUtterance({
            id: 3,
            kind: 'proofread',
            status: 'applied',
          }),
        ],
        selectedUtteranceId: null,
        connectionState: 'connected',
      }),
    )
    expect(proofreadButtonMarkup(markup)).not.toContain('disabled')
  })

  it('renders the proofread action above the replica list', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaPane, {
        document: makeDocument(),
        utterances: [],
        selectedUtteranceId: null,
      }),
    )
    expect(markup.indexOf('proofread-action')).toBeLessThan(
      markup.indexOf('replica-list'),
    )
  })
})

describe('ReplicaItem proofread rows', () => {
  it('renders the manual proofread row label and text', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaItem, {
        utterance: makeUtterance({
          kind: 'proofread',
          status: 'pending',
          text: 'Вычитка документа',
        }),
        selected: false,
        onSelect: () => undefined,
      }),
    )
    expect(markup).toContain('Вычитка документа')
    expect(markup).toContain('✓ вычитка')
    expect(markup).not.toContain('Автовычитка документа')
  })

  it('renders the automatic proofread row with the shared kind label', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaItem, {
        utterance: makeUtterance({
          kind: 'proofread',
          status: 'applied',
          text: 'Автовычитка документа',
        }),
        selected: false,
        onSelect: () => undefined,
      }),
    )
    expect(markup).toContain('Автовычитка документа')
    expect(markup).toContain('✓ вычитка')
  })

  it('renders the doc_too_large failure, retry button, and thought block', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaItem, {
        utterance: makeUtterance({
          kind: 'proofread',
          status: 'failed',
          text: '',
          error_code: 'doc_too_large',
          understanding: 'Тема: договор и сроки',
          reasoning: 'Не уверен в одном термине',
        }),
        selected: false,
        retrying: false,
        onSelect: () => undefined,
        onRetry: () => undefined,
      }),
    )
    expect(markup).toContain('Документ слишком большой для вычитки.')
    expect(markup.toLowerCase()).toContain('настройк')
    expect(markup).toContain('Повторить')
    expect(markup).toContain('aria-label="Повторить обработку реплики 1"')
    expect(markup).toContain('Тема: договор и сроки')
    expect(markup).toContain('Не уверен в одном термине')
    expect(markup).not.toContain('disabled')
  })

  it('renders a specific message and safe detail for llm_bad_request', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaItem, {
        utterance: makeUtterance({
          status: 'failed',
          error_code: 'llm_bad_request',
          error_detail: 'model not found',
        }),
        selected: false,
        onSelect: () => undefined,
      }),
    )
    expect(markup).toContain('Запрос отклонён')
    expect(markup).not.toContain('Ошибка обработки.')
    expect(markup).toContain('model not found')
  })

  it('renders a specific message and detail for llm_unavailable', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaItem, {
        utterance: makeUtterance({
          status: 'failed',
          error_code: 'llm_unavailable',
          error_detail: 'connection refused',
        }),
        selected: false,
        onSelect: () => undefined,
      }),
    )
    expect(markup).toContain('Эндпоинт недоступен')
    expect(markup).toContain('connection refused')
  })

  it('renders a specific message and detail for llm_protocol', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaItem, {
        utterance: makeUtterance({
          status: 'failed',
          error_code: 'llm_protocol',
          error_detail: 'unexpected chunk shape',
        }),
        selected: false,
        onSelect: () => undefined,
      }),
    )
    expect(markup).toContain('неожиданный формат протокола')
    expect(markup).toContain('unexpected chunk shape')
  })

  it('bounds long error detail to 160 characters', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaItem, {
        utterance: makeUtterance({
          status: 'failed',
          error_code: 'llm_bad_request',
          error_detail: 'x'.repeat(200),
        }),
        selected: false,
        onSelect: () => undefined,
      }),
    )
    expect(markup).toContain('x'.repeat(160))
    expect(markup).not.toContain('x'.repeat(161))
  })

  it('renders a specific message without detail for conflict', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaItem, {
        utterance: makeUtterance({
          status: 'failed',
          error_code: 'conflict',
          error_detail: 'version changed during processing',
        }),
        selected: false,
        onSelect: () => undefined,
      }),
    )
    expect(markup).toContain('Документ изменился во время обработки.')
    expect(markup).not.toContain('version changed during processing')
  })

  it('renders a specific message without detail for editor_error', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaItem, {
        utterance: makeUtterance({
          status: 'failed',
          error_code: 'editor_error',
          error_detail: 'internal traceback text',
        }),
        selected: false,
        onSelect: () => undefined,
      }),
    )
    expect(markup).toContain('Внутренняя ошибка обработки.')
    expect(markup).not.toContain('internal traceback text')
  })

  it('renders a specific message without detail for llm_key_unreadable', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaItem, {
        utterance: makeUtterance({
          status: 'failed',
          error_code: 'llm_key_unreadable',
          error_detail: 'key material snippet',
        }),
        selected: false,
        onSelect: () => undefined,
      }),
    )
    expect(markup).toContain('расшифровать')
    expect(markup).not.toContain('key material snippet')
  })

  it('falls back to the generic message without detail for unknown codes', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaItem, {
        utterance: makeUtterance({
          status: 'failed',
          error_code: 'mystery_code',
          error_detail: 'some detail',
        }),
        selected: false,
        onSelect: () => undefined,
      }),
    )
    expect(markup).toContain('Ошибка обработки.')
    expect(markup).not.toContain('some detail')
  })

  it('preserves the disabled retry state for a failed proofread row', () => {
    const markup = renderToStaticMarkup(
      createElement(ReplicaItem, {
        utterance: makeUtterance({
          kind: 'proofread',
          status: 'failed',
          error_code: 'doc_too_large',
        }),
        selected: false,
        retrying: true,
        onSelect: () => undefined,
        onRetry: () => undefined,
      }),
    )
    expect(markup).toContain('Повтор…')
    expect(markup).toContain('disabled=""')
  })
})
