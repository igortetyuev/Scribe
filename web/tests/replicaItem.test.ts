import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import {
  ReplicaItem,
  isUnappliedManualConflict,
} from '../src/components/ReplicaItem'
import type { UtteranceOut } from '../src/types'

function makeUtterance(
  overrides: Partial<UtteranceOut> = {},
): UtteranceOut {
  return {
    id: 1,
    document_id: 1,
    seq: 1,
    kind: 'manual',
    status: 'failed',
    text: 'Ручное редактирование не применено: конфликт версий',
    started_at: '2026-01-01T10:00:00Z',
    ended_at: '2026-01-01T10:00:00Z',
    understanding: null,
    reasoning: null,
    error_code: 'conflict',
    error_detail: 'manual_edit_not_applied',
    version_id: null,
    created_at: '2026-01-01T10:00:00Z',
    edits: [],
    ...overrides,
  }
}

function renderItem(
  utterance: UtteranceOut,
  props: Partial<{
    onRetry: (utterance: UtteranceOut) => void
  }> = {},
): string {
  return renderToStaticMarkup(
    createElement(ReplicaItem, {
      utterance,
      selected: false,
      onSelect: () => undefined,
      ...props,
    }),
  )
}

describe('isUnappliedManualConflict', () => {
  it('matches only the exact terminal manual conflict marker shape', () => {
    expect(isUnappliedManualConflict(makeUtterance())).toBe(true)
    expect(
      isUnappliedManualConflict(
        makeUtterance({ kind: 'manual', status: 'failed' }),
      ),
    ).toBe(true)
  })

  it('rejects every near-miss field variant', () => {
    const variants: Array<Partial<UtteranceOut>> = [
      { kind: 'manual_trigger' },
      { kind: 'speech' },
      { status: 'pending' },
      { status: 'applied' },
      { error_code: null },
      { error_code: 'llm_failed' },
      { error_detail: null },
      { error_detail: 'version_changed_during_processing' },
      { version_id: 0 },
      { version_id: 42 },
    ]
    for (const variant of variants) {
      expect(
        isUnappliedManualConflict(makeUtterance(variant)),
        JSON.stringify(variant),
      ).toBe(false)
    }
  })
})

describe('ReplicaItem conflict and failure rendering', () => {
  it('renders badge, specific note, and no retry for unapplied manual conflicts', () => {
    const markup = renderItem(makeUtterance(), {
      onRetry: () => undefined,
    })
    expect(markup).toContain('⚠ конфликт')
    expect(markup).toContain(
      'Ручная правка не применена: документ уже изменился.',
    )
    expect(markup).not.toContain('Документ изменился во время обработки.')
    expect(markup).not.toContain('replica-item__retry')
    expect(markup).not.toContain('Повторить')
  })

  it('keeps retry and generic note for retryable worker conflict rows', () => {
    const markup = renderItem(
      makeUtterance({
        kind: 'proofread',
        error_code: 'conflict',
        error_detail: 'version changed during processing',
        version_id: 12,
      }),
      { onRetry: () => undefined },
    )
    expect(markup).toContain('⚠ конфликт')
    expect(markup).toContain('Документ изменился во время обработки.')
    expect(markup).not.toContain('Ручная правка не применена')
    expect(markup).not.toContain('version changed during processing')
    expect(markup).toContain('replica-item__retry')
    expect(markup).toContain('aria-label="Повторить обработку реплики 1"')
  })

  it('keeps retry when a manual conflict row has a non-null version id', () => {
    const markup = renderItem(makeUtterance({ version_id: 7 }), {
      onRetry: () => undefined,
    })
    expect(markup).toContain('⚠ конфликт')
    expect(markup).toContain('Документ изменился во время обработки.')
    expect(markup).toContain('replica-item__retry')
  })

  it('renders safe generic behavior for ordinary and unknown failure codes', () => {
    const unknownMarkup = renderItem(
      makeUtterance({
        kind: 'speech',
        error_code: 'mystery_code',
        error_detail: 'raw internal detail',
        version_id: null,
      }),
      { onRetry: () => undefined },
    )
    expect(unknownMarkup).not.toContain('⚠ конфликт')
    expect(unknownMarkup).toContain('Ошибка обработки.')
    expect(unknownMarkup).not.toContain('mystery_code')
    expect(unknownMarkup).not.toContain('raw internal detail')
    expect(unknownMarkup).toContain('replica-item__retry')

    const knownMarkup = renderItem(
      makeUtterance({
        kind: 'speech',
        error_code: 'stt_failed',
        error_detail: 'unexpected detail',
        version_id: null,
      }),
      { onRetry: () => undefined },
    )
    expect(knownMarkup).not.toContain('⚠ конфликт')
    expect(knownMarkup).toContain('Не удалось распознать речь.')
    expect(knownMarkup).not.toContain('unexpected detail')
    expect(knownMarkup).toContain('replica-item__retry')
  })

  it('renders a localized quota failure without backend detail', () => {
    const markup = renderItem(
      makeUtterance({
        kind: 'speech',
        error_code: 'quota_exceeded',
        error_detail: 'backend detail must stay hidden',
        version_id: null,
      }),
      { onRetry: () => undefined },
    )

    expect(markup).toContain('Превышен лимит LLM. Попробуйте позже.')
    expect(markup).not.toContain('quota_exceeded')
    expect(markup).not.toContain('backend detail must stay hidden')
    expect(markup).toContain('replica-item__retry')
  })
})
