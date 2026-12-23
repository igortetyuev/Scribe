import { describe, expect, it } from 'vitest'

import {
  formFromSettings,
  maxOutputTokensWarning,
  validateSettingsForm,
} from '../src/components/SettingsDialog'
import type { EffectiveSettings } from '../src/types'

function settingsFixture(): EffectiveSettings {
  return {
    stt: {
      base_url: 'http://stt.local:8000',
      model: 'large-v3',
      language: 'ru',
      chunk_ms: 1000,
      streaming: 'auto',
    },
    llm: {
      base_url: 'https://llm.example/v1',
      model: 'gpt-x',
      temperature: 0.3,
      max_tokens: 4096,
      timeout_s: 120,
      system_prompt: 'Custom prompt',
      context_replicas: 2,
    },
    vad: {
      pause_s: 5,
      segment_silence_ms: 800,
      max_segment_s: 30,
      max_utterance_s: 120,
    },
    proofread: {
      auto_pause_s: 60,
      max_doc_chars: 60000,
    },
    llm_key: {
      configured: true,
      source: 'db',
      origin_matches: true,
    },
  }
}

function formWithProofread(overrides: {
  auto_pause_s?: string
  max_doc_chars?: string
}) {
  const form = formFromSettings(settingsFixture())
  return {
    ...form,
    proofread: { ...form.proofread, ...overrides },
  }
}

function formWithLlm(overrides: { model?: string; max_tokens?: string }) {
  const form = formFromSettings(settingsFixture())
  return {
    ...form,
    llm: { ...form.llm, ...overrides },
  }
}

describe('formFromSettings', () => {
  it('maps proofread values to form state', () => {
    const settings = settingsFixture()
    settings.proofread = { auto_pause_s: 15, max_doc_chars: 1234 }

    expect(formFromSettings(settings).proofread).toEqual({
      auto_pause_s: '15',
      max_doc_chars: '1234',
    })
  })
})

describe('maxOutputTokensWarning', () => {
  it('returns no warning for non-GigaChat models', () => {
    expect(maxOutputTokensWarning('gpt-x', 32000)).toBeNull()
    expect(maxOutputTokensWarning('my-gigachat-proxy', '32000')).toBeNull()
  })

  it('returns no warning for GigaChat at the 8192 boundary', () => {
    expect(maxOutputTokensWarning('GigaChat-2-Max', 8192)).toBeNull()
    expect(maxOutputTokensWarning('GigaChat-2-Max', '8192')).toBeNull()
  })

  it('warns for GigaChat above 8192', () => {
    expect(maxOutputTokensWarning('GigaChat-2-Max', 8193)).toContain('8192')
    expect(maxOutputTokensWarning('GigaChat-2-Max', '8193')).toContain('8192')
  })

  it.each(['gigachat-2-max', 'GIGACHAT-2-MAX', '  GigaChat-2-Max  '])(
    'matches GigaChat case-insensitively and trims model %j',
    (model) => {
      expect(maxOutputTokensWarning(model, '8193')).not.toBeNull()
    },
  )

  it.each(['', '   ', 'abc', '8193.5x', 'Infinity', 'NaN'])(
    'returns no misleading warning for non-numeric token text %j',
    (maxTokens) => {
      expect(maxOutputTokensWarning('GigaChat-2-Max', maxTokens)).toBeNull()
    },
  )
})

describe('validateSettingsForm', () => {
  it.each(['', '-1', '9', '3601', '60.5'])(
    'rejects invalid auto pause %j',
    (autoPause) => {
      const result = validateSettingsForm(
        formWithProofread({ auto_pause_s: autoPause }),
      )

      expect(result.payload).toBeNull()
      expect(
        result.errors.some((error) => error.includes('Автовычитка после паузы')),
      ).toBe(true)
    },
  )

  it.each(['0', '10', '3600'])(
    'accepts boundary auto pause %j',
    (autoPause) => {
      const result = validateSettingsForm(
        formWithProofread({ auto_pause_s: autoPause }),
      )

      expect(result.errors).toEqual([])
      expect(result.payload?.proofread?.auto_pause_s).toBe(Number(autoPause))
    },
  )

  it.each(['', '999', '200001', '1000.5'])(
    'rejects invalid max document chars %j',
    (maxChars) => {
      const result = validateSettingsForm(
        formWithProofread({ max_doc_chars: maxChars }),
      )

      expect(result.payload).toBeNull()
      expect(
        result.errors.some((error) =>
          error.includes('Макс. размер документа для вычитки'),
        ),
      ).toBe(true)
    },
  )

  it.each(['1000', '200000'])(
    'accepts boundary max document chars %j',
    (maxChars) => {
      const result = validateSettingsForm(
        formWithProofread({ max_doc_chars: maxChars }),
      )

      expect(result.errors).toEqual([])
      expect(result.payload?.proofread?.max_doc_chars).toBe(Number(maxChars))
    },
  )

  it('emits numeric proofread fields in the payload', () => {
    const result = validateSettingsForm(
      formWithProofread({ auto_pause_s: '10', max_doc_chars: '1000' }),
    )

    expect(result.errors).toEqual([])
    expect(result.payload?.proofread).toEqual({
      auto_pause_s: 10,
      max_doc_chars: 1000,
    })
    expect(typeof result.payload?.proofread?.auto_pause_s).toBe('number')
    expect(typeof result.payload?.proofread?.max_doc_chars).toBe('number')
  })

  it('keeps unrelated settings sections unchanged in the payload', () => {
    const settings = settingsFixture()
    const result = validateSettingsForm(formFromSettings(settings))

    expect(result.errors).toEqual([])
    expect(result.payload).toEqual({
      stt: settings.stt,
      llm: settings.llm,
      vad: settings.vad,
      proofread: settings.proofread,
    })
  })

  it('accepts 32000 max tokens for GigaChat and preserves payload construction', () => {
    const settings = settingsFixture()
    const result = validateSettingsForm(
      formWithLlm({ model: 'GigaChat-2-Max', max_tokens: '32000' }),
    )

    expect(maxOutputTokensWarning('GigaChat-2-Max', '32000')).not.toBeNull()
    expect(result.errors).toEqual([])
    expect(result.payload?.llm).toEqual({
      base_url: settings.llm.base_url,
      model: 'GigaChat-2-Max',
      temperature: settings.llm.temperature,
      max_tokens: 32000,
      timeout_s: settings.llm.timeout_s,
      system_prompt: settings.llm.system_prompt,
      context_replicas: settings.llm.context_replicas,
    })
  })

  it('keeps validation errors unchanged for GigaChat when max tokens is invalid', () => {
    const gigaResult = validateSettingsForm(
      formWithLlm({ model: 'GigaChat-2-Max', max_tokens: '131073' }),
    )
    const otherResult = validateSettingsForm(
      formWithLlm({ model: 'gpt-x', max_tokens: '131073' }),
    )

    expect(gigaResult.payload).toBeNull()
    expect(gigaResult.errors).toEqual(otherResult.errors)
    expect(gigaResult.errors).toContain(
      'Макс. токенов ответа LLM: допустимо от 1 до 131072.',
    )
  })
})
