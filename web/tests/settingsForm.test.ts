import { readFileSync } from 'node:fs'

import { describe, expect, it } from 'vitest'

import {
  beginSemanticCheck,
  createSemanticCheckToken,
  formFromSettings,
  invalidateSemanticCheck,
  isSemanticCheckCurrent,
  maxOutputTokensWarning,
  semanticCheckItems,
  semanticErrorText,
  validateSettingsForm,
} from '../src/components/SettingsDialog'
import type {
  EffectiveSettings,
  SemanticCheckResult,
  SemanticSettings,
} from '../src/types'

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
    semantic: {
      enabled: true,
      retrieval_enabled: true,
      indexing_enabled: false,
      qdrant_url: 'http://qdrant.local:6333',
      embedding_api: 'ollama',
      embedding_base_url: 'http://embed.local:11434',
      embedding_model: 'bge-m3',
      embedding_timeout_s: 10,
      search_collections: [
        { collection: 'docs', vector_name: 'docs_vec', enabled: true },
        {
          collection: 'disabled_docs',
          vector_name: 'disabled_vec',
          enabled: false,
        },
      ],
      index_collection: 'scribe_index',
      index_vector_name: 'index_vec',
      top_k: 5,
      max_context_chars: 4000,
      index_debounce_s: 10,
    },
    llm_key: {
      configured: true,
      source: 'db',
      origin_matches: true,
    },
  }
}

type SemanticFormState = ReturnType<typeof formFromSettings>['semantic']

function formWithSemantic(overrides: Partial<SemanticFormState>) {
  const form = formFromSettings(settingsFixture())
  return {
    ...form,
    semantic: { ...form.semantic, ...overrides },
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
      semantic: settings.semantic,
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

describe('semantic settings form', () => {
  const defaults: SemanticSettings = {
    enabled: false,
    retrieval_enabled: false,
    indexing_enabled: false,
    qdrant_url: '',
    embedding_api: 'ollama',
    embedding_base_url: '',
    embedding_model: 'bge-m3',
    embedding_timeout_s: 10,
    search_collections: [],
    index_collection: 'scribe_documents__bgem3',
    index_vector_name: 'ollama-bge-m3',
    top_k: 5,
    max_context_chars: 4000,
    index_debounce_s: 10,
  }

  it('maps default semantic settings to form state and round-trips', () => {
    const settings = settingsFixture()
    settings.semantic = defaults

    const form = formFromSettings(settings)
    expect(form.semantic).toEqual({
      enabled: false,
      retrieval_enabled: false,
      indexing_enabled: false,
      qdrant_url: '',
      embedding_api: 'ollama',
      embedding_base_url: '',
      embedding_model: 'bge-m3',
      embedding_timeout_s: '10',
      search_collections: [],
      index_collection: 'scribe_documents__bgem3',
      index_vector_name: 'ollama-bge-m3',
      top_k: '5',
      max_context_chars: '4000',
      index_debounce_s: '10',
    })

    const result = validateSettingsForm(form)
    expect(result.errors).toEqual([])
    expect(result.payload?.semantic).toEqual(defaults)
  })

  it('emits the complete semantic section in the payload', () => {
    const settings = settingsFixture()
    const result = validateSettingsForm(formFromSettings(settings))

    expect(result.errors).toEqual([])
    expect(result.payload?.semantic).toEqual(settings.semantic)
    expect(typeof result.payload?.semantic?.enabled).toBe('boolean')
    expect(typeof result.payload?.semantic?.embedding_timeout_s).toBe('number')
    expect(typeof result.payload?.semantic?.top_k).toBe('number')
    expect(typeof result.payload?.semantic?.max_context_chars).toBe('number')
    expect(typeof result.payload?.semantic?.index_debounce_s).toBe('number')
    expect(result.payload?.semantic?.search_collections).toEqual(
      settings.semantic.search_collections,
    )
  })

  it.each([
    ['Qdrant URL', { qdrant_url: 'ftp://qdrant.local:6333' }],
    ['Qdrant URL', { qdrant_url: 'not-a-url' }],
    ['Embedding base URL', { embedding_base_url: 'ftp://embed.local:11434' }],
    ['Embedding base URL', { embedding_base_url: 'https://user:pass@embed.local' }],
  ])('rejects invalid URL for %s %j', (label, override) => {
    const result = validateSettingsForm(formWithSemantic(override))

    expect(result.payload).toBeNull()
    expect(result.errors.some((error) => error.includes(label))).toBe(true)
  })

  it('rejects bad collection and vector names', () => {
    const result = validateSettingsForm(
      formWithSemantic({
        search_collections: [
          { collection: 'bad name', vector_name: '.hidden', enabled: true },
        ],
        index_collection: 'bad/name',
        index_vector_name: '',
      }),
    )

    expect(result.payload).toBeNull()
    expect(
      result.errors.some((error) => error.includes('Коллекция поиска №1, коллекция')),
    ).toBe(true)
    expect(
      result.errors.some((error) =>
        error.includes('Коллекция поиска №1, имя вектора'),
      ),
    ).toBe(true)
    expect(
      result.errors.some((error) => error.includes('Коллекция индекса')),
    ).toBe(true)
    expect(
      result.errors.some((error) => error.includes('Имя вектора индекса')),
    ).toBe(true)
  })

  it('rejects duplicate search collection names', () => {
    const result = validateSettingsForm(
      formWithSemantic({
        search_collections: [
          { collection: 'docs', vector_name: 'docs_vec', enabled: true },
          { collection: 'docs', vector_name: 'other_vec', enabled: false },
        ],
      }),
    )

    expect(result.payload).toBeNull()
    expect(
      result.errors.some((error) => error.includes('повторяется')),
    ).toBe(true)
  })

  it('requires an enabled collection when semantic retrieval is enabled', () => {
    const result = validateSettingsForm(
      formWithSemantic({
        enabled: true,
        retrieval_enabled: true,
        indexing_enabled: false,
        search_collections: [
          { collection: 'docs', vector_name: 'docs_vec', enabled: false },
        ],
      }),
    )

    expect(result.payload).toBeNull()
    expect(
      result.errors.some((error) =>
        error.includes('хотя бы одну включённую коллекцию'),
      ),
    ).toBe(true)
  })

  it('requires both URLs when retrieval or indexing is enabled', () => {
    const retrieval = validateSettingsForm(
      formWithSemantic({
        enabled: true,
        retrieval_enabled: true,
        qdrant_url: '',
        embedding_base_url: '',
      }),
    )
    const indexing = validateSettingsForm(
      formWithSemantic({
        enabled: true,
        retrieval_enabled: false,
        indexing_enabled: true,
        qdrant_url: '',
        embedding_base_url: '',
      }),
    )

    expect(retrieval.payload).toBeNull()
    expect(
      retrieval.errors.some((error) => error.includes('укажите Qdrant URL')),
    ).toBe(true)
    expect(indexing.payload).toBeNull()
    expect(
      indexing.errors.some((error) => error.includes('укажите Qdrant URL')),
    ).toBe(true)
  })

  it.each([
    ['embedding_timeout_s', '0', 'Таймаут эмбеддингов'],
    ['embedding_timeout_s', '121', 'Таймаут эмбеддингов'],
    ['embedding_timeout_s', '1.5', 'Таймаут эмбеддингов'],
    ['top_k', '0', 'Top-k'],
    ['top_k', '21', 'Top-k'],
    ['top_k', '2.5', 'Top-k'],
    ['max_context_chars', '499', 'Макс. контекст'],
    ['max_context_chars', '20001', 'Макс. контекст'],
    ['max_context_chars', '500.5', 'Макс. контекст'],
    ['index_debounce_s', '0', 'Задержка индексации'],
    ['index_debounce_s', '601', 'Задержка индексации'],
    ['index_debounce_s', '1.5', 'Задержка индексации'],
  ])('rejects out-of-range %s=%j', (field, value, label) => {
    const result = validateSettingsForm(
      formWithSemantic({ [field]: value }),
    )

    expect(result.payload).toBeNull()
    expect(result.errors.some((error) => error.includes(label))).toBe(true)
  })

  it('accepts numeric boundary values', () => {
    const result = validateSettingsForm(
      formWithSemantic({
        embedding_timeout_s: '120',
        top_k: '20',
        max_context_chars: '20000',
        index_debounce_s: '600',
      }),
    )

    expect(result.errors).toEqual([])
    expect(result.payload?.semantic).toMatchObject({
      embedding_timeout_s: 120,
      top_k: 20,
      max_context_chars: 20000,
      index_debounce_s: 600,
    })
  })

  it('rejects more than 8 search collection rows', () => {
    const rows = Array.from({ length: 9 }, (_item, index) => ({
      collection: `docs_${index}`,
      vector_name: `vec_${index}`,
      enabled: true,
    }))
    const result = validateSettingsForm(
      formWithSemantic({ search_collections: rows }),
    )

    expect(result.payload).toBeNull()
    expect(
      result.errors.some((error) => error.includes('не более 8 строк')),
    ).toBe(true)
  })

  it('formats failed semantic check results with Russian code explanations', () => {
    const result: SemanticCheckResult = {
      embedding: {
        ok: false,
        dimension: null,
        error_code: 'connect_error',
      },
      qdrant: {
        ok: false,
        version: null,
        error_code: 'timeout',
      },
      collections: [
        {
          collection: 'docs',
          vector_name: 'docs_vec',
          role: 'search',
          exists: true,
          vector_found: false,
          size: null,
          compatible: false,
          error_code: 'vector_missing',
        },
        {
          collection: 'scribe_index',
          vector_name: 'index_vec',
          role: 'index',
          exists: false,
          vector_found: false,
          size: null,
          compatible: false,
          error_code: 'collection_missing',
        },
      ],
    }

    const items = semanticCheckItems(result)

    expect(items).toHaveLength(4)
    expect(items.every((item) => item.ok === false)).toBe(true)
    expect(items[0].text).toContain('не удалось подключиться')
    expect(items[0].text).toContain('connect_error')
    expect(items[1].text).toContain('превышено время ожидания')
    expect(items[1].text).toContain('timeout')
    expect(items[2].text).toContain('вектор не найден')
    expect(items[2].text).toContain('vector_missing')
    expect(items[3].text).toContain('коллекция не найдена')
    expect(items[3].text).toContain('collection_missing')
    expect(semanticErrorText('http_401')).toContain('HTTP 401')
    expect(semanticErrorText('unknown_code')).toBe('ошибка проверки')
  })

  it('uses text inputs without native numeric constraints for semantic numbers', () => {
    const source = readFileSync(
      new URL('../src/components/SettingsDialog.tsx', import.meta.url),
      'utf8',
    )
    const inputTags = source.match(/<input\b[\s\S]*?\/>/g) ?? []
    const fields = [
      'embedding_timeout_s',
      'top_k',
      'max_context_chars',
      'index_debounce_s',
    ]

    for (const field of fields) {
      const matches = inputTags.filter((tag) =>
        tag.includes(`form.semantic.${field}`),
      )
      expect(matches, field).toHaveLength(1)
      const tag = matches[0]
      expect(tag, field).toContain('type="text"')
      expect(tag, field).toContain('inputMode="numeric"')
      expect(tag, field).not.toContain('type="number"')
      expect(tag, field).not.toMatch(/\b(min|max|step|pattern)=/)
    }
  })

  it('sends fractional and out-of-range semantic values to the Russian validator', () => {
    const fractional = validateSettingsForm(
      formWithSemantic({
        embedding_timeout_s: '1.5',
        top_k: '2.5',
        max_context_chars: '500.5',
        index_debounce_s: '1.5',
      }),
    )
    expect(fractional.payload).toBeNull()
    expect(fractional.errors).toEqual(
      expect.arrayContaining([
        'Таймаут эмбеддингов, с: должно быть целым числом.',
        'Top-k: должно быть целым числом.',
        'Макс. контекст, симв.: должно быть целым числом.',
        'Задержка индексации, с: должно быть целым числом.',
      ]),
    )

    const outOfRange = validateSettingsForm(
      formWithSemantic({
        embedding_timeout_s: '121',
        top_k: '0',
        max_context_chars: '20001',
        index_debounce_s: '601',
      }),
    )
    expect(outOfRange.payload).toBeNull()
    expect(outOfRange.errors).toEqual(
      expect.arrayContaining([
        'Таймаут эмбеддингов, с: допустимо от 1 до 120.',
        'Top-k: допустимо от 1 до 20.',
        'Макс. контекст, симв.: допустимо от 500 до 20000.',
        'Задержка индексации, с: допустимо от 1 до 600.',
      ]),
    )
  })

  it('ignores in-flight check results invalidated by an edit, save, or reset', () => {
    const token = createSemanticCheckToken()
    const generation = beginSemanticCheck(token)
    expect(isSemanticCheckCurrent(token, generation)).toBe(true)

    invalidateSemanticCheck(token)
    expect(isSemanticCheckCurrent(token, generation)).toBe(false)

    const secondGeneration = beginSemanticCheck(token)
    expect(isSemanticCheckCurrent(token, generation)).toBe(false)
    expect(isSemanticCheckCurrent(token, secondGeneration)).toBe(true)
  })
})
