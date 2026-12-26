import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react'

import {
  checkSemantic,
  deleteLlmKey as deleteLlmKeyApi,
  describeApiError,
  getSettings,
  setLlmKey as setLlmKeyApi,
  updateSettings,
} from '../api'
import { PasswordChangeForm } from './PasswordChangeForm'
import type {
  EffectiveSettings,
  KeyStatus,
  SearchCollection,
  SemanticCheckResult,
  SemanticEmbeddingApi,
  SemanticSettings,
  SettingsUpdate,
  StreamingMode,
} from '../types'

export interface SettingsDialogProps {
  open: boolean
  onClose: () => void
  isAdmin: boolean
  username: string
  onLogout: () => void
}

interface SttForm {
  base_url: string
  model: string
  language: string
  chunk_ms: string
  streaming: StreamingMode
}

interface LlmForm {
  base_url: string
  model: string
  temperature: string
  max_tokens: string
  timeout_s: string
  system_prompt: string
  context_replicas: string
}

interface VadForm {
  pause_s: string
  segment_silence_ms: string
  max_segment_s: string
  max_utterance_s: string
}

interface ProofreadForm {
  auto_pause_s: string
  max_doc_chars: string
}

interface SemanticCollectionForm {
  collection: string
  vector_name: string
  enabled: boolean
}

interface SemanticForm {
  enabled: boolean
  retrieval_enabled: boolean
  indexing_enabled: boolean
  qdrant_url: string
  embedding_api: SemanticEmbeddingApi
  embedding_base_url: string
  embedding_model: string
  embedding_timeout_s: string
  search_collections: SemanticCollectionForm[]
  index_collection: string
  index_vector_name: string
  top_k: string
  max_context_chars: string
  index_debounce_s: string
}

interface SettingsFormState {
  stt: SttForm
  llm: LlmForm
  vad: VadForm
  proofread: ProofreadForm
  semantic: SemanticForm
}

const SEMANTIC_NAME_RE = /^[A-Za-z0-9_.-]{1,128}$/
const MAX_SEARCH_COLLECTIONS = 8

function semanticFormFromSettings(settings: SemanticSettings): SemanticForm {
  return {
    enabled: settings.enabled,
    retrieval_enabled: settings.retrieval_enabled,
    indexing_enabled: settings.indexing_enabled,
    qdrant_url: settings.qdrant_url,
    embedding_api: settings.embedding_api,
    embedding_base_url: settings.embedding_base_url,
    embedding_model: settings.embedding_model,
    embedding_timeout_s: String(settings.embedding_timeout_s),
    search_collections: settings.search_collections.map((item) => ({
      collection: item.collection,
      vector_name: item.vector_name,
      enabled: item.enabled,
    })),
    index_collection: settings.index_collection,
    index_vector_name: settings.index_vector_name,
    top_k: String(settings.top_k),
    max_context_chars: String(settings.max_context_chars),
    index_debounce_s: String(settings.index_debounce_s),
  }
}

function semanticFormMatchesSettings(
  form: SemanticForm,
  settings: SemanticSettings,
): boolean {
  return JSON.stringify(form) === JSON.stringify(semanticFormFromSettings(settings))
}

export function formFromSettings(settings: EffectiveSettings): SettingsFormState {
  return {
    stt: {
      base_url: settings.stt.base_url,
      model: settings.stt.model,
      language: settings.stt.language,
      chunk_ms: String(settings.stt.chunk_ms),
      streaming: settings.stt.streaming,
    },
    llm: {
      base_url: settings.llm.base_url,
      model: settings.llm.model,
      temperature: String(settings.llm.temperature),
      max_tokens: String(settings.llm.max_tokens),
      timeout_s: String(settings.llm.timeout_s),
      system_prompt: settings.llm.system_prompt,
      context_replicas: String(settings.llm.context_replicas),
    },
    vad: {
      pause_s: String(settings.vad.pause_s),
      segment_silence_ms: String(settings.vad.segment_silence_ms),
      max_segment_s: String(settings.vad.max_segment_s),
      max_utterance_s: String(settings.vad.max_utterance_s),
    },
    proofread: {
      auto_pause_s: String(settings.proofread.auto_pause_s),
      max_doc_chars: String(settings.proofread.max_doc_chars),
    },
    semantic: semanticFormFromSettings(settings.semantic),
  }
}

export function llmKeyStatusText(status: KeyStatus): string {
  if (!status.configured) {
    return 'нет'
  }
  if (status.source === 'db') {
    return status.origin_matches
      ? 'Ключ задан (DB)'
      : '⚠ не совпадает с base_url'
  }
  if (status.source === 'env') {
    return 'из env'
  }
  return 'нет'
}

const GIGACHAT_MAX_OUTPUT_TOKENS = 8192

export function maxOutputTokensWarning(
  model: string,
  maxTokens: string | number,
): string | null {
  const normalizedModel = model.trim().toLowerCase()
  if (!normalizedModel.startsWith('gigachat')) {
    return null
  }
  const text = typeof maxTokens === 'number' ? String(maxTokens) : maxTokens.trim()
  if (text === '') {
    return null
  }
  const value = Number(text)
  if (!Number.isFinite(value) || value <= GIGACHAT_MAX_OUTPUT_TOKENS) {
    return null
  }
  return `Для GigaChat рекомендуем не более ${GIGACHAT_MAX_OUTPUT_TOKENS} токенов ответа: это длина ответа, а не контекстное окно модели.`
}

const SEMANTIC_ERROR_TEXT: Record<string, string> = {
  timeout: 'превышено время ожидания',
  connect_error: 'не удалось подключиться',
  not_configured: 'URL не задан в сохранённых настройках',
  config_error: 'ошибка конфигурации клиента',
  embedding_error: 'ошибка сервиса эмбеддингов',
  qdrant_error: 'ошибка Qdrant',
  invalid_response: 'некорректный ответ сервиса',
  response_too_large: 'ответ сервиса слишком большой',
  invalid_name: 'недопустимое имя коллекции или вектора',
  collection_missing: 'коллекция не найдена',
  vector_missing: 'вектор не найден в коллекции',
  dimension_mismatch: 'размерность вектора не совпадает с моделью',
  embedding_unavailable: 'размерность не проверена: эмбеддинг недоступен',
}

export function semanticErrorText(code: string | null | undefined): string {
  if (!code) {
    return 'неизвестная ошибка'
  }
  if (/^http_\d+$/.test(code)) {
    return `ошибка HTTP ${code.slice(5)}`
  }
  return SEMANTIC_ERROR_TEXT[code] ?? 'ошибка проверки'
}

export interface SemanticCheckItem {
  key: string
  ok: boolean
  text: string
}

function semanticFailureText(
  prefix: string,
  code: string | null | undefined,
): string {
  const detail = semanticErrorText(code)
  return code ? `${prefix}: ${detail} (код: ${code})` : `${prefix}: ${detail}`
}

export function semanticCheckItems(result: SemanticCheckResult): SemanticCheckItem[] {
  const items: SemanticCheckItem[] = []

  const embedding = result.embedding
  const embeddingOk = Boolean(embedding && embedding.ok === true && !embedding.error_code)
  if (embeddingOk && embedding) {
    const dimension =
      typeof embedding.dimension === 'number' ? `, размерность ${embedding.dimension}` : ''
    items.push({
      key: 'embedding',
      ok: true,
      text: `Эмбеддинги: доступны${dimension}`,
    })
  } else {
    items.push({
      key: 'embedding',
      ok: false,
      text: semanticFailureText('Эмбеддинги', embedding?.error_code),
    })
  }

  const qdrant = result.qdrant
  const qdrantOk = Boolean(qdrant && qdrant.ok === true && !qdrant.error_code)
  if (qdrantOk && qdrant) {
    const version = qdrant.version ? ` (версия ${qdrant.version})` : ''
    items.push({
      key: 'qdrant',
      ok: true,
      text: `Qdrant: доступен${version}`,
    })
  } else {
    items.push({
      key: 'qdrant',
      ok: false,
      text: semanticFailureText('Qdrant', qdrant?.error_code),
    })
  }

  const collections = Array.isArray(result.collections) ? result.collections : []
  collections.forEach((item, index) => {
    const role =
      item.role === 'index'
        ? 'индексация'
        : item.role === 'search'
          ? 'поиск'
          : item.role || 'роль не указана'
    const prefix = `Коллекция «${item.collection}» / «${item.vector_name}» (${role})`
    const ok = Boolean(
      item.exists === true &&
        item.vector_found === true &&
        item.compatible === true &&
        !item.error_code,
    )
    if (ok) {
      const size = typeof item.size === 'number' ? `, размерность ${item.size}` : ''
      items.push({
        key: `collection-${index}-${item.role}-${item.collection}`,
        ok: true,
        text: `${prefix}: доступна${size}`,
      })
      return
    }
    let code = item.error_code
    if (!code) {
      if (!item.exists) {
        code = 'collection_missing'
      } else if (!item.vector_found) {
        code = 'vector_missing'
      } else if (!item.compatible) {
        code = 'dimension_mismatch'
      }
    }
    const detail = semanticErrorText(code)
    items.push({
      key: `collection-${index}-${item.role}-${item.collection}`,
      ok: false,
      text: code ? `${prefix}: ${detail} (код: ${code})` : `${prefix}: ${detail}`,
    })
  })

  return items
}

export interface SemanticCheckToken {
  generation: number
}

export function createSemanticCheckToken(): SemanticCheckToken {
  return { generation: 0 }
}

export function beginSemanticCheck(token: SemanticCheckToken): number {
  token.generation += 1
  return token.generation
}

export function invalidateSemanticCheck(token: SemanticCheckToken): number {
  token.generation += 1
  return token.generation
}

export function isSemanticCheckCurrent(
  token: SemanticCheckToken,
  generation: number,
): boolean {
  return token.generation === generation
}

function hasWhitespaceOrControl(value: string): boolean {
  for (const char of value) {
    const code = char.codePointAt(0) ?? 0
    if (
      /\s/.test(char) ||
      code < 0x20 ||
      code === 0x7f ||
      (code >= 0x80 && code <= 0x9f)
    ) {
      return true
    }
  }
  return false
}

export function validateSettingsForm(form: SettingsFormState): {
  payload: SettingsUpdate | null
  errors: string[]
} {
  const errors: string[] = []

  function readNumber(
    label: string,
    raw: string,
    min: number,
    max: number,
    integer = false,
  ): number {
    const text = raw.trim()
    if (text === '') {
      errors.push(`${label}: укажите число.`)
      return 0
    }
    const value = Number(text)
    if (!Number.isFinite(value)) {
      errors.push(`${label}: должно быть числом.`)
      return 0
    }
    if (integer && !Number.isInteger(value)) {
      errors.push(`${label}: должно быть целым числом.`)
      return 0
    }
    if (value < min || value > max) {
      errors.push(`${label}: допустимо от ${min} до ${max}.`)
      return 0
    }
    return value
  }

  function checkHttpUrl(label: string, raw: string, required: boolean): void {
    const value = raw.trim()
    if (!value) {
      if (required) {
        errors.push(`${label}: укажите URL.`)
      }
      return
    }
    if (hasWhitespaceOrControl(value)) {
      errors.push(`${label}: уберите пробелы и управляющие символы.`)
      return
    }
    try {
      const url = new URL(value)
      if (url.protocol !== 'http:' && url.protocol !== 'https:') {
        errors.push(`${label}: используйте http:// или https://.`)
        return
      }
      if (!url.hostname) {
        errors.push(`${label}: укажите имя хоста.`)
        return
      }
      if (url.username || url.password) {
        errors.push(`${label}: не указывайте логин и пароль в URL.`)
        return
      }
      if (url.search || url.hash) {
        errors.push(`${label}: URL не должен содержать query или fragment.`)
      }
    } catch {
      errors.push(`${label}: некорректный URL.`)
    }
  }

  checkHttpUrl('Base URL STT', form.stt.base_url, false)
  const sttModel = form.stt.model.trim()
  if (!sttModel) {
    errors.push('Модель STT: укажите значение.')
  } else if (sttModel.length > 200) {
    errors.push('Модель STT: не более 200 символов.')
  }
  const sttLanguage = form.stt.language.trim()
  if (sttLanguage.length < 2 || sttLanguage.length > 20) {
    errors.push('Язык STT: от 2 до 20 символов.')
  }
  const chunkMs = readNumber('Chunk STT, мс', form.stt.chunk_ms, 80, 2000, true)

  checkHttpUrl('Base URL LLM', form.llm.base_url, true)
  const llmModel = form.llm.model.trim()
  if (!llmModel) {
    errors.push('Модель LLM: укажите значение.')
  } else if (llmModel.length > 200) {
    errors.push('Модель LLM: не более 200 символов.')
  }
  const temperature = readNumber('Температура LLM', form.llm.temperature, 0, 2)
  const maxTokens = readNumber(
    'Макс. токенов ответа LLM',
    form.llm.max_tokens,
    1,
    131072,
    true,
  )
  const timeoutS = readNumber('Таймаут LLM, с', form.llm.timeout_s, 1, 600, true)
  const contextReplicas = readNumber(
    'Контекстных реплик LLM',
    form.llm.context_replicas,
    0,
    3,
    true,
  )
  if (form.llm.system_prompt.length > 50000) {
    errors.push('Системный промпт LLM: не более 50 000 символов.')
  }

  const pauseS = readNumber('Пауза VAD, с', form.vad.pause_s, 1, 60)
  const segmentSilenceMs = readNumber(
    'Тишина сегмента, мс',
    form.vad.segment_silence_ms,
    50,
    10000,
    true,
  )
  const maxSegmentS = readNumber('Макс. сегмент VAD, с', form.vad.max_segment_s, 1, 300, true)
  const maxUtteranceS = readNumber(
    'Макс. реплика VAD, с',
    form.vad.max_utterance_s,
    1,
    600,
    true,
  )

  const autoPauseLabel = 'Автовычитка после паузы, с'
  const autoPauseRaw = form.proofread.auto_pause_s.trim()
  let autoPauseS = 0
  if (autoPauseRaw === '') {
    errors.push(`${autoPauseLabel}: укажите число.`)
  } else {
    const value = Number(autoPauseRaw)
    if (!Number.isFinite(value)) {
      errors.push(`${autoPauseLabel}: должно быть числом.`)
    } else if (!Number.isInteger(value)) {
      errors.push(`${autoPauseLabel}: должно быть целым числом.`)
    } else if (value !== 0 && (value < 10 || value > 3600)) {
      errors.push(`${autoPauseLabel}: допустимо 0 или от 10 до 3600.`)
    } else {
      autoPauseS = value
    }
  }
  const maxDocChars = readNumber(
    'Макс. размер документа для вычитки, симв.',
    form.proofread.max_doc_chars,
    1000,
    200000,
    true,
  )

  const semantic = form.semantic
  checkHttpUrl('Qdrant URL', semantic.qdrant_url, false)
  checkHttpUrl('Embedding base URL', semantic.embedding_base_url, false)

  const embeddingModel = semantic.embedding_model
  if (embeddingModel.length < 1 || embeddingModel.length > 200) {
    errors.push('Модель эмбеддингов: от 1 до 200 символов.')
  } else if (hasWhitespaceOrControl(embeddingModel)) {
    errors.push('Модель эмбеддингов: без пробелов и управляющих символов.')
  }
  if (
    semantic.embedding_api !== 'ollama' &&
    semantic.embedding_api !== 'openai'
  ) {
    errors.push('Embedding API: выберите Ollama или OpenAI-совместимый.')
  }
  const embeddingTimeoutS = readNumber(
    'Таймаут эмбеддингов, с',
    semantic.embedding_timeout_s,
    1,
    120,
    true,
  )
  const topK = readNumber('Top-k', semantic.top_k, 1, 20, true)
  const maxContextChars = readNumber(
    'Макс. контекст, симв.',
    semantic.max_context_chars,
    500,
    20000,
    true,
  )
  const indexDebounceS = readNumber(
    'Задержка индексации, с',
    semantic.index_debounce_s,
    1,
    600,
    true,
  )

  function checkSemanticName(label: string, raw: string): string {
    if (
      raw === '' ||
      raw.startsWith('.') ||
      !SEMANTIC_NAME_RE.test(raw)
    ) {
      errors.push(
        `${label}: допустимы латинские буквы, цифры, «_», «.», «-» (1–128), не начиная с точки.`,
      )
      return ''
    }
    return raw
  }

  if (semantic.search_collections.length > MAX_SEARCH_COLLECTIONS) {
    errors.push('Коллекции поиска: не более 8 строк.')
  }
  const collectionNames = new Set<string>()
  const searchCollections: SearchCollection[] = []
  semantic.search_collections.forEach((row, index) => {
    const rowLabel = `Коллекция поиска №${index + 1}`
    const collection = checkSemanticName(`${rowLabel}, коллекция`, row.collection)
    const vectorName = checkSemanticName(
      `${rowLabel}, имя вектора`,
      row.vector_name,
    )
    if (collection) {
      if (collectionNames.has(collection)) {
        errors.push(
          `Коллекции поиска: название «${collection}» повторяется.`,
        )
      } else {
        collectionNames.add(collection)
      }
    }
    searchCollections.push({
      collection,
      vector_name: vectorName,
      enabled: row.enabled,
    })
  })
  const indexCollection = checkSemanticName(
    'Коллекция индекса',
    semantic.index_collection,
  )
  const indexVectorName = checkSemanticName(
    'Имя вектора индекса',
    semantic.index_vector_name,
  )

  if (semantic.enabled) {
    const hasUrls =
      semantic.qdrant_url.trim() !== '' &&
      semantic.embedding_base_url.trim() !== ''
    if (
      (semantic.retrieval_enabled || semantic.indexing_enabled) &&
      !hasUrls
    ) {
      errors.push(
        'Семантический слой: для поиска или индексации укажите Qdrant URL и Embedding base URL.',
      )
    }
    if (
      semantic.retrieval_enabled &&
      !semantic.search_collections.some((row) => row.enabled)
    ) {
      errors.push(
        'Семантический поиск: добавьте хотя бы одну включённую коллекцию.',
      )
    }
  }

  if (errors.length > 0) {
    return { payload: null, errors }
  }

  return {
    errors: [],
    payload: {
      stt: {
        base_url: form.stt.base_url.trim(),
        model: sttModel,
        language: sttLanguage,
        chunk_ms: chunkMs,
        streaming: form.stt.streaming,
      },
      llm: {
        base_url: form.llm.base_url.trim(),
        model: llmModel,
        temperature,
        max_tokens: maxTokens,
        timeout_s: timeoutS,
        system_prompt: form.llm.system_prompt,
        context_replicas: contextReplicas,
      },
      vad: {
        pause_s: pauseS,
        segment_silence_ms: segmentSilenceMs,
        max_segment_s: maxSegmentS,
        max_utterance_s: maxUtteranceS,
      },
      proofread: {
        auto_pause_s: autoPauseS,
        max_doc_chars: maxDocChars,
      },
      semantic: {
        enabled: semantic.enabled,
        retrieval_enabled: semantic.retrieval_enabled,
        indexing_enabled: semantic.indexing_enabled,
        qdrant_url: semantic.qdrant_url.trim(),
        embedding_api: semantic.embedding_api,
        embedding_base_url: semantic.embedding_base_url.trim(),
        embedding_model: embeddingModel,
        embedding_timeout_s: embeddingTimeoutS,
        search_collections: searchCollections,
        index_collection: indexCollection,
        index_vector_name: indexVectorName,
        top_k: topK,
        max_context_chars: maxContextChars,
        index_debounce_s: indexDebounceS,
      },
    },
  }
}

export function SettingsDialog({ open, onClose, isAdmin, username, onLogout }: SettingsDialogProps) {
  const [settings, setSettings] = useState<EffectiveSettings | null>(null)
  const [form, setForm] = useState<SettingsFormState | null>(null)
  const [keyStatus, setKeyStatus] = useState<KeyStatus | null>(null)
  const [loadingSettings, setLoadingSettings] = useState(false)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)
  const [validationErrors, setValidationErrors] = useState<string[]>([])
  const [actionError, setActionError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [keyDraft, setKeyDraft] = useState('')
  const [keyBusy, setKeyBusy] = useState(false)
  const [keyError, setKeyError] = useState<string | null>(null)
  const [keyNotice, setKeyNotice] = useState<string | null>(null)
  const [checkBusy, setCheckBusy] = useState(false)
  const [checkResult, setCheckResult] = useState<SemanticCheckResult | null>(null)
  const [checkError, setCheckError] = useState<string | null>(null)
  const [checkNotice, setCheckNotice] = useState<string | null>(null)
  const checkTokenRef = useRef<SemanticCheckToken>(createSemanticCheckToken())

  const loadSettings = useCallback(async () => {
    setLoadingSettings(true)
    setLoadError(null)
    try {
      const data = await getSettings()
      setSettings(data)
      setForm(formFromSettings(data))
      setKeyStatus(data.llm_key)
    } catch (err) {
      setLoadError(describeApiError(err))
    } finally {
      setLoadingSettings(false)
    }
  }, [])

  useEffect(() => {
    invalidateSemanticCheck(checkTokenRef.current)
    setKeyDraft('')
    setKeyError(null)
    setKeyNotice(null)
    setValidationErrors([])
    setActionError(null)
    setNotice(null)
    setLoadError(null)
    setCheckBusy(false)
    setCheckResult(null)
    setCheckError(null)
    setCheckNotice(null)
    if (open) {
      setSettings(null)
      setForm(null)
      setKeyStatus(null)
      if (isAdmin) {
        void loadSettings()
      }
    }
  }, [open, isAdmin, loadSettings])

  useEffect(() => {
    if (!open) {
      return
    }
    function handleKeyDown(event: globalThis.KeyboardEvent): void {
      if (event.key === 'Escape' && !saving && !keyBusy) {
        onClose()
      }
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [open, saving, keyBusy, onClose])

  if (!open) {
    return null
  }

  function invalidateCheckOutput(): void {
    invalidateSemanticCheck(checkTokenRef.current)
    setCheckBusy(false)
    setCheckResult(null)
    setCheckError(null)
    setCheckNotice(null)
  }

  function updateStt<K extends keyof SttForm>(key: K, value: SttForm[K]): void {
    setForm((prev) => (prev ? { ...prev, stt: { ...prev.stt, [key]: value } } : prev))
  }

  function updateLlm<K extends keyof LlmForm>(key: K, value: LlmForm[K]): void {
    setForm((prev) => (prev ? { ...prev, llm: { ...prev.llm, [key]: value } } : prev))
  }

  function updateVad<K extends keyof VadForm>(key: K, value: VadForm[K]): void {
    setForm((prev) => (prev ? { ...prev, vad: { ...prev.vad, [key]: value } } : prev))
  }

  function updateProofread<K extends keyof ProofreadForm>(
    key: K,
    value: ProofreadForm[K],
  ): void {
    setForm((prev) =>
      prev ? { ...prev, proofread: { ...prev.proofread, [key]: value } } : prev,
    )
  }

  function updateSemantic<K extends keyof SemanticForm>(
    key: K,
    value: SemanticForm[K],
  ): void {
    invalidateCheckOutput()
    setForm((prev) =>
      prev ? { ...prev, semantic: { ...prev.semantic, [key]: value } } : prev,
    )
  }

  function updateSearchCollection(
    index: number,
    patch: Partial<SemanticCollectionForm>,
  ): void {
    invalidateCheckOutput()
    setForm((prev) => {
      if (!prev) {
        return prev
      }
      return {
        ...prev,
        semantic: {
          ...prev.semantic,
          search_collections: prev.semantic.search_collections.map((row, rowIndex) =>
            rowIndex === index ? { ...row, ...patch } : row,
          ),
        },
      }
    })
  }

  function addSearchCollection(): void {
    invalidateCheckOutput()
    setForm((prev) => {
      if (
        !prev ||
        prev.semantic.search_collections.length >= MAX_SEARCH_COLLECTIONS
      ) {
        return prev
      }
      return {
        ...prev,
        semantic: {
          ...prev.semantic,
          search_collections: [
            ...prev.semantic.search_collections,
            { collection: '', vector_name: '', enabled: true },
          ],
        },
      }
    })
  }

  function removeSearchCollection(index: number): void {
    invalidateCheckOutput()
    setForm((prev) => {
      if (!prev) {
        return prev
      }
      return {
        ...prev,
        semantic: {
          ...prev.semantic,
          search_collections: prev.semantic.search_collections.filter(
            (_row, rowIndex) => rowIndex !== index,
          ),
        },
      }
    })
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault()
    if (!form || saving || checkBusy) {
      return
    }
    const result = validateSettingsForm(form)
    setValidationErrors(result.errors)
    if (!result.payload) {
      return
    }
    invalidateCheckOutput()
    setSaving(true)
    setActionError(null)
    setNotice(null)
    try {
      const updated = await updateSettings(result.payload)
      setSettings(updated)
      setForm(formFromSettings(updated))
      setKeyStatus(updated.llm_key)
      setNotice('Настройки сохранены.')
    } catch (err) {
      setActionError(describeApiError(err))
    } finally {
      setSaving(false)
    }
  }

  async function handleSaveKey(): Promise<void> {
    const raw = keyDraft
    setKeyDraft('')
    setKeyError(null)
    setKeyNotice(null)
    const trimmed = raw.trim()
    if (!trimmed) {
      setKeyError('Введите ключ LLM API.')
      return
    }
    if (trimmed.length > 512 || /[^\x21-\x7e]/.test(trimmed)) {
      setKeyError('Некорректный ключ API: допустимы печатные ASCII-символы без пробелов (до 512).')
      return
    }
    setKeyBusy(true)
    try {
      const status = await setLlmKeyApi(trimmed)
      setKeyStatus(status)
      setSettings((prev) => (prev ? { ...prev, llm_key: status } : prev))
      setKeyNotice('Ключ сохранён.')
    } catch (err) {
      setKeyError(describeApiError(err))
    } finally {
      setKeyBusy(false)
    }
  }

  async function handleDeleteKey(): Promise<void> {
    setKeyDraft('')
    setKeyError(null)
    setKeyNotice(null)
    setKeyBusy(true)
    try {
      const status = await deleteLlmKeyApi()
      setKeyStatus(status)
      setSettings((prev) => (prev ? { ...prev, llm_key: status } : prev))
      setKeyNotice('Ключ из базы удалён.')
    } catch (err) {
      setKeyError(describeApiError(err))
    } finally {
      setKeyBusy(false)
    }
  }

  async function handleCheckSemantic(): Promise<void> {
    if (!form || !settings || checkBusy || saving) {
      return
    }
    setCheckError(null)
    setCheckNotice(null)
    setCheckResult(null)
    if (!semanticFormMatchesSettings(form.semantic, settings.semantic)) {
      setCheckNotice(
        'Сначала сохраните настройки: проверка использует сохранённые настройки.',
      )
      return
    }
    const generation = beginSemanticCheck(checkTokenRef.current)
    setCheckBusy(true)
    try {
      const result = await checkSemantic()
      if (!isSemanticCheckCurrent(checkTokenRef.current, generation)) {
        return
      }
      setCheckResult(result)
    } catch (err) {
      if (!isSemanticCheckCurrent(checkTokenRef.current, generation)) {
        return
      }
      setCheckError(describeApiError(err))
    } finally {
      if (isSemanticCheckCurrent(checkTokenRef.current, generation)) {
        setCheckBusy(false)
      }
    }
  }

  const keyWarning =
    keyStatus !== null &&
    keyStatus.configured &&
    keyStatus.source === 'db' &&
    !keyStatus.origin_matches

  const maxTokensWarning = form
    ? maxOutputTokensWarning(form.llm.model, form.llm.max_tokens)
    : null
  const semanticLocked = saving || checkBusy

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !saving && !keyBusy) {
          onClose()
        }
      }}
    >
      <div
        className="modal modal--settings"
        role="dialog"
        aria-modal="true"
        aria-labelledby="settings-title"
      >
        <div className="modal__header">
          <h2 id="settings-title">Настройки</h2>
          <button
            type="button"
            className="btn btn--ghost"
            onClick={onClose}
            disabled={saving || keyBusy}
          >
            Закрыть
          </button>
        </div>
        <div className="modal__body">
          {isAdmin && loadingSettings && !settings && (
            <p className="muted">Загрузка настроек…</p>
          )}
          {isAdmin && loadError && (
            <div className="error-text" role="alert">
              <span>{loadError}</span>{' '}
              <button
                type="button"
                className="btn btn--small"
                onClick={() => void loadSettings()}
              >
                Повторить
              </button>
            </div>
          )}

          <section className="settings-section settings-account">
            <div className="settings-account__top">
              <div>
                <h3>Аккаунт</h3>
                <p className="muted settings-account__user">
                  Пользователь: <span title={username}>{username}</span>
                </p>
              </div>
              <button
                type="button"
                className="btn btn--small"
                onClick={onLogout}
              >
                Выйти
              </button>
            </div>
            <PasswordChangeForm />
          </section>

          {isAdmin && settings && form && (
            <>
              {validationErrors.length > 0 && (
                <ul className="error-list" role="alert">
                  {validationErrors.map((message, index) => (
                    <li key={`${index}-${message}`}>{message}</li>
                  ))}
                </ul>
              )}
              {actionError && (
                <div className="error-text" role="alert">
                  {actionError}
                </div>
              )}
              {notice && (
                <div className="success-text" role="status">
                  {notice}
                </div>
              )}

              <form id="settings-form" className="settings-form" onSubmit={(event) => void handleSubmit(event)}>
                <section className="settings-section">
                  <h3>STT — распознавание речи</h3>
                  <div className="field-grid">
                    <label className="field field--wide">
                      <span>Base URL (необязательно)</span>
                      <input
                        type="text"
                        value={form.stt.base_url}
                        onChange={(event) => updateStt('base_url', event.currentTarget.value)}
                        placeholder="http://…"
                        disabled={saving}
                      />
                    </label>
                    <label className="field">
                      <span>Модель</span>
                      <input
                        type="text"
                        value={form.stt.model}
                        onChange={(event) => updateStt('model', event.currentTarget.value)}
                        disabled={saving}
                      />
                    </label>
                    <label className="field">
                      <span>Язык</span>
                      <input
                        type="text"
                        value={form.stt.language}
                        onChange={(event) => updateStt('language', event.currentTarget.value)}
                        disabled={saving}
                      />
                    </label>
                    <label className="field">
                      <span>Chunk, мс (80–2000)</span>
                      <input
                        type="number"
                        min={80}
                        max={2000}
                        step={1}
                        value={form.stt.chunk_ms}
                        onChange={(event) => updateStt('chunk_ms', event.currentTarget.value)}
                        disabled={saving}
                      />
                    </label>
                    <label className="field">
                      <span>Потоковый режим</span>
                      <select
                        value={form.stt.streaming}
                        onChange={(event) =>
                          updateStt(
                            'streaming',
                            event.currentTarget.value as StreamingMode,
                          )
                        }
                        disabled={saving}
                      >
                        <option value="auto">auto</option>
                        <option value="on">on</option>
                        <option value="off">off</option>
                      </select>
                    </label>
                  </div>
                </section>

                <section className="settings-section">
                  <h3>LLM — редактор документа</h3>
                  <div className="field-grid">
                    <label className="field field--wide">
                      <span>Base URL</span>
                      <input
                        type="text"
                        value={form.llm.base_url}
                        onChange={(event) => updateLlm('base_url', event.currentTarget.value)}
                        disabled={saving}
                      />
                    </label>
                    <label className="field">
                      <span>Модель</span>
                      <input
                        type="text"
                        value={form.llm.model}
                        onChange={(event) => updateLlm('model', event.currentTarget.value)}
                        disabled={saving}
                      />
                    </label>
                    <label className="field">
                      <span>Температура (0–2)</span>
                      <input
                        type="number"
                        min={0}
                        max={2}
                        step="0.1"
                        value={form.llm.temperature}
                        onChange={(event) => updateLlm('temperature', event.currentTarget.value)}
                        disabled={saving}
                      />
                    </label>
                    <label className="field">
                      <span>Макс. токенов ответа (1–131072)</span>
                      <input
                        type="number"
                        min={1}
                        max={131072}
                        step={1}
                        value={form.llm.max_tokens}
                        onChange={(event) => updateLlm('max_tokens', event.currentTarget.value)}
                        disabled={saving}
                      />
                    </label>
                    <label className="field">
                      <span>Таймаут, с (1–600)</span>
                      <input
                        type="number"
                        min={1}
                        max={600}
                        step={1}
                        value={form.llm.timeout_s}
                        onChange={(event) => updateLlm('timeout_s', event.currentTarget.value)}
                        disabled={saving}
                      />
                    </label>
                    <label className="field">
                      <span>Контекстных реплик (0–3)</span>
                      <input
                        type="number"
                        min={0}
                        max={3}
                        step={1}
                        value={form.llm.context_replicas}
                        onChange={(event) =>
                          updateLlm('context_replicas', event.currentTarget.value)
                        }
                        disabled={saving}
                      />
                    </label>
                    <label className="field field--wide">
                      <span>Системный промпт</span>
                      <textarea
                        rows={6}
                        value={form.llm.system_prompt}
                        onChange={(event) =>
                          updateLlm('system_prompt', event.currentTarget.value)
                        }
                        disabled={saving}
                      />
                    </label>
                  </div>
                  <p className="hint">
                    Макс. токенов ответа ограничивает длину ответа модели, а не
                    размер её контекстного окна.
                  </p>
                  {maxTokensWarning && (
                    <p className="hint" role="status">
                      ⚠ {maxTokensWarning}
                    </p>
                  )}
                  <p className="hint">
                    После изменения base_url ключ из БД нужно ввести заново: он
                    привязан к origin URL.
                  </p>
                </section>

                <section className="settings-section">
                  <h3>Вычитка</h3>
                  <div className="field-grid">
                    <label className="field">
                      <span>Автовычитка после паузы, с (0 — выкл.)</span>
                      <input
                        type="number"
                        min={0}
                        max={3600}
                        step={1}
                        value={form.proofread.auto_pause_s}
                        onChange={(event) =>
                          updateProofread('auto_pause_s', event.currentTarget.value)
                        }
                        disabled={saving}
                      />
                    </label>
                    <label className="field">
                      <span>Макс. размер документа для вычитки, симв.</span>
                      <input
                        type="number"
                        min={1000}
                        max={200000}
                        step={1}
                        value={form.proofread.max_doc_chars}
                        onChange={(event) =>
                          updateProofread('max_doc_chars', event.currentTarget.value)
                        }
                        disabled={saving}
                      />
                    </label>
                  </div>
                  <p className="hint">
                    Пауза отсчитывается от конца (финализации) реплики; фактическая
                    тишина — примерно пауза VAD + автовычитка. Промпт вычитки
                    фиксирован.
                  </p>
                </section>

                <section className="settings-section">
                  <h3>VAD — сегментация речи</h3>
                  <div className="field-grid">
                    <label className="field">
                      <span>Пауза, с (1–60)</span>
                      <input
                        type="number"
                        min={1}
                        max={60}
                        step="0.1"
                        value={form.vad.pause_s}
                        onChange={(event) => updateVad('pause_s', event.currentTarget.value)}
                        disabled={saving}
                      />
                    </label>
                    <label className="field">
                      <span>Тишина сегмента, мс (50–10000)</span>
                      <input
                        type="number"
                        min={50}
                        max={10000}
                        step={1}
                        value={form.vad.segment_silence_ms}
                        onChange={(event) =>
                          updateVad('segment_silence_ms', event.currentTarget.value)
                        }
                        disabled={saving}
                      />
                    </label>
                    <label className="field">
                      <span>Макс. сегмент, с (1–300)</span>
                      <input
                        type="number"
                        min={1}
                        max={300}
                        step={1}
                        value={form.vad.max_segment_s}
                        onChange={(event) =>
                          updateVad('max_segment_s', event.currentTarget.value)
                        }
                        disabled={saving}
                      />
                    </label>
                    <label className="field">
                      <span>Макс. реплика, с (1–600)</span>
                      <input
                        type="number"
                        min={1}
                        max={600}
                        step={1}
                        value={form.vad.max_utterance_s}
                        onChange={(event) =>
                          updateVad('max_utterance_s', event.currentTarget.value)
                        }
                        disabled={saving}
                      />
                    </label>
                  </div>
                </section>

                <section className="settings-section">
                  <h3>Семантический поиск (Qdrant)</h3>
                  <div className="settings-checks">
                    <label className="settings-check">
                      <input
                        type="checkbox"
                        checked={form.semantic.enabled}
                        onChange={(event) =>
                          updateSemantic('enabled', event.currentTarget.checked)
                        }
                        disabled={semanticLocked}
                      />
                      <span>Включить семантический слой</span>
                    </label>
                    <label className="settings-check">
                      <input
                        type="checkbox"
                        checked={form.semantic.retrieval_enabled}
                        onChange={(event) =>
                          updateSemantic(
                            'retrieval_enabled',
                            event.currentTarget.checked,
                          )
                        }
                        disabled={semanticLocked}
                      />
                      <span>Подмешивать справочный контекст</span>
                    </label>
                    <label className="settings-check">
                      <input
                        type="checkbox"
                        checked={form.semantic.indexing_enabled}
                        onChange={(event) =>
                          updateSemantic(
                            'indexing_enabled',
                            event.currentTarget.checked,
                          )
                        }
                        disabled={semanticLocked}
                      />
                      <span>Индексировать документы</span>
                    </label>
                  </div>
                  <p className="hint">
                    Если семантический слой включён, а индексация приостановлена,
                    отслеживаемые документы не переиндексируются, но устаревшие
                    данные индекса могут быть очищены. Если отключён весь
                    семантический слой, исходящих запросов на очистку нет.
                  </p>
                  <div className="field-grid">
                    <label className="field field--wide">
                      <span>Qdrant URL</span>
                      <input
                        type="text"
                        value={form.semantic.qdrant_url}
                        onChange={(event) =>
                          updateSemantic('qdrant_url', event.currentTarget.value)
                        }
                        placeholder="http://…"
                        disabled={semanticLocked}
                      />
                    </label>
                    <label className="field">
                      <span>Embedding API</span>
                      <select
                        value={form.semantic.embedding_api}
                        onChange={(event) =>
                          updateSemantic(
                            'embedding_api',
                            event.currentTarget.value as SemanticEmbeddingApi,
                          )
                        }
                        disabled={semanticLocked}
                      >
                        <option value="ollama">Ollama</option>
                        <option value="openai">OpenAI-совместимый</option>
                      </select>
                    </label>
                    <label className="field field--wide">
                      <span>Embedding base URL</span>
                      <input
                        type="text"
                        value={form.semantic.embedding_base_url}
                        onChange={(event) =>
                          updateSemantic(
                            'embedding_base_url',
                            event.currentTarget.value,
                          )
                        }
                        placeholder="http://…"
                        disabled={semanticLocked}
                      />
                    </label>
                    <label className="field">
                      <span>Модель эмбеддингов</span>
                      <input
                        type="text"
                        value={form.semantic.embedding_model}
                        onChange={(event) =>
                          updateSemantic(
                            'embedding_model',
                            event.currentTarget.value,
                          )
                        }
                        disabled={semanticLocked}
                      />
                    </label>
                    <label className="field">
                      <span>Таймаут эмбеддингов, с (1–120)</span>
                      <input
                        type="text"
                        inputMode="numeric"
                        value={form.semantic.embedding_timeout_s}
                        onChange={(event) =>
                          updateSemantic(
                            'embedding_timeout_s',
                            event.currentTarget.value,
                          )
                        }
                        disabled={semanticLocked}
                      />
                    </label>
                  </div>

                  <div className="semantic-collections">
                    <div className="semantic-collections__head">
                      <span>Коллекция</span>
                      <span>Имя вектора</span>
                      <span>Вкл.</span>
                      <span />
                    </div>
                    {form.semantic.search_collections.length === 0 && (
                      <p className="hint">Коллекции поиска не добавлены.</p>
                    )}
                    {form.semantic.search_collections.map((row, index) => (
                      <div className="collection-row" key={index}>
                        <input
                          type="text"
                          aria-label={`Коллекция ${index + 1}`}
                          placeholder="Коллекция"
                          value={row.collection}
                          onChange={(event) =>
                            updateSearchCollection(index, {
                              collection: event.currentTarget.value,
                            })
                          }
                          disabled={semanticLocked}
                        />
                        <input
                          type="text"
                          aria-label={`Имя вектора ${index + 1}`}
                          placeholder="Имя вектора"
                          value={row.vector_name}
                          onChange={(event) =>
                            updateSearchCollection(index, {
                              vector_name: event.currentTarget.value,
                            })
                          }
                          disabled={semanticLocked}
                        />
                        <label className="settings-check">
                          <input
                            type="checkbox"
                            aria-label={`Включить коллекцию ${index + 1}`}
                            checked={row.enabled}
                            onChange={(event) =>
                              updateSearchCollection(index, {
                                enabled: event.currentTarget.checked,
                              })
                            }
                            disabled={semanticLocked}
                          />
                          <span>Вкл.</span>
                        </label>
                        <button
                          type="button"
                          className="btn btn--small btn--danger"
                          onClick={() => removeSearchCollection(index)}
                          disabled={semanticLocked}
                        >
                          Удалить
                        </button>
                      </div>
                    ))}
                    <div className="semantic-collections__actions">
                      <button
                        type="button"
                        className="btn btn--small"
                        onClick={addSearchCollection}
                        disabled={
                          semanticLocked ||
                          form.semantic.search_collections.length >=
                            MAX_SEARCH_COLLECTIONS
                        }
                      >
                        Добавить коллекцию
                      </button>
                      <span className="hint">Максимум 8 коллекций.</span>
                    </div>
                  </div>

                  <div className="field-grid">
                    <label className="field">
                      <span>Коллекция индекса</span>
                      <input
                        type="text"
                        value={form.semantic.index_collection}
                        onChange={(event) =>
                          updateSemantic(
                            'index_collection',
                            event.currentTarget.value,
                          )
                        }
                        disabled={semanticLocked}
                      />
                    </label>
                    <label className="field">
                      <span>Имя вектора индекса</span>
                      <input
                        type="text"
                        value={form.semantic.index_vector_name}
                        onChange={(event) =>
                          updateSemantic(
                            'index_vector_name',
                            event.currentTarget.value,
                          )
                        }
                        disabled={semanticLocked}
                      />
                    </label>
                    <label className="field">
                      <span>Top-k (1–20)</span>
                      <input
                        type="text"
                        inputMode="numeric"
                        value={form.semantic.top_k}
                        onChange={(event) =>
                          updateSemantic('top_k', event.currentTarget.value)
                        }
                        disabled={semanticLocked}
                      />
                    </label>
                    <label className="field">
                      <span>Макс. контекст, симв. (500–20000)</span>
                      <input
                        type="text"
                        inputMode="numeric"
                        value={form.semantic.max_context_chars}
                        onChange={(event) =>
                          updateSemantic(
                            'max_context_chars',
                            event.currentTarget.value,
                          )
                        }
                        disabled={semanticLocked}
                      />
                    </label>
                    <label className="field">
                      <span>Задержка индексации, с (1–600)</span>
                      <input
                        type="text"
                        inputMode="numeric"
                        value={form.semantic.index_debounce_s}
                        onChange={(event) =>
                          updateSemantic(
                            'index_debounce_s',
                            event.currentTarget.value,
                          )
                        }
                        disabled={semanticLocked}
                      />
                    </label>
                  </div>

                  <div className="semantic-check">
                    <button
                      type="button"
                      className="btn"
                      onClick={() => void handleCheckSemantic()}
                      disabled={checkBusy || saving || !settings}
                    >
                      {checkBusy ? 'Проверка…' : 'Проверить подключение'}
                    </button>
                    <p className="hint">
                      Проверка использует сохранённые настройки — сначала
                      сохраните изменения.
                    </p>
                    {checkNotice && (
                      <p className="hint" role="status">
                        {checkNotice}
                      </p>
                    )}
                    {checkError && (
                      <div className="error-text" role="alert">
                        {checkError}
                      </div>
                    )}
                    {checkResult && (
                      <div className="semantic-check__result" role="status">
                        <ul className="semantic-check__list">
                          {semanticCheckItems(checkResult).map((item) => (
                            <li
                              key={item.key}
                              className={
                                item.ok
                                  ? 'semantic-check__item semantic-check__item--ok'
                                  : 'semantic-check__item semantic-check__item--fail'
                              }
                            >
                              {item.ok ? '✓' : '✗'} {item.text}
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                </section>
              </form>

              <section className="settings-section settings-key">
                <h3>Ключ LLM API</h3>
                <p className="key-status">
                  Статус:{' '}
                  <span
                    className={
                      keyWarning ? 'key-status__value key-status__value--warn' : 'key-status__value'
                    }
                  >
                    {keyStatus ? llmKeyStatusText(keyStatus) : '…'}
                  </span>
                </p>
                <p className="hint">
                  Ключ хранится в БД в зашифрованном виде, никогда не показывается
                  и привязан к origin LLM base_url. После изменения base_url
                  введите ключ заново.
                </p>
                <form
                  className="key-form"
                  onSubmit={(event) => {
                    event.preventDefault()
                    void handleSaveKey()
                  }}
                >
                  <label className="field field--grow" htmlFor="llm-key-input">
                    <span>Новый ключ</span>
                    <input
                      id="llm-key-input"
                      type="password"
                      value={keyDraft}
                      onChange={(event) => setKeyDraft(event.currentTarget.value)}
                      autoComplete="new-password"
                      spellCheck={false}
                      placeholder="Введите ключ (не отображается)"
                      disabled={keyBusy}
                    />
                  </label>
                  <div className="key-actions">
                    <button
                      type="submit"
                      className="btn btn--primary"
                      disabled={keyBusy || !settings}
                    >
                      Заменить
                    </button>
                    <button
                      type="button"
                      className="btn btn--danger"
                      onClick={() => void handleDeleteKey()}
                      disabled={keyBusy || !keyStatus || keyStatus.source !== 'db'}
                    >
                      Удалить
                    </button>
                  </div>
                </form>
                {keyError && (
                  <div className="error-text" role="alert">
                    {keyError}
                  </div>
                )}
                {keyNotice && (
                  <div className="success-text" role="status">
                    {keyNotice}
                  </div>
                )}
              </section>
            </>
          )}
        </div>
        <div className="modal__footer">
          <button
            type="button"
            className="btn btn--ghost"
            onClick={onClose}
            disabled={saving || keyBusy}
          >
            Закрыть
          </button>
          {isAdmin && (
            <button
              type="submit"
              form="settings-form"
              className="btn btn--primary"
              disabled={!form || saving || checkBusy}
            >
              Сохранить настройки
            </button>
          )}
        </div>
      </div>
    </div>
  )
}
