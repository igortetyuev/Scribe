import {
  documentSocketUrl,
  getDocument as getDocumentApi,
  getDocumentVersion as getDocumentVersionApi,
} from '../api'
import {
  currentDocument,
  setCurrentDocument,
  upsertUtterance as upsertUtteranceStore,
  upsertVersion as upsertVersionStore,
  type ConnectionState,
} from '../store'
import type {
  DocumentChangedEvent,
  DocumentChangedReason,
  DocumentDetailOut,
  DocumentStateEvent,
  UtteranceOut,
  VersionOut,
} from '../types'

export const PCM_SAMPLE_RATE = 16000
export const PCM_BYTES_PER_SECOND = 32000
export const PCM_FRAME_BYTES = 3200
export const RECONNECT_INITIAL_MS = 500
export const RECONNECT_MAX_MS = 5000
const HEARTBEAT_DEFAULT_MS: number | null = null
const WS_OPEN = 1
const MAX_IMMEDIATE_DIRTY_RESYNCS = 3
const RESYNC_ERROR_MESSAGE =
  'Не удалось обновить документ. Проверьте соединение.'
const DOCUMENT_CHANGED_REASONS: ReadonlySet<string> = new Set([
  'metadata',
  'manual_edit',
  'restore',
  'utterance_delete',
  'sharing_access',
])
const TERMINAL_CLOSE_MESSAGES = new Map<number, string>([
  [4401, 'Сессия истекла. Войдите заново.'],
  [4403, 'Доступ к документу запрещён сервером (недопустимый источник).'],
  [4404, 'Документ недоступен. Возможно, он был удалён или доступ к нему изменился.'],
  [4410, 'Документ закрыт или удалён на сервере.'],
])

const SECURE_CONTEXT_MESSAGE =
  'Запись с микрофона требует защищённого соединения. Откройте https://…/scribe в браузере и разрешите доступ к микрофону.'
const BROWSER_SUPPORT_MESSAGE =
  'Браузер не поддерживает запись с микрофона (нужны mediaDevices и AudioWorklet). Откройте https://…/scribe в современном браузере.'
const UNSUPPORTED_ENVIRONMENT_MESSAGE =
  'Запись с микрофона доступна только в браузере. Откройте https://…/scribe в современном браузере.'

export interface WebSocketLike {
  readyState: number
  onopen: ((event: unknown) => void) | null
  onclose: ((event: unknown) => void) | null
  onerror: ((event: unknown) => void) | null
  onmessage: ((event: { data: unknown }) => void) | null
  send(data: string | ArrayBuffer): void
  close(code?: number, reason?: string): void
}

export interface CaptureHandle {
  stop(): void | Promise<void>
}

export type CaptureFactory = (
  onPcm: (chunk: ArrayBuffer) => void,
) => Promise<CaptureHandle>

export interface ServerEvent {
  type: string
  [key: string]: unknown
}

export interface ScribeSocketSnapshot {
  connection: ConnectionState
  ready: boolean
  recording: boolean
  inputSource: 'microphone' | 'file'
  documentRecording: boolean
  documentPaused: boolean
  activeSessions: number
  pausedSessions: number
  ownedRecording: boolean
  ownedPaused: boolean
  sessionId: number | null
  paused: boolean
  desiredRecording: boolean
  desiredPaused: boolean
  starting: boolean
  stopPending: boolean
  speech: boolean
  lostBytes: number
  lostSeconds: number
  error: string | null
  errorCode: string | null
}

export interface UploadCompleteEvent {
  type: 'upload_complete'
  utteranceIds: number[]
  sessionId?: number
}

export interface ScribeSocketOptions {
  url?: string
  createWebSocket?: (url: string) => WebSocketLike
  createCapture?: CaptureFactory
  fetchVersion?: (documentId: number, versionId: number) => Promise<VersionOut>
  resyncDocument?: (
    documentId: number,
  ) => Promise<void | DocumentDetailOut>
  applyDocument?: (detail: DocumentDetailOut) => void
  onUtterance?: (utterance: UtteranceOut) => void
  onVersion?: (version: VersionOut) => void
  onUploadComplete?: (event: UploadCompleteEvent) => void
  getKnownMaxVersionSeq?: (documentId: number) => number
  setTimer?: (callback: () => void, delayMs: number) => unknown
  clearTimer?: (handle: unknown) => void
  heartbeatMs?: number | null
}

export type ScribeSocketListener = (snapshot: ScribeSocketSnapshot) => void

class MicrophoneCaptureError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'MicrophoneCaptureError'
  }
}

export function parseServerMessage(data: unknown): ServerEvent | null {
  if (typeof data !== 'string') {
    return null
  }
  try {
    const parsed: unknown = JSON.parse(data)
    if (
      parsed === null ||
      typeof parsed !== 'object' ||
      Array.isArray(parsed)
    ) {
      return null
    }
    const record = parsed as Record<string, unknown>
    if (typeof record.type !== 'string' || record.type.length === 0) {
      return null
    }
    return record as ServerEvent
  } catch {
    return null
  }
}

interface AggregateDocumentState {
  recording: boolean
  paused: boolean
  activeSessions: number
  pausedSessions: number
}

function parseOptionalSessionId(
  event: ServerEvent,
): { ok: true; value: number | null } | { ok: false } {
  const raw = event.session_id
  if (raw === undefined) {
    return { ok: true, value: null }
  }
  if (typeof raw !== 'number' || !Number.isInteger(raw) || raw <= 0) {
    return { ok: false }
  }
  return { ok: true, value: raw }
}

function parseOptionalCount(
  raw: unknown,
): { ok: true; value: number | undefined } | { ok: false } {
  if (raw === undefined) {
    return { ok: true, value: undefined }
  }
  if (
    typeof raw !== 'number' ||
    !Number.isInteger(raw) ||
    raw < 0
  ) {
    return { ok: false }
  }
  return { ok: true, value: raw === 0 ? 0 : raw }
}

function parseAggregateDocumentState(
  event: ServerEvent,
  requirePaused: boolean,
): AggregateDocumentState | null {
  const recording = event.recording
  const paused = event.paused
  if (typeof recording !== 'boolean') {
    return null
  }
  if (
    paused === undefined
      ? requirePaused
      : typeof paused !== 'boolean'
  ) {
    return null
  }
  const pausedInput = paused === true
  const activeParsed = parseOptionalCount(event.active_sessions)
  const pausedParsed = parseOptionalCount(event.paused_sessions)
  if (!activeParsed.ok || !pausedParsed.ok) {
    return null
  }
  const activeSessions =
    activeParsed.value === undefined
      ? recording
        ? 1
        : 0
      : activeParsed.value
  const pausedSessions =
    pausedParsed.value === undefined
      ? recording && pausedInput
        ? activeSessions
        : 0
      : pausedParsed.value
  if (!recording || activeSessions <= 0) {
    return {
      recording: false,
      paused: false,
      activeSessions,
      pausedSessions: 0,
    }
  }
  if (pausedSessions > activeSessions) {
    return null
  }
  return {
    recording: true,
    paused: pausedSessions >= activeSessions,
    activeSessions,
    pausedSessions,
  }
}

export function mergeUtteranceList(
  list: UtteranceOut[],
  incoming: UtteranceOut,
): UtteranceOut[] {
  const exists = list.some((item) => item.id === incoming.id)
  const next = exists
    ? list.map((item) => (item.id === incoming.id ? incoming : item))
    : [...list, incoming]
  next.sort((a, b) => a.seq - b.seq)
  return next
}

export function maxVersionSeq(
  versions: ReadonlyArray<{ seq: number }>,
): number {
  return versions.reduce((max, version) => {
    return Number.isFinite(version.seq) ? Math.max(max, version.seq) : max
  }, -1)
}

export function isStaleVersionSeq(seq: number, maxSeq: number): boolean {
  return !Number.isFinite(seq) || seq <= maxSeq
}

function parseUtteranceEvent(event: ServerEvent): UtteranceOut | null {
  const {
    id,
    document_id: documentId,
    seq,
    kind,
    status,
    text,
    created_at: createdAt,
  } = event
  if (
    typeof id !== 'number' ||
    !Number.isFinite(id) ||
    typeof documentId !== 'number' ||
    !Number.isFinite(documentId) ||
    typeof seq !== 'number' ||
    !Number.isFinite(seq) ||
    typeof status !== 'string' ||
    typeof text !== 'string' ||
    typeof createdAt !== 'string'
  ) {
    return null
  }
  const edits: UtteranceOut['edits'] = []
  if (Array.isArray(event.edits)) {
    for (const rawEdit of event.edits) {
      if (
        rawEdit &&
        typeof rawEdit === 'object' &&
        !Array.isArray(rawEdit)
      ) {
        const edit = rawEdit as Record<string, unknown>
        if (
          typeof edit.ord === 'number' &&
          Number.isFinite(edit.ord) &&
          edit.op &&
          typeof edit.op === 'object' &&
          !Array.isArray(edit.op)
        ) {
          edits.push({
            ord: edit.ord,
            op: edit.op as Record<string, unknown>,
          })
        }
      }
    }
  }
  return {
    id,
    document_id: documentId,
    seq,
    kind: typeof kind === 'string' ? kind : 'speech',
    status,
    text,
    started_at: typeof event.started_at === 'string' ? event.started_at : null,
    ended_at: typeof event.ended_at === 'string' ? event.ended_at : null,
    understanding:
      typeof event.understanding === 'string' ? event.understanding : null,
    reasoning: typeof event.reasoning === 'string' ? event.reasoning : null,
    error_code:
      typeof event.error_code === 'string' ? event.error_code : null,
    error_detail:
      typeof event.error_detail === 'string' ? event.error_detail : null,
    version_id:
      typeof event.version_id === 'number' && Number.isFinite(event.version_id)
        ? event.version_id
        : null,
    created_at: createdAt,
    edits,
  }
}

interface VersionNotification {
  id: number
  seq: number
  utteranceId: number | null
}

function parseDocumentChangedEvent(
  event: ServerEvent,
): DocumentChangedEvent | null {
  const { document_id: documentId, reason } = event
  if (
    typeof documentId !== 'number' ||
    !Number.isFinite(documentId) ||
    typeof reason !== 'string' ||
    !DOCUMENT_CHANGED_REASONS.has(reason)
  ) {
    return null
  }
  return {
    type: 'document_changed',
    document_id: documentId,
    reason: reason as DocumentChangedReason,
  }
}

function parseVersionNotification(
  event: ServerEvent,
): VersionNotification | null {
  const { id, seq, utterance_id: utteranceId } = event
  if (
    typeof id !== 'number' ||
    !Number.isFinite(id) ||
    typeof seq !== 'number' ||
    !Number.isFinite(seq)
  ) {
    return null
  }
  return {
    id,
    seq,
    utteranceId:
      typeof utteranceId === 'number' && Number.isFinite(utteranceId)
        ? utteranceId
        : null,
  }
}

export function describeSocketError(code: string): string {
  switch (code) {
    case 'busy':
      return 'Документ уже записывается в другом окне. Подождите или остановите запись там.'
    case 'already_recording':
      return 'Запись уже запущена. Остановите её перед новым запуском.'
    case 'recording_session_limit_reached':
      return 'Достигнут лимит одновременных записей документа. Подождите или остановите другую запись.'
    case 'recording_user_session_limit_reached':
      return 'Достигнут лимит одновременных записей пользователя. Остановите другую запись.'
    case 'recording_global_session_limit_reached':
      return 'Достигнут общий лимит одновременных записей на сервере. Попробуйте позже.'
    case 'stt_quota_exceeded':
      return 'Лимит распознавания речи исчерпан. Попробуйте позже.'
    case 'invalid_session':
      return 'Сессия записи недействительна. Запустите запись заново.'
    case 'invalid_start':
      return 'Сервер отклонил параметры записи.'
    case 'recording_unavailable':
      return 'Запись недоступна. Проверьте настройки STT на сервере.'
    case 'document_not_found':
      return 'Документ не найден.'
    case 'stt_auth':
      return 'Ошибка авторизации STT. Проверьте ключ и настройки.'
    case 'stt_failed':
      return 'Не удалось распознать речь. Попробуйте повторить.'
    case 'upload_too_large':
      return 'Аудиофайл слишком длинный для загрузки (максимум 2 часа).'
    case 'invalid_audio':
      return 'Сервер отклонил аудиоданные файла.'
    case 'bad_message':
      return 'Сервер отклонил сообщение.'
    case 'not_recording':
      return 'Сессия записи уже остановлена.'
    case 'edit_access_required':
      return 'Для записи нужен доступ на редактирование.'
    default:
      return 'Ошибка записи на сервере.'
  }
}

export function describeCloseCodeError(code: number): string | null {
  return TERMINAL_CLOSE_MESSAGES.get(code) ?? null
}

function extractCloseCode(event: unknown): number | null {
  if (
    event &&
    typeof event === 'object' &&
    'code' in event
  ) {
    const code = (event as { code?: unknown }).code
    if (typeof code === 'number' && Number.isFinite(code)) {
      return code
    }
  }
  return null
}

export function microphoneBlockedReason(): string | null {
  if (typeof window === 'undefined') {
    return UNSUPPORTED_ENVIRONMENT_MESSAGE
  }
  if (!window.isSecureContext) {
    return SECURE_CONTEXT_MESSAGE
  }
  const mediaDevices = navigator.mediaDevices
  const audioWorkletNode = (
    window as unknown as { AudioWorkletNode?: unknown }
  ).AudioWorkletNode
  const audioContext =
    (window as unknown as { AudioContext?: unknown }).AudioContext ??
    (window as unknown as { webkitAudioContext?: unknown }).webkitAudioContext
  if (
    !mediaDevices ||
    typeof mediaDevices.getUserMedia !== 'function' ||
    typeof audioWorkletNode === 'undefined' ||
    typeof audioContext === 'undefined'
  ) {
    return BROWSER_SUPPORT_MESSAGE
  }
  return null
}

export function describeMicrophoneError(err: unknown): string {
  if (
    err &&
    typeof err === 'object' &&
    'name' in err &&
    (err as { name?: unknown }).name === 'MicrophoneCaptureError'
  ) {
    const message = (err as { message?: unknown }).message
    if (typeof message === 'string' && message.length > 0) {
      return message
    }
  }
  const name =
    err && typeof err === 'object' && 'name' in err
      ? String((err as { name?: unknown }).name)
      : ''
  switch (name) {
    case 'NotAllowedError':
    case 'SecurityError':
    case 'PermissionDeniedError':
      return 'Нет доступа к микрофону. Разрешите доступ в настройках браузера.'
    case 'NotFoundError':
    case 'DevicesNotFoundError':
      return 'Микрофон не найден. Подключите устройство и повторите попытку.'
    case 'NotReadableError':
    case 'TrackStartError':
      return 'Микрофон занят другим приложением или недоступен.'
    case 'OverconstrainedError':
      return 'Не удалось подобрать подходящие параметры микрофона.'
    case 'AbortError':
      return 'Захват микрофона прерван. Попробуйте ещё раз.'
    default:
      return 'Не удалось включить микрофон. Проверьте разрешения и устройство.'
  }
}

function audioChunkBytes(chunk: ArrayBuffer | ArrayBufferView): Uint8Array {
  if (chunk instanceof ArrayBuffer) {
    return new Uint8Array(chunk)
  }
  if (ArrayBuffer.isView(chunk)) {
    return new Uint8Array(chunk.buffer, chunk.byteOffset, chunk.byteLength)
  }
  return new Uint8Array(0)
}

async function createMicrophoneCapture(
  onPcm: (chunk: ArrayBuffer) => void,
): Promise<CaptureHandle> {
  const blocked = microphoneBlockedReason()
  if (blocked) {
    throw new MicrophoneCaptureError(blocked)
  }
  let stream: MediaStream | null = null
  let audioContext: AudioContext | null = null
  let source: MediaStreamAudioSourceNode | null = null
  let node: AudioWorkletNode | null = null
  let gain: GainNode | null = null
  let stopped = false

  const cleanup = (): void => {
    if (node) {
      try {
        node.port.onmessage = null
      } catch {
        // ignore cleanup failures
      }
      try {
        node.port.close()
      } catch {
        // ignore cleanup failures
      }
      try {
        node.disconnect()
      } catch {
        // ignore cleanup failures
      }
      node = null
    }
    if (source) {
      try {
        source.disconnect()
      } catch {
        // ignore cleanup failures
      }
      source = null
    }
    if (gain) {
      try {
        gain.disconnect()
      } catch {
        // ignore cleanup failures
      }
      gain = null
    }
    if (stream) {
      for (const track of stream.getTracks()) {
        try {
          track.stop()
        } catch {
          // ignore cleanup failures
        }
      }
      stream = null
    }
    if (audioContext) {
      const context = audioContext
      audioContext = null
      try {
        if (context.state !== 'closed') {
          void context.close().catch(() => undefined)
        }
      } catch {
        // ignore cleanup failures
      }
    }
  }

  try {
    const mediaDevices = navigator.mediaDevices
    stream = await mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
      video: false,
    })
    const AudioContextCtor = (
      (window as unknown as { AudioContext?: typeof AudioContext })
        .AudioContext ??
      (
        window as unknown as {
          webkitAudioContext?: typeof AudioContext
        }
      ).webkitAudioContext
    )
    if (!AudioContextCtor) {
      throw new MicrophoneCaptureError(BROWSER_SUPPORT_MESSAGE)
    }
    audioContext = new AudioContextCtor()
    if (
      !audioContext.audioWorklet ||
      typeof audioContext.audioWorklet.addModule !== 'function'
    ) {
      throw new MicrophoneCaptureError(BROWSER_SUPPORT_MESSAGE)
    }
    await audioContext.audioWorklet.addModule('/pcm16-worklet.js')
    if (stopped) {
      cleanup()
      throw new Error('stopped')
    }
    source = audioContext.createMediaStreamSource(stream)
    node = new AudioWorkletNode(audioContext, 'pcm16-worklet', {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [1],
    })
    gain = audioContext.createGain()
    gain.gain.value = 0
    node.port.onmessage = (event: MessageEvent) => {
      if (stopped) {
        return
      }
      const data: unknown = event.data
      if (data instanceof ArrayBuffer) {
        onPcm(data)
      } else if (ArrayBuffer.isView(data)) {
        const copy = new Uint8Array(
          data.buffer,
          data.byteOffset,
          data.byteLength,
        ).slice()
        onPcm(copy.buffer as ArrayBuffer)
      }
    }
    source.connect(node)
    node.connect(gain)
    gain.connect(audioContext.destination)
    if (audioContext.state === 'suspended') {
      await audioContext.resume()
    }
    return {
      stop: () => {
        if (stopped) {
          return
        }
        stopped = true
        cleanup()
      },
    }
  } catch (err) {
    stopped = true
    cleanup()
    throw err
  }
}

function defaultSocketUrl(documentId: number): string {
  if (typeof window !== 'undefined' && window.location) {
    return documentSocketUrl(documentId)
  }
  return `ws://localhost/api/documents/${documentId}/ws`
}

function defaultCreateWebSocket(url: string): WebSocketLike {
  if (typeof WebSocket === 'undefined') {
    throw new Error('WebSocket is unavailable')
  }
  return new WebSocket(url) as unknown as WebSocketLike
}

function defaultSetTimer(callback: () => void, delayMs: number): unknown {
  return globalThis.setTimeout(callback, delayMs)
}

function defaultClearTimer(handle: unknown): void {
  globalThis.clearTimeout(handle as ReturnType<typeof setTimeout>)
}

async function defaultResyncDocument(
  documentId: number,
): Promise<DocumentDetailOut> {
  return getDocumentApi(documentId)
}

function defaultGetKnownMaxVersionSeq(documentId: number): number {
  const doc = currentDocument.get()
  if (!doc || doc.id !== documentId) {
    return -1
  }
  return maxVersionSeq(doc.versions)
}

function safeStopCapture(handle: CaptureHandle | null): void {
  if (!handle) {
    return
  }
  try {
    const result = handle.stop()
    if (result && typeof result.catch === 'function') {
      void result.catch(() => undefined)
    }
  } catch {
    // Capture cleanup must not break manager state transitions.
  }
}

function isVersionObjectInconsistent(
  version: VersionOut,
  documentId: number,
  notification: VersionNotification,
): boolean {
  if (
    !version ||
    typeof version !== 'object' ||
    version.document_id !== documentId ||
    version.id !== notification.id ||
    version.seq !== notification.seq
  ) {
    return true
  }
  if (
    notification.utteranceId !== null &&
    version.utterance_id !== null &&
    version.utterance_id !== notification.utteranceId
  ) {
    return true
  }
  const content = version.content as unknown
  if (!content || typeof content !== 'object') {
    return true
  }
  const blocks = (content as { blocks?: unknown }).blocks
  return !Array.isArray(blocks)
}

const activeSockets = new Map<number, Set<ScribeSocket>>()

export class ScribeSocket {
  readonly documentId: number

  private readonly url: string
  private readonly createWebSocket: (url: string) => WebSocketLike
  private readonly createCapture: CaptureFactory
  private readonly fetchVersion: (
    documentId: number,
    versionId: number,
  ) => Promise<VersionOut>
  private readonly resyncDocument: (
    documentId: number,
  ) => Promise<void | DocumentDetailOut>
  private readonly applyDocument: (detail: DocumentDetailOut) => void
  private readonly onUtterance: (utterance: UtteranceOut) => void
  private readonly onVersion: (version: VersionOut) => void
  private readonly onUploadComplete: ((event: UploadCompleteEvent) => void) | null
  private readonly getKnownMaxVersionSeq: (documentId: number) => number
  private readonly setTimer: (
    callback: () => void,
    delayMs: number,
  ) => unknown
  private readonly clearTimer: (handle: unknown) => void
  private readonly heartbeatMs: number | null

  private ws: WebSocketLike | null = null
  private connection: ConnectionState = 'disconnected'
  private ready = false
  private documentRecording = false
  private documentPaused = false
  private activeSessions = 0
  private pausedSessions = 0
  private serverRecording = false
  private serverPaused = false
  private sessionId: number | null = null
  private pendingUploadSessionId: number | null = null
  private desiredRecording = false
  private desiredPaused = false
  private starting = false
  private speech = false
  private lostBytes = 0
  private error: string | null = null
  private errorCode: string | null = null
  private disposed = false

  private reconnectTimer: unknown = null
  private heartbeatTimer: unknown = null
  private reconnectAttempt = 0
  private startPending = false
  private pausePending = false
  private resumePending = false
  private stopPending = false
  private pending = new Uint8Array(0)
  private startSource: 'microphone' | 'file' = 'microphone'
  private startExpectedBytes: number | null = null
  private highestVersionSeq = -1
  private capture: CaptureHandle | null = null
  private captureToken = 0
  private documentGeneration = 0
  private resyncInFlight: Promise<void> | null = null
  private resyncQueued = false
  private resyncRetryTimer: unknown = null
  private resyncRetryAttempt = 0
  private resyncDirtyAttempts = 0
  private resyncErrorMessageActive = false

  private readonly listeners = new Set<ScribeSocketListener>()
  private snapshot: ScribeSocketSnapshot

  constructor(documentId: number, options: ScribeSocketOptions = {}) {
    this.documentId = documentId
    this.url = options.url ?? defaultSocketUrl(documentId)
    this.createWebSocket = options.createWebSocket ?? defaultCreateWebSocket
    this.createCapture = options.createCapture ?? createMicrophoneCapture
    this.fetchVersion =
      options.fetchVersion ??
      ((docId, versionId) => getDocumentVersionApi(docId, versionId))
    this.resyncDocument = options.resyncDocument ?? defaultResyncDocument
    this.applyDocument = options.applyDocument ?? setCurrentDocument
    this.onUtterance = options.onUtterance ?? upsertUtteranceStore
    this.onVersion = options.onVersion ?? upsertVersionStore
    this.onUploadComplete = options.onUploadComplete ?? null
    this.getKnownMaxVersionSeq =
      options.getKnownMaxVersionSeq ?? defaultGetKnownMaxVersionSeq
    this.setTimer = options.setTimer ?? defaultSetTimer
    this.clearTimer = options.clearTimer ?? defaultClearTimer
    this.heartbeatMs =
      options.heartbeatMs === undefined
        ? HEARTBEAT_DEFAULT_MS
        : options.heartbeatMs
    this.highestVersionSeq = this.safeKnownMaxSeq()
    this.snapshot = this.buildSnapshot()
    const registered = activeSockets.get(documentId)
    if (registered) {
      registered.add(this)
    } else {
      activeSockets.set(documentId, new Set([this]))
    }
  }

  getSnapshot(): ScribeSocketSnapshot {
    return this.snapshot
  }

  subscribe(listener: ScribeSocketListener): () => void {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  noteDocumentMutation(): void {
    this.documentGeneration += 1
  }

  connect(): void {
    if (this.disposed || this.ws || this.reconnectTimer !== null) {
      return
    }
    if (this.connection === 'disconnected') {
      this.connection = 'connecting'
      this.notify()
    }
    this.openSocket()
  }

  async start(): Promise<void> {
    if (
      this.disposed ||
      this.desiredRecording ||
      this.serverRecording ||
      this.stopPending
    ) {
      return
    }
    this.startSource = 'microphone'
    this.startExpectedBytes = null
    this.sessionId = null
    this.desiredRecording = true
    this.desiredPaused = false
    this.lostBytes = 0
    this.error = null
    this.errorCode = null
    this.startPending = false
    this.pausePending = false
    this.resumePending = false
    this.stopPending = false
    this.starting = true
    this.notify()
    this.connect()

    const token = ++this.captureToken
    let handle: CaptureHandle
    try {
      handle = await this.createCapture((chunk) => {
        if (token !== this.captureToken || this.disposed) {
          return
        }
        this.feedPcm(chunk)
      })
    } catch (err) {
      if (token !== this.captureToken || this.disposed) {
        return
      }
      this.starting = false
      this.desiredRecording = false
      this.desiredPaused = false
      this.clearPending(false)
      this.error = describeMicrophoneError(err)
      this.errorCode = null
      this.notify()
      return
    }

    if (
      token !== this.captureToken ||
      this.disposed ||
      !this.desiredRecording
    ) {
      safeStopCapture(handle)
      if (token === this.captureToken && !this.disposed) {
        this.starting = false
        this.notify()
      }
      return
    }
    this.capture = handle
    this.starting = false
    this.maybeSendStart()
    this.notify()
  }

  startExternal(expectedBytes?: number): boolean {
    if (
      this.disposed ||
      this.desiredRecording ||
      this.serverRecording ||
      this.stopPending
    ) {
      return false
    }
    this.sessionId = null
    this.startSource = 'file'
    this.startExpectedBytes =
      typeof expectedBytes === 'number' &&
      Number.isFinite(expectedBytes) &&
      expectedBytes > 0
        ? Math.floor(expectedBytes)
        : null
    this.desiredRecording = true
    this.desiredPaused = false
    this.lostBytes = 0
    this.error = null
    this.errorCode = null
    this.startPending = false
    this.pausePending = false
    this.resumePending = false
    this.stopPending = false
    this.starting = false
    this.speech = false
    this.notify()
    this.connect()
    this.maybeSendStart()
    return true
  }

  pause(): void {
    if (
      this.disposed ||
      !this.desiredRecording ||
      this.desiredPaused
    ) {
      return
    }
    this.desiredPaused = true
    this.speech = false
    this.clearPending(false)
    if (
      this.ready &&
      this.isOpen() &&
      this.serverRecording &&
      !this.serverPaused
    ) {
      this.requestPause()
    }
    this.notify()
  }

  resume(): void {
    if (
      this.disposed ||
      !this.desiredRecording ||
      !this.desiredPaused
    ) {
      return
    }
    this.desiredPaused = false
    if (this.serverRecording) {
      if (this.serverPaused) {
        this.requestResume()
      }
    } else {
      this.maybeSendStart()
    }
    this.notify()
  }

  stop(): void {
    if (this.disposed) {
      return
    }
    this.desiredRecording = false
    this.desiredPaused = false
    this.speech = false
    this.starting = false
    this.captureToken += 1
    const capture = this.capture
    this.capture = null
    safeStopCapture(capture)
    this.clearPending(false)
    this.serverRecording = false
    this.serverPaused = false
    this.startPending = false
    this.pausePending = false
    this.resumePending = false
    if (this.ready && this.isOpen() && !this.stopPending) {
      this.requestStop()
    }
    this.sessionId = null
    this.notify()
  }

  ping(): boolean {
    if (this.disposed || !this.ready || !this.isOpen()) {
      return false
    }
    return this.sendControl({ type: 'ping' })
  }

  feedPcm(chunk: ArrayBuffer | ArrayBufferView): void {
    if (this.disposed) {
      return
    }
    const bytes = audioChunkBytes(chunk)
    if (bytes.byteLength === 0) {
      return
    }
    const canSend =
      this.desiredRecording &&
      !this.desiredPaused &&
      this.serverRecording &&
      !this.serverPaused &&
      this.ready &&
      this.isOpen()
    if (!canSend) {
      if (this.desiredRecording && !this.desiredPaused) {
        this.addLost(bytes.byteLength)
      }
      return
    }
    this.appendPending(bytes)
    this.flushPending()
  }

  dispose(): void {
    if (this.disposed) {
      return
    }
    this.disposed = true
    const registered = activeSockets.get(this.documentId)
    if (registered) {
      registered.delete(this)
      if (registered.size === 0) {
        activeSockets.delete(this.documentId)
      }
    }
    if (this.reconnectTimer !== null) {
      this.clearTimer(this.reconnectTimer)
      this.reconnectTimer = null
    }
    this.clearHeartbeat()
    this.clearResyncRetryTimer()
    const ws = this.ws
    this.ws = null
    if (ws) {
      ws.onopen = null
      ws.onclose = null
      ws.onerror = null
      ws.onmessage = null
      try {
        ws.close(1000)
      } catch {
        // ignore close failures during cleanup
      }
    }
    this.ready = false
    this.documentRecording = false
    this.documentPaused = false
    this.activeSessions = 0
    this.pausedSessions = 0
    this.serverRecording = false
    this.serverPaused = false
    this.sessionId = null
    this.pendingUploadSessionId = null
    this.desiredRecording = false
    this.desiredPaused = false
    this.starting = false
    this.speech = false
    this.startPending = false
    this.pausePending = false
    this.resumePending = false
    this.stopPending = false
    this.pending = new Uint8Array(0)
    this.captureToken += 1
    const capture = this.capture
    this.capture = null
    safeStopCapture(capture)
    this.connection = 'disconnected'
    this.snapshot = this.buildSnapshot()
  }

  private safeKnownMaxSeq(): number {
    try {
      const known = this.getKnownMaxVersionSeq(this.documentId)
      return Number.isFinite(known) ? known : -1
    } catch {
      return -1
    }
  }

  private buildSnapshot(): ScribeSocketSnapshot {
    return {
      connection: this.connection,
      ready: this.ready,
      recording: this.documentRecording,
      inputSource: this.startSource,
      documentRecording: this.documentRecording,
      documentPaused: this.documentRecording ? this.documentPaused : false,
      activeSessions: this.activeSessions,
      pausedSessions: this.pausedSessions,
      ownedRecording: this.serverRecording,
      ownedPaused: this.serverPaused,
      sessionId: this.sessionId,
      paused: this.documentRecording ? this.documentPaused : false,
      desiredRecording: this.desiredRecording,
      desiredPaused: this.desiredPaused,
      starting: this.starting,
      stopPending: this.stopPending,
      speech: this.speech,
      lostBytes: this.lostBytes,
      lostSeconds: this.lostBytes / PCM_BYTES_PER_SECOND,
      error: this.error,
      errorCode: this.errorCode,
    }
  }

  private notify(): void {
    if (this.disposed) {
      return
    }
    this.snapshot = this.buildSnapshot()
    const listeners = Array.from(this.listeners)
    for (const listener of listeners) {
      try {
        listener(this.snapshot)
      } catch {
        // Listener failures must not break the socket state machine.
      }
    }
  }

  private isOpen(): boolean {
    return this.ws !== null && this.ws.readyState === WS_OPEN
  }

  private openSocket(): void {
    if (this.disposed || this.ws) {
      return
    }
    let ws: WebSocketLike
    try {
      ws = this.createWebSocket(this.url)
    } catch {
      this.scheduleReconnect()
      return
    }
    this.ws = ws
    ws.onopen = () => {
      this.handleOpen(ws)
    }
    ws.onclose = (event) => {
      this.handleTransportDown(ws, event)
    }
    ws.onerror = () => {
      if (this.ws === ws && ws.readyState === WS_OPEN) {
        this.handleTransportDown(ws)
      }
    }
    ws.onmessage = (event) => {
      this.handleMessage(ws, event.data)
    }
    if (this.connection !== 'reconnecting') {
      this.connection = 'connecting'
      this.notify()
    }
  }

  private handleOpen(ws: WebSocketLike): void {
    if (this.disposed || this.ws !== ws) {
      return
    }
    this.connection = 'connected'
    this.notify()
  }

  private detachSocket(ws: WebSocketLike): void {
    this.ws = null
    ws.onopen = null
    ws.onclose = null
    ws.onerror = null
    ws.onmessage = null
    try {
      ws.close()
    } catch {
      // Socket may already be closed.
    }
  }

  private handleTerminalClose(
    ws: WebSocketLike,
    code: number,
    message: string,
  ): void {
    this.detachSocket(ws)
    this.clearHeartbeat()
    this.clearResyncRetryTimer()
    this.resyncQueued = false
    this.resyncDirtyAttempts = 0
    const activeDrop = this.desiredRecording && !this.desiredPaused
    this.ready = false
    this.documentRecording = false
    this.documentPaused = false
    this.activeSessions = 0
    this.pausedSessions = 0
    this.serverRecording = false
    this.serverPaused = false
    this.sessionId = null
    this.pendingUploadSessionId = null
    this.speech = false
    this.startPending = false
    this.pausePending = false
    this.resumePending = false
    this.stopPending = false
    this.clearPending(activeDrop)
    this.desiredRecording = false
    this.desiredPaused = false
    this.starting = false
    this.captureToken += 1
    const capture = this.capture
    this.capture = null
    safeStopCapture(capture)
    this.error = message
    this.errorCode = `close_${code}`
    this.resyncErrorMessageActive = false
    this.connection = 'error'
    this.notify()
  }

  private handleTransportDown(ws: WebSocketLike, event?: unknown): void {
    if (this.ws !== ws) {
      return
    }
    const closeCode = extractCloseCode(event)
    if (closeCode !== null) {
      const terminalMessage = describeCloseCodeError(closeCode)
      if (terminalMessage) {
        this.handleTerminalClose(ws, closeCode, terminalMessage)
        return
      }
    }
    this.detachSocket(ws)
    this.clearHeartbeat()
    this.clearResyncRetryTimer()
    this.resyncQueued = false
    this.resyncDirtyAttempts = 0
    this.ready = false
    this.documentRecording = false
    this.documentPaused = false
    this.activeSessions = 0
    this.pausedSessions = 0
    this.serverRecording = false
    this.serverPaused = false
    this.sessionId = null
    this.pendingUploadSessionId = null
    this.speech = false
    this.startPending = false
    this.pausePending = false
    this.resumePending = false
    this.stopPending = false
    this.clearPending(this.desiredRecording && !this.desiredPaused)
    if (this.disposed) {
      this.connection = 'disconnected'
      return
    }
    this.scheduleReconnect()
  }

  private scheduleReconnect(): void {
    if (this.disposed || this.reconnectTimer !== null) {
      return
    }
    const delay = Math.min(
      RECONNECT_INITIAL_MS * 2 ** this.reconnectAttempt,
      RECONNECT_MAX_MS,
    )
    this.reconnectAttempt += 1
    this.connection = 'reconnecting'
    this.notify()
    this.reconnectTimer = this.setTimer(() => {
      this.reconnectTimer = null
      if (this.disposed) {
        return
      }
      this.openSocket()
    }, delay)
  }

  private clearHeartbeat(): void {
    if (this.heartbeatTimer !== null) {
      this.clearTimer(this.heartbeatTimer)
      this.heartbeatTimer = null
    }
  }

  private clearResyncRetryTimer(): void {
    if (this.resyncRetryTimer !== null) {
      this.clearTimer(this.resyncRetryTimer)
      this.resyncRetryTimer = null
    }
  }

  private scheduleResyncRetry(): void {
    if (
      this.disposed ||
      this.resyncRetryTimer !== null ||
      !this.ready ||
      !this.isOpen()
    ) {
      return
    }
    const delay = Math.min(
      RECONNECT_INITIAL_MS * 2 ** this.resyncRetryAttempt,
      RECONNECT_MAX_MS,
    )
    this.resyncRetryAttempt += 1
    this.resyncRetryTimer = this.setTimer(() => {
      this.resyncRetryTimer = null
      if (this.disposed || !this.ready || !this.isOpen()) {
        return
      }
      void this.triggerResync(false)
    }, delay)
  }

  private scheduleHeartbeat(): void {
    if (
      this.heartbeatMs === null ||
      this.heartbeatMs <= 0 ||
      this.disposed
    ) {
      return
    }
    this.clearHeartbeat()
    this.heartbeatTimer = this.setTimer(() => {
      this.heartbeatTimer = null
      if (this.disposed || !this.ready || !this.isOpen()) {
        return
      }
      this.ping()
      this.scheduleHeartbeat()
    }, this.heartbeatMs)
  }

  private sendControl(message: Record<string, unknown>): boolean {
    const ws = this.ws
    if (!ws || ws.readyState !== WS_OPEN) {
      return false
    }
    try {
      ws.send(JSON.stringify(message))
      return true
    } catch {
      this.handleTransportDown(ws)
      return false
    }
  }

  private maybeSendStart(): void {
    if (
      !this.ready ||
      !this.isOpen() ||
      !this.desiredRecording ||
      this.desiredPaused ||
      this.starting ||
      this.serverRecording ||
      this.startPending
    ) {
      return
    }
    this.requestStart()
  }

  private requestStart(): void {
    if (this.startPending) {
      return
    }
    const message: Record<string, unknown> = {
      type: 'start',
      encoding: 'pcm_s16le',
      sample_rate: PCM_SAMPLE_RATE,
    }
    if (this.startSource === 'file') {
      message.source = 'file'
      if (this.startExpectedBytes !== null) {
        message.expected_bytes = this.startExpectedBytes
      }
    }
    this.startPending = this.sendControl(message)
  }

  private controlMessage(type: string): Record<string, unknown> {
    const message: Record<string, unknown> = { type }
    if (this.sessionId !== null) {
      message.session_id = this.sessionId
    }
    return message
  }

  private requestPause(): void {
    if (this.pausePending) {
      return
    }
    this.pausePending = this.sendControl(this.controlMessage('pause'))
  }

  private requestResume(): void {
    if (this.resumePending) {
      return
    }
    this.resumePending = this.sendControl(this.controlMessage('resume'))
  }

  private requestStop(): void {
    if (this.stopPending) {
      return
    }
    this.stopPending = this.sendControl(this.controlMessage('stop'))
  }

  private handleMessage(ws: WebSocketLike, data: unknown): void {
    if (this.disposed || this.ws !== ws) {
      return
    }
    const event = parseServerMessage(data)
    if (!event) {
      return
    }
    switch (event.type) {
      case 'ready':
        this.handleReady(event)
        break
      case 'state':
        this.handleState(event)
        break
      case 'document_state':
        this.handleDocumentState(event)
        break
      case 'document_changed':
        this.handleDocumentChanged(event)
        break
      case 'vad':
        this.handleVad(event)
        break
      case 'error':
        this.handleServerError(event)
        break
      case 'utterance':
        this.handleUtterance(event)
        break
      case 'upload_complete':
        this.handleUploadComplete(event)
        break
      case 'version':
        this.handleVersionNotification(event)
        break
      default:
        break
    }
  }

  private handleReady(event: ServerEvent): void {
    const aggregate = parseAggregateDocumentState(event, false)
    const parsedSession = parseOptionalSessionId(event)
    if (!aggregate || !parsedSession.ok) {
      return
    }
    this.ready = true
    this.connection = 'connected'
    this.reconnectAttempt = 0
    this.serverRecording = false
    this.serverPaused = false
    this.sessionId = null
    this.pendingUploadSessionId = null
    this.documentRecording = aggregate.recording
    this.documentPaused = aggregate.paused
    this.activeSessions = aggregate.activeSessions
    this.pausedSessions = aggregate.pausedSessions
    this.startPending = false
    this.pausePending = false
    this.resumePending = false
    this.stopPending = false
    this.pending = new Uint8Array(0)
    if (this.desiredRecording && !this.desiredPaused) {
      this.maybeSendStart()
    }
    void this.triggerResync()
    this.scheduleHeartbeat()
    this.notify()
  }

  private handleState(event: ServerEvent): void {
    const recording = event.recording
    const paused = event.paused
    if (typeof recording !== 'boolean' || typeof paused !== 'boolean') {
      return
    }
    const parsedSession = parseOptionalSessionId(event)
    if (!parsedSession.ok) {
      return
    }
    const incomingSessionId = parsedSession.value
    if (recording) {
      const wasRecording = this.serverRecording
      this.serverRecording = true
      this.serverPaused = paused
      if (incomingSessionId !== null) {
        this.sessionId = incomingSessionId
      }
      if (this.startSource === 'file' && this.sessionId !== null) {
        this.pendingUploadSessionId = this.sessionId
      }
      this.startPending = false
      this.pausePending = false
      this.resumePending = false
      if (!this.desiredRecording) {
        if (!this.stopPending) {
          this.requestStop()
        }
      } else if (this.desiredPaused && !paused) {
        this.requestPause()
      } else if (!this.desiredPaused && paused) {
        this.requestResume()
      }
      if (!wasRecording && this.desiredRecording && !paused) {
        this.error = null
        this.errorCode = null
      }
      this.notify()
      return
    }
    const wasRecording = this.serverRecording
    this.serverRecording = false
    this.serverPaused = false
    this.sessionId = null
    this.startPending = false
    this.pausePending = false
    this.resumePending = false
    this.stopPending = false
    this.speech = false
    this.clearPending(
      wasRecording && this.desiredRecording && !this.desiredPaused,
    )
    if (wasRecording && this.desiredRecording) {
      // Server finalized the recording (e.g. permission downgrade).
      // Terminate locally: clear desired state and release capture.
      this.desiredRecording = false
      this.desiredPaused = false
      this.starting = false
      this.captureToken += 1
      const capture = this.capture
      this.capture = null
      safeStopCapture(capture)
    }
    this.notify()
  }

  private handleDocumentState(event: ServerEvent): void {
    const aggregate = parseAggregateDocumentState(event, true)
    const parsedSession = parseOptionalSessionId(event)
    if (!aggregate || !parsedSession.ok) {
      return
    }
    const state: DocumentStateEvent = {
      type: 'document_state',
      recording: aggregate.recording,
      paused: aggregate.paused,
      active_sessions: aggregate.activeSessions,
      paused_sessions: aggregate.pausedSessions,
    }
    if (
      this.documentRecording === state.recording &&
      this.documentPaused === state.paused &&
      this.activeSessions === aggregate.activeSessions &&
      this.pausedSessions === aggregate.pausedSessions
    ) {
      return
    }
    this.documentRecording = state.recording
    this.documentPaused = state.paused
    this.activeSessions = aggregate.activeSessions
    this.pausedSessions = aggregate.pausedSessions
    this.notify()
  }

  private handleDocumentChanged(event: ServerEvent): void {
    const changed = parseDocumentChangedEvent(event)
    if (!changed || changed.document_id !== this.documentId) {
      return
    }
    this.documentGeneration += 1
    void this.triggerResync()
  }

  private handleVad(event: ServerEvent): void {
    if (typeof event.speech !== 'boolean') {
      return
    }
    const parsedSession = parseOptionalSessionId(event)
    if (!parsedSession.ok) {
      return
    }
    if (parsedSession.value !== null) {
      if (
        this.sessionId === null ||
        parsedSession.value !== this.sessionId
      ) {
        return
      }
    }
    if (this.speech === event.speech) {
      return
    }
    this.speech = event.speech
    this.notify()
  }

  private handleServerError(event: ServerEvent): void {
    const code = typeof event.code === 'string' ? event.code : 'unknown'
    const parsedErrorSession = parseOptionalSessionId(event)
    if (!parsedErrorSession.ok) {
      return
    }
    if (
      parsedErrorSession.value !== null &&
      this.sessionId !== null &&
      parsedErrorSession.value !== this.sessionId
    ) {
      return
    }
    if (code === 'not_recording' || code === 'invalid_session') {
      this.sessionId = null
      this.serverRecording = false
      this.serverPaused = false
      this.pausePending = false
      this.resumePending = false
      this.stopPending = false
      if (code === 'not_recording') {
        this.notify()
        return
      }
      this.desiredRecording = false
      this.desiredPaused = false
      this.starting = false
      this.speech = false
      this.startPending = false
      this.clearPending(false)
      this.captureToken += 1
      const capture = this.capture
      this.capture = null
      safeStopCapture(capture)
    }
    this.errorCode = code
    this.error = describeSocketError(code)
    const fatalStartCodes = new Set([
      'busy',
      'already_recording',
      'invalid_start',
      'recording_unavailable',
      'document_not_found',
      'recording_session_limit_reached',
      'recording_user_session_limit_reached',
      'recording_global_session_limit_reached',
    ])
    const fatalUploadCodes = new Set(['upload_too_large', 'invalid_audio'])
    // edit_access_required is terminal even after the start handshake
    // (e.g. audio/control frames after a permission downgrade).
    const terminalCodes = new Set([
      'busy',
      'edit_access_required',
      'stt_quota_exceeded',
      ...fatalUploadCodes,
    ])
    if (
      terminalCodes.has(code) ||
      (this.startPending && fatalStartCodes.has(code))
    ) {
      this.desiredRecording = false
      this.desiredPaused = false
      this.starting = false
      this.speech = false
      this.serverRecording = false
      this.serverPaused = false
      this.startPending = false
      this.pausePending = false
      this.resumePending = false
      this.stopPending = false
      this.clearPending(false)
      this.captureToken += 1
      const capture = this.capture
      this.capture = null
      safeStopCapture(capture)
    }
    if (code === 'edit_access_required') {
      // Refresh authoritative access metadata so the UI can switch to
      // view-only after a downgrade. Existing resync coalescing applies.
      void this.triggerResync()
    }
    this.notify()
  }

  private handleUploadComplete(event: ServerEvent): void {
    const parsedSession = parseOptionalSessionId(event)
    if (!parsedSession.ok) {
      return
    }
    const sessionId = parsedSession.value
    if (sessionId !== null) {
      if (
        this.pendingUploadSessionId === null ||
        sessionId !== this.pendingUploadSessionId
      ) {
        return
      }
    }
    const rawIds = event.utterance_ids
    const utteranceIds = Array.isArray(rawIds)
      ? rawIds.filter(
          (value): value is number =>
            typeof value === 'number' && Number.isFinite(value),
        )
      : []
    this.pendingUploadSessionId = null
    if (!this.onUploadComplete) {
      return
    }
    const completion: UploadCompleteEvent = {
      type: 'upload_complete',
      utteranceIds,
    }
    if (sessionId !== null) {
      completion.sessionId = sessionId
    }
    this.onUploadComplete(completion)
  }

  private handleUtterance(event: ServerEvent): void {
    const utterance = parseUtteranceEvent(event)
    if (!utterance || utterance.document_id !== this.documentId) {
      return
    }
    this.documentGeneration += 1
    this.onUtterance(utterance)
  }

  private handleVersionNotification(event: ServerEvent): void {
    const notification = parseVersionNotification(event)
    if (!notification) {
      return
    }
    const known = Math.max(this.highestVersionSeq, this.safeKnownMaxSeq())
    if (isStaleVersionSeq(notification.seq, known)) {
      return
    }
    this.highestVersionSeq = notification.seq
    this.documentGeneration += 1
    void this.fetchAndApplyVersion(notification)
  }

  private async fetchAndApplyVersion(
    notification: VersionNotification,
  ): Promise<void> {
    try {
      const version = await this.fetchVersion(
        this.documentId,
        notification.id,
      )
      if (this.disposed) {
        return
      }
      if (
        isVersionObjectInconsistent(
          version,
          this.documentId,
          notification,
        )
      ) {
        void this.triggerResync()
        return
      }
      if (version.seq > this.highestVersionSeq) {
        this.highestVersionSeq = version.seq
      }
      this.documentGeneration += 1
      this.onVersion(version)
    } catch {
      if (!this.disposed) {
        void this.triggerResync()
      }
    }
  }

  private triggerResync(resetCycle = true): Promise<void> {
    if (this.disposed) {
      return Promise.resolve()
    }
    if (resetCycle) {
      this.clearResyncRetryTimer()
      this.resyncRetryAttempt = 0
      this.resyncDirtyAttempts = 0
    }
    if (this.resyncInFlight) {
      this.resyncQueued = true
      return this.resyncInFlight
    }
    if (!resetCycle && this.resyncRetryTimer !== null) {
      return Promise.resolve()
    }
    if (this.resyncRetryTimer !== null) {
      this.clearResyncRetryTimer()
    }
    this.resyncQueued = false
    const startGeneration = this.documentGeneration
    const run = this.executeResyncCycle(startGeneration)
    this.resyncInFlight = run
    return run
  }

  private async executeResyncCycle(startGeneration: number): Promise<void> {
    await Promise.resolve()
    if (this.disposed) {
      this.resyncInFlight = null
      return
    }
    let detail: DocumentDetailOut | null = null
    let completed = false
    try {
      const result = await this.resyncDocument(this.documentId)
      if (
        result &&
        typeof result === 'object' &&
        'id' in result &&
        'versions' in result &&
        'utterances' in result
      ) {
        detail = result as DocumentDetailOut
      }
      completed = true
    } catch {
      completed = false
    }
    if (this.disposed || this.connection === 'error') {
      this.resyncInFlight = null
      return
    }
    const queuedDuring = this.resyncQueued
    this.resyncQueued = false
    if (!completed) {
      this.resyncInFlight = null
      this.handleResyncFailure()
      return
    }
    const overlapped =
      this.documentGeneration !== startGeneration || queuedDuring
    if (overlapped) {
      this.resyncInFlight = null
      if (this.ready && this.isOpen()) {
        this.resyncDirtyAttempts += 1
        if (this.resyncDirtyAttempts <= MAX_IMMEDIATE_DIRTY_RESYNCS) {
          void this.triggerResync(false)
        } else {
          this.scheduleResyncRetry()
        }
      }
      return
    }
    if (detail !== null && detail.id !== this.documentId) {
      this.resyncInFlight = null
      this.handleResyncFailure()
      return
    }
    if (detail !== null) {
      this.applyDocument(detail)
      this.highestVersionSeq = Math.max(
        this.highestVersionSeq,
        maxVersionSeq(detail.versions),
        this.safeKnownMaxSeq(),
      )
    }
    this.resyncRetryAttempt = 0
    this.resyncDirtyAttempts = 0
    this.clearResyncRetryTimer()
    this.resyncInFlight = null
    if (this.resyncErrorMessageActive) {
      this.resyncErrorMessageActive = false
      this.error = null
      this.errorCode = null
      this.notify()
    }
  }

  private handleResyncFailure(): void {
    this.error = RESYNC_ERROR_MESSAGE
    this.errorCode = null
    this.resyncErrorMessageActive = true
    this.notify()
    if (!this.disposed) {
      this.scheduleResyncRetry()
    }
  }

  private addLost(bytes: number): void {
    if (bytes <= 0) {
      return
    }
    this.lostBytes += bytes
    this.notify()
  }

  private clearPending(countAsLost: boolean): void {
    const dropped = this.pending.byteLength
    this.pending = new Uint8Array(0)
    if (countAsLost && dropped > 0) {
      this.addLost(dropped)
    }
  }

  private appendPending(bytes: Uint8Array): void {
    const next = new Uint8Array(this.pending.byteLength + bytes.byteLength)
    next.set(this.pending, 0)
    next.set(bytes, this.pending.byteLength)
    this.pending = next
  }

  private flushPending(): void {
    while (this.pending.byteLength >= PCM_FRAME_BYTES) {
      const ws = this.ws
      if (!ws || ws.readyState !== WS_OPEN) {
        break
      }
      const frame = this.pending.slice(0, PCM_FRAME_BYTES)
      try {
        ws.send(frame.buffer as ArrayBuffer)
      } catch {
        const dropped = this.pending.byteLength
        this.pending = new Uint8Array(0)
        if (this.desiredRecording && !this.desiredPaused) {
          this.addLost(dropped)
        }
        this.handleTransportDown(ws)
        return
      }
      const rest = this.pending.subarray(PCM_FRAME_BYTES)
      this.pending = rest.length > 0 ? rest.slice() : new Uint8Array(0)
    }
  }
}

export function invalidateDocumentResync(documentId: number): void {
  const registered = activeSockets.get(documentId)
  if (!registered) {
    return
  }
  for (const socket of Array.from(registered)) {
    socket.noteDocumentMutation()
  }
}

export async function withDocumentMutation<T>(
  documentId: number,
  mutate: () => Promise<T>,
): Promise<T> {
  invalidateDocumentResync(documentId)
  try {
    return await mutate()
  } finally {
    invalidateDocumentResync(documentId)
  }
}
