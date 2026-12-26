import { useEffect, useRef, useState } from 'react'

import {
  decodeAudioFile,
  describeAudioFileError,
  type AudioFileDecodeStage,
} from './audioFile'
import type {
  ScribeSocket,
  ScribeSocketSnapshot,
  UploadCompleteEvent,
} from './scribeSocket'
import { currentDocument } from '../store'

export type AudioUploadStatus =
  | 'queued'
  | 'decoding'
  | 'waiting'
  | 'sending'
  | 'transcribing'
  | 'processing'
  | 'done'
  | 'error'

export interface AudioUploadItem {
  id: number
  file: File
  name: string
  size: number
  status: AudioUploadStatus
  progress: number
  error: string | null
  note: string | null
  utteranceCount: number
  terminalCount: number
}

export interface AudioUploadsControls {
  items: AudioUploadItem[]
  addFiles: (files: ArrayLike<File> | Iterable<File>) => void
  handleUploadComplete: (event: UploadCompleteEvent) => void
}

const UPLOAD_SPEED_FACTOR = 5
const UPLOAD_CHUNK_BYTES = 16_000
const UPLOAD_CHUNK_AUDIO_MS = (UPLOAD_CHUNK_BYTES / 32_000) * 1000
const UPLOAD_CHUNK_DELAY_MS = UPLOAD_CHUNK_AUDIO_MS / UPLOAD_SPEED_FACTOR
const START_TIMEOUT_MS = 10_000
const UPLOAD_COMPLETION_TIMEOUT_MS = 10 * 60 * 1000
const TERMINAL_UTTERANCE_STATUSES = new Set(['applied', 'noop', 'failed'])

class UploadAbortError extends Error {
  constructor() {
    super('upload_aborted')
    this.name = 'UploadAbortError'
  }
}

interface PendingUploadCompletion {
  expectedSessionId: number | null
  resolve: (utteranceIds: number[]) => void
  reject: (reason: unknown) => void
}

function sleep(delayMs: number): Promise<void> {
  return new Promise((resolve) => {
    globalThis.setTimeout(resolve, delayMs)
  })
}

function clampProgress(value: number): number {
  return Math.max(0, Math.min(1, value))
}

export function canStartUpload(snapshot: ScribeSocketSnapshot): boolean {
  return (
    snapshot.error === null &&
    snapshot.ready &&
    !snapshot.desiredRecording &&
    !snapshot.ownedRecording &&
    !snapshot.starting &&
    !snapshot.stopPending
  )
}

export function canStreamUploadPcm(
  snapshot: ScribeSocketSnapshot,
): boolean {
  return (
    snapshot.desiredRecording &&
    snapshot.ownedRecording &&
    !snapshot.ownedPaused &&
    !snapshot.desiredPaused &&
    snapshot.ready &&
    snapshot.connection === 'connected'
  )
}

export function uploadCompletionMatchesSession(
  event: UploadCompleteEvent,
  expectedSessionId: number | null,
): boolean {
  if (event.sessionId === undefined) {
    return true
  }
  return (
    typeof expectedSessionId === 'number' &&
    Number.isInteger(expectedSessionId) &&
    expectedSessionId > 0 &&
    event.sessionId === expectedSessionId
  )
}

function describeUploadError(err: unknown): string {
  if (err instanceof Error && err.message) {
    if (err.name === 'AudioFileDecodeError') {
      return describeAudioFileError(err)
    }
    return err.message
  }
  return 'Не удалось обработать аудиофайл.'
}

export function useAudioUploads(
  documentId: number | null,
  getSocket: () => ScribeSocket | null,
): AudioUploadsControls {
  const [items, setItems] = useState<AudioUploadItem[]>([])
  const itemsRef = useRef<AudioUploadItem[]>([])
  const runningRef = useRef(false)
  const nextIdRef = useRef(1)
  const generationRef = useRef(0)
  const generationListenersRef = useRef(new Set<() => void>())
  const completionRef = useRef<PendingUploadCompletion | null>(null)

  function notifyGenerationChanged(): void {
    generationRef.current += 1
    for (const listener of Array.from(generationListenersRef.current)) {
      listener()
    }
  }

  function rejectPendingCompletion(reason: unknown): void {
    const pending = completionRef.current
    completionRef.current = null
    pending?.reject(reason)
  }

  useEffect(() => {
    notifyGenerationChanged()
    itemsRef.current = []
    setItems([])
    return () => {
      notifyGenerationChanged()
      rejectPendingCompletion(new UploadAbortError())
    }
  }, [documentId])

  function replaceItems(next: AudioUploadItem[]): void {
    itemsRef.current = next
    setItems(next)
  }

  function patchItem(id: number, patch: Partial<AudioUploadItem>): void {
    if (!itemsRef.current.some((item) => item.id === id)) {
      return
    }
    replaceItems(
      itemsRef.current.map((item) =>
        item.id === id ? { ...item, ...patch } : item,
      ),
    )
  }

  function ensureGeneration(generation: number): void {
    if (generation !== generationRef.current) {
      throw new UploadAbortError()
    }
  }

  function waitForSnapshot(
    socket: ScribeSocket,
    predicate: (snapshot: ScribeSocketSnapshot) => boolean,
    timeoutMs: number | null,
    timeoutMessage: string,
    generation: number,
  ): Promise<void> {
    if (predicate(socket.getSnapshot())) {
      return Promise.resolve()
    }
    return new Promise((resolve, reject) => {
      let settled = false
      let timer: ReturnType<typeof globalThis.setTimeout> | null = null
      const cleanup = (): void => {
        unsubscribe()
        generationListenersRef.current.delete(onGenerationChanged)
        if (timer !== null) {
          globalThis.clearTimeout(timer)
          timer = null
        }
      }
      const finish = (callback: () => void): void => {
        if (settled) {
          return
        }
        settled = true
        cleanup()
        callback()
      }
      const check = (snapshot: ScribeSocketSnapshot): void => {
        if (generation !== generationRef.current) {
          finish(() => reject(new UploadAbortError()))
          return
        }
        if (predicate(snapshot)) {
          finish(resolve)
        }
      }
      const unsubscribe = socket.subscribe(check)
      const onGenerationChanged = (): void => {
        if (generation !== generationRef.current) {
          finish(() => reject(new UploadAbortError()))
        }
      }
      generationListenersRef.current.add(onGenerationChanged)
      if (timeoutMs !== null) {
        timer = globalThis.setTimeout(() => {
          finish(() => reject(new Error(timeoutMessage)))
        }, timeoutMs)
      }
    })
  }

  function registerUploadCompletion(
    socket: ScribeSocket,
    generation: number,
  ): Promise<number[]> {
    return new Promise((resolve, reject) => {
      const expectedSessionId = socket.getSnapshot().sessionId
      let settled = false
      const cleanup = (): void => {
        unsubscribe()
        globalThis.clearTimeout(timer)
        if (completionRef.current?.resolve === finishResolve) {
          completionRef.current = null
        }
      }
      const finishResolve = (utteranceIds: number[]): void => {
        if (settled) {
          return
        }
        settled = true
        cleanup()
        resolve(utteranceIds)
      }
      const finishReject = (reason: unknown): void => {
        if (settled) {
          return
        }
        settled = true
        cleanup()
        reject(reason)
      }
      const unsubscribe = socket.subscribe((snapshot) => {
        if (generation !== generationRef.current) {
          finishReject(new UploadAbortError())
          return
        }
        if (!snapshot.desiredRecording && snapshot.error) {
          finishReject(new Error(snapshot.error))
        }
      })
      const timer = globalThis.setTimeout(() => {
        finishReject(
          new Error('Сервер не завершил распознавание файла вовремя.'),
        )
      }, UPLOAD_COMPLETION_TIMEOUT_MS)
      completionRef.current = {
        expectedSessionId,
        resolve: finishResolve,
        reject: finishReject,
      }
    })
  }

  async function sendPcm(
    socket: ScribeSocket,
    pcm: ArrayBuffer,
    item: AudioUploadItem,
    generation: number,
  ): Promise<void> {
    const bytes = new Uint8Array(pcm)
    let sent = 0
    let lastReportedProgress = 0.3
    while (sent < bytes.byteLength) {
      ensureGeneration(generation)
      const snapshot = socket.getSnapshot()
      if (snapshot.error) {
        throw new Error(snapshot.error)
      }
      if (!canStreamUploadPcm(snapshot)) {
        throw new Error('Соединение с сервером прервалось во время загрузки.')
      }
      const end = Math.min(sent + UPLOAD_CHUNK_BYTES, bytes.byteLength)
      socket.feedPcm(bytes.subarray(sent, end))
      sent = end
      const progress = 0.3 + 0.4 * (sent / bytes.byteLength)
      if (
        progress - lastReportedProgress >= 0.005 ||
        sent === bytes.byteLength
      ) {
        lastReportedProgress = progress
        patchItem(item.id, {
          status: 'sending',
          progress: clampProgress(progress),
        })
      }
      if (sent < bytes.byteLength) {
        await sleep(UPLOAD_CHUNK_DELAY_MS)
      }
    }
    if (socket.getSnapshot().lostBytes > 0) {
      throw new Error('Часть аудиоданных потеряна при передаче.')
    }
  }

  function waitForUploadedUtterances(
    targetDocumentId: number,
    utteranceIds: number[],
    generation: number,
    onProgress: (terminalCount: number) => void,
  ): Promise<{ failedCount: number }> {
    if (utteranceIds.length === 0) {
      return Promise.resolve({ failedCount: 0 })
    }
    return new Promise((resolve, reject) => {
      let settled = false
      const cleanup = (): void => {
        unsubscribe()
        generationListenersRef.current.delete(onGenerationChanged)
      }
      const finishResolve = (failedCount: number): void => {
        if (settled) {
          return
        }
        settled = true
        cleanup()
        resolve({ failedCount })
      }
      const finishReject = (reason: unknown): void => {
        if (settled) {
          return
        }
        settled = true
        cleanup()
        reject(reason)
      }
      const check = (): void => {
        if (generation !== generationRef.current) {
          finishReject(new UploadAbortError())
          return
        }
        const detail = currentDocument.get()
        if (!detail || detail.id !== targetDocumentId) {
          return
        }
        const rows = utteranceIds.map((id) =>
          detail.utterances.find((utterance) => utterance.id === id),
        )
        const terminalRows = rows.filter(
          (utterance): utterance is NonNullable<typeof utterance> =>
            utterance !== undefined &&
            TERMINAL_UTTERANCE_STATUSES.has(utterance.status),
        )
        onProgress(terminalRows.length)
        if (terminalRows.length === utteranceIds.length) {
          const failedCount = terminalRows.filter(
            (utterance) => utterance.status === 'failed',
          ).length
          finishResolve(failedCount)
        }
      }
      const unsubscribe = currentDocument.listen(check)
      const onGenerationChanged = (): void => {
        if (generation !== generationRef.current) {
          finishReject(new UploadAbortError())
        }
      }
      generationListenersRef.current.add(onGenerationChanged)
      check()
    })
  }

  async function processFile(
    item: AudioUploadItem,
    targetDocumentId: number,
    generation: number,
  ): Promise<void> {
    let socket: ScribeSocket | null = null
    let externalStarted = false
    try {
      ensureGeneration(generation)
      socket = getSocket()
      if (!socket) {
        throw new Error('Нет соединения с сервером для загрузки файла.')
      }
      patchItem(item.id, {
        status: 'decoding',
        progress: 0.03,
        error: null,
        note: null,
      })
      const stageProgress: Record<AudioFileDecodeStage, number> = {
        reading: 0.06,
        decoding: 0.14,
        converting: 0.24,
      }
      const decoded = await decodeAudioFile(item.file, (stage) => {
        patchItem(item.id, {
          status: 'decoding',
          progress: stageProgress[stage],
        })
      })
      ensureGeneration(generation)

      patchItem(item.id, { status: 'waiting', progress: 0.28 })
      await waitForSnapshot(
        socket,
        (snapshot) => snapshot.error !== null || canStartUpload(snapshot),
        null,
        '',
        generation,
      )
      ensureGeneration(generation)
      const availableSnapshot = socket.getSnapshot()
      if (availableSnapshot.error) {
        throw new Error(availableSnapshot.error)
      }

      externalStarted = socket.startExternal(decoded.pcm.byteLength)
      if (!externalStarted) {
        throw new Error('Дождитесь окончания текущей записи.')
      }
      patchItem(item.id, { status: 'waiting', progress: 0.3 })
      await waitForSnapshot(
        socket,
        (snapshot) =>
          (snapshot.ownedRecording &&
            !snapshot.ownedPaused &&
            !snapshot.desiredPaused) ||
          snapshot.error !== null,
        START_TIMEOUT_MS,
        'Сервер не начал приём аудиофайла вовремя.',
        generation,
      )
      const startedSnapshot = socket.getSnapshot()
      if (startedSnapshot.error) {
        throw new Error(startedSnapshot.error)
      }

      await sendPcm(socket, decoded.pcm, item, generation)
      ensureGeneration(generation)
      patchItem(item.id, { status: 'transcribing', progress: 0.72 })

      const completion = registerUploadCompletion(socket, generation)
      socket.stop()
      externalStarted = false
      const utteranceIds = await completion
      ensureGeneration(generation)
      if (utteranceIds.length === 0) {
        patchItem(item.id, {
          status: 'done',
          progress: 1,
          note: 'Речь в файле не распознана.',
          utteranceCount: 0,
          terminalCount: 0,
        })
        return
      }

      patchItem(item.id, {
        status: 'processing',
        progress: 0.85,
        utteranceCount: utteranceIds.length,
        terminalCount: 0,
      })
      const result = await waitForUploadedUtterances(
        targetDocumentId,
        utteranceIds,
        generation,
        (terminalCount) => {
          patchItem(item.id, {
            status: 'processing',
            progress: clampProgress(
              0.85 + 0.15 * (terminalCount / utteranceIds.length),
            ),
            terminalCount,
          })
        },
      )
      ensureGeneration(generation)
      if (result.failedCount > 0) {
        patchItem(item.id, {
          status: 'error',
          progress: 1,
          error: `Не удалось обработать реплик: ${result.failedCount} из ${utteranceIds.length}. Их можно повторить в журнале.`,
        })
        return
      }
      patchItem(item.id, {
        status: 'done',
        progress: 1,
        terminalCount: utteranceIds.length,
      })
    } catch (err) {
      if (err instanceof UploadAbortError) {
        return
      }
      if (externalStarted && socket?.getSnapshot().desiredRecording) {
        socket.stop()
      }
      patchItem(item.id, {
        status: 'error',
        error: describeUploadError(err),
      })
    }
  }

  async function drainQueue(generation: number): Promise<void> {
    if (runningRef.current) {
      return
    }
    runningRef.current = true
    try {
      while (generation === generationRef.current) {
        const next = itemsRef.current.find((item) => item.status === 'queued')
        if (!next) {
          break
        }
        await processFile(next, documentId ?? -1, generation)
      }
    } finally {
      runningRef.current = false
    }
  }

  function addFiles(files: ArrayLike<File> | Iterable<File>): void {
    if (documentId === null) {
      return
    }
    const selected = Array.from(files as ArrayLike<File>)
    if (selected.length === 0) {
      return
    }
    const generation = generationRef.current
    const additions = selected.map((file) => {
      const id = nextIdRef.current
      nextIdRef.current += 1
      return {
        id,
        file,
        name: file.name || 'аудиофайл',
        size: file.size,
        status: 'queued' as const,
        progress: 0,
        error: null,
        note: null,
        utteranceCount: 0,
        terminalCount: 0,
      }
    })
    replaceItems([...itemsRef.current, ...additions])
    void drainQueue(generation)
  }

  function handleUploadComplete(event: UploadCompleteEvent): void {
    const pending = completionRef.current
    if (!pending) {
      return
    }
    if (
      !uploadCompletionMatchesSession(event, pending.expectedSessionId)
    ) {
      return
    }
    completionRef.current = null
    pending.resolve(event.utteranceIds)
  }

  return {
    items,
    addFiles,
    handleUploadComplete,
  }
}
