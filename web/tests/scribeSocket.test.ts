import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, describe, expect, it } from 'vitest'

import {
  ScribeSocket,
  invalidateDocumentResync,
  mergeUtteranceList,
  withDocumentMutation,
  type CaptureHandle,
  type ScribeSocketOptions,
  type UploadCompleteEvent,
  type WebSocketLike,
} from '../src/audio/scribeSocket'
import {
  RecordControls,
  recordingStateLabel,
} from '../src/components/RecordControls'
import {
  currentDocument,
  setCurrentDocument,
  utterances as storeUtterances,
} from '../src/store'
import type {
  DocumentDetailOut,
  UtteranceOut,
  VersionOut,
} from '../src/types'

class FakeWebSocket implements WebSocketLike {
  readyState = 0
  onopen: ((event: unknown) => void) | null = null
  onclose: ((event: unknown) => void) | null = null
  onerror: ((event: unknown) => void) | null = null
  onmessage: ((event: { data: unknown }) => void) | null = null
  readonly sent: Array<string | ArrayBuffer> = []
  closed = false

  constructor(readonly url: string) {}

  send(data: string | ArrayBuffer): void {
    if (this.readyState !== 1) {
      throw new Error('socket is not open')
    }
    if (typeof data === 'string') {
      this.sent.push(data)
    } else {
      this.sent.push(data.slice(0))
    }
  }

  close(_code?: number, _reason?: string): void {
    this.readyState = 3
    this.closed = true
  }

  open(): void {
    this.readyState = 1
    this.onopen?.({})
  }

  message(data: unknown): void {
    this.onmessage?.({ data })
  }

  json(payload: unknown): void {
    this.message(JSON.stringify(payload))
  }

  serverClose(code?: number): void {
    this.readyState = 3
    this.closed = true
    this.onclose?.(code === undefined ? {} : { code })
  }

  sentJson(): Array<Record<string, unknown>> {
    return this.sent
      .filter((item): item is string => typeof item === 'string')
      .map((item) => JSON.parse(item) as Record<string, unknown>)
  }

  sentBinary(): Uint8Array[] {
    return this.sent
      .filter((item): item is ArrayBuffer => item instanceof ArrayBuffer)
      .map((item) => new Uint8Array(item))
  }
}

interface FakeTimer {
  id: number
  delay: number
  callback: () => void
  cancelled: boolean
  fired: boolean
}

function createClock() {
  let nextId = 1
  const timers: FakeTimer[] = []
  return {
    timers,
    setTimer(callback: () => void, delay: number): unknown {
      const timer: FakeTimer = {
        id: nextId++,
        delay,
        callback,
        cancelled: false,
        fired: false,
      }
      nextId += 1
      timers.push(timer)
      return timer.id
    },
    clearTimer(handle: unknown): void {
      const timer = timers.find((item) => item.id === handle)
      if (timer) {
        timer.cancelled = true
      }
    },
    pending(): FakeTimer[] {
      return timers.filter((item) => !item.cancelled && !item.fired)
    },
    nextDelay(): number {
      const timer = this.pending()[0]
      if (!timer) {
        throw new Error('no pending timer')
      }
      return timer.delay
    },
    runNext(): number {
      const timer = this.pending()[0]
      if (!timer) {
        throw new Error('no pending timer')
      }
      timer.fired = true
      timer.callback()
      return timer.delay
    },
  }
}

function createFakeCapture() {
  let onPcm: ((chunk: ArrayBuffer) => void) | null = null
  let stopCalls = 0
  const handle: CaptureHandle = {
    stop() {
      stopCalls += 1
      onPcm = null
    },
  }
  return {
    factory: async (callback: (chunk: ArrayBuffer) => void): Promise<CaptureHandle> => {
      onPcm = callback
      return handle
    },
    emit(bytes: Uint8Array): void {
      const copy = bytes.slice()
      onPcm?.(copy.buffer as ArrayBuffer)
    },
    emitBytes(count: number): void {
      onPcm?.(new Uint8Array(count).buffer)
    },
    stopCalls(): number {
      return stopCalls
    },
  }
}

function makeUtterance(
  overrides: Partial<UtteranceOut> & Pick<UtteranceOut, 'id' | 'seq'>,
): UtteranceOut {
  return {
    document_id: 1,
    kind: 'speech',
    status: 'applied',
    text: `text ${overrides.id}`,
    started_at: '2025-01-01T10:05:00Z',
    ended_at: null,
    understanding: null,
    reasoning: null,
    error_code: null,
    error_detail: null,
    version_id: null,
    created_at: '2025-01-01T10:05:00Z',
    edits: [],
    ...overrides,
  }
}

function makeVersion(
  id: number,
  seq: number,
  documentId = 1,
): VersionOut {
  return {
    id,
    document_id: documentId,
    seq,
    parent_id: null,
    utterance_id: null,
    content: { schema: 1, blocks: [] },
    created_at: '2025-01-01T10:05:00Z',
  }
}

function makeDetail(
  documentId: number,
  versions: VersionOut[] = [],
  utterances: UtteranceOut[] = [],
): DocumentDetailOut {
  const ordered = [...versions].sort((a, b) => a.seq - b.seq)
  const head = ordered.length > 0 ? ordered[ordered.length - 1] : null
  return {
    id: documentId,
    title: 'Test document',
    head_version_id: head ? head.id : null,
    created_at: '2025-01-01T09:00:00Z',
    updated_at: '2025-01-01T09:00:00Z',
    head_version: head ?? null,
    versions: ordered,
    utterances: [...utterances],
  }
}

interface Deferred<T> {
  promise: Promise<T>
  resolve: (value: T) => void
  reject: (reason: unknown) => void
}

function createDeferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void
  let reject!: (reason: unknown) => void
  const promise = new Promise<T>((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

async function flushMicrotasks(): Promise<void> {
  for (let index = 0; index < 6; index += 1) {
    await Promise.resolve()
  }
}

function createHarness(overrides: ScribeSocketOptions = {}) {
  const sockets: FakeWebSocket[] = []
  const clock = createClock()
  const capture = createFakeCapture()
  const order: string[] = []
  let latestSocket: FakeWebSocket | null = null
  const options: ScribeSocketOptions = {
    url: 'ws://test/api/documents/1/ws',
    createWebSocket: (url) => {
      const socket = new FakeWebSocket(url)
      sockets.push(socket)
      latestSocket = socket
      return socket
    },
    createCapture: capture.factory,
    fetchVersion: async () => {
      throw new Error('unexpected fetchVersion')
    },
    resyncDocument: async (documentId) => {
      order.push(`resync:${documentId}`)
    },
    setTimer: clock.setTimer,
    clearTimer: clock.clearTimer,
    heartbeatMs: null,
    ...overrides,
  }
  const manager = new ScribeSocket(1, options)
  const getSocket = (): FakeWebSocket => {
    if (!latestSocket) {
      throw new Error('no socket created yet')
    }
    return latestSocket
  }
  const connectReady = (): FakeWebSocket => {
    manager.connect()
    const socket = getSocket()
    socket.open()
    socket.json({ type: 'ready', recording: false })
    return socket
  }
  const connectAndRecord = async (
    socket: FakeWebSocket,
  ): Promise<void> => {
    await manager.start()
    socket.json({ type: 'state', recording: true, paused: false })
  }
  return {
    manager,
    sockets,
    clock,
    capture,
    order,
    getSocket,
    connectReady,
    connectAndRecord,
  }
}

afterEach(() => {
  setCurrentDocument(null)
  currentDocument.set(null)
})

describe('scribeSocket reducer and protocol manager', () => {
  it('treats duplicate utterance events as idempotent sorted upserts', async () => {
    setCurrentDocument(makeDetail(1))
    const harness = createHarness()
    const socket = harness.connectReady()

    const first = makeUtterance({ id: 20, seq: 2, text: 'вторая' })
    const second = makeUtterance({ id: 10, seq: 1, text: 'первая' })
    socket.json({ type: 'utterance', ...second })
    socket.json({ type: 'utterance', ...first })
    socket.json({
      type: 'utterance',
      ...makeUtterance({ id: 20, seq: 2, text: 'вторая обновлённая' }),
    })

    const stored = storeUtterances.get()
    expect(stored.map((item) => item.id)).toEqual([10, 20])
    expect(stored.map((item) => item.seq)).toEqual([1, 2])
    expect(stored[1]?.text).toBe('вторая обновлённая')

    const merged = mergeUtteranceList(stored, stored[1]!)
    expect(merged).toHaveLength(2)
    expect(merged.map((item) => item.id)).toEqual([10, 20])
    harness.manager.dispose()
  })

  it('ignores stale version notifications before fetching or updating', async () => {
    const versions = [makeVersion(5, 5)]
    setCurrentDocument(makeDetail(1, versions))
    let fetchCalls = 0
    const harness = createHarness({
      fetchVersion: async () => {
        fetchCalls += 1
        return makeVersion(6, 6)
      },
    })
    const socket = harness.connectReady()

    socket.json({ type: 'version', id: 5, seq: 5, utterance_id: null })
    socket.json({ type: 'version', id: 4, seq: 4, utterance_id: null })
    await flushMicrotasks()

    expect(fetchCalls).toBe(0)
    expect(currentDocument.get()?.versions.map((item) => item.seq)).toEqual([5])
    harness.manager.dispose()
  })

  it('fetches the full version before upserting a non-stale notification', async () => {
    let resolveFetch!: (version: VersionOut) => void
    const fetchPromise = new Promise<VersionOut>((resolve) => {
      resolveFetch = resolve
    })
    const fetchCalls: Array<[number, number]> = []
    const upserted: VersionOut[] = []
    const order: string[] = []
    const harness = createHarness({
      fetchVersion: (documentId, versionId) => {
        fetchCalls.push([documentId, versionId])
        order.push('fetch')
        return fetchPromise
      },
      onVersion: (version) => {
        order.push('upsert')
        upserted.push(version)
      },
    })
    const socket = harness.connectReady()

    socket.json({ type: 'version', id: 7, seq: 3, utterance_id: null })
    await flushMicrotasks()
    expect(fetchCalls).toEqual([[1, 7]])
    expect(upserted).toHaveLength(0)

    const full = makeVersion(7, 3)
    full.content = {
      schema: 1,
      blocks: [{ id: 'b1', type: 'paragraph', md: 'полный текст' }],
    }
    resolveFetch(full)
    await flushMicrotasks()

    expect(order).toEqual(['fetch', 'upsert'])
    expect(upserted).toHaveLength(1)
    expect(upserted[0]).toEqual(full)
    expect(upserted[0]?.content.blocks).toHaveLength(1)
    harness.manager.dispose()
  })

  it('resyncs the document when version fetch or state is inconsistent', async () => {
    const resyncCalls: number[] = []
    const upserted: VersionOut[] = []
    const harness = createHarness({
      fetchVersion: async () => makeVersion(9, 4, 999),
      resyncDocument: async (documentId) => {
        resyncCalls.push(documentId)
      },
      onVersion: (version) => {
        upserted.push(version)
      },
    })
    const socket = harness.connectReady()
    await flushMicrotasks()
    expect(resyncCalls).toEqual([1])
    resyncCalls.length = 0

    socket.json({ type: 'version', id: 9, seq: 4, utterance_id: null })
    await flushMicrotasks()
    expect(resyncCalls).toEqual([1])
    expect(upserted).toHaveLength(0)
    harness.manager.dispose()
  })

  it('reconciles documents on the first ready before any reconnect', async () => {
    const resyncCalls: number[] = []
    const harness = createHarness({
      resyncDocument: async (documentId) => {
        resyncCalls.push(documentId)
      },
    })
    harness.manager.connect()
    const socket = harness.getSocket()
    socket.open()
    socket.json({ type: 'ready', recording: false })
    await flushMicrotasks()
    expect(resyncCalls).toEqual([1])
    harness.manager.dispose()
  })

  it('reconciles commits that land between initial GET and first websocket ready', async () => {
    const pendingUtterance = makeUtterance({
      id: 1,
      seq: 1,
      status: 'pending',
      text: 'pending',
    })
    setCurrentDocument(
      makeDetail(1, [makeVersion(5, 5)], [pendingUtterance]),
    )
    const committed = makeDetail(
      1,
      [makeVersion(5, 5), makeVersion(6, 6)],
      [
        makeUtterance({
          id: 1,
          seq: 1,
          status: 'applied',
          text: 'committed',
        }),
      ],
    )
    const harness = createHarness({
      resyncDocument: async () => committed,
    })
    harness.manager.connect()
    const socket = harness.getSocket()
    socket.open()
    socket.json({ type: 'ready', recording: false })
    await flushMicrotasks()

    expect(currentDocument.get()?.versions.map((item) => item.seq)).toEqual([
      5, 6,
    ])
    expect(storeUtterances.get()[0]?.status).toBe('applied')
    expect(storeUtterances.get()[0]?.text).toBe('committed')
    harness.manager.dispose()
  })

  it('resyncs the full document on a valid current-document document_changed event', async () => {
    setCurrentDocument(makeDetail(1, [makeVersion(5, 5)]))
    const resyncRequests: Array<Deferred<DocumentDetailOut>> = []
    let fetchVersionCalls = 0
    const harness = createHarness({
      fetchVersion: async () => {
        fetchVersionCalls += 1
        throw new Error('unexpected fetchVersion')
      },
      resyncDocument: () => {
        const deferred = createDeferred<DocumentDetailOut>()
        resyncRequests.push(deferred)
        return deferred.promise
      },
    })
    const socket = harness.connectReady()
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(1)
    resyncRequests[0]!.resolve(makeDetail(1, [makeVersion(5, 5)]))
    await flushMicrotasks()

    socket.json({
      type: 'document_changed',
      document_id: 1,
      reason: 'manual_edit',
    })
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(2)
    expect(fetchVersionCalls).toBe(0)

    resyncRequests[1]!.resolve(
      makeDetail(1, [makeVersion(5, 5), makeVersion(6, 6)]),
    )
    await flushMicrotasks()
    expect(currentDocument.get()?.versions.map((item) => item.seq)).toEqual([
      5, 6,
    ])
    expect(fetchVersionCalls).toBe(0)
    harness.manager.dispose()
  })

  it('resyncs permission metadata on a sharing_access document_changed event', async () => {
    setCurrentDocument({
      ...makeDetail(1, [makeVersion(5, 5)]),
      access: 'edit' as const,
      owner_username: 'owner',
      share_id: 10,
    })
    const resyncRequests: Array<Deferred<DocumentDetailOut>> = []
    const harness = createHarness({
      resyncDocument: () => {
        const deferred = createDeferred<DocumentDetailOut>()
        resyncRequests.push(deferred)
        return deferred.promise
      },
    })
    const socket = harness.connectReady()
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(1)
    resyncRequests[0]!.resolve({
      ...makeDetail(1, [makeVersion(5, 5)]),
      access: 'edit' as const,
      owner_username: 'owner',
      share_id: 10,
    })
    await flushMicrotasks()
    expect(currentDocument.get()?.access).toBe('edit')

    socket.json({
      type: 'document_changed',
      document_id: 1,
      reason: 'sharing_access',
    })
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(2)

    resyncRequests[1]!.resolve({
      ...makeDetail(1, [makeVersion(5, 5), makeVersion(6, 6)]),
      access: 'view' as const,
      owner_username: 'owner',
      share_id: 10,
    })
    await flushMicrotasks()
    expect(currentDocument.get()?.versions.map((item) => item.seq)).toEqual([
      5, 6,
    ])
    expect(currentDocument.get()?.access).toBe('view')
    harness.manager.dispose()
  })

  it('ignores malformed and wrong-document document_changed events', async () => {
    setCurrentDocument(makeDetail(1, [makeVersion(5, 5)]))
    let resyncCalls = 0
    const harness = createHarness({
      resyncDocument: async () => {
        resyncCalls += 1
      },
    })
    const socket = harness.connectReady()
    await flushMicrotasks()
    expect(resyncCalls).toBe(1)

    expect(() => {
      socket.message('not json')
      socket.message('null')
      socket.message('[]')
      socket.message('123')
      socket.message('"document_changed"')
      socket.message(
        '{"type":"document_changed","document_id":1e999,"reason":"manual_edit"}',
      )
      socket.json({ type: 'document_changed', reason: 'manual_edit' })
      socket.json({
        type: 'document_changed',
        document_id: null,
        reason: 'manual_edit',
      })
      socket.json({
        type: 'document_changed',
        document_id: '1',
        reason: 'manual_edit',
      })
      socket.json({
        type: 'document_changed',
        document_id: 2,
        reason: 'manual_edit',
      })
      socket.json({
        type: 'document_changed',
        document_id: 1.5,
        reason: 'manual_edit',
      })
      socket.json({ type: 'document_changed', document_id: 1 })
      socket.json({
        type: 'document_changed',
        document_id: 1,
        reason: 'unknown_reason',
      })
      socket.json({
        type: 'document_changed',
        document_id: 1,
        reason: 'sharing-access',
      })
      socket.json({
        type: 'document_changed',
        document_id: 1,
        reason: 42,
      })
    }).not.toThrow()
    await flushMicrotasks()
    expect(resyncCalls).toBe(1)
    harness.manager.dispose()
  })

  it('coalesces rapid duplicate document_changed events into bounded resyncs', async () => {
    setCurrentDocument(makeDetail(1, [makeVersion(5, 5)]))
    const resyncRequests: Array<Deferred<DocumentDetailOut>> = []
    const harness = createHarness({
      resyncDocument: () => {
        const deferred = createDeferred<DocumentDetailOut>()
        resyncRequests.push(deferred)
        return deferred.promise
      },
    })
    const socket = harness.connectReady()
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(1)
    resyncRequests[0]!.resolve(makeDetail(1, [makeVersion(5, 5)]))
    await flushMicrotasks()

    for (let index = 0; index < 20; index += 1) {
      socket.json({
        type: 'document_changed',
        document_id: 1,
        reason: 'manual_edit',
      })
    }
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(2)

    resyncRequests[1]!.resolve(makeDetail(1, [makeVersion(5, 5)]))
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(3)

    resyncRequests[2]!.resolve(
      makeDetail(1, [makeVersion(5, 5), makeVersion(6, 6)]),
    )
    await flushMicrotasks()
    expect(currentDocument.get()?.versions.map((item) => item.seq)).toEqual([
      5, 6,
    ])
    expect(harness.clock.pending()).toHaveLength(0)
    harness.manager.dispose()
  })

  it('invalidates an in-flight resync when document_changed arrives and reconciles fresh state', async () => {
    const initialUtterance = makeUtterance({
      id: 1,
      seq: 1,
      status: 'pending',
      text: 'initial',
    })
    setCurrentDocument(
      makeDetail(1, [makeVersion(5, 5)], [initialUtterance]),
    )
    const resyncRequests: Array<Deferred<DocumentDetailOut>> = []
    const harness = createHarness({
      resyncDocument: () => {
        const deferred = createDeferred<DocumentDetailOut>()
        resyncRequests.push(deferred)
        return deferred.promise
      },
    })
    const socket = harness.connectReady()
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(1)

    socket.json({
      type: 'document_changed',
      document_id: 1,
      reason: 'manual_edit',
    })
    resyncRequests[0]!.resolve(
      makeDetail(
        1,
        [makeVersion(5, 5)],
        [
          makeUtterance({
            id: 1,
            seq: 1,
            status: 'applied',
            text: 'stale',
          }),
        ],
      ),
    )
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(2)
    expect(storeUtterances.get()[0]?.text).toBe('initial')
    expect(currentDocument.get()?.versions.map((item) => item.seq)).toEqual([
      5,
    ])

    resyncRequests[1]!.resolve(
      makeDetail(
        1,
        [makeVersion(5, 5), makeVersion(6, 6)],
        [
          makeUtterance({
            id: 1,
            seq: 1,
            status: 'applied',
            text: 'fresh',
          }),
        ],
      ),
    )
    await flushMicrotasks()
    expect(currentDocument.get()?.versions.map((item) => item.seq)).toEqual([
      5, 6,
    ])
    expect(storeUtterances.get()[0]?.text).toBe('fresh')
    expect(harness.clock.pending()).toHaveLength(0)
    harness.manager.dispose()
  })

  it('invalidates an in-flight resync before a manual mutation starts', async () => {
    const pendingUtterance = makeUtterance({
      id: 1,
      seq: 1,
      status: 'pending',
      text: 'pending',
    })
    setCurrentDocument(
      makeDetail(1, [makeVersion(5, 5)], [pendingUtterance]),
    )
    const resyncRequests: Array<Deferred<DocumentDetailOut>> = []
    const harness = createHarness({
      resyncDocument: () => {
        const deferred = createDeferred<DocumentDetailOut>()
        resyncRequests.push(deferred)
        return deferred.promise
      },
    })
    harness.manager.connect()
    const socket = harness.getSocket()
    socket.open()
    socket.json({ type: 'ready', recording: false })
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(1)

    // Mirrors DocumentPane/HistoryBanner invalidating before the mutation request.
    invalidateDocumentResync(1)
    const manualUpdated = makeDetail(
      1,
      [makeVersion(5, 5), makeVersion(6, 6)],
      [
        makeUtterance({
          id: 1,
          seq: 1,
          status: 'applied',
          text: 'manual edit',
        }),
      ],
    )
    setCurrentDocument(manualUpdated)

    resyncRequests[0]!.resolve(
      makeDetail(1, [makeVersion(5, 5)], [pendingUtterance]),
    )
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(2)
    expect(currentDocument.get()?.versions.map((item) => item.seq)).toEqual([
      5, 6,
    ])
    expect(storeUtterances.get()[0]?.status).toBe('applied')

    resyncRequests[1]!.resolve(manualUpdated)
    await flushMicrotasks()
    expect(currentDocument.get()?.versions.map((item) => item.seq)).toEqual([
      5, 6,
    ])
    expect(storeUtterances.get()[0]?.text).toBe('manual edit')
    harness.manager.dispose()
  })

  it('discards a stale resync overlapping the full manual mutation request', async () => {
    const pendingUtterance = makeUtterance({
      id: 1,
      seq: 1,
      status: 'pending',
      text: 'pending',
    })
    setCurrentDocument(
      makeDetail(1, [makeVersion(5, 5)], [pendingUtterance]),
    )
    const resyncRequests: Array<Deferred<DocumentDetailOut>> = []
    const harness = createHarness({
      resyncDocument: () => {
        const deferred = createDeferred<DocumentDetailOut>()
        resyncRequests.push(deferred)
        return deferred.promise
      },
    })
    const manualUpdated = makeDetail(
      1,
      [makeVersion(5, 5), makeVersion(6, 6)],
      [
        makeUtterance({
          id: 1,
          seq: 1,
          status: 'applied',
          text: 'manual edit',
        }),
      ],
    )
    const mutation = createDeferred<DocumentDetailOut>()
    const mutationPromise = withDocumentMutation(1, () => mutation.promise).then(
      (updated) => {
        setCurrentDocument(updated)
        return updated
      },
    )

    harness.manager.connect()
    const socket = harness.getSocket()
    socket.open()
    socket.json({ type: 'ready', recording: false })
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(1)

    mutation.resolve(manualUpdated)
    await mutationPromise
    expect(currentDocument.get()?.versions.map((item) => item.seq)).toEqual([
      5, 6,
    ])

    resyncRequests[0]!.resolve(
      makeDetail(1, [makeVersion(5, 5)], [pendingUtterance]),
    )
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(2)
    expect(currentDocument.get()?.versions.map((item) => item.seq)).toEqual([
      5, 6,
    ])
    expect(storeUtterances.get()[0]?.status).toBe('applied')

    resyncRequests[1]!.resolve(
      makeDetail(
        1,
        [makeVersion(5, 5), makeVersion(6, 6), makeVersion(7, 7)],
        [
          makeUtterance({
            id: 1,
            seq: 1,
            status: 'applied',
            text: 'fresh reconciliation',
          }),
        ],
      ),
    )
    await flushMicrotasks()
    expect(currentDocument.get()?.versions.map((item) => item.seq)).toEqual([
      5, 6, 7,
    ])
    expect(storeUtterances.get()[0]?.text).toBe('fresh reconciliation')
    harness.manager.dispose()
  })

  it('handles mutation invalidation during the resync prologue window', async () => {
    const pendingUtterance = makeUtterance({
      id: 1,
      seq: 1,
      status: 'pending',
      text: 'pending',
    })
    setCurrentDocument(
      makeDetail(1, [makeVersion(5, 5)], [pendingUtterance]),
    )
    const resyncRequests: Array<Deferred<DocumentDetailOut>> = []
    const harness = createHarness({
      resyncDocument: () => {
        const deferred = createDeferred<DocumentDetailOut>()
        resyncRequests.push(deferred)
        return deferred.promise
      },
    })
    harness.manager.connect()
    const socket = harness.getSocket()
    socket.open()
    // Resync is marked in flight synchronously by ready, before its first yield.
    socket.json({ type: 'ready', recording: false })

    const manualUpdated = makeDetail(
      1,
      [makeVersion(5, 5), makeVersion(6, 6)],
      [
        makeUtterance({
          id: 1,
          seq: 1,
          status: 'applied',
          text: 'prologue edit',
        }),
      ],
    )
    const mutation = createDeferred<DocumentDetailOut>()
    const mutationPromise = withDocumentMutation(1, () => mutation.promise).then(
      (updated) => {
        setCurrentDocument(updated)
        return updated
      },
    )
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(1)

    mutation.resolve(manualUpdated)
    await mutationPromise
    expect(currentDocument.get()?.versions.map((item) => item.seq)).toEqual([
      5, 6,
    ])

    resyncRequests[0]!.resolve(
      makeDetail(1, [makeVersion(5, 5)], [pendingUtterance]),
    )
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(2)
    expect(currentDocument.get()?.versions.map((item) => item.seq)).toEqual([
      5, 6,
    ])
    expect(storeUtterances.get()[0]?.text).toBe('prologue edit')

    resyncRequests[1]!.resolve(
      makeDetail(
        1,
        [makeVersion(5, 5), makeVersion(6, 6), makeVersion(7, 7)],
        [
          makeUtterance({
            id: 1,
            seq: 1,
            status: 'applied',
            text: 'prologue edit',
          }),
        ],
      ),
    )
    await flushMicrotasks()
    expect(currentDocument.get()?.versions.map((item) => item.seq)).toEqual([
      5, 6, 7,
    ])
    harness.manager.dispose()
  })

  it('keeps reconciling after a failed manual mutation', async () => {
    const pendingUtterance = makeUtterance({
      id: 1,
      seq: 1,
      status: 'pending',
      text: 'pending',
    })
    setCurrentDocument(
      makeDetail(1, [makeVersion(5, 5)], [pendingUtterance]),
    )
    const resyncRequests: Array<Deferred<DocumentDetailOut>> = []
    const harness = createHarness({
      resyncDocument: () => {
        const deferred = createDeferred<DocumentDetailOut>()
        resyncRequests.push(deferred)
        return deferred.promise
      },
    })
    harness.connectReady()
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(1)

    await expect(
      withDocumentMutation(1, async () => {
        throw new Error('save failed')
      }),
    ).rejects.toThrow('save failed')

    resyncRequests[0]!.resolve(
      makeDetail(1, [makeVersion(5, 5)], [pendingUtterance]),
    )
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(2)
    expect(harness.manager.getSnapshot().connection).toBe('connected')

    const reconciled = makeDetail(
      1,
      [makeVersion(5, 5), makeVersion(6, 6)],
      [
        makeUtterance({
          id: 1,
          seq: 1,
          status: 'applied',
          text: 'reconciled',
        }),
      ],
    )
    resyncRequests[1]!.resolve(reconciled)
    await flushMicrotasks()
    expect(currentDocument.get()?.versions.map((item) => item.seq)).toEqual([
      5, 6,
    ])
    expect(storeUtterances.get()[0]?.status).toBe('applied')

    const laterMutation = makeDetail(
      1,
      [makeVersion(5, 5), makeVersion(6, 6), makeVersion(7, 7)],
      [
        makeUtterance({
          id: 1,
          seq: 1,
          status: 'applied',
          text: 'later edit',
        }),
      ],
    )
    const result = await withDocumentMutation(1, async () => laterMutation)
    setCurrentDocument(result)
    expect(currentDocument.get()?.versions.map((item) => item.seq)).toEqual([
      5, 6, 7,
    ])
    expect(resyncRequests).toHaveLength(2)
    expect(harness.clock.pending()).toHaveLength(0)
    harness.manager.dispose()
  })

  it('caps immediate dirty resyncs and backs off under continuous overlap', async () => {
    setCurrentDocument(makeDetail(1, [makeVersion(5, 5)]))
    const resyncRequests: Array<Deferred<DocumentDetailOut>> = []
    const harness = createHarness({
      resyncDocument: () => {
        const deferred = createDeferred<DocumentDetailOut>()
        resyncRequests.push(deferred)
        return deferred.promise
      },
    })
    harness.manager.connect()
    const socket = harness.getSocket()
    socket.open()
    socket.json({ type: 'ready', recording: false })
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(1)

    for (let index = 0; index < 4; index += 1) {
      invalidateDocumentResync(1)
      resyncRequests[index]!.resolve(
        makeDetail(1, [makeVersion(5, 5)]),
      )
      await flushMicrotasks()
    }
    expect(resyncRequests).toHaveLength(4)
    expect(harness.clock.nextDelay()).toBe(500)

    harness.clock.runNext()
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(5)
    resyncRequests[4]!.resolve(makeDetail(1, [makeVersion(5, 5)]))
    await flushMicrotasks()
    expect(harness.clock.pending()).toHaveLength(0)
    harness.manager.dispose()
  })

  it('re-resyncs when live events overlap a resync that applies stale detail', async () => {
    const pendingUtterance = makeUtterance({
      id: 1,
      seq: 1,
      status: 'pending',
      text: 'pending',
    })
    setCurrentDocument(
      makeDetail(1, [makeVersion(5, 5)], [pendingUtterance]),
    )
    const resyncRequests: Array<Deferred<DocumentDetailOut>> = []
    const resyncDocument = (): Promise<void> => {
      const deferred = createDeferred<DocumentDetailOut>()
      resyncRequests.push(deferred)
      return deferred.promise.then((detail) => {
        setCurrentDocument(detail)
      })
    }
    const version6 = makeVersion(6, 6)
    const harness = createHarness({
      fetchVersion: async () => version6,
      resyncDocument,
    })
    const firstSocket = harness.connectReady()
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(1)
    resyncRequests[0]!.resolve(
      makeDetail(1, [makeVersion(5, 5)], [pendingUtterance]),
    )
    await flushMicrotasks()
    resyncRequests.length = 0

    firstSocket.serverClose()
    harness.clock.runNext()
    const secondSocket = harness.getSocket()
    secondSocket.open()
    secondSocket.json({ type: 'ready', recording: false })
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(1)

    secondSocket.json({
      type: 'version',
      id: 6,
      seq: 6,
      utterance_id: null,
    })
    secondSocket.json({
      type: 'utterance',
      ...makeUtterance({
        id: 1,
        seq: 1,
        status: 'applied',
        text: 'applied',
      }),
    })
    await flushMicrotasks()
    expect(currentDocument.get()?.versions.map((item) => item.seq)).toEqual([
      5, 6,
    ])
    expect(storeUtterances.get().map((item) => item.status)).toEqual([
      'applied',
    ])

    resyncRequests[0]!.resolve(
      makeDetail(1, [makeVersion(5, 5)], [pendingUtterance]),
    )
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(2)

    resyncRequests[1]!.resolve(
      makeDetail(
        1,
        [makeVersion(5, 5), version6, makeVersion(7, 7)],
        [
          makeUtterance({
            id: 1,
            seq: 1,
            status: 'applied',
            text: 'applied',
          }),
        ],
      ),
    )
    await flushMicrotasks()
    expect(currentDocument.get()?.versions.map((item) => item.seq)).toEqual([
      5, 6, 7,
    ])
    expect(storeUtterances.get()[0]?.status).toBe('applied')
    harness.manager.dispose()
  })

  it('discards a stale resync detail snapshot with overlapping live events', async () => {
    const pendingUtterance = makeUtterance({
      id: 1,
      seq: 1,
      status: 'pending',
      text: 'pending',
    })
    setCurrentDocument(
      makeDetail(1, [makeVersion(5, 5)], [pendingUtterance]),
    )
    const resyncRequests: Array<Deferred<DocumentDetailOut>> = []
    const version6 = makeVersion(6, 6)
    const harness = createHarness({
      fetchVersion: async () => version6,
      resyncDocument: () => {
        const deferred = createDeferred<DocumentDetailOut>()
        resyncRequests.push(deferred)
        return deferred.promise
      },
    })
    const firstSocket = harness.connectReady()
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(1)
    resyncRequests[0]!.resolve(
      makeDetail(1, [makeVersion(5, 5)], [pendingUtterance]),
    )
    await flushMicrotasks()
    resyncRequests.length = 0

    firstSocket.serverClose()
    harness.clock.runNext()
    const secondSocket = harness.getSocket()
    secondSocket.open()
    secondSocket.json({ type: 'ready', recording: false })
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(1)

    secondSocket.json({
      type: 'version',
      id: 6,
      seq: 6,
      utterance_id: null,
    })
    secondSocket.json({
      type: 'utterance',
      ...makeUtterance({
        id: 1,
        seq: 1,
        status: 'applied',
        text: 'live',
      }),
    })
    await flushMicrotasks()

    resyncRequests[0]!.resolve(
      makeDetail(1, [makeVersion(5, 5)], [pendingUtterance]),
    )
    await flushMicrotasks()
    expect(resyncRequests).toHaveLength(2)
    expect(currentDocument.get()?.versions.map((item) => item.seq)).toEqual([
      5, 6,
    ])
    expect(storeUtterances.get()[0]?.status).toBe('applied')

    resyncRequests[1]!.resolve(
      makeDetail(
        1,
        [makeVersion(5, 5), version6, makeVersion(7, 7)],
        [
          makeUtterance({
            id: 1,
            seq: 1,
            status: 'applied',
            text: 'fresh',
          }),
        ],
      ),
    )
    await flushMicrotasks()
    expect(currentDocument.get()?.versions.map((item) => item.seq)).toEqual([
      5, 6, 7,
    ])
    expect(storeUtterances.get()[0]?.text).toBe('fresh')
    harness.manager.dispose()
  })

  it('initializes document recording from ready.recording without authorizing PCM', async () => {
    const harness = createHarness()
    harness.manager.connect()
    const socket = harness.getSocket()
    socket.open()
    socket.json({ type: 'ready', recording: true })

    let snapshot = harness.manager.getSnapshot()
    expect(snapshot.recording).toBe(true)
    expect(snapshot.documentRecording).toBe(true)
    expect(snapshot.ownedRecording).toBe(false)
    expect(snapshot.paused).toBe(false)

    await harness.manager.start()
    expect(socket.sentJson().some((message) => message.type === 'start')).toBe(
      true,
    )
    harness.capture.emitBytes(3200)
    expect(socket.sentBinary()).toHaveLength(0)
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.ownedRecording).toBe(false)
    expect(snapshot.lostBytes).toBe(3200)

    socket.json({ type: 'state', recording: true, paused: false })
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.ownedRecording).toBe(true)
    expect(snapshot.recording).toBe(true)
    harness.capture.emitBytes(3200)
    expect(socket.sentBinary()).toHaveLength(1)
    harness.manager.dispose()
  })

  it('treats document_state as document truth without granting PCM or ownership', async () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    await flushMicrotasks()
    await harness.manager.start()

    socket.json({
      type: 'document_state',
      recording: true,
      paused: false,
    })
    let snapshot = harness.manager.getSnapshot()
    expect(snapshot.documentRecording).toBe(true)
    expect(snapshot.documentPaused).toBe(false)
    expect(snapshot.recording).toBe(true)
    expect(snapshot.ownedRecording).toBe(false)

    harness.capture.emitBytes(3200)
    expect(socket.sentBinary()).toHaveLength(0)
    expect(harness.manager.getSnapshot().lostBytes).toBe(3200)

    socket.json({
      type: 'document_state',
      recording: true,
      paused: true,
    })
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.documentRecording).toBe(true)
    expect(snapshot.documentPaused).toBe(true)
    expect(snapshot.paused).toBe(true)
    expect(snapshot.ownedRecording).toBe(false)

    // Duplicate document_state is harmless.
    socket.json({
      type: 'document_state',
      recording: true,
      paused: true,
    })
    harness.capture.emitBytes(3200)
    expect(socket.sentBinary()).toHaveLength(0)
    expect(harness.manager.getSnapshot().lostBytes).toBe(6400)

    // Only the owner-only state confirmation grants PCM authorization, and it
    // must not rewrite aggregate document state.
    socket.json({ type: 'state', recording: true, paused: false })
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.ownedRecording).toBe(true)
    expect(snapshot.ownedPaused).toBe(false)
    expect(snapshot.documentRecording).toBe(true)
    expect(snapshot.documentPaused).toBe(true)
    harness.capture.emitBytes(3200)
    expect(socket.sentBinary()).toHaveLength(1)

    socket.json({
      type: 'document_state',
      recording: true,
      paused: false,
      active_sessions: 1,
      paused_sessions: 0,
    })
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.documentPaused).toBe(false)
    expect(snapshot.paused).toBe(false)
    expect(snapshot.ownedRecording).toBe(true)
    harness.manager.dispose()
  })

  it('shows foreign pause state without enabling owned pause/stop controls', async () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    await flushMicrotasks()
    socket.json({
      type: 'document_state',
      recording: true,
      paused: true,
    })
    const snapshot = harness.manager.getSnapshot()
    expect(snapshot.documentRecording).toBe(true)
    expect(snapshot.documentPaused).toBe(true)
    expect(snapshot.ownedRecording).toBe(false)
    expect(snapshot.desiredRecording).toBe(false)
    expect(snapshot.desiredPaused).toBe(false)
    expect(recordingStateLabel(snapshot)).toBe('Пауза (другое окно)')

    const noop = (): void => undefined
    const foreignMarkup = renderToStaticMarkup(
      createElement(RecordControls, {
        snapshot,
        onStart: noop,
        onPause: noop,
        onResume: noop,
        onStop: noop,
      }),
    )
    expect(foreignMarkup).toContain('Пауза (другое окно)')
    expect(foreignMarkup).not.toContain(
      'aria-label="Приостановить запись"',
    )
    expect(foreignMarkup).not.toContain(
      'aria-label="Продолжить запись"',
    )
    expect(foreignMarkup).not.toContain(
      'aria-label="Остановить запись и освободить микрофон"',
    )

    const ownedPaused = {
      ...snapshot,
      ownedRecording: true,
      documentRecording: true,
      documentPaused: true,
      recording: true,
      paused: true,
      desiredRecording: true,
      desiredPaused: true,
    }
    expect(recordingStateLabel(ownedPaused)).toBe('Пауза')
    const ownedMarkup = renderToStaticMarkup(
      createElement(RecordControls, {
        snapshot: ownedPaused,
        onStart: noop,
        onPause: noop,
        onResume: noop,
        onStop: noop,
      }),
    )
    expect(ownedMarkup).not.toContain('Пауза (другое окно)')
    expect(ownedMarkup).toContain('aria-label="Продолжить запись"')
    expect(ownedMarkup).toContain(
      'aria-label="Остановить запись и освободить микрофон"',
    )
    harness.manager.dispose()
  })

  it('retries failed resyncs with backoff and clears retry timers', async () => {
    let resyncCalls = 0
    let failuresLeft = 6
    const harness = createHarness({
      resyncDocument: async () => {
        resyncCalls += 1
        if (failuresLeft > 0) {
          failuresLeft -= 1
          throw new Error('network')
        }
        return makeDetail(1, [makeVersion(1, 1)])
      },
    })
    const firstSocket = harness.connectReady()
    await flushMicrotasks()

    expect(resyncCalls).toBe(1)
    expect(harness.manager.getSnapshot().error).toContain(
      'Не удалось обновить документ',
    )

    const delays: number[] = []
    for (let index = 0; index < 6; index += 1) {
      delays.push(harness.clock.nextDelay())
      harness.clock.runNext()
      await flushMicrotasks()
    }
    expect(delays).toEqual([500, 1000, 2000, 4000, 5000, 5000])
    expect(resyncCalls).toBe(7)
    expect(harness.manager.getSnapshot().error).toBeNull()
    expect(harness.clock.pending()).toHaveLength(0)

    failuresLeft = 1
    firstSocket.serverClose()
    harness.clock.runNext()
    const reconnected = harness.getSocket()
    reconnected.open()
    reconnected.json({ type: 'ready', recording: false })
    await flushMicrotasks()
    expect(resyncCalls).toBe(8)
    expect(harness.clock.nextDelay()).toBe(500)
    expect(harness.clock.pending()).toHaveLength(1)

    harness.manager.dispose()
    expect(harness.clock.pending()).toHaveLength(0)
  })

  it('treats permanent close codes as terminal but reconnects normal closes', () => {
    const cases: Array<[number, RegExp]> = [
      [4401, /Сессия истекла/],
      [4403, /Доступ/],
      [4404, /Документ недоступен/],
      [4410, /Документ/],
    ]
    for (const [code, pattern] of cases) {
      const harness = createHarness()
      harness.manager.connect()
      const socket = harness.getSocket()
      socket.open()
      socket.json({ type: 'ready', recording: false })
      socket.serverClose(code)
      const snapshot = harness.manager.getSnapshot()
      expect(snapshot.connection).toBe('error')
      expect(snapshot.error).toMatch(pattern)
      expect(harness.clock.pending()).toHaveLength(0)
      harness.manager.dispose()
    }

    const normal = createHarness()
    normal.manager.connect()
    const socket = normal.getSocket()
    socket.open()
    socket.serverClose(1006)
    expect(normal.manager.getSnapshot().connection).toBe('reconnecting')
    expect(normal.clock.nextDelay()).toBe(500)
    normal.manager.dispose()
  })

  it('treats edit_access_required as terminal and resyncs document access', async () => {
    let resyncCalls = 0
    const harness = createHarness({
      resyncDocument: async () => {
        resyncCalls += 1
      },
    })
    const socket = harness.connectReady()
    await flushMicrotasks()
    // The initial ready already triggered one resync.
    expect(resyncCalls).toBe(1)

    await harness.manager.start()
    socket.json({
      type: 'state',
      recording: true,
      paused: false,
      session_id: 7,
    })
    expect(harness.manager.getSnapshot().ownedRecording).toBe(true)

    socket.json({ type: 'error', code: 'edit_access_required', session_id: 7 })
    const snapshot = harness.manager.getSnapshot()
    expect(snapshot.error).toContain('доступ на редактирование')
    expect(snapshot.errorCode).toBe('edit_access_required')
    expect(snapshot.desiredRecording).toBe(false)
    expect(snapshot.desiredPaused).toBe(false)
    expect(snapshot.ownedRecording).toBe(false)
    expect(snapshot.connection).toBe('connected')
    expect(harness.capture.stopCalls()).toBe(1)
    expect(snapshot.lostBytes).toBe(0)

    // Capture is stopped: no further audio is sent or counted.
    const binaryBefore = socket.sentBinary().length
    harness.capture.emitBytes(3200)
    expect(socket.sentBinary().length).toBe(binaryBefore)

    // No retry spam: no reconnect or resync-retry timers scheduled.
    expect(harness.clock.pending()).toHaveLength(0)

    await flushMicrotasks()
    // ready-triggered resync + edit_access_required resync.
    expect(resyncCalls).toBe(2)

    harness.manager.dispose()
  })

  it('uses exponential reconnect backoff from 0.5s to a 5s cap', () => {
    const harness = createHarness()
    harness.manager.connect()
    const delays: number[] = []
    for (let index = 0; index < 6; index += 1) {
      const socket = harness.getSocket()
      socket.serverClose()
      delays.push(harness.clock.nextDelay())
      if (index < 5) {
        harness.clock.runNext()
      }
    }
    expect(delays).toEqual([500, 1000, 2000, 4000, 5000, 5000])
    harness.manager.dispose()
  })

  it('re-sends start before resyncing after reconnect while recording unpaused', async () => {
    let resyncSawStart = false
    const harness = createHarness({
      resyncDocument: async () => {
        resyncSawStart = harness
          .getSocket()
          .sentJson()
          .some((message) => message.type === 'start')
      },
    })
    const firstSocket = harness.connectReady()
    await harness.manager.start()
    firstSocket.json({ type: 'state', recording: true, paused: false })
    expect(firstSocket.sentJson().some((m) => m.type === 'start')).toBe(true)

    firstSocket.serverClose()
    expect(harness.manager.getSnapshot().connection).toBe('reconnecting')
    harness.clock.runNext()
    const secondSocket = harness.getSocket()
    secondSocket.open()
    secondSocket.json({ type: 'ready', recording: false })
    await flushMicrotasks()

    const firstJson = secondSocket.sentJson()[0]
    expect(firstJson).toEqual({
      type: 'start',
      encoding: 'pcm_s16le',
      sample_rate: 16000,
    })
    expect(resyncSawStart).toBe(true)
    expect(secondSocket.sentJson().some((m) => m.type === 'resume')).toBe(false)
    harness.manager.dispose()
  })

  it('drops audio captured while disconnected and never replays it after reconnect', async () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    await harness.manager.start()
    socket.json({ type: 'state', recording: true, paused: false })

    harness.capture.emitBytes(6400)
    expect(socket.sentBinary().map((frame) => frame.byteLength)).toEqual([
      3200, 3200,
    ])
    // Partial pending frame is dropped on disconnect and counted as lost.
    harness.capture.emitBytes(1600)
    socket.serverClose()
    harness.capture.emitBytes(6400)

    const afterClose = harness.manager.getSnapshot()
    expect(afterClose.lostBytes).toBe(8000)
    expect(afterClose.lostSeconds).toBeCloseTo(0.25)

    harness.clock.runNext()
    const reconnected = harness.getSocket()
    reconnected.open()
    reconnected.json({ type: 'ready', recording: false })
    await flushMicrotasks()
    expect(reconnected.sentBinary()).toHaveLength(0)

    reconnected.json({ type: 'state', recording: true, paused: false })
    const freshChunk = new Uint8Array(3200)
    freshChunk.fill(7)
    harness.capture.emit(freshChunk)
    const sent = reconnected.sentBinary()
    expect(sent).toHaveLength(1)
    expect(sent[0]?.byteLength).toBe(3200)
    expect(sent[0]?.[0]).toBe(7)
    // The reconnect only sends new audio, never the dropped pre-reconnect bytes.
    expect(reconnected.sentBinary().every((frame) => frame.byteLength === 3200)).toBe(
      true,
    )
    harness.manager.dispose()
  })

  it('accumulates lost seconds from dropped bytes but not while paused', async () => {
    const harness = createHarness()
    harness.manager.connect()
    await harness.manager.start()

    harness.capture.emitBytes(3200)
    harness.capture.emitBytes(3200)
    let snapshot = harness.manager.getSnapshot()
    expect(snapshot.lostBytes).toBe(6400)
    expect(snapshot.lostSeconds).toBeCloseTo(0.2)

    const socket = harness.getSocket()
    socket.open()
    socket.json({ type: 'ready', recording: false })
    socket.json({ type: 'state', recording: true, paused: false })
    harness.capture.emitBytes(3200)
    expect(socket.sentBinary()).toHaveLength(1)
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.lostBytes).toBe(6400)

    harness.manager.pause()
    harness.capture.emitBytes(12800)
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.lostBytes).toBe(6400)
    expect(snapshot.lostSeconds).toBeCloseTo(0.2)
    expect(socket.sentBinary()).toHaveLength(1)
    harness.manager.dispose()
  })

  it('pausing while connecting produces no start or replay burst', async () => {
    const harness = createHarness()
    harness.manager.connect()
    await harness.manager.start()
    harness.manager.pause()
    harness.capture.emitBytes(6400)

    const socket = harness.getSocket()
    socket.open()
    socket.json({ type: 'ready', recording: false })
    expect(socket.sentJson().some((m) => m.type === 'start')).toBe(false)
    expect(socket.sentBinary()).toHaveLength(0)
    expect(harness.manager.getSnapshot().lostBytes).toBe(0)

    harness.manager.resume()
    expect(socket.sentJson().map((m) => m.type)).toContain('start')
    expect(socket.sentJson().some((m) => m.type === 'resume')).toBe(false)

    // Audio before server state confirmation is still dropped, not buffered.
    harness.capture.emitBytes(6400)
    expect(socket.sentBinary()).toHaveLength(0)

    socket.json({ type: 'state', recording: true, paused: false })
    harness.capture.emitBytes(3200)
    expect(socket.sentBinary()).toHaveLength(1)
    harness.manager.dispose()
  })

  it('pause after start was sent but before confirmation sends pause without audio burst', async () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    await harness.manager.start()
    expect(socket.sentJson().map((m) => m.type)).toContain('start')

    harness.manager.pause()
    harness.capture.emitBytes(6400)
    expect(socket.sentBinary()).toHaveLength(0)

    socket.json({ type: 'state', recording: true, paused: false })
    expect(socket.sentJson().map((m) => m.type)).toContain('pause')
    expect(socket.sentBinary()).toHaveLength(0)
    expect(harness.manager.getSnapshot().lostBytes).toBe(0)
    harness.manager.dispose()
  })

  it('stop sends stop when open and releases capture resources', async () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    await harness.manager.start()
    socket.json({ type: 'state', recording: true, paused: false })

    harness.manager.stop()
    expect(socket.sentJson().filter((m) => m.type === 'stop')).toHaveLength(1)
    expect(harness.capture.stopCalls()).toBe(1)
    const snapshot = harness.manager.getSnapshot()
    expect(snapshot.desiredRecording).toBe(false)
    expect(snapshot.starting).toBe(false)
    expect(snapshot.recording).toBe(false)
    expect(harness.manager.getSnapshot().connection).toBe('connected')

    harness.manager.stop()
    expect(harness.capture.stopCalls()).toBe(1)
    expect(socket.sentJson().filter((m) => m.type === 'stop')).toHaveLength(1)
    harness.manager.dispose()
  })

  it('ignores malformed and non-json frames without crashing', () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    expect(() => {
      socket.message('not json')
      socket.message('null')
      socket.message('[]')
      socket.message('"string"')
      socket.message(123)
      socket.json({ type: 123 })
      socket.json({ type: '' })
      socket.json({ type: 'state', recording: 'yes', paused: false })
      socket.json({ type: 'vad', speech: 'yes' })
      socket.json({ type: 'utterance', id: 'wrong' })
      socket.json({ type: 'version', id: 'wrong', seq: 1 })
    }).not.toThrow()

    socket.json({ type: 'vad', speech: true })
    expect(harness.manager.getSnapshot().speech).toBe(true)
    socket.json({ type: 'error', code: 'busy', detail: 'document_already_recording' })
    expect(harness.manager.getSnapshot().error).toContain('уже записывается')
    expect(harness.manager.getSnapshot().error).not.toContain(
      'document_already_recording',
    )
    harness.manager.dispose()
  })

  it('derives legacy aggregate counts and accepts legacy owner state without a session id', async () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    let snapshot = harness.manager.getSnapshot()
    expect(snapshot.activeSessions).toBe(0)
    expect(snapshot.pausedSessions).toBe(0)

    socket.json({ type: 'document_state', recording: true, paused: false })
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.documentRecording).toBe(true)
    expect(snapshot.documentPaused).toBe(false)
    expect(snapshot.activeSessions).toBe(1)
    expect(snapshot.pausedSessions).toBe(0)

    socket.json({ type: 'document_state', recording: true, paused: true })
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.documentPaused).toBe(true)
    expect(snapshot.activeSessions).toBe(1)
    expect(snapshot.pausedSessions).toBe(1)

    await harness.manager.start()
    socket.json({ type: 'state', recording: true, paused: false })
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.ownedRecording).toBe(true)
    expect(snapshot.sessionId).toBeNull()
    harness.manager.pause()
    expect(socket.sentJson().at(-1)).toEqual({ type: 'pause' })
    harness.manager.dispose()
  })

  it('applies additive counts and distinguishes mixed pause from global pause', async () => {
    const harness = createHarness()
    harness.manager.connect()
    const socket = harness.getSocket()
    socket.open()
    socket.json({
      type: 'ready',
      recording: true,
      paused: false,
      active_sessions: 2,
      paused_sessions: 0,
    })
    let snapshot = harness.manager.getSnapshot()
    expect(snapshot.recording).toBe(true)
    expect(snapshot.documentPaused).toBe(false)
    expect(snapshot.activeSessions).toBe(2)
    expect(snapshot.pausedSessions).toBe(0)

    socket.json({
      type: 'document_state',
      recording: true,
      paused: false,
      active_sessions: 2,
      paused_sessions: 1,
    })
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.recording).toBe(true)
    expect(snapshot.documentPaused).toBe(false)
    expect(snapshot.paused).toBe(false)
    expect(snapshot.activeSessions).toBe(2)
    expect(snapshot.pausedSessions).toBe(1)
    expect(recordingStateLabel(snapshot)).toBe('Идёт запись (другое окно)')
    expect(recordingStateLabel(snapshot)).not.toContain('Пауза')

    // Duplicate aggregate events are harmless.
    socket.json({
      type: 'document_state',
      recording: true,
      paused: false,
      active_sessions: 2,
      paused_sessions: 1,
    })
    expect(harness.manager.getSnapshot().activeSessions).toBe(2)
    expect(harness.manager.getSnapshot().pausedSessions).toBe(1)

    socket.json({
      type: 'document_state',
      recording: true,
      paused: true,
      active_sessions: 2,
      paused_sessions: 2,
    })
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.documentPaused).toBe(true)
    expect(snapshot.paused).toBe(true)
    expect(snapshot.pausedSessions).toBe(2)
    expect(recordingStateLabel(snapshot)).toBe('Пауза (другое окно)')
    harness.manager.dispose()
  })

  it('keeps owner state separate from aggregate state across owner stop', async () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    await harness.manager.start()
    socket.json({
      type: 'state',
      recording: true,
      paused: false,
      session_id: 11,
    })
    socket.json({
      type: 'document_state',
      recording: true,
      paused: false,
      active_sessions: 2,
      paused_sessions: 0,
    })
    let snapshot = harness.manager.getSnapshot()
    expect(snapshot.ownedRecording).toBe(true)
    expect(snapshot.sessionId).toBe(11)
    expect(snapshot.recording).toBe(true)
    expect(snapshot.activeSessions).toBe(2)

    harness.manager.stop()
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.ownedRecording).toBe(false)
    expect(snapshot.sessionId).toBeNull()
    expect(snapshot.desiredRecording).toBe(false)
    // Local stop must not clear aggregate document recording while another
    // browser may still be recording.
    expect(snapshot.recording).toBe(true)
    expect(snapshot.documentRecording).toBe(true)
    expect(snapshot.activeSessions).toBe(2)

    socket.json({
      type: 'state',
      recording: false,
      paused: false,
      session_id: 11,
    })
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.ownedRecording).toBe(false)
    expect(snapshot.recording).toBe(true)
    expect(snapshot.activeSessions).toBe(2)

    socket.json({
      type: 'document_state',
      recording: true,
      paused: false,
      active_sessions: 1,
      paused_sessions: 0,
    })
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.recording).toBe(true)
    expect(snapshot.activeSessions).toBe(1)
    harness.manager.dispose()
  })

  it('rejects malformed optional aggregate counts and session fields without corrupting state', async () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    await harness.manager.start()
    socket.json({
      type: 'state',
      recording: true,
      paused: false,
      session_id: 7,
    })
    socket.json({
      type: 'document_state',
      recording: true,
      paused: false,
      active_sessions: 2,
      paused_sessions: 1,
    })

    const badValues: unknown[] = [
      -1,
      1.5,
      '2',
      true,
      {},
      null,
      Number.NaN,
      Number.POSITIVE_INFINITY,
    ]
    expect(() => {
      for (const bad of badValues) {
        socket.json({
          type: 'document_state',
          recording: true,
          paused: true,
          active_sessions: bad,
          paused_sessions: 0,
        })
        socket.json({
          type: 'document_state',
          recording: true,
          paused: true,
          active_sessions: 2,
          paused_sessions: bad,
        })
        socket.json({
          type: 'document_state',
          recording: true,
          paused: false,
          active_sessions: 2,
          paused_sessions: 1,
          session_id: bad,
        })
        socket.json({
          type: 'state',
          recording: true,
          paused: true,
          session_id: bad,
        })
        socket.json({
          type: 'state',
          recording: false,
          paused: false,
          session_id: bad,
        })
        socket.json({ type: 'vad', speech: true, session_id: bad })
      }
      socket.json({
        type: 'document_state',
        recording: true,
        paused: false,
        active_sessions: 1,
        paused_sessions: 2,
      })
    }).not.toThrow()

    let snapshot = harness.manager.getSnapshot()
    expect(snapshot.documentRecording).toBe(true)
    expect(snapshot.documentPaused).toBe(false)
    expect(snapshot.activeSessions).toBe(2)
    expect(snapshot.pausedSessions).toBe(1)
    expect(snapshot.ownedRecording).toBe(true)
    expect(snapshot.ownedPaused).toBe(false)
    expect(snapshot.sessionId).toBe(7)
    expect(snapshot.speech).toBe(false)

    socket.json({
      type: 'document_state',
      recording: true,
      paused: false,
      active_sessions: 0,
      paused_sessions: 0,
    })
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.recording).toBe(false)
    expect(snapshot.activeSessions).toBe(0)
    expect(snapshot.pausedSessions).toBe(0)
    harness.manager.dispose()
  })

  it('rejects malformed ready counts and accepts a later valid ready', async () => {
    const harness = createHarness()
    harness.manager.connect()
    const socket = harness.getSocket()
    socket.open()
    socket.json({
      type: 'ready',
      recording: true,
      active_sessions: '2',
      paused_sessions: 0,
    })
    expect(harness.manager.getSnapshot().ready).toBe(false)
    expect(harness.manager.getSnapshot().recording).toBe(false)

    socket.json({
      type: 'ready',
      recording: true,
      active_sessions: 1,
      paused_sessions: 0,
    })
    expect(harness.manager.getSnapshot().ready).toBe(true)
    expect(harness.manager.getSnapshot().activeSessions).toBe(1)
    harness.manager.dispose()
  })

  it('includes the known session id in pause, resume, and stop control frames', async () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    await harness.manager.start()
    socket.json({
      type: 'state',
      recording: true,
      paused: false,
      session_id: 42,
    })
    expect(harness.manager.getSnapshot().sessionId).toBe(42)

    harness.manager.pause()
    expect(socket.sentJson().at(-1)).toEqual({
      type: 'pause',
      session_id: 42,
    })
    socket.json({
      type: 'state',
      recording: true,
      paused: true,
      session_id: 42,
    })
    expect(harness.manager.getSnapshot().ownedPaused).toBe(true)

    harness.manager.resume()
    expect(socket.sentJson().at(-1)).toEqual({
      type: 'resume',
      session_id: 42,
    })
    socket.json({
      type: 'state',
      recording: true,
      paused: false,
      session_id: 42,
    })

    harness.manager.stop()
    expect(socket.sentJson().at(-1)).toEqual({
      type: 'stop',
      session_id: 42,
    })
    expect(harness.manager.getSnapshot().sessionId).toBeNull()
    harness.manager.stop()
    expect(socket.sentJson().filter((m) => m.type === 'stop')).toHaveLength(1)
    harness.manager.dispose()
  })

  it('discards stale session id on reconnect, terminal close, and own-session errors', async () => {
    const reconnect = createHarness()
    const firstSocket = reconnect.connectReady()
    await reconnect.manager.start()
    firstSocket.json({
      type: 'state',
      recording: true,
      paused: false,
      session_id: 7,
    })
    expect(reconnect.manager.getSnapshot().sessionId).toBe(7)
    firstSocket.serverClose()
    expect(reconnect.manager.getSnapshot().sessionId).toBeNull()
    expect(reconnect.manager.getSnapshot().documentRecording).toBe(false)
    expect(reconnect.manager.getSnapshot().activeSessions).toBe(0)
    reconnect.clock.runNext()
    const secondSocket = reconnect.getSocket()
    secondSocket.open()
    secondSocket.json({ type: 'ready', recording: false })
    expect(reconnect.manager.getSnapshot().sessionId).toBeNull()
    secondSocket.json({
      type: 'state',
      recording: true,
      paused: false,
      session_id: 9,
    })
    reconnect.manager.pause()
    expect(secondSocket.sentJson().at(-1)).toEqual({
      type: 'pause',
      session_id: 9,
    })
    reconnect.manager.dispose()

    const terminal = createHarness()
    const terminalSocket = terminal.connectReady()
    await terminal.manager.start()
    terminalSocket.json({
      type: 'state',
      recording: true,
      paused: false,
      session_id: 5,
    })
    terminalSocket.serverClose(4401)
    expect(terminal.manager.getSnapshot().sessionId).toBeNull()
    expect(terminal.manager.getSnapshot().ownedRecording).toBe(false)
    terminal.manager.dispose()

    const notRecording = createHarness()
    const notRecordingSocket = notRecording.connectReady()
    await notRecording.manager.start()
    notRecordingSocket.json({
      type: 'state',
      recording: true,
      paused: false,
      session_id: 3,
    })
    notRecordingSocket.json({ type: 'error', code: 'not_recording' })
    expect(notRecording.manager.getSnapshot().sessionId).toBeNull()
    expect(notRecording.manager.getSnapshot().ownedRecording).toBe(false)
    notRecording.manager.dispose()

    const invalid = createHarness()
    const invalidSocket = invalid.connectReady()
    await invalid.manager.start()
    invalidSocket.json({
      type: 'state',
      recording: true,
      paused: false,
      session_id: 4,
    })
    invalidSocket.json({ type: 'error', code: 'invalid_session' })
    const invalidSnapshot = invalid.manager.getSnapshot()
    expect(invalidSnapshot.sessionId).toBeNull()
    expect(invalidSnapshot.ownedRecording).toBe(false)
    expect(invalidSnapshot.desiredRecording).toBe(false)
    expect(invalidSnapshot.error).toContain('недействительна')
    invalid.manager.dispose()
  })

  it('blocks a repeated same-connection start while the owned session is active', async () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    await harness.manager.start()
    socket.json({
      type: 'state',
      recording: true,
      paused: false,
      session_id: 12,
    })

    await harness.manager.start()
    expect(harness.manager.startExternal(3200)).toBe(false)
    expect(socket.sentJson().filter((m) => m.type === 'start')).toHaveLength(1)
    expect(harness.manager.getSnapshot().sessionId).toBe(12)
    harness.manager.dispose()
  })

  it('maps recording_session_limit_reached to a Russian error and releases the start', () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    expect(harness.manager.startExternal(3200)).toBe(true)
    socket.json({
      type: 'error',
      code: 'recording_session_limit_reached',
      detail: 'recording_session_limit_reached',
    })
    const snapshot = harness.manager.getSnapshot()
    expect(snapshot.desiredRecording).toBe(false)
    expect(snapshot.error).toContain('лимит')
    expect(snapshot.errorCode).toBe('recording_session_limit_reached')
    harness.manager.dispose()
  })

  it('maps new session-cap and STT quota errors and releases pending starts', async () => {
    const cases: Array<[string, string]> = [
      ['recording_user_session_limit_reached', 'записей пользователя'],
      ['recording_global_session_limit_reached', 'общий лимит'],
      ['stt_quota_exceeded', 'распознавания речи'],
    ]
    for (const [code, expectedMessage] of cases) {
      const harness = createHarness()
      const socket = harness.connectReady()
      await harness.manager.start()
      expect(harness.capture.stopCalls()).toBe(0)

      socket.json({
        type: 'error',
        code,
        detail: 'backend detail must stay hidden',
      })

      const snapshot = harness.manager.getSnapshot()
      expect(snapshot.desiredRecording).toBe(false)
      expect(snapshot.starting).toBe(false)
      expect(snapshot.error).toContain(expectedMessage)
      expect(snapshot.error).not.toContain('backend detail must stay hidden')
      expect(snapshot.errorCode).toBe(code)
      expect(harness.capture.stopCalls()).toBe(1)
      harness.manager.dispose()
    }
  })

  it('terminates locally on unsolicited server state recording=false while paused', async () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    await harness.manager.start()
    socket.json({ type: 'state', recording: true, paused: false, session_id: 10 })
    harness.manager.pause()

    // Server finalizes the recording (e.g. permission downgrade).
    socket.json({ type: 'state', recording: false, paused: false, session_id: 10 })

    const snapshot = harness.manager.getSnapshot()
    expect(snapshot.desiredRecording).toBe(false)
    expect(snapshot.desiredPaused).toBe(false)
    expect(snapshot.ownedRecording).toBe(false)
    expect(snapshot.sessionId).toBeNull()
    expect(snapshot.error).toBeNull()
    expect(snapshot.errorCode).toBeNull()
    expect(harness.capture.stopCalls()).toBe(1)

    // No extra stop frame sent (server already finalized).
    expect(socket.sentJson().filter((m) => m.type === 'stop')).toHaveLength(0)

    // Later captured audio does not increase lostBytes or produce binary sends.
    const binaryBefore = socket.sentBinary().length
    const lostBefore = snapshot.lostBytes
    harness.capture.emitBytes(3200)
    expect(socket.sentBinary().length).toBe(binaryBefore)
    expect(harness.manager.getSnapshot().lostBytes).toBe(lostBefore)

    harness.manager.dispose()
  })

  it('user-initiated stop followed by server state recording=false does not duplicate capture release or stop frame', async () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    await harness.manager.start()
    socket.json({ type: 'state', recording: true, paused: false, session_id: 20 })

    harness.manager.stop()
    expect(harness.capture.stopCalls()).toBe(1)
    expect(socket.sentJson().filter((m) => m.type === 'stop')).toHaveLength(1)

    // Server confirms the finalization.
    socket.json({ type: 'state', recording: false, paused: false, session_id: 20 })

    // Capture not released a second time, no duplicate stop frame.
    expect(harness.capture.stopCalls()).toBe(1)
    expect(socket.sentJson().filter((m) => m.type === 'stop')).toHaveLength(1)

    harness.manager.dispose()
  })

  it('duplicate server state recording=false events are idempotent', async () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    await harness.manager.start()
    socket.json({ type: 'state', recording: true, paused: false, session_id: 30 })

    socket.json({ type: 'state', recording: false, paused: false, session_id: 30 })
    expect(harness.capture.stopCalls()).toBe(1)

    // Duplicate event does not release capture again.
    socket.json({ type: 'state', recording: false, paused: false, session_id: 30 })
    expect(harness.capture.stopCalls()).toBe(1)

    harness.manager.dispose()
  })

  it('terminates locally on unsolicited server state recording=false while not paused', async () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    await harness.manager.start()
    socket.json({ type: 'state', recording: true, paused: false, session_id: 40 })

    // Server finalizes the recording (e.g. permission downgrade).
    socket.json({ type: 'state', recording: false, paused: false, session_id: 40 })

    const snapshot = harness.manager.getSnapshot()
    expect(snapshot.desiredRecording).toBe(false)
    expect(snapshot.desiredPaused).toBe(false)
    expect(snapshot.ownedRecording).toBe(false)
    expect(snapshot.sessionId).toBeNull()
    expect(snapshot.error).toBeNull()
    expect(snapshot.errorCode).toBeNull()
    expect(harness.capture.stopCalls()).toBe(1)

    // No extra stop frame sent (server already finalized).
    expect(socket.sentJson().filter((m) => m.type === 'stop')).toHaveLength(0)

    // Direct feedPcm after finalization: no binary send, no lostBytes growth.
    // In pre-fix code this would fail because desiredRecording remains true
    // while serverRecording is false, so feedPcm would count lost bytes.
    const binaryBefore = socket.sentBinary().length
    const lostBefore = snapshot.lostBytes
    harness.manager.feedPcm(new Uint8Array(3200))
    expect(socket.sentBinary().length).toBe(binaryBefore)
    expect(harness.manager.getSnapshot().lostBytes).toBe(lostBefore)

    harness.manager.dispose()
  })
})

describe('audio file upload socket support', () => {
  it('starts an external file session without microphone capture and forwards completion', async () => {
    let captureCalls = 0
    const completions: UploadCompleteEvent[] = []
    const harness = createHarness({
      createCapture: async () => {
        captureCalls += 1
        return { stop: () => undefined }
      },
      onUploadComplete: (event) => {
        completions.push(event)
      },
    })
    const socket = harness.connectReady()

    expect(harness.manager.startExternal(6400)).toBe(true)
    expect(captureCalls).toBe(0)
    expect(harness.manager.getSnapshot().inputSource).toBe('file')
    expect(harness.manager.getSnapshot().desiredRecording).toBe(true)
    expect(socket.sentJson().filter((message) => message.type === 'start')).toEqual([
      {
        type: 'start',
        encoding: 'pcm_s16le',
        sample_rate: 16000,
        source: 'file',
        expected_bytes: 6400,
      },
    ])

    socket.json({ type: 'state', recording: true, paused: false })
    harness.manager.feedPcm(new Uint8Array(3200))
    expect(socket.sentBinary()).toHaveLength(1)

    harness.manager.stop()
    expect(socket.sentJson().filter((message) => message.type === 'stop')).toHaveLength(1)

    socket.json({ type: 'upload_complete', utterance_ids: [7, 9] })
    expect(completions).toEqual([{ type: 'upload_complete', utteranceIds: [7, 9] }])
    harness.manager.dispose()
  })

  it('keeps microphone starts free of file-upload fields', async () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    await harness.manager.start()

    expect(socket.sentJson().filter((message) => message.type === 'start')).toEqual([
      {
        type: 'start',
        encoding: 'pcm_s16le',
        sample_rate: 16000,
      },
    ])
    expect(harness.manager.getSnapshot().inputSource).toBe('microphone')
    harness.manager.dispose()
  })

  it('treats file-upload rejection as terminal for the external session', () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    expect(harness.manager.startExternal(3200)).toBe(true)

    socket.json({ type: 'error', code: 'upload_too_large', detail: 'upload_audio_too_large' })
    const snapshot = harness.manager.getSnapshot()
    expect(snapshot.desiredRecording).toBe(false)
    expect(snapshot.error).toContain('слишком длинный')
    harness.manager.dispose()
  })

  it('ignores wrong-session and malformed upload_complete events and correlates matching ids', () => {
    const completions: UploadCompleteEvent[] = []
    const harness = createHarness({
      onUploadComplete: (event) => {
        completions.push(event)
      },
    })
    const socket = harness.connectReady()
    expect(harness.manager.startExternal(3200)).toBe(true)
    socket.json({
      type: 'state',
      recording: true,
      paused: false,
      session_id: 50,
    })
    harness.manager.stop()
    expect(socket.sentJson().at(-1)).toEqual({
      type: 'stop',
      session_id: 50,
    })

    socket.json({
      type: 'upload_complete',
      utterance_ids: [1],
      session_id: 51,
    })
    for (const bad of [-1, 0, 1.5, '50', true, {}, null]) {
      socket.json({
        type: 'upload_complete',
        utterance_ids: [2],
        session_id: bad,
      })
    }
    expect(completions).toEqual([])

    socket.json({
      type: 'upload_complete',
      utterance_ids: [7, 9],
      session_id: 50,
    })
    expect(completions).toEqual([
      {
        type: 'upload_complete',
        utteranceIds: [7, 9],
        sessionId: 50,
      },
    ])
    harness.manager.dispose()
  })

  it('accepts a missing upload_complete session id as legacy fallback', () => {
    const completions: UploadCompleteEvent[] = []
    const harness = createHarness({
      onUploadComplete: (event) => {
        completions.push(event)
      },
    })
    const socket = harness.connectReady()
    expect(harness.manager.startExternal(3200)).toBe(true)
    socket.json({
      type: 'state',
      recording: true,
      paused: false,
      session_id: 60,
    })
    harness.manager.stop()
    socket.json({ type: 'upload_complete', utterance_ids: [3, 4] })
    expect(completions).toEqual([
      { type: 'upload_complete', utteranceIds: [3, 4] },
    ])
    harness.manager.dispose()
  })

  it('renders file-upload state without microphone pause controls', () => {
    const harness = createHarness()
    harness.connectReady()
    expect(harness.manager.startExternal(3200)).toBe(true)
    const snapshot = {
      ...harness.manager.getSnapshot(),
      ready: true,
      recording: true,
      documentRecording: true,
      ownedRecording: true,
    }
    expect(recordingStateLabel(snapshot)).toBe('Загрузка аудиофайла')

    const noop = (): void => undefined
    const markup = renderToStaticMarkup(
      createElement(RecordControls, {
        snapshot,
        onStart: noop,
        onPause: noop,
        onResume: noop,
        onStop: noop,
        uploadAction: createElement('span', { className: 'upload-slot' }, 'upload'),
      }),
    )
    expect(markup).toContain('Загрузка аудиофайла')
    expect(markup).toContain('upload-slot')
    expect(markup).not.toContain('aria-label="Приостановить запись"')
    expect(markup).not.toContain('aria-label="Продолжить запись"')
    expect(markup).toContain('aria-label="Остановить загрузку аудиофайла"')
    harness.manager.dispose()
  })
})
