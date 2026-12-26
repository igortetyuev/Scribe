import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import {
  ScribeSocket,
  type CaptureHandle,
  type ScribeSocketOptions,
  type WebSocketLike,
} from '../src/audio/scribeSocket'
import {
  canStartUpload,
  canStreamUploadPcm,
  uploadCompletionMatchesSession,
} from '../src/audio/useAudioUploads'
import {
  RecordControls,
  recordingStateLabel,
} from '../src/components/RecordControls'

class FakeWebSocket implements WebSocketLike {
  readyState = 0
  onopen: ((event: unknown) => void) | null = null
  onclose: ((event: unknown) => void) | null = null
  onerror: ((event: unknown) => void) | null = null
  onmessage: ((event: { data: unknown }) => void) | null = null
  readonly sent: Array<string | ArrayBuffer> = []

  constructor(readonly url: string) {}

  send(data: string | ArrayBuffer): void {
    if (this.readyState !== 1) {
      throw new Error('socket is not open')
    }
    this.sent.push(typeof data === 'string' ? data : data.slice(0))
  }

  close(_code?: number, _reason?: string): void {
    this.readyState = 3
  }

  open(): void {
    this.readyState = 1
    this.onopen?.({})
  }

  json(payload: unknown): void {
    this.onmessage?.({ data: JSON.stringify(payload) })
  }

  sentJson(): Array<Record<string, unknown>> {
    return this.sent
      .filter((item): item is string => typeof item === 'string')
      .map((item) => JSON.parse(item) as Record<string, unknown>)
  }
}

function createHarness(overrides: ScribeSocketOptions = {}) {
  const sockets: FakeWebSocket[] = []
  let latestSocket: FakeWebSocket | null = null
  let captureStops = 0
  const createCapture = async (): Promise<CaptureHandle> => ({
    stop() {
      captureStops += 1
    },
  })
  const manager = new ScribeSocket(1, {
    url: 'ws://test/api/documents/1/ws',
    createWebSocket: (url) => {
      const socket = new FakeWebSocket(url)
      sockets.push(socket)
      latestSocket = socket
      return socket
    },
    createCapture,
    fetchVersion: async () => {
      throw new Error('unexpected fetchVersion')
    },
    resyncDocument: async () => undefined,
    setTimer: () => 1,
    clearTimer: () => undefined,
    heartbeatMs: null,
    ...overrides,
  })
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
  return {
    manager,
    getSocket,
    connectReady,
    captureStops: () => captureStops,
  }
}

describe('multi-session recording web state machine', () => {
  it('allows starting an independent upload while a foreign recording is active', () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    socket.json({
      type: 'document_state',
      recording: true,
      paused: false,
      active_sessions: 2,
      paused_sessions: 0,
    })
    let snapshot = harness.manager.getSnapshot()
    expect(snapshot.documentRecording).toBe(true)
    expect(snapshot.ownedRecording).toBe(false)
    expect(snapshot.activeSessions).toBe(2)
    expect(canStartUpload(snapshot)).toBe(true)

    expect(harness.manager.startExternal(3200)).toBe(true)
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.desiredRecording).toBe(true)
    expect(
      socket.sentJson().filter((message) => message.type === 'start'),
    ).toHaveLength(1)
    expect(canStartUpload(snapshot)).toBe(false)
    harness.manager.dispose()
  })

  it('keeps foreign document_state from authorizing local PCM capture', async () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    await harness.manager.start()
    socket.json({
      type: 'document_state',
      recording: true,
      paused: false,
      active_sessions: 3,
      paused_sessions: 0,
    })
    let snapshot = harness.manager.getSnapshot()
    expect(snapshot.ownedRecording).toBe(false)
    expect(snapshot.sessionId).toBeNull()
    expect(canStreamUploadPcm(snapshot)).toBe(false)
    harness.manager.feedPcm(new Uint8Array(3200))
    expect(
      socket.sent.filter((item) => item instanceof ArrayBuffer),
    ).toHaveLength(0)
    expect(harness.manager.getSnapshot().lostBytes).toBe(3200)

    socket.json({
      type: 'state',
      recording: true,
      paused: false,
      session_id: 15,
    })
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.ownedRecording).toBe(true)
    expect(snapshot.sessionId).toBe(15)
    harness.manager.feedPcm(new Uint8Array(3200))
    expect(
      socket.sent.filter((item) => item instanceof ArrayBuffer),
    ).toHaveLength(1)
    harness.manager.dispose()
  })

  it('uses own pause and connection state for upload streaming, not aggregate pause', async () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    expect(harness.manager.startExternal(3200)).toBe(true)
    socket.json({
      type: 'document_state',
      recording: true,
      paused: false,
      active_sessions: 2,
      paused_sessions: 1,
    })
    socket.json({
      type: 'state',
      recording: true,
      paused: true,
      session_id: 21,
    })
    let snapshot = harness.manager.getSnapshot()
    expect(snapshot.documentPaused).toBe(false)
    expect(snapshot.ownedPaused).toBe(true)
    expect(canStreamUploadPcm(snapshot)).toBe(false)

    socket.json({
      type: 'state',
      recording: true,
      paused: false,
      session_id: 21,
    })
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.documentPaused).toBe(false)
    expect(snapshot.ownedPaused).toBe(false)
    expect(canStreamUploadPcm(snapshot)).toBe(true)
    harness.manager.dispose()
  })

  it('correlates upload completion with the owning session id', () => {
    const matching = {
      type: 'upload_complete' as const,
      utteranceIds: [1, 2],
      sessionId: 7,
    }
    expect(uploadCompletionMatchesSession(matching, 7)).toBe(true)
    expect(uploadCompletionMatchesSession(matching, 8)).toBe(false)
    expect(uploadCompletionMatchesSession(matching, null)).toBe(false)
    expect(
      uploadCompletionMatchesSession(
        { type: 'upload_complete', utteranceIds: [1, 2] },
        7,
      ),
    ).toBe(true)
    expect(
      uploadCompletionMatchesSession(
        { type: 'upload_complete', utteranceIds: [1, 2] },
        null,
      ),
    ).toBe(true)
  })

  it('keeps upload_complete correlation in the socket across the stop handshake', () => {
    const completions: unknown[] = []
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
      session_id: 31,
    })
    harness.manager.stop()
    expect(socket.sentJson().at(-1)).toEqual({
      type: 'stop',
      session_id: 31,
    })
    socket.json({
      type: 'upload_complete',
      utterance_ids: [9],
      session_id: 32,
    })
    expect(completions).toEqual([])
    socket.json({
      type: 'upload_complete',
      utterance_ids: [9],
      session_id: 31,
    })
    expect(completions).toEqual([
      {
        type: 'upload_complete',
        utteranceIds: [9],
        sessionId: 31,
      },
    ])
    harness.manager.dispose()
  })

  it('keeps an old upload completion pending across the start of a new microphone session', async () => {
    const completions: unknown[] = []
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
      session_id: 5,
    })
    harness.manager.stop()
    expect(socket.sentJson().at(-1)).toEqual({
      type: 'stop',
      session_id: 5,
    })
    socket.json({
      type: 'state',
      recording: false,
      paused: false,
      session_id: 5,
    })
    expect(harness.manager.getSnapshot().stopPending).toBe(false)

    await harness.manager.start()
    socket.json({
      type: 'state',
      recording: true,
      paused: false,
      session_id: 6,
    })
    expect(harness.manager.getSnapshot().sessionId).toBe(6)

    // Wrong-session completion during the new mic session is ignored.
    socket.json({
      type: 'upload_complete',
      utterance_ids: [1],
      session_id: 6,
    })
    expect(completions).toEqual([])

    socket.json({
      type: 'upload_complete',
      utterance_ids: [7, 9],
      session_id: 5,
    })
    expect(completions).toEqual([
      {
        type: 'upload_complete',
        utteranceIds: [7, 9],
        sessionId: 5,
      },
    ])
    harness.manager.dispose()
  })

  it('keeps an old upload completion pending across a subsequent microphone stop', async () => {
    const completions: unknown[] = []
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
      session_id: 5,
    })
    harness.manager.stop()
    expect(socket.sentJson().at(-1)).toEqual({
      type: 'stop',
      session_id: 5,
    })
    socket.json({
      type: 'state',
      recording: false,
      paused: false,
      session_id: 5,
    })
    expect(harness.manager.getSnapshot().stopPending).toBe(false)

    await harness.manager.start()
    socket.json({
      type: 'state',
      recording: true,
      paused: false,
      session_id: 6,
    })
    harness.manager.stop()
    expect(socket.sentJson().at(-1)).toEqual({
      type: 'stop',
      session_id: 6,
    })
    socket.json({
      type: 'state',
      recording: false,
      paused: false,
      session_id: 6,
    })

    socket.json({
      type: 'upload_complete',
      utterance_ids: [1],
      session_id: 6,
    })
    expect(completions).toEqual([])

    socket.json({
      type: 'upload_complete',
      utterance_ids: [7, 9],
      session_id: 5,
    })
    expect(completions).toEqual([
      {
        type: 'upload_complete',
        utteranceIds: [7, 9],
        sessionId: 5,
      },
    ])
    harness.manager.dispose()
  })

  it('waits for the stop handshake before allowing a queued upload to start', async () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    await harness.manager.start()
    socket.json({
      type: 'state',
      recording: true,
      paused: false,
      session_id: 7,
    })
    let snapshot = harness.manager.getSnapshot()
    expect(canStartUpload(snapshot)).toBe(false)

    harness.manager.stop()
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.stopPending).toBe(true)
    expect(canStartUpload(snapshot)).toBe(false)
    // Same-tick predicate evaluation immediately after stop must stay false.
    expect(canStartUpload(harness.manager.getSnapshot())).toBe(false)
    expect(harness.manager.startExternal(3200)).toBe(false)

    socket.json({
      type: 'state',
      recording: false,
      paused: false,
      session_id: 7,
    })
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.stopPending).toBe(false)
    expect(canStartUpload(snapshot)).toBe(true)
    expect(harness.manager.startExternal(3200)).toBe(true)
    expect(harness.manager.getSnapshot().desiredRecording).toBe(true)
    expect(
      socket.sentJson().filter((message) => message.type === 'start'),
    ).toHaveLength(2)
    harness.manager.dispose()
  })

  it('renders foreign recording activity while keeping local start control available', async () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    socket.json({
      type: 'document_state',
      recording: true,
      paused: false,
      active_sessions: 2,
      paused_sessions: 1,
    })
    const snapshot = harness.manager.getSnapshot()
    expect(recordingStateLabel(snapshot)).toBe('Идёт запись (другое окно)')
    expect(recordingStateLabel(snapshot)).not.toContain('Пауза')

    const noop = (): void => undefined
    const markup = renderToStaticMarkup(
      createElement(RecordControls, {
        snapshot,
        onStart: noop,
        onPause: noop,
        onResume: noop,
        onStop: noop,
      }),
    )
    expect(markup).toContain('aria-label="Начать запись"')
    expect(markup).not.toContain('record-controls__state--paused')
    expect(markup).not.toContain('aria-label="Приостановить запись"')
    expect(markup).not.toContain(
      'aria-label="Остановить запись и освободить микрофон"',
    )

    socket.json({
      type: 'document_state',
      recording: true,
      paused: true,
      active_sessions: 2,
      paused_sessions: 2,
    })
    const allPaused = harness.manager.getSnapshot()
    expect(recordingStateLabel(allPaused)).toBe('Пауза (другое окно)')
    const allPausedMarkup = renderToStaticMarkup(
      createElement(RecordControls, {
        snapshot: allPaused,
        onStart: noop,
        onPause: noop,
        onResume: noop,
        onStop: noop,
      }),
    )
    expect(allPausedMarkup).toContain('record-controls__state--paused')
    expect(allPausedMarkup).toContain('Пауза (другое окно)')

    await harness.manager.start()
    expect(
      socket.sentJson().filter((message) => message.type === 'start'),
    ).toHaveLength(1)
    harness.manager.dispose()
  })

  it('distinguishes own control from aggregate activity while both sessions record', async () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    await harness.manager.start()
    socket.json({
      type: 'document_state',
      recording: true,
      paused: false,
      active_sessions: 2,
      paused_sessions: 0,
    })
    socket.json({
      type: 'state',
      recording: true,
      paused: false,
      session_id: 44,
    })
    let snapshot = harness.manager.getSnapshot()
    expect(recordingStateLabel(snapshot)).toBe(
      'Идёт запись (и в других окнах)',
    )

    socket.json({
      type: 'document_state',
      recording: true,
      paused: false,
      active_sessions: 2,
      paused_sessions: 1,
    })
    harness.manager.pause()
    socket.json({
      type: 'state',
      recording: true,
      paused: true,
      session_id: 44,
    })
    snapshot = harness.manager.getSnapshot()
    expect(snapshot.documentPaused).toBe(false)
    expect(snapshot.ownedPaused).toBe(true)
    expect(recordingStateLabel(snapshot)).toBe('Пауза')

    const noop = (): void => undefined
    const markup = renderToStaticMarkup(
      createElement(RecordControls, {
        snapshot,
        onStart: noop,
        onPause: noop,
        onResume: noop,
        onStop: noop,
      }),
    )
    expect(markup).toContain('aria-label="Продолжить запись"')
    expect(markup).toContain('record-controls__state--paused')
    expect(markup).not.toContain('Пауза (другое окно)')
    harness.manager.dispose()
  })

  it('blocks repeated starts while the owned session is active and discards stale ids on stop', async () => {
    const harness = createHarness()
    const socket = harness.connectReady()
    await harness.manager.start()
    socket.json({
      type: 'state',
      recording: true,
      paused: false,
      session_id: 77,
    })

    await harness.manager.start()
    expect(harness.manager.startExternal(6400)).toBe(false)
    expect(
      socket.sentJson().filter((message) => message.type === 'start'),
    ).toHaveLength(1)

    harness.manager.stop()
    expect(socket.sentJson().at(-1)).toEqual({
      type: 'stop',
      session_id: 77,
    })
    expect(harness.manager.getSnapshot().sessionId).toBeNull()
    expect(harness.captureStops()).toBe(1)
    harness.manager.dispose()
  })
})
