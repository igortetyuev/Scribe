import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  ApiError,
  createTextUtterance,
  deleteUtterance,
  describeApiError,
  proofreadDocument,
  withBasePath,
} from '../src/api'
import { describeProofreadError } from '../src/lib/proofread'
import type { DocumentDetailOut } from '../src/types'

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('withBasePath', () => {
  it('leaves API paths unchanged at the root base', () => {
    expect(withBasePath('/api/documents', '/')).toBe('/api/documents')
  })

  it('prefixes API paths for a path-mounted deployment', () => {
    expect(withBasePath('/api/documents', '/scribe/')).toBe('/scribe/api/documents')
    expect(withBasePath('/api/documents', '/scribe')).toBe('/scribe/api/documents')
  })
})

describe('proofreadDocument', () => {
  it('posts to the proofread endpoint with headers, no body, and signal', async () => {
    const detail = { id: 42, utterances: [] } as unknown as DocumentDetailOut
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(detail), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)
    const controller = new AbortController()

    const result = await proofreadDocument(42, controller.signal)

    expect(result).toEqual(detail)
    expect(fetchMock).toHaveBeenCalledTimes(1)
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/documents/42/proofread'))
    expect(init.method).toBe('POST')
    expect(init.body).toBeUndefined()
    expect(init.signal).toBe(controller.signal)
    expect(init.credentials).toBe('same-origin')
    const headers = new Headers(init.headers)
    expect(headers.get('X-Scribe')).toBe('1')
    expect(headers.get('Content-Type')).toBe('application/json')
  })

  it.each([
    [409, 'proofread_in_progress'],
    [422, 'document_empty'],
    [422, 'doc_too_large'],
  ])(
    'maps %i %s without leaking the raw backend body',
    async (status, code) => {
      const rawBody = 'internal backend detail that must not leak'
      const fetchMock = vi.fn().mockResolvedValue(
        new Response(
          JSON.stringify({ detail: { code, message: rawBody } }),
          {
            status,
            headers: { 'Content-Type': 'application/json' },
          },
        ),
      )
      vi.stubGlobal('fetch', fetchMock)

      let caught: unknown
      try {
        await proofreadDocument(7)
      } catch (err) {
        caught = err
      }

      expect(caught).toBeInstanceOf(ApiError)
      const apiError = caught as ApiError
      expect(apiError.status).toBe(status)
      expect(apiError.code).toBe(code)
      const displayed = describeApiError(apiError)
      expect(displayed).toBe(describeProofreadError(code))
      expect(displayed).not.toContain(rawBody)
    },
  )

  it('does not expose an unknown error code or raw body', () => {
    const displayed = describeApiError(
      new ApiError(422, 'secret raw backend body', 'unknown_proofread_error'),
    )
    expect(displayed).not.toContain('secret raw backend body')
    expect(displayed).not.toContain('unknown_proofread_error')
  })
})

describe('deleteUtterance', () => {
  it('deletes the utterance endpoint and returns the updated document', async () => {
    const detail = { id: 42, utterances: [] } as unknown as DocumentDetailOut
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(detail), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)
    const controller = new AbortController()

    const result = await deleteUtterance(42, 7, controller.signal)

    expect(result).toEqual(detail)
    expect(fetchMock).toHaveBeenCalledTimes(1)
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/documents/42/utterances/7'))
    expect(init.method).toBe('DELETE')
    expect(init.body).toBeUndefined()
    expect(init.signal).toBe(controller.signal)
    const headers = new Headers(init.headers)
    expect(headers.get('X-Scribe')).toBe('1')
    expect(headers.get('Content-Type')).toBeNull()
  })
})

describe('createTextUtterance', () => {
  it('posts typed text to the utterances endpoint', async () => {
    const detail = { id: 42, utterances: [] } as unknown as DocumentDetailOut
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(detail), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)
    const controller = new AbortController()

    const result = await createTextUtterance(
      42,
      { text: 'текстовая реплика' },
      controller.signal,
    )

    expect(result).toEqual(detail)
    expect(fetchMock).toHaveBeenCalledTimes(1)
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/documents/42/utterances'))
    expect(init.method).toBe('POST')
    expect(init.body).toBe(JSON.stringify({ text: 'текстовая реплика' }))
    expect(init.signal).toBe(controller.signal)
    const headers = new Headers(init.headers)
    expect(headers.get('X-Scribe')).toBe('1')
    expect(headers.get('Content-Type')).toBe('application/json')
  })
})
