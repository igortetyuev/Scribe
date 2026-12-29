import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  acceptShare,
  ApiError,
  blockShare,
  changePassword,
  checkSemantic,
  copyDocument,
  createDocumentShare,
  createEditLease,
  createFolder,
  createTextUtterance,
  declineShare,
  deleteDocumentShare,
  deleteEditLease,
  deleteFolder,
  deleteUtterance,
  EDIT_LEASE_TOKEN_HEADER,
  describeApiError,
  fetchCurrentUser,
  getSharingOverview,
  leaveShare,
  listDocumentShares,
  listFolders,
  loginRequest,
  logoutRequest,
  patchDocument,
  patchFolder,
  proofreadDocument,
  setAuthenticationRequiredHandler,
  unblockSender,
  updateDocumentShare,
  withBasePath,
} from '../src/api'
import { describeProofreadError } from '../src/lib/proofread'
import type { DocumentDetailOut } from '../src/types'

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  setAuthenticationRequiredHandler(null)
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

describe('folder API request shapes', () => {
  const folderOut = {
    id: 1,
    name: 'Папка',
    parent_id: null,
    created_at: '2025-01-01T00:00:00Z',
    updated_at: '2025-01-01T00:00:00Z',
  }

  it('lists folders via GET /api/folders with X-Scribe header', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify([folderOut]), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    const result = await listFolders()

    expect(result).toEqual([folderOut])
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/folders'))
    expect(init.method).toBe('GET')
    expect(init.body).toBeUndefined()
    expect(init.credentials).toBe('same-origin')
    const headers = new Headers(init.headers)
    expect(headers.get('X-Scribe')).toBe('1')
  })

  it('creates a folder with name and optional parent_id', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(folderOut), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    await createFolder({ name: 'Папка', parent_id: 3 })

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/folders'))
    expect(init.method).toBe('POST')
    expect(init.body).toBe(JSON.stringify({ name: 'Папка', parent_id: 3 }))
    const headers = new Headers(init.headers)
    expect(headers.get('X-Scribe')).toBe('1')
    expect(headers.get('Content-Type')).toBe('application/json')
  })

  it('patches a folder with tri-state fields', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(folderOut), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    await patchFolder(1, { parent_id: null })

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/folders/1'))
    expect(init.method).toBe('PATCH')
    expect(init.body).toBe(JSON.stringify({ parent_id: null }))
  })

  it('deletes a folder and returns void on 204', async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(null, { status: 204 }))
    vi.stubGlobal('fetch', fetchMock)

    await expect(deleteFolder(1)).resolves.toBeUndefined()

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/folders/1'))
    expect(init.method).toBe('DELETE')
    expect(init.body).toBeUndefined()
  })

  it('copies a document via POST /api/documents/{id}/copy', async () => {
    const copy = { ...folderOut, title: 'Копия', head_version_id: null, folder_id: null }
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(copy), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    const result = await copyDocument(42)

    expect(result).toEqual(copy)
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/documents/42/copy'))
    expect(init.method).toBe('POST')
    expect(init.body).toBeUndefined()
    const headers = new Headers(init.headers)
    expect(headers.get('X-Scribe')).toBe('1')
  })

  it('moves a document with a tri-state folder_id patch', async () => {
    const updated = { ...folderOut, title: null, head_version_id: null, folder_id: null }
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(updated), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    await patchDocument(42, { folder_id: null })

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/documents/42'))
    expect(init.method).toBe('PATCH')
    expect(init.body).toBe(JSON.stringify({ folder_id: null }))
  })
})

describe('folder and copy error mapping', () => {
  it.each([
    [409, 'folder_not_empty'],
    [409, 'folder_cycle'],
    [404, 'folder_not_found'],
    [422, 'invalid_folder'],
    [422, 'empty_patch'],
    [422, 'folder_name_required'],
    [422, 'folder_name_too_long'],
    [422, 'invalid_folder_name'],
    [404, 'document_not_found'],
    [429, 'quota_exceeded'],
  ])('maps %i %s to a Russian message without leaking the raw body', async (status, code) => {
    const rawBody = 'internal backend detail that must not leak'
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ detail: { code, message: rawBody } }), {
        status,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    let caught: unknown
    try {
      await listFolders()
    } catch (err) {
      caught = err
    }

    expect(caught).toBeInstanceOf(ApiError)
    const apiError = caught as ApiError
    expect(apiError.status).toBe(status)
    expect(apiError.code).toBe(code)
    const displayed = describeApiError(apiError)
    expect(displayed).not.toBe(code)
    expect(displayed).not.toContain(rawBody)
    expect(displayed).toMatch(/[а-яА-Я]/)
  })

  it('maps folder_not_empty and folder_cycle to distinct Russian texts', () => {
    const notEmpty = describeApiError(new ApiError(409, 'folder_not_empty', 'folder_not_empty'))
    const cycle = describeApiError(new ApiError(409, 'folder_cycle', 'folder_cycle'))
    expect(notEmpty).not.toBe(cycle)
    expect(notEmpty).toContain('папк')
    expect(cycle).toContain('папк')
  })
})

describe('auth API request shapes', () => {
  const user = { id: 1, username: 'admin', is_admin: true }

  it('logs in via POST /api/auth/login with snake_case credentials', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(user), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    const result = await loginRequest({ username: 'admin', password: 'secret123' })

    expect(result).toEqual(user)
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/auth/login'))
    expect(init.method).toBe('POST')
    expect(init.body).toBe(JSON.stringify({ username: 'admin', password: 'secret123' }))
    expect(init.credentials).toBe('same-origin')
    const headers = new Headers(init.headers)
    expect(headers.get('X-Scribe')).toBe('1')
    expect(headers.get('Content-Type')).toBe('application/json')
  })

  it('logs out via POST /api/auth/logout and returns void on 204', async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(null, { status: 204 }))
    vi.stubGlobal('fetch', fetchMock)

    await expect(logoutRequest()).resolves.toBeUndefined()

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/auth/logout'))
    expect(init.method).toBe('POST')
    expect(init.body).toBeUndefined()
    expect(init.credentials).toBe('same-origin')
  })

  it('fetches the current user via GET /api/auth/me', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(user), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    const result = await fetchCurrentUser()

    expect(result).toEqual(user)
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/auth/me'))
    expect(init.method).toBe('GET')
    expect(init.body).toBeUndefined()
    expect(init.credentials).toBe('same-origin')
    const headers = new Headers(init.headers)
    expect(headers.get('X-Scribe')).toBe('1')
  })

  it('changes the password without ever sending a confirm field', async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(null, { status: 204 }))
    vi.stubGlobal('fetch', fetchMock)

    await expect(
      changePassword({ current_password: 'old-pass-123', new_password: 'new-pass-456' }),
    ).resolves.toBeUndefined()

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/auth/password'))
    expect(init.method).toBe('POST')
    expect(init.body).toBe(
      JSON.stringify({ current_password: 'old-pass-123', new_password: 'new-pass-456' }),
    )
    expect(String(init.body)).not.toContain('confirm')
    expect(init.credentials).toBe('same-origin')
  })

  it.each([
    [401, 'invalid_credentials'],
    [401, 'authentication_required'],
    [401, 'invalid_current_password'],
    [429, 'too_many_attempts'],
    [403, 'admin_required'],
    [422, 'invalid_password'],
  ])(
    'maps %i %s to a localized message without leaking the raw body',
    async (status, code) => {
      const rawBody = 'internal backend detail that must not leak'
      const fetchMock = vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail: { code, message: rawBody } }), {
          status,
          headers: { 'Content-Type': 'application/json' },
        }),
      )
      vi.stubGlobal('fetch', fetchMock)

      let caught: unknown
      try {
        await fetchCurrentUser()
      } catch (err) {
        caught = err
      }

      expect(caught).toBeInstanceOf(ApiError)
      const apiError = caught as ApiError
      expect(apiError.status).toBe(status)
      expect(apiError.code).toBe(code)
      const displayed = describeApiError(apiError)
      expect(displayed).not.toBe(code)
      expect(displayed).not.toContain(rawBody)
      expect(displayed).toMatch(/[а-яА-Я]/)
    },
  )

  it('invokes the registered handler only for 401 authentication_required', async () => {
    const calls: string[] = []
    setAuthenticationRequiredHandler(() => calls.push('handler'))

    const unauthorized = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ detail: { code: 'authentication_required' } }), {
        status: 401,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', unauthorized)
    await expect(fetchCurrentUser()).rejects.toBeInstanceOf(ApiError)
    expect(calls).toEqual(['handler'])

    const invalidCredentials = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ detail: { code: 'invalid_credentials' } }), {
        status: 401,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', invalidCredentials)
    await expect(
      loginRequest({ username: 'admin', password: 'secret123' }),
    ).rejects.toBeInstanceOf(ApiError)
    expect(calls).toEqual(['handler'])
  })
})

describe('edit lease API request shapes', () => {
  const lease = {
    document_id: 42,
    active: true,
    ttl_seconds: 30,
    lease_token: 'Exact-Case_Token-123',
  }

  it('acquires tokenlessly via POST without the lease token header', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(lease), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    const result = await createEditLease(42)

    expect(result).toEqual(lease)
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/documents/42/edit-lease'))
    expect(init.method).toBe('POST')
    expect(init.body).toBeUndefined()
    const headers = new Headers(init.headers)
    expect(headers.get('X-Scribe')).toBe('1')
    expect(headers.get('Content-Type')).toBe('application/json')
    expect(headers.get(EDIT_LEASE_TOKEN_HEADER)).toBeNull()
  })

  it('sends the exact heartbeat token via X-Scribe-Edit-Lease-Token', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(lease), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)
    const signal = new AbortController().signal

    await createEditLease(42, lease.lease_token, signal)

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/documents/42/edit-lease'))
    expect(init.method).toBe('POST')
    expect(init.body).toBeUndefined()
    expect(init.signal).toBe(signal)
    const headers = new Headers(init.headers)
    expect(EDIT_LEASE_TOKEN_HEADER).toBe('X-Scribe-Edit-Lease-Token')
    expect(headers.get('X-Scribe-Edit-Lease-Token')).toBe(lease.lease_token)
    expect(headers.get('X-Scribe-Edit-Lease-Token')).toBe(
      'Exact-Case_Token-123',
    )
  })

  it('sends the empty heartbeat token header instead of acquiring', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(lease), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    await createEditLease(42, '')

    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    const headers = new Headers(init.headers)
    expect(headers.has('X-Scribe-Edit-Lease-Token')).toBe(true)
    expect(headers.get('X-Scribe-Edit-Lease-Token')).toBe('')
  })

  it('releases with the exact token header via DELETE', async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(null, { status: 204 }))
    vi.stubGlobal('fetch', fetchMock)

    await expect(deleteEditLease(42, lease.lease_token)).resolves.toBeUndefined()

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/documents/42/edit-lease'))
    expect(init.method).toBe('DELETE')
    expect(init.body).toBeUndefined()
    const headers = new Headers(init.headers)
    expect(headers.get('X-Scribe')).toBe('1')
    expect(headers.get('Content-Type')).toBeNull()
    expect(headers.get('X-Scribe-Edit-Lease-Token')).toBe(lease.lease_token)
  })
})

describe('edit lease error mapping', () => {
  it.each(['edit_lease_not_active', 'too_many_edit_leases'])(
    'maps %s to a localized message without leaking raw body or code',
    (code) => {
      const rawBody = 'internal backend detail that must not leak'
      const err = new ApiError(409, rawBody, code)
      const displayed = describeApiError(err)
      expect(displayed).not.toBe(code)
      expect(displayed).not.toContain(rawBody)
      expect(displayed).toMatch(/[а-яА-Я]/)
    },
  )
})

describe('sharing API request shapes', () => {
  const shareOut = {
    id: 11,
    document_id: 42,
    recipient_username: 'bob',
    permission: 'edit',
    status: 'pending',
    folder_id: 7,
    created_at: '2025-01-01T00:00:00Z',
    updated_at: '2025-01-02T00:00:00Z',
  }

  it('lists owner shares via GET /api/documents/{id}/shares with full round-trip', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify([shareOut]), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)
    const controller = new AbortController()

    const result = await listDocumentShares(42, controller.signal)

    expect(result).toEqual([shareOut])
    expect(result[0]).toMatchObject({
      permission: 'edit',
      status: 'pending',
      recipient_username: 'bob',
      folder_id: 7,
    })
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/documents/42/shares'))
    expect(init.method).toBe('GET')
    expect(init.body).toBeUndefined()
    expect(init.signal).toBe(controller.signal)
    expect(init.credentials).toBe('same-origin')
    const headers = new Headers(init.headers)
    expect(headers.get('X-Scribe')).toBe('1')
  })

  it('creates a share with username and permission', async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(shareOut), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    const result = await createDocumentShare(42, {
      username: 'bob',
      permission: 'edit',
    })

    expect(result).toEqual(shareOut)
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/documents/42/shares'))
    expect(init.method).toBe('POST')
    expect(init.body).toBe(JSON.stringify({ username: 'bob', permission: 'edit' }))
    const headers = new Headers(init.headers)
    expect(headers.get('X-Scribe')).toBe('1')
    expect(headers.get('Content-Type')).toBe('application/json')
  })

  it('patches a share permission via PATCH /api/documents/{id}/shares/{shareId}', async () => {
    const updated = { ...shareOut, permission: 'view', status: 'accepted' }
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(updated), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    const result = await updateDocumentShare(42, 11, { permission: 'view' })

    expect(result).toEqual(updated)
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/documents/42/shares/11'))
    expect(init.method).toBe('PATCH')
    expect(init.body).toBe(JSON.stringify({ permission: 'view' }))
    const headers = new Headers(init.headers)
    expect(headers.get('X-Scribe')).toBe('1')
    expect(headers.get('Content-Type')).toBe('application/json')
  })

  it('deletes an owner share and returns void on 204', async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(null, { status: 204 }))
    vi.stubGlobal('fetch', fetchMock)

    await expect(deleteDocumentShare(42, 11)).resolves.toBeUndefined()

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/documents/42/shares/11'))
    expect(init.method).toBe('DELETE')
    expect(init.body).toBeUndefined()
    const headers = new Headers(init.headers)
    expect(headers.get('X-Scribe')).toBe('1')
    expect(headers.get('Content-Type')).toBeNull()
  })

  it('fetches the sharing overview with full field round-trip', async () => {
    const overview = {
      invitations: [
        {
          share_id: 11,
          document_id: 42,
          document_title: 'Общий документ',
          owner_username: 'alice',
          permission: 'view',
          created_at: '2025-01-01T00:00:00Z',
          updated_at: '2025-01-02T00:00:00Z',
        },
      ],
      shared_documents: [
        {
          share_id: 12,
          document_id: 43,
          document_title: null,
          owner_username: 'alice',
          permission: 'edit',
          created_at: '2025-01-01T00:00:00Z',
          updated_at: '2025-01-02T00:00:00Z',
          folder_id: 7,
        },
      ],
      blocked_senders: [
        {
          block_id: 3,
          sender_username: 'carol',
          created_at: '2025-01-03T00:00:00Z',
        },
      ],
    }
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(overview), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)
    const controller = new AbortController()

    const result = await getSharingOverview(controller.signal)

    expect(result).toEqual(overview)
    expect(result.shared_documents[0]).toMatchObject({
      owner_username: 'alice',
      permission: 'edit',
      folder_id: 7,
    })
    expect(result.blocked_senders[0]).toMatchObject({
      block_id: 3,
      sender_username: 'carol',
    })
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/sharing/overview'))
    expect(init.method).toBe('GET')
    expect(init.body).toBeUndefined()
    expect(init.signal).toBe(controller.signal)
    expect(init.credentials).toBe('same-origin')
    const headers = new Headers(init.headers)
    expect(headers.get('X-Scribe')).toBe('1')
  })

  it.each([
    ['accept', acceptShare, '/api/shares/11/accept'],
    ['decline', declineShare, '/api/shares/11/decline'],
    ['block', blockShare, '/api/shares/11/block'],
  ] as const)('posts recipient %s without a body', async (_name, fn, path) => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(shareOut), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)
    const controller = new AbortController()

    const result = await (fn as (id: number, signal?: AbortSignal) => Promise<unknown>)(
      11,
      controller.signal,
    )

    expect(result).toEqual(shareOut)
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath(path))
    expect(init.method).toBe('POST')
    expect(init.body).toBeUndefined()
    expect(init.signal).toBe(controller.signal)
    const headers = new Headers(init.headers)
    expect(headers.get('X-Scribe')).toBe('1')
    expect(headers.get('Content-Type')).toBe('application/json')
  })

  it('leaves a share via DELETE /api/shares/{id} and returns void on 204', async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(null, { status: 204 }))
    vi.stubGlobal('fetch', fetchMock)

    await expect(leaveShare(11)).resolves.toBeUndefined()

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/shares/11'))
    expect(init.method).toBe('DELETE')
    expect(init.body).toBeUndefined()
    const headers = new Headers(init.headers)
    expect(headers.get('X-Scribe')).toBe('1')
    expect(headers.get('Content-Type')).toBeNull()
  })

  it('unblocks a sender via DELETE /api/sharing/blocks/{id} and returns void on 204', async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(null, { status: 204 }))
    vi.stubGlobal('fetch', fetchMock)

    await expect(unblockSender(3)).resolves.toBeUndefined()

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/sharing/blocks/3'))
    expect(init.method).toBe('DELETE')
    expect(init.body).toBeUndefined()
    const headers = new Headers(init.headers)
    expect(headers.get('X-Scribe')).toBe('1')
  })
})

describe('sharing error mapping', () => {
  it.each([
    [422, 'share_recipient_unavailable'],
    [422, 'invalid_username'],
    [422, 'invalid_permission'],
    [422, 'self_share'],
    [409, 'permission_conflict'],
    [409, 'share_not_pending'],
    [409, 'share_not_accepted'],
    [409, 'must_leave_first'],
    [404, 'share_not_found'],
    [404, 'block_not_found'],
    [409, 'system_folder_protected'],
    [422, 'shared_folder_boundary'],
    [422, 'mixed_shared_patch_unsupported'],
    [403, 'edit_access_required'],
  ])(
    'maps %i %s to a Russian message without leaking raw body or code',
    async (status, code) => {
      const rawBody = 'internal backend detail that must not leak'
      const fetchMock = vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail: { code, message: rawBody } }), {
          status,
          headers: { 'Content-Type': 'application/json' },
        }),
      )
      vi.stubGlobal('fetch', fetchMock)

      let caught: unknown
      try {
        await getSharingOverview()
      } catch (err) {
        caught = err
      }

      expect(caught).toBeInstanceOf(ApiError)
      const apiError = caught as ApiError
      expect(apiError.status).toBe(status)
      expect(apiError.code).toBe(code)
      const displayed = describeApiError(apiError)
      expect(displayed).not.toBe(code)
      expect(displayed).not.toContain(rawBody)
      expect(displayed).not.toContain(code)
      expect(displayed).toMatch(/[а-яА-Я]/)
    },
  )

  it('maps sharing codes to distinct Russian texts', () => {
    const texts = new Set(
      [
        'share_recipient_unavailable',
        'invalid_username',
        'invalid_permission',
        'self_share',
        'permission_conflict',
        'share_not_pending',
        'share_not_accepted',
        'must_leave_first',
        'share_not_found',
        'block_not_found',
        'system_folder_protected',
        'shared_folder_boundary',
        'mixed_shared_patch_unsupported',
        'edit_access_required',
      ].map((code) => describeApiError(new ApiError(409, 'raw', code))),
    )
    expect(texts.size).toBe(14)
  })
})

describe('checkSemantic', () => {
  it('posts without a query using X-Scribe headers and signal', async () => {
    const result = {
      embedding: { ok: true, dimension: 4, error_code: null },
      qdrant: { ok: true, version: '1.16.0', error_code: null },
      collections: [],
    }
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(result), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)
    const controller = new AbortController()

    const data = await checkSemantic(undefined, controller.signal)

    expect(data).toEqual(result)
    expect(fetchMock).toHaveBeenCalledTimes(1)
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/semantic/check'))
    expect(init.method).toBe('POST')
    expect(init.body).toBeUndefined()
    expect(init.signal).toBe(controller.signal)
    expect(init.credentials).toBe('same-origin')
    const headers = new Headers(init.headers)
    expect(headers.get('X-Scribe')).toBe('1')
    expect(headers.get('Content-Type')).toBe('application/json')
  })

  it('sends the optional query in a JSON body', async () => {
    const result = {
      embedding: { ok: true, dimension: 4, error_code: null },
      qdrant: { ok: true, version: '1.16.0', error_code: null },
      collections: [],
      search: [],
    }
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(result), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    vi.stubGlobal('fetch', fetchMock)

    const data = await checkSemantic('найти документ')

    expect(data).toEqual(result)
    expect(fetchMock).toHaveBeenCalledTimes(1)
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toBe(withBasePath('/api/semantic/check'))
    expect(init.method).toBe('POST')
    expect(init.body).toBe(JSON.stringify({ query: 'найти документ' }))
    expect(init.signal).toBeUndefined()
    const headers = new Headers(init.headers)
    expect(headers.get('X-Scribe')).toBe('1')
    expect(headers.get('Content-Type')).toBe('application/json')
  })
})
