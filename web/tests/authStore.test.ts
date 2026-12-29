import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  authError,
  authState,
  authUser,
  canManageSettings,
  changePasswordAction,
  currentDocument,
  currentFolderId,
  documentList,
  error,
  folderList,
  loading,
  loginAction,
  logoutAction,
  pendingInvitationCount,
  refreshDocumentList,
  setCurrentDocument,
  sharingError,
  sharingOverview,
  startAuth,
  validatePasswordChange,
} from '../src/store'
import type { AuthUser, DocumentDetailOut, DocumentOut, SharingOverview } from '../src/types'

const adminUser: AuthUser = { id: 1, username: 'admin', is_admin: true }
const regularUser: AuthUser = { id: 2, username: 'user', is_admin: false }

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

function makeSummary(id: number): DocumentOut {
  return {
    id,
    title: `Doc ${id}`,
    head_version_id: null,
    folder_id: null,
    created_at: '2025-01-01T00:00:00Z',
    updated_at: '2025-01-01T00:00:00Z',
  }
}

function makeDetail(id: number): DocumentDetailOut {
  return {
    ...makeSummary(id),
    head_version: null,
    versions: [],
    utterances: [],
  }
}

interface Route {
  match: (url: string) => boolean
  respond: () => Response | Promise<Response>
}

function stubRoutes(routes: Route[]): string[] {
  const seen: string[] = []
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input)
    seen.push(url)
    for (const route of routes) {
      if (route.match(url)) {
        return route.respond()
      }
    }
    throw new Error(`unexpected fetch: ${url}`)
  })
  vi.stubGlobal('fetch', fetchMock)
  return seen
}

const meRoute = (respond: () => Response | Promise<Response>): Route => ({
  match: (url) => url.endsWith('/api/auth/me'),
  respond,
})

const listRoute = (respond: () => Response | Promise<Response>): Route => ({
  match: (url) => url.endsWith('/api/documents'),
  respond,
})

const detailRoute = (respond: () => Response | Promise<Response>): Route => ({
  match: (url) => /\/api\/documents\/\d+$/.test(url),
  respond,
})

const overviewRoute = (
  respond: () => Response | Promise<Response>,
): Route => ({
  match: (url) => url.endsWith('/api/sharing/overview'),
  respond,
})

const sharingOverviewFixture: SharingOverview = {
  invitations: [
    {
      share_id: 1,
      document_id: 10,
      document_title: 'Shared doc',
      owner_username: 'alice',
      permission: 'view',
      created_at: '2025-01-01T00:00:00Z',
      updated_at: '2025-01-02T00:00:00Z',
    },
  ],
  shared_documents: [],
  blocked_senders: [],
}

function resetStore(): void {
  authState.set('unknown')
  authUser.set(null)
  authError.set(null)
  documentList.set([])
  setCurrentDocument(null)
  folderList.set([])
  currentFolderId.set(null)
  error.set(null)
  loading.set(false)
  sharingOverview.set(null)
  sharingError.set(null)
}

beforeEach(resetStore)

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  resetStore()
})

describe('startup auth state machine', () => {
  it('initializes documents when GET /api/auth/me succeeds', async () => {
    const seen = stubRoutes([
      meRoute(() => jsonResponse(adminUser)),
      listRoute(() => jsonResponse([makeSummary(7)])),
      detailRoute(() => jsonResponse(makeDetail(7))),
      overviewRoute(() => jsonResponse(sharingOverviewFixture)),
    ])

    await startAuth()
    await vi.waitFor(() => {
      expect(sharingOverview.get()).toEqual(sharingOverviewFixture)
    })

    expect(authState.get()).toBe('authenticated')
    expect(authUser.get()).toEqual(adminUser)
    expect(authError.get()).toBeNull()
    expect(seen.some((url) => url.endsWith('/api/documents'))).toBe(true)
    expect(currentDocument.get()?.id).toBe(7)
  })

  it('triggers sharing overview on successful startup auth', async () => {
    const seen = stubRoutes([
      meRoute(() => jsonResponse(adminUser)),
      listRoute(() => jsonResponse([])),
      overviewRoute(() => jsonResponse(sharingOverviewFixture)),
    ])

    await startAuth()
    await vi.waitFor(() => {
      expect(sharingOverview.get()).toEqual(sharingOverviewFixture)
    })

    expect(seen.some((url) => url.endsWith('/api/sharing/overview'))).toBe(true)
    expect(pendingInvitationCount.get()).toBe(1)
  })

  it('shows login without document initialization when unauthenticated', async () => {
    const seen = stubRoutes([
      meRoute(() =>
        jsonResponse(
          { detail: { code: 'authentication_required' } },
          401,
        ),
      ),
    ])

    await startAuth()

    expect(authState.get()).toBe('unauthenticated')
    expect(authUser.get()).toBeNull()
    expect(seen.some((url) => url.endsWith('/api/documents'))).toBe(false)
    expect(seen.some((url) => url.endsWith('/api/sharing/overview'))).toBe(false)
  })

  it('treats startup network failure as a recoverable error with retry', async () => {
    stubRoutes([
      meRoute(() => {
        throw new TypeError('Failed to fetch')
      }),
    ])

    await startAuth()

    expect(authState.get()).toBe('error')
    expect(authUser.get()).toBeNull()
    expect(authError.get()).toMatch(/[а-яА-Я]/)

    stubRoutes([
      meRoute(() => jsonResponse(regularUser)),
      listRoute(() => jsonResponse([])),
      overviewRoute(() => jsonResponse(sharingOverviewFixture)),
    ])
    await startAuth()

    expect(authState.get()).toBe('authenticated')
    expect(authUser.get()).toEqual(regularUser)
    expect(authError.get()).toBeNull()
  })

  it('sharing overview failure does not prevent startup auth or document init', async () => {
    const seen = stubRoutes([
      meRoute(() => jsonResponse(adminUser)),
      listRoute(() => jsonResponse([makeSummary(7)])),
      detailRoute(() => jsonResponse(makeDetail(7))),
      overviewRoute(() =>
        jsonResponse(
          { detail: { code: 'internal_error', message: 'boom' } },
          500,
        ),
      ),
    ])

    await startAuth()
    await vi.waitFor(() => {
      expect(sharingError.get()).not.toBeNull()
    })

    expect(authState.get()).toBe('authenticated')
    expect(authUser.get()).toEqual(adminUser)
    expect(authError.get()).toBeNull()
    expect(currentDocument.get()?.id).toBe(7)
    expect(seen.some((url) => url.endsWith('/api/sharing/overview'))).toBe(true)
  })
})

describe('login action', () => {
  it('sets the user and initializes documents on success', async () => {
    const seen = stubRoutes([
      {
        match: (url) => url.endsWith('/api/auth/login'),
        respond: () => jsonResponse(adminUser),
      },
      listRoute(() => jsonResponse([makeSummary(3)])),
      detailRoute(() => jsonResponse(makeDetail(3))),
      overviewRoute(() => jsonResponse(sharingOverviewFixture)),
    ])

    const result = await loginAction('admin', 'secret123')
    await vi.waitFor(() => {
      expect(sharingOverview.get()).toEqual(sharingOverviewFixture)
    })

    expect(result).toEqual({ ok: true, message: null })
    expect(authState.get()).toBe('authenticated')
    expect(authUser.get()).toEqual(adminUser)
    expect(seen.some((url) => url.endsWith('/api/documents'))).toBe(true)
    expect(currentDocument.get()?.id).toBe(3)
  })

  it('triggers sharing overview on successful login', async () => {
    const seen = stubRoutes([
      {
        match: (url) => url.endsWith('/api/auth/login'),
        respond: () => jsonResponse(adminUser),
      },
      listRoute(() => jsonResponse([])),
      overviewRoute(() => jsonResponse(sharingOverviewFixture)),
    ])

    const result = await loginAction('admin', 'secret123')
    await vi.waitFor(() => {
      expect(sharingOverview.get()).toEqual(sharingOverviewFixture)
    })

    expect(result.ok).toBe(true)
    expect(seen.some((url) => url.endsWith('/api/sharing/overview'))).toBe(true)
    expect(pendingInvitationCount.get()).toBe(1)
  })

  it('keeps invalid credentials inline without recursive auth clearing', async () => {
    const seen = stubRoutes([
      {
        match: (url) => url.endsWith('/api/auth/login'),
        respond: () =>
          jsonResponse(
            { detail: { code: 'invalid_credentials' } },
            401,
          ),
      },
    ])
    authState.set('unauthenticated')

    const result = await loginAction('admin', 'wrong-pass')

    expect(result.ok).toBe(false)
    expect(result.message).toMatch(/Неверное имя пользователя или пароль/)
    expect(authState.get()).toBe('unauthenticated')
    expect(authUser.get()).toBeNull()
    expect(seen.some((url) => url.endsWith('/api/documents'))).toBe(false)
    expect(seen.some((url) => url.endsWith('/api/sharing/overview'))).toBe(false)
  })

  it('sharing overview failure does not prevent login or document init', async () => {
    const seen = stubRoutes([
      {
        match: (url) => url.endsWith('/api/auth/login'),
        respond: () => jsonResponse(adminUser),
      },
      listRoute(() => jsonResponse([makeSummary(3)])),
      detailRoute(() => jsonResponse(makeDetail(3))),
      overviewRoute(() =>
        jsonResponse(
          { detail: { code: 'internal_error', message: 'boom' } },
          500,
        ),
      ),
    ])

    const result = await loginAction('admin', 'secret123')
    await vi.waitFor(() => {
      expect(sharingError.get()).not.toBeNull()
    })

    expect(result.ok).toBe(true)
    expect(authState.get()).toBe('authenticated')
    expect(currentDocument.get()?.id).toBe(3)
    expect(seen.some((url) => url.endsWith('/api/sharing/overview'))).toBe(true)
  })
})

describe('logout action', () => {
  it('clears auth and document state after server logout', async () => {
    const seen = stubRoutes([
      {
        match: (url) => url.endsWith('/api/auth/logout'),
        respond: () => new Response(null, { status: 204 }),
      },
    ])
    authState.set('authenticated')
    authUser.set(adminUser)
    documentList.set([makeSummary(1)])
    setCurrentDocument(makeDetail(1))
    folderList.set([
      {
        id: 5,
        name: 'Папка',
        parent_id: null,
        created_at: '2025-01-01T00:00:00Z',
        updated_at: '2025-01-01T00:00:00Z',
      },
    ])
    currentFolderId.set(5)

    const ok = await logoutAction()

    expect(ok).toBe(true)
    expect(seen.some((url) => url.endsWith('/api/auth/logout'))).toBe(true)
    expect(authState.get()).toBe('unauthenticated')
    expect(authUser.get()).toBeNull()
    expect(documentList.get()).toEqual([])
    expect(currentDocument.get()).toBeNull()
    expect(folderList.get()).toEqual([])
    expect(currentFolderId.get()).toBeNull()
  })

  it('still clears local state when the server logout fails', async () => {
    stubRoutes([
      {
        match: (url) => url.endsWith('/api/auth/logout'),
        respond: () => {
          throw new TypeError('Failed to fetch')
        },
      },
    ])
    authState.set('authenticated')
    authUser.set(adminUser)
    documentList.set([makeSummary(1)])

    const ok = await logoutAction()

    expect(ok).toBe(false)
    expect(authState.get()).toBe('unauthenticated')
    expect(authUser.get()).toBeNull()
    expect(documentList.get()).toEqual([])
  })
})

describe('central 401 clearing for authenticated actions', () => {
  it('clears auth state when a document action fails with 401', async () => {
    stubRoutes([
      listRoute(() =>
        jsonResponse(
          { detail: { code: 'authentication_required' } },
          401,
        ),
      ),
    ])
    authState.set('authenticated')
    authUser.set(adminUser)
    documentList.set([makeSummary(1)])

    await refreshDocumentList()

    expect(authState.get()).toBe('unauthenticated')
    expect(authUser.get()).toBeNull()
    expect(documentList.get()).toEqual([])
  })

  it('does not recurse when already unauthenticated', async () => {
    stubRoutes([
      listRoute(() =>
        jsonResponse(
          { detail: { code: 'authentication_required' } },
          401,
        ),
      ),
    ])
    authState.set('unauthenticated')
    authUser.set(null)

    await refreshDocumentList()

    expect(authState.get()).toBe('unauthenticated')
    expect(authUser.get()).toBeNull()
  })
})

describe('admin visibility logic', () => {
  it('exposes settings management only for authenticated admins', () => {
    authUser.set(adminUser)
    expect(canManageSettings.get()).toBe(true)

    authUser.set(regularUser)
    expect(canManageSettings.get()).toBe(false)

    authUser.set(null)
    expect(canManageSettings.get()).toBe(false)
  })
})

describe('password change validation', () => {
  it('requires current and new passwords', () => {
    expect(validatePasswordChange('', 'new-pass-123', 'new-pass-123')).toMatch(
      /текущий пароль/i,
    )
    expect(validatePasswordChange('old-pass-123', '', '')).toMatch(
      /новый пароль/i,
    )
  })

  it('rejects short passwords and identical passwords', () => {
    expect(validatePasswordChange('old-pass-123', 'short', 'short')).toMatch(
      /12 до 256/,
    )
    expect(
      validatePasswordChange('old-pass-123', 'old-pass-123', 'old-pass-123'),
    ).toMatch(/отличаться/)
  })

  it('rejects confirm mismatch and accepts valid input', () => {
    expect(
      validatePasswordChange('old-pass-123', 'new-pass-456', 'new-pass-789'),
    ).toMatch(/не совпадают/)
    expect(
      validatePasswordChange('old-pass-123', 'new-pass-456', 'new-pass-456'),
    ).toBeNull()
  })

  it('accepts non-ASCII letters as valid character classes', () => {
    // Cyrillic lowercase + digits = 2 classes, should be accepted.
    expect(
      validatePasswordChange('old-pass-123', 'пароль123ABC', 'пароль123ABC'),
    ).toBeNull()
    // Cyrillic uppercase + digits = 2 classes.
    expect(
      validatePasswordChange('old-pass-123', 'ПАРОЛЬ123abc', 'ПАРОЛЬ123abc'),
    ).toBeNull()
    // Only Cyrillic lowercase = 1 class, should be rejected.
    expect(
      validatePasswordChange('old-pass-123', 'парольпароль', 'парольпароль'),
    ).toMatch(/2 из 4/)
  })

  it('maps backend wrong-current-password errors without leaking raw text', async () => {
    stubRoutes([
      {
        match: (url) => url.endsWith('/api/auth/password'),
        respond: () =>
          jsonResponse(
            {
              detail: {
                code: 'invalid_current_password',
                message: 'raw backend text that must not leak',
              },
            },
            401,
          ),
      },
    ])

    const message = await changePasswordAction('old-pass-123', 'new-pass-456')

    expect(message).toMatch(/Текущий пароль неверен/)
    expect(message).not.toContain('raw backend text')
  })
})