import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import {
  acceptShareAction,
  blockShareAction,
  clearSessionState,
  declineShareAction,
  documentList,
  error,
  folderList,
  leaveShareAction,
  pendingInvitationCount,
  refreshSharingOverview,
  sharingError,
  sharingLoading,
  sharingOverview,
  unblockSenderAction,
} from '../src/store'
import type { SharingOverview } from '../src/types'

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

const overview: SharingOverview = {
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
    {
      share_id: 12,
      document_id: 43,
      document_title: null,
      owner_username: 'alice',
      permission: 'edit',
      created_at: '2025-01-01T00:00:00Z',
      updated_at: '2025-01-02T00:00:00Z',
    },
  ],
  shared_documents: [
    {
      share_id: 13,
      document_id: 44,
      document_title: 'Принятый',
      owner_username: 'bob',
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

const shareOut = {
  id: 11,
  document_id: 42,
  recipient_username: 'bob',
  permission: 'view',
  status: 'accepted',
  folder_id: null,
  created_at: '2025-01-01T00:00:00Z',
  updated_at: '2025-01-02T00:00:00Z',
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

const overviewRoute = (
  respond: () => Response | Promise<Response>,
): Route => ({
  match: (url) => url.endsWith('/api/sharing/overview'),
  respond,
})

const listRoute = (respond: () => Response | Promise<Response>): Route => ({
  match: (url) => url.endsWith('/api/documents'),
  respond,
})

const folderRoute = (respond: () => Response | Promise<Response>): Route => ({
  match: (url) => url.endsWith('/api/folders'),
  respond,
})

function resetStore(): void {
  sharingOverview.set(null)
  sharingLoading.set(false)
  sharingError.set(null)
  documentList.set([])
  folderList.set([])
  error.set(null)
}

beforeEach(resetStore)

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  resetStore()
})

describe('refreshSharingOverview', () => {
  it('stores the overview and computes the pending invitation count', async () => {
    stubRoutes([overviewRoute(() => jsonResponse(overview))])

    await refreshSharingOverview()

    expect(sharingOverview.get()).toEqual(overview)
    expect(sharingError.get()).toBeNull()
    expect(sharingLoading.get()).toBe(false)
    expect(pendingInvitationCount.get()).toBe(overview.invitations.length)
  })

  it('sets a localized error and preserves the old overview on failure', async () => {
    stubRoutes([overviewRoute(() => jsonResponse(overview))])
    await refreshSharingOverview()
    const previous = sharingOverview.get()

    stubRoutes([
      overviewRoute(() =>
        jsonResponse(
          {
            detail: {
              code: 'share_not_found',
              message: 'raw backend text that must not leak',
            },
          },
          404,
        ),
      ),
    ])
    await refreshSharingOverview()

    expect(sharingOverview.get()).toEqual(previous)
    expect(sharingError.get()).toMatch(/[а-яА-Я]/)
    expect(sharingError.get()).not.toContain('raw backend text')
    expect(sharingLoading.get()).toBe(false)
  })
})

describe('sharing mutations', () => {
  it('accepts a share, refreshes overview and document/folder lists', async () => {
    const seen = stubRoutes([
      {
        match: (url) => url.endsWith('/api/shares/11/accept'),
        respond: () => jsonResponse(shareOut),
      },
      overviewRoute(() => jsonResponse(overview)),
      listRoute(() => jsonResponse([])),
      folderRoute(() => jsonResponse([])),
    ])

    const ok = await acceptShareAction(11)

    expect(ok).toBe(true)
    expect(seen.some((url) => url.endsWith('/api/shares/11/accept'))).toBe(true)
    expect(seen.some((url) => url.endsWith('/api/sharing/overview'))).toBe(true)
    expect(seen.some((url) => url.endsWith('/api/documents'))).toBe(true)
    expect(seen.some((url) => url.endsWith('/api/folders'))).toBe(true)
    expect(sharingError.get()).toBeNull()
    expect(sharingOverview.get()).toEqual(overview)
  })

  it('declines a share and refreshes the overview only', async () => {
    const seen = stubRoutes([
      {
        match: (url) => url.endsWith('/api/shares/11/decline'),
        respond: () => jsonResponse({ ...shareOut, status: 'declined' }),
      },
      overviewRoute(() => jsonResponse(overview)),
    ])

    const ok = await declineShareAction(11)

    expect(ok).toBe(true)
    expect(seen.some((url) => url.endsWith('/api/shares/11/decline'))).toBe(true)
    expect(seen.some((url) => url.endsWith('/api/sharing/overview'))).toBe(true)
    expect(seen.some((url) => url.endsWith('/api/documents'))).toBe(false)
    expect(seen.some((url) => url.endsWith('/api/folders'))).toBe(false)
  })

  it('blocks a sender and refreshes the overview', async () => {
    const seen = stubRoutes([
      {
        match: (url) => url.endsWith('/api/shares/11/block'),
        respond: () => jsonResponse(shareOut),
      },
      overviewRoute(() => jsonResponse(overview)),
    ])

    const ok = await blockShareAction(11)

    expect(ok).toBe(true)
    expect(seen.some((url) => url.endsWith('/api/shares/11/block'))).toBe(true)
    expect(seen.some((url) => url.endsWith('/api/sharing/overview'))).toBe(true)
  })

  it('leaves a share, refreshes overview and document/folder lists', async () => {
    const seen = stubRoutes([
      {
        match: (url) => url.endsWith('/api/shares/13') && !url.includes('/blocks/'),
        respond: () => new Response(null, { status: 204 }),
      },
      overviewRoute(() => jsonResponse(overview)),
      listRoute(() => jsonResponse([])),
      folderRoute(() => jsonResponse([])),
    ])

    const ok = await leaveShareAction(13)

    expect(ok).toBe(true)
    expect(seen.some((url) => url.endsWith('/api/shares/13'))).toBe(true)
    expect(seen.some((url) => url.endsWith('/api/sharing/overview'))).toBe(true)
    expect(seen.some((url) => url.endsWith('/api/documents'))).toBe(true)
    expect(seen.some((url) => url.endsWith('/api/folders'))).toBe(true)
  })

  it('unblocks a sender and refreshes the overview', async () => {
    const seen = stubRoutes([
      {
        match: (url) => url.endsWith('/api/sharing/blocks/3'),
        respond: () => new Response(null, { status: 204 }),
      },
      overviewRoute(() => jsonResponse(overview)),
    ])

    const ok = await unblockSenderAction(3)

    expect(ok).toBe(true)
    expect(seen.some((url) => url.endsWith('/api/sharing/blocks/3'))).toBe(true)
    expect(seen.some((url) => url.endsWith('/api/sharing/overview'))).toBe(true)
  })

  it('does not silently mutate overview state on mutation failure', async () => {
    stubRoutes([overviewRoute(() => jsonResponse(overview))])
    await refreshSharingOverview()
    const previous = sharingOverview.get()

    stubRoutes([
      {
        match: (url) => url.endsWith('/api/shares/11/accept'),
        respond: () =>
          jsonResponse(
            {
              detail: {
                code: 'share_not_pending',
                message: 'raw backend text that must not leak',
              },
            },
            409,
          ),
      },
    ])

    const ok = await acceptShareAction(11)

    expect(ok).toBe(false)
    expect(sharingOverview.get()).toEqual(previous)
    expect(pendingInvitationCount.get()).toBe(previous?.invitations.length ?? 0)
    expect(sharingError.get()).toMatch(/[а-яА-Я]/)
    expect(sharingError.get()).not.toContain('raw backend text')
  })
})

describe('clearSessionState', () => {
  it('clears all sharing state so another user never sees stale data', async () => {
    stubRoutes([overviewRoute(() => jsonResponse(overview))])
    await refreshSharingOverview()
    expect(sharingOverview.get()).not.toBeNull()

    clearSessionState()

    expect(sharingOverview.get()).toBeNull()
    expect(sharingLoading.get()).toBe(false)
    expect(sharingError.get()).toBeNull()
    expect(pendingInvitationCount.get()).toBe(0)
  })
})