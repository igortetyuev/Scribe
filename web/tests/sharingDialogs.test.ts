import { createElement, type ComponentProps } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, describe, expect, it } from 'vitest'

import App from '../src/App'
import {
  DocumentShareDialogView,
  SHARE_USERNAME_MAX_LENGTH,
} from '../src/components/DocumentShareDialog'
import { SharingCenterDialogView } from '../src/components/SharingCenterDialog'
import {
  authState,
  authUser,
  documentList,
  sharingOverview,
} from '../src/store'
import type { ShareOut, SharingOverview } from '../src/types'

const noop = () => undefined

function share(overrides: Partial<ShareOut> & { id: number }): ShareOut {
  return {
    document_id: 1,
    recipient_username: 'alice',
    permission: 'view',
    status: 'pending',
    folder_id: null,
    created_at: '2025-01-01T00:00:00Z',
    updated_at: '2025-01-02T00:00:00Z',
    ...overrides,
  }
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
      owner_username: 'bob',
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
      owner_username: 'carol',
      permission: 'edit',
      created_at: '2025-01-01T00:00:00Z',
      updated_at: '2025-01-02T00:00:00Z',
      folder_id: 7,
    },
  ],
  blocked_senders: [
    {
      block_id: 21,
      sender_username: 'dave',
      created_at: '2025-01-01T00:00:00Z',
    },
  ],
}

function renderShareView(overrides: Partial<ComponentProps<typeof DocumentShareDialogView>> = {}) {
  return renderToStaticMarkup(
    createElement(DocumentShareDialogView, {
      documentTitle: 'Мой документ',
      shares: [],
      loading: false,
      error: null,
      busy: false,
      inviteUsername: '',
      invitePermission: 'view',
      inviteError: null,
      onInviteUsernameChange: noop,
      onInvitePermissionChange: noop,
      onSubmitInvite: noop,
      onTogglePermission: noop,
      onRemove: noop,
      onClose: noop,
      ...overrides,
    }),
  )
}

function renderSharingView(
  overrides: Partial<ComponentProps<typeof SharingCenterDialogView>> = {},
) {
  return renderToStaticMarkup(
    createElement(SharingCenterDialogView, {
      overview: null,
      loading: false,
      error: null,
      busyKey: null,
      onAccept: noop,
      onDecline: noop,
      onBlock: noop,
      onOpen: noop,
      onLeave: noop,
      onUnblock: noop,
      onClose: noop,
      ...overrides,
    }),
  )
}

afterEach(() => {
  authState.set('unknown')
  authUser.set(null)
  documentList.set([])
  sharingOverview.set(null)
})

describe('DocumentShareDialogView', () => {
  it('renders recipient usernames, statuses, toggles, and remove controls', () => {
    const markup = renderShareView({
      shares: [
        share({ id: 1, recipient_username: 'alice', status: 'pending', permission: 'view' }),
        share({ id: 2, recipient_username: 'bob', status: 'accepted', permission: 'edit' }),
        share({ id: 3, recipient_username: 'carol', status: 'declined', permission: 'view' }),
      ],
    })

    expect(markup).toContain('alice')
    expect(markup).toContain('bob')
    expect(markup).toContain('carol')
    expect(markup).toContain('ожидает ответа')
    expect(markup).toContain('принят')
    expect(markup).toContain('отклонён')
    // Permission controls show visible Russian labels, not only aria text.
    expect(markup).toContain('Просмотр')
    expect(markup).toContain('Редактирование')
    // Invite form (view active) + 3 recipient rows of view/edit toggles.
    expect(markup.match(/aria-pressed="true"/g)?.length).toBe(4)
    expect(markup.match(/aria-pressed="false"/g)?.length).toBe(4)
    expect(markup).toContain('aria-label="Убрать доступ: alice"')
    expect(markup).toContain('aria-label="Убрать доступ: bob"')
    expect(markup).toContain('aria-label="Убрать доступ: carol"')
  })

  it('limits the invite username input to 64 characters', () => {
    const markup = renderShareView()
    expect(markup).toContain(`maxLength="${SHARE_USERNAME_MAX_LENGTH}"`)
    expect(markup).toContain('Пригласить')
  })

  it('shows the empty state and mutation error markup', () => {
    const empty = renderShareView()
    expect(empty).toContain('empty-state')

    const errored = renderShareView({ error: 'Получатель недоступен.' })
    expect(errored).toContain('role="alert"')
    expect(errored).toContain('Получатель недоступен.')
  })
})

describe('SharingCenterDialogView', () => {
  it('renders pending invitations with accept/decline/block controls', () => {
    const markup = renderSharingView({ overview })

    expect(markup).toContain('Общий документ')
    expect(markup).toContain('alice')
    expect(markup).toContain('bob')
    expect(markup).toContain('Без названия')
    expect(markup).toContain('Просмотр')
    expect(markup).toContain('Редактирование')
    expect(markup.match(/>Принять</g)?.length).toBe(2)
    expect(markup.match(/>Отклонить</g)?.length).toBe(2)
    expect(markup.match(/>Заблокировать</g)?.length).toBe(2)
  })

  it('renders accepted documents with open/leave controls and blocked senders with unblock', () => {
    const markup = renderSharingView({ overview })

    expect(markup).toContain('Принятый')
    expect(markup).toContain('carol')
    expect(markup).toContain('>Открыть<')
    expect(markup).toContain('>Выйти<')
    expect(markup).toContain('dave')
    expect(markup).toContain('>Разблокировать<')
  })

  it('renders Russian empty states and mutation error markup', () => {
    const empty = renderSharingView({ overview: null })
    expect(empty).toContain('Нет ожидающих приглашений.')
    expect(empty).toContain('Нет общих документов.')
    expect(empty).toContain('Нет заблокированных отправителей.')

    const errored = renderSharingView({ overview: null, error: 'Сессия истекла.' })
    expect(errored).toContain('role="alert"')
    expect(errored).toContain('Сессия истекла.')
  })

  it('disables all actions while a mutation is active', () => {
    const markup = renderSharingView({ overview, busyKey: 'accept-11' })
    expect(markup.match(/disabled=""/g)?.length).toBeGreaterThan(0)
  })
})

describe('App sharing toolbar button', () => {
  it('shows the share icon label and pending count badge', () => {
    authState.set('authenticated')
    authUser.set({ id: 1, username: 'alice', is_admin: false })
    sharingOverview.set(overview)
    const markup = renderToStaticMarkup(createElement(App))

    expect(markup).toContain('aria-label="Общий доступ, приглашения: 2"')
    expect(markup).toContain('>2<')
  })

  it('shows no badge when there are no pending invitations', () => {
    authState.set('authenticated')
    authUser.set({ id: 1, username: 'alice', is_admin: false })
    sharingOverview.set(null)
    const markup = renderToStaticMarkup(createElement(App))

    expect(markup).toContain('aria-label="Общий доступ"')
    expect(markup).not.toContain('Общий доступ, приглашения')
  })
})