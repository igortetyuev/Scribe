import { useEffect, useState } from 'react'
import { useStore } from '@nanostores/react'

import {
  acceptShareAction,
  blockShareAction,
  declineShareAction,
  leaveShareAction,
  openDocument,
  refreshSharingOverview,
  sharingError,
  sharingLoading,
  sharingOverview,
  unblockSenderAction,
} from '../store'
import type { SharingOverview } from '../types'
import { SHARE_PERMISSION_LABELS } from './DocumentShareDialog'
import { UNNAMED_LABEL } from '../lib/filetree'

export interface SharingCenterDialogViewProps {
  overview: SharingOverview | null
  loading: boolean
  error: string | null
  busyKey: string | null
  onAccept: (shareId: number) => void
  onDecline: (shareId: number) => void
  onBlock: (shareId: number) => void
  onOpen: (documentId: number) => void
  onLeave: (shareId: number) => void
  onUnblock: (blockId: number) => void
  onClose: () => void
}

function documentTitleLabel(title: string | null): string {
  return title?.trim() ? title : UNNAMED_LABEL
}

/**
 * Pure presentational part of the sharing center. Store reads and API
 * dispatch live in the container below, so this view is SSR-testable.
 */
export function SharingCenterDialogView({
  overview,
  loading,
  error,
  busyKey,
  onAccept,
  onDecline,
  onBlock,
  onOpen,
  onLeave,
  onUnblock,
  onClose,
}: SharingCenterDialogViewProps) {
  const busy = busyKey !== null
  const invitations = overview?.invitations ?? []
  const sharedDocuments = overview?.shared_documents ?? []
  const blockedSenders = overview?.blocked_senders ?? []

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !busy) {
          onClose()
        }
      }}
    >
      <div
        className="modal modal--sharing"
        role="dialog"
        aria-modal="true"
        aria-labelledby="sharing-center-title"
      >
        <div className="modal__header">
          <h2 id="sharing-center-title">Общий доступ</h2>
          <button
            type="button"
            className="btn btn--ghost"
            onClick={onClose}
            disabled={busy}
          >
            Закрыть
          </button>
        </div>
        <div className="modal__body">
          {error && (
            <div className="error-text" role="alert">
              {error}
            </div>
          )}
          {loading && <p className="muted">Загрузка…</p>}

          <section className="settings-section sharing-section">
            <h3>Ожидающие приглашения</h3>
            {!loading && invitations.length === 0 && (
              <p className="empty-state">Нет ожидающих приглашений.</p>
            )}
            {invitations.length > 0 && (
              <ul className="sharing-list">
                {invitations.map((invitation) => (
                  <li key={invitation.share_id} className="share-row">
                    <span className="share-row__name">
                      {documentTitleLabel(invitation.document_title)}
                    </span>
                    <span className="muted share-row__meta">
                      {invitation.owner_username} ·{' '}
                      {SHARE_PERMISSION_LABELS[invitation.permission]}
                    </span>
                    <span className="share-row__actions">
                      <button
                        type="button"
                        className="btn btn--small btn--primary"
                        onClick={() => onAccept(invitation.share_id)}
                        disabled={busy}
                      >
                        Принять
                      </button>
                      <button
                        type="button"
                        className="btn btn--small"
                        onClick={() => onDecline(invitation.share_id)}
                        disabled={busy}
                      >
                        Отклонить
                      </button>
                      <button
                        type="button"
                        className="btn btn--small btn--danger"
                        onClick={() => onBlock(invitation.share_id)}
                        disabled={busy}
                      >
                        Заблокировать
                      </button>
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </section>

          <section className="settings-section sharing-section">
            <h3>Общие документы</h3>
            {!loading && sharedDocuments.length === 0 && (
              <p className="empty-state">Нет общих документов.</p>
            )}
            {sharedDocuments.length > 0 && (
              <ul className="sharing-list">
                {sharedDocuments.map((shared) => (
                  <li key={shared.share_id} className="share-row">
                    <span className="share-row__name">
                      {documentTitleLabel(shared.document_title)}
                    </span>
                    <span className="muted share-row__meta">
                      {shared.owner_username} ·{' '}
                      {SHARE_PERMISSION_LABELS[shared.permission]}
                    </span>
                    <span className="share-row__actions">
                      <button
                        type="button"
                        className="btn btn--small btn--primary"
                        onClick={() => onOpen(shared.document_id)}
                        disabled={busy}
                      >
                        Открыть
                      </button>
                      <button
                        type="button"
                        className="btn btn--small"
                        onClick={() => onLeave(shared.share_id)}
                        disabled={busy}
                      >
                        Выйти
                      </button>
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </section>

          <section className="settings-section sharing-section">
            <h3>Заблокированные отправители</h3>
            {!loading && blockedSenders.length === 0 && (
              <p className="empty-state">Нет заблокированных отправителей.</p>
            )}
            {blockedSenders.length > 0 && (
              <ul className="sharing-list">
                {blockedSenders.map((blocked) => (
                  <li key={blocked.block_id} className="share-row">
                    <span className="share-row__name">
                      {blocked.sender_username}
                    </span>
                    <span className="share-row__actions">
                      <button
                        type="button"
                        className="btn btn--small"
                        onClick={() => onUnblock(blocked.block_id)}
                        disabled={busy}
                      >
                        Разблокировать
                      </button>
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </div>
      </div>
    </div>
  )
}

export interface SharingCenterDialogProps {
  open: boolean
  onClose: () => void
}

export function SharingCenterDialog({ open, onClose }: SharingCenterDialogProps) {
  const overview = useStore(sharingOverview)
  const loading = useStore(sharingLoading)
  const error = useStore(sharingError)
  const [busyKey, setBusyKey] = useState<string | null>(null)

  useEffect(() => {
    if (!open) {
      return
    }
    setBusyKey(null)
    void refreshSharingOverview()
  }, [open])

  useEffect(() => {
    if (!open) {
      return
    }
    function handleKeyDown(event: globalThis.KeyboardEvent): void {
      if (event.key === 'Escape' && busyKey === null) {
        event.stopPropagation()
        onClose()
      }
    }
    document.addEventListener('keydown', handleKeyDown)
    return () => document.removeEventListener('keydown', handleKeyDown)
  }, [open, busyKey, onClose])

  if (!open) {
    return null
  }

  async function runAction(key: string, action: () => Promise<unknown>): Promise<void> {
    if (busyKey !== null) {
      return
    }
    setBusyKey(key)
    try {
      await action()
    } finally {
      setBusyKey(null)
    }
  }

  async function handleOpen(documentId: number): Promise<void> {
    if (busyKey !== null) {
      return
    }
    setBusyKey(`open-${documentId}`)
    try {
      const ok = await openDocument(documentId)
      if (ok) {
        onClose()
      }
    } finally {
      setBusyKey(null)
    }
  }

  return (
    <SharingCenterDialogView
      overview={overview}
      loading={loading}
      error={error}
      busyKey={busyKey}
      onAccept={(shareId) => void runAction(`accept-${shareId}`, () => acceptShareAction(shareId))}
      onDecline={(shareId) => void runAction(`decline-${shareId}`, () => declineShareAction(shareId))}
      onBlock={(shareId) => void runAction(`block-${shareId}`, () => blockShareAction(shareId))}
      onOpen={(documentId) => void handleOpen(documentId)}
      onLeave={(shareId) => void runAction(`leave-${shareId}`, () => leaveShareAction(shareId))}
      onUnblock={(blockId) => void runAction(`unblock-${blockId}`, () => unblockSenderAction(blockId))}
      onClose={onClose}
    />
  )
}