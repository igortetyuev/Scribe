import { useEffect, useState } from 'react'

import {
  createDocumentShare,
  deleteDocumentShare,
  describeApiError,
  listDocumentShares,
  updateDocumentShare,
} from '../api'
import type { ShareOut, SharePermission } from '../types'
import { Icon } from './Icon'

export const SHARE_USERNAME_MAX_LENGTH = 64

export const SHARE_PERMISSION_LABELS: Record<SharePermission, string> = {
  view: 'Просмотр',
  edit: 'Редактирование',
}

export const SHARE_STATUS_LABELS: Record<ShareOut['status'], string> = {
  pending: 'ожидает ответа',
  accepted: 'принят',
  declined: 'отклонён',
}

export interface DocumentShareDialogViewProps {
  documentTitle: string | null
  shares: ShareOut[]
  loading: boolean
  error: string | null
  busy: boolean
  inviteUsername: string
  invitePermission: SharePermission
  inviteError: string | null
  onInviteUsernameChange: (value: string) => void
  onInvitePermissionChange: (permission: SharePermission) => void
  onSubmitInvite: () => void
  onTogglePermission: (shareId: number, permission: SharePermission) => void
  onRemove: (shareId: number) => void
  onClose: () => void
}

function PermissionToggle({
  permission,
  active,
  disabled,
  onSelect,
}: {
  permission: SharePermission
  active: boolean
  disabled: boolean
  onSelect: () => void
}) {
  return (
    <button
      type="button"
      className="btn btn--small share-permission__btn"
      aria-pressed={active}
      title={SHARE_PERMISSION_LABELS[permission]}
      onClick={onSelect}
      disabled={disabled}
    >
      <Icon name={permission === 'view' ? 'eye' : 'pencil'} />
      {SHARE_PERMISSION_LABELS[permission]}
    </button>
  )
}

/**
 * Pure presentational part of the owner share dialog. All state and API
 * calls live in the container below, so this view is SSR-testable.
 */
export function DocumentShareDialogView({
  documentTitle,
  shares,
  loading,
  error,
  busy,
  inviteUsername,
  invitePermission,
  inviteError,
  onInviteUsernameChange,
  onInvitePermissionChange,
  onSubmitInvite,
  onTogglePermission,
  onRemove,
  onClose,
}: DocumentShareDialogViewProps) {
  const disabled = busy || loading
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
        className="modal modal--share"
        role="dialog"
        aria-modal="true"
        aria-labelledby="document-share-title"
      >
        <div className="modal__header">
          <h2 id="document-share-title">
            Доступ: {documentTitle?.trim() ? documentTitle : 'Без названия'}
          </h2>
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

          <form
            className="share-invite"
            onSubmit={(event) => {
              event.preventDefault()
              onSubmitInvite()
            }}
          >
            <label className="field field--grow">
              <span>Имя пользователя</span>
              <input
                type="text"
                value={inviteUsername}
                onChange={(event) => onInviteUsernameChange(event.currentTarget.value)}
                maxLength={SHARE_USERNAME_MAX_LENGTH}
                placeholder="Точное имя пользователя"
                disabled={disabled}
                aria-invalid={inviteError ? true : undefined}
              />
            </label>
            <div
              className="share-permission"
              role="group"
              aria-label="Уровень доступа"
            >
              <PermissionToggle
                permission="view"
                active={invitePermission === 'view'}
                disabled={disabled}
                onSelect={() => onInvitePermissionChange('view')}
              />
              <PermissionToggle
                permission="edit"
                active={invitePermission === 'edit'}
                disabled={disabled}
                onSelect={() => onInvitePermissionChange('edit')}
              />
            </div>
            <button
              type="submit"
              className="btn btn--primary"
              disabled={disabled}
            >
              Пригласить
            </button>
          </form>
          {inviteError && (
            <div className="error-text" role="alert">
              {inviteError}
            </div>
          )}

          {loading && <p className="muted">Загрузка списка доступа…</p>}
          {!loading && shares.length === 0 && (
            <p className="empty-state">
              Пока никто не приглашён. Отправьте приглашение по точному имени
              пользователя.
            </p>
          )}
          {!loading && shares.length > 0 && (
            <ul className="sharing-list">
              {shares.map((share) => (
                <li key={share.id} className="share-row">
                  <span className="share-row__name">{share.recipient_username}</span>
                  <span className="muted share-row__status">
                    {SHARE_STATUS_LABELS[share.status]}
                  </span>
                  <span className="share-permission" role="group" aria-label="Уровень доступа">
                    <PermissionToggle
                      permission="view"
                      active={share.permission === 'view'}
                      disabled={disabled}
                      onSelect={() => onTogglePermission(share.id, 'view')}
                    />
                    <PermissionToggle
                      permission="edit"
                      active={share.permission === 'edit'}
                      disabled={disabled}
                      onSelect={() => onTogglePermission(share.id, 'edit')}
                    />
                  </span>
                  <button
                    type="button"
                    className="btn btn--small btn--ghost share-row__remove"
                    aria-label={`Убрать доступ: ${share.recipient_username}`}
                    title="Убрать доступ"
                    onClick={() => onRemove(share.id)}
                    disabled={disabled}
                  >
                    <Icon name="trash" />
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
    </div>
  )
}

export interface DocumentShareDialogProps {
  open: boolean
  documentId: number
  documentTitle: string | null
  onClose: () => void
}

export function DocumentShareDialog({
  open,
  documentId,
  documentTitle,
  onClose,
}: DocumentShareDialogProps) {
  const [shares, setShares] = useState<ShareOut[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [inviteUsername, setInviteUsername] = useState('')
  const [invitePermission, setInvitePermission] = useState<SharePermission>('view')
  const [inviteError, setInviteError] = useState<string | null>(null)

  useEffect(() => {
    if (!open) {
      return
    }
    setShares([])
    setError(null)
    setBusy(false)
    setInviteUsername('')
    setInvitePermission('view')
    setInviteError(null)
    let cancelled = false
    setLoading(true)
    listDocumentShares(documentId)
      .then((list) => {
        if (!cancelled) {
          setShares(list)
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(describeApiError(err))
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false)
        }
      })
    return () => {
      cancelled = true
    }
  }, [open, documentId])

  useEffect(() => {
    if (!open) {
      return
    }
    function handleKeyDown(event: globalThis.KeyboardEvent): void {
      if (event.key === 'Escape' && !busy) {
        event.stopPropagation()
        onClose()
      }
    }
    document.addEventListener('keydown', handleKeyDown)
    return () => document.removeEventListener('keydown', handleKeyDown)
  }, [open, busy, onClose])

  if (!open) {
    return null
  }

  async function refreshShares(): Promise<void> {
    const list = await listDocumentShares(documentId)
    setShares(list)
  }

  async function handleSubmitInvite(): Promise<void> {
    if (busy || loading) {
      return
    }
    const username = inviteUsername.trim()
    if (username === '') {
      setInviteError('Укажите имя пользователя.')
      return
    }
    setInviteError(null)
    setBusy(true)
    try {
      await createDocumentShare(documentId, {
        username,
        permission: invitePermission,
      })
      setInviteUsername('')
      await refreshShares()
    } catch (err) {
      setError(describeApiError(err))
    } finally {
      setBusy(false)
    }
  }

  async function handleTogglePermission(
    shareId: number,
    permission: SharePermission,
  ): Promise<void> {
    if (busy || loading) {
      return
    }
    setBusy(true)
    setError(null)
    try {
      await updateDocumentShare(documentId, shareId, { permission })
      await refreshShares()
    } catch (err) {
      setError(describeApiError(err))
    } finally {
      setBusy(false)
    }
  }

  async function handleRemove(shareId: number): Promise<void> {
    if (busy || loading) {
      return
    }
    setBusy(true)
    setError(null)
    try {
      await deleteDocumentShare(documentId, shareId)
      await refreshShares()
    } catch (err) {
      setError(describeApiError(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <DocumentShareDialogView
      documentTitle={documentTitle}
      shares={shares}
      loading={loading}
      error={error}
      busy={busy}
      inviteUsername={inviteUsername}
      invitePermission={invitePermission}
      inviteError={inviteError}
      onInviteUsernameChange={setInviteUsername}
      onInvitePermissionChange={setInvitePermission}
      onSubmitInvite={() => void handleSubmitInvite()}
      onTogglePermission={(shareId, permission) =>
        void handleTogglePermission(shareId, permission)
      }
      onRemove={(shareId) => void handleRemove(shareId)}
      onClose={onClose}
    />
  )
}