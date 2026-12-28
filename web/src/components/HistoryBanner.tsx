import { useEffect, useState } from 'react'

import { ApiError, describeApiError, restoreVersion } from '../api'
import { withDocumentMutation } from '../audio/scribeSocket'
import { selectUtterance, setCurrentDocument } from '../store'
import type { DocumentDetailOut, VersionOut } from '../types'

export interface HistoryBannerProps {
  document: DocumentDetailOut
  version: VersionOut
  canRestore?: boolean
  onReturn: () => void
  onRestored?: (updated: DocumentDetailOut) => void
}

export function HistoryBanner({
  document,
  version,
  canRestore = true,
  onReturn,
  onRestored,
}: HistoryBannerProps) {
  const [restoring, setRestoring] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    setError(null)
    setRestoring(false)
  }, [document.id, version.id])

  async function handleRestore(): Promise<void> {
    if (!canRestore || restoring) {
      return
    }
    const baseVersionId = document.head_version_id
    if (baseVersionId === null) {
      setError('Текущая версия документа недоступна.')
      return
    }
    setRestoring(true)
    setError(null)
    try {
      const updated = await withDocumentMutation(document.id, () =>
        restoreVersion(document.id, version.id, {
          base_version_id: baseVersionId,
        }),
      )
      setRestoring(false)
      if (onRestored) {
        onRestored(updated)
      } else {
        setCurrentDocument(updated)
        selectUtterance(null)
      }
    } catch (err) {
      setRestoring(false)
      if (err instanceof ApiError && err.status === 409) {
        setError(
          'Документ уже изменился. Вернитесь к текущей версии и обновите данные.',
        )
      } else {
        setError(describeApiError(err))
      }
    }
  }

  return (
    <div className="history-banner" role="status">
      <div className="history-banner__text">
        <strong>Историческая версия</strong>
        <span className="muted">
          {' '}
          №{version.seq} · только чтение
        </span>
      </div>
      <div className="history-banner__actions">
        <button
          type="button"
          className="btn btn--small"
          onClick={onReturn}
          disabled={restoring}
        >
          Вернуться к текущему
        </button>
        {canRestore && (
          <button
            type="button"
            className="btn btn--small btn--primary"
            onClick={() => void handleRestore()}
            disabled={restoring}
          >
            {restoring ? 'Восстановление…' : 'Восстановить эту версию'}
          </button>
        )}
      </div>
      {error && (
        <div className="error-text history-banner__error" role="alert">
          {error}
        </div>
      )}
    </div>
  )
}
