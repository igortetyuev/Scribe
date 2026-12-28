import { useEffect, useRef, useState, type KeyboardEvent } from 'react'

import { describeApiError } from '../api'
import { canEditDocumentAccess } from '../lib/access'
import { patchDocumentTitleAction } from '../store'
import type { DocumentAccess } from '../types'

export interface TitleEditorProps {
  docId: number
  title: string | null
  access?: DocumentAccess
}

export function TitleEditor({ docId, title, access }: TitleEditorProps) {
  const canEdit = canEditDocumentAccess(access)
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState(title ?? '')
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const submittingRef = useRef(false)

  useEffect(() => {
    setEditing(false)
    setDraft(title ?? '')
    setError(null)
    setSaving(false)
    submittingRef.current = false
  }, [docId])

  useEffect(() => {
    if (!editing) {
      setDraft(title ?? '')
    }
  }, [title, editing])

  function beginEdit(): void {
    if (!canEdit) {
      return
    }
    setDraft(title ?? '')
    setError(null)
    setEditing(true)
  }

  function cancel(): void {
    if (saving) {
      return
    }
    setDraft(title ?? '')
    setError(null)
    setEditing(false)
  }

  async function submit(): Promise<void> {
    if (!canEdit || submittingRef.current || saving) {
      return
    }
    const trimmed = draft.trim()
    const nextTitle = trimmed === '' ? null : trimmed
    const currentTitle = title?.trim() ? title.trim() : null
    if (nextTitle === currentTitle) {
      setEditing(false)
      setError(null)
      return
    }
    submittingRef.current = true
    setSaving(true)
    setError(null)
    try {
      await patchDocumentTitleAction(docId, nextTitle)
      setEditing(false)
    } catch (err) {
      setError(describeApiError(err))
    } finally {
      submittingRef.current = false
      setSaving(false)
    }
  }

  function handleKeyDown(event: KeyboardEvent<HTMLInputElement>): void {
    if (event.key === 'Enter') {
      event.preventDefault()
      void submit()
    } else if (event.key === 'Escape') {
      event.preventDefault()
      cancel()
    }
  }

  return (
    <div className="title-editor">
      {editing && canEdit ? (
        <div className="title-editor__edit">
          <input
            className="title-editor__input"
            aria-label="Название документа"
            value={draft}
            onChange={(event) => setDraft(event.currentTarget.value)}
            onKeyDown={handleKeyDown}
            onBlur={() => {
              if (!saving) {
                void submit()
              }
            }}
            autoFocus
            disabled={saving}
            aria-invalid={error ? true : undefined}
          />
          <button
            type="button"
            className="btn btn--small"
            onMouseDown={(event) => event.preventDefault()}
            onClick={() => void submit()}
            disabled={saving}
          >
            Сохранить
          </button>
          <button
            type="button"
            className="btn btn--small btn--ghost"
            onMouseDown={(event) => event.preventDefault()}
            onClick={cancel}
            disabled={saving}
          >
            Отмена
          </button>
        </div>
      ) : canEdit ? (
        <button
          type="button"
          className="title-editor__display"
          onClick={beginEdit}
          title="Нажмите, чтобы изменить название"
        >
          {title?.trim() ? title : 'Без названия'}
        </button>
      ) : (
        <span className="title-editor__display title-editor__display--readonly">
          {title?.trim() ? title : 'Без названия'}
        </span>
      )}
      {error && (
        <div className="error-text title-editor__error" role="alert">
          {error}
        </div>
      )}
    </div>
  )
}
