import { useEffect, useRef, useState, type ChangeEvent } from 'react'
import { useStore } from '@nanostores/react'

import { describeApiError } from '../api'
import {
  createDocumentAction,
  currentDocument,
  deleteDocumentAction,
  documentList,
  error as storeError,
  importDocumentAction,
  loading as storeLoading,
  openDocument,
  refreshDocumentList,
} from '../store'

export interface DocListProps {
  open: boolean
  onClose: () => void
}

const MAX_IMPORT_BYTES = 1024 * 1024
const MAX_IMPORT_CHARS = 1_000_000
const ACCEPTED_FILE_PATTERN = /\.(md|txt)$/i

function formatTimestamp(value: string): string {
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) {
    return ''
  }
  return date.toLocaleString('ru-RU', {
    day: '2-digit',
    month: '2-digit',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  })
}

function documentLabel(title: string | null): string {
  return title?.trim() ? title : 'Без названия'
}

export function DocList({ open, onClose }: DocListProps) {
  const docs = useStore(documentList)
  const current = useStore(currentDocument)
  const loading = useStore(storeLoading)
  const loadError = useStore(storeError)
  const [newTitle, setNewTitle] = useState('')
  const [busy, setBusy] = useState(false)
  const [actionError, setActionError] = useState<string | null>(null)
  const [confirmingDeleteId, setConfirmingDeleteId] = useState<number | null>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    if (!open) {
      return
    }
    setNewTitle('')
    setActionError(null)
    setConfirmingDeleteId(null)
    setBusy(false)
    void refreshDocumentList()
  }, [open])

  useEffect(() => {
    if (!open) {
      return
    }
    function handleKeyDown(event: globalThis.KeyboardEvent): void {
      if (event.key === 'Escape' && !busy && confirmingDeleteId === null) {
        onClose()
      }
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [open, busy, confirmingDeleteId, onClose])

  if (!open) {
    return null
  }

  async function handleCreate(): Promise<void> {
    const title = newTitle.trim()
    if (title.length > 200) {
      setActionError('Название слишком длинное (максимум 200 символов).')
      return
    }
    setBusy(true)
    setActionError(null)
    try {
      await createDocumentAction(title === '' ? null : title)
      setNewTitle('')
      onClose()
    } catch (err) {
      setActionError(describeApiError(err))
    } finally {
      setBusy(false)
    }
  }

  async function handleOpen(id: number): Promise<void> {
    setBusy(true)
    setActionError(null)
    try {
      const ok = await openDocument(id)
      if (ok) {
        onClose()
      }
    } finally {
      setBusy(false)
    }
  }

  async function handleDelete(id: number): Promise<void> {
    setBusy(true)
    setActionError(null)
    try {
      await deleteDocumentAction(id)
      setConfirmingDeleteId(null)
    } catch (err) {
      setActionError(describeApiError(err))
    } finally {
      setBusy(false)
    }
  }

  async function handleFileChange(event: ChangeEvent<HTMLInputElement>): Promise<void> {
    const input = event.currentTarget
    const file = input.files?.[0]
    input.value = ''
    if (!file) {
      return
    }
    setActionError(null)
    if (!ACCEPTED_FILE_PATTERN.test(file.name)) {
      setActionError('Можно импортировать только файлы .md и .txt.')
      return
    }
    if (file.size > MAX_IMPORT_BYTES) {
      setActionError('Файл больше 1 МБ — импорт невозможен.')
      return
    }
    setBusy(true)
    try {
      const buffer = await file.arrayBuffer()
      let text: string
      try {
        text = new TextDecoder('utf-8', { fatal: true }).decode(buffer)
      } catch {
        setActionError('Файл не является корректным UTF-8. Выберите текстовый файл в UTF-8.')
        return
      }
      if (text.length > MAX_IMPORT_CHARS) {
        setActionError('Файл содержит больше 1 000 000 символов.')
        return
      }
      await importDocumentAction(file.name, text)
      onClose()
    } catch (err) {
      setActionError(describeApiError(err))
    } finally {
      setBusy(false)
    }
  }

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
        className="modal modal--documents"
        role="dialog"
        aria-modal="true"
        aria-labelledby="doc-list-title"
      >
        <div className="modal__header">
          <h2 id="doc-list-title">Документы</h2>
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
          <div className="doc-list__create">
            <label className="field field--grow">
              <span>Название нового документа</span>
              <input
                type="text"
                value={newTitle}
                onChange={(event) => setNewTitle(event.currentTarget.value)}
                placeholder="Необязательно"
                onKeyDown={(event) => {
                  if (event.key === 'Enter') {
                    event.preventDefault()
                    void handleCreate()
                  }
                }}
                disabled={busy}
              />
            </label>
            <button
              type="button"
              className="btn btn--primary"
              onClick={() => void handleCreate()}
              disabled={busy}
            >
              Создать
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => fileInputRef.current?.click()}
              disabled={busy}
            >
              Импортировать .md/.txt
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept=".md,.txt,text/markdown,text/plain"
              hidden
              onChange={(event) => void handleFileChange(event)}
            />
          </div>
          <p className="hint">
            Импорт принимает файлы .md и .txt размером до 1 МБ в кодировке UTF-8.
          </p>

          {actionError && (
            <div className="error-text" role="alert">
              {actionError}
            </div>
          )}
          {loadError && (
            <div className="error-text" role="alert">
              {loadError}
            </div>
          )}

          {loading && docs.length === 0 && (
            <p className="muted">Загрузка документов…</p>
          )}
          {!loading && docs.length === 0 && (
            <p className="empty-state">
              Документов пока нет. Создайте новый документ или импортируйте файл
              .md/.txt.
            </p>
          )}

          <ul className="doc-list">
            {docs.map((doc) => {
              const isCurrent = current?.id === doc.id
              const isConfirming = confirmingDeleteId === doc.id
              const label = documentLabel(doc.title)
              return (
                <li
                  key={doc.id}
                  className={
                    isCurrent ? 'doc-list__item doc-list__item--active' : 'doc-list__item'
                  }
                >
                  <div className="doc-list__row">
                    <button
                      type="button"
                      className="doc-list__open"
                      onClick={() => void handleOpen(doc.id)}
                      disabled={busy}
                    >
                      <span className="doc-list__title">{label}</span>
                      <span className="doc-list__meta">
                        {isCurrent ? 'Открыт сейчас · ' : ''}
                        {formatTimestamp(doc.updated_at)}
                      </span>
                    </button>
                    <button
                      type="button"
                      className="btn btn--small btn--danger"
                      onClick={() => setConfirmingDeleteId(doc.id)}
                      disabled={busy || isConfirming}
                    >
                      Удалить
                    </button>
                  </div>
                  {isConfirming && (
                    <div className="confirm-inline" role="alert">
                      <span>
                        Удалить документ «{label}»? Это действие нельзя отменить.
                      </span>
                      <div className="confirm-inline__actions">
                        <button
                          type="button"
                          className="btn btn--small btn--danger"
                          onClick={() => void handleDelete(doc.id)}
                          disabled={busy}
                        >
                          Подтвердить удаление
                        </button>
                        <button
                          type="button"
                          className="btn btn--small btn--ghost"
                          onClick={() => setConfirmingDeleteId(null)}
                          disabled={busy}
                        >
                          Отмена
                        </button>
                      </div>
                    </div>
                  )}
                </li>
              )
            })}
          </ul>
        </div>
      </div>
    </div>
  )
}
