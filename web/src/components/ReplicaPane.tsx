import { useEffect, useRef, useState, type FormEvent } from 'react'

import {
  ApiError,
  createTextUtterance,
  deleteUtterance,
  describeApiError,
  proofreadDocument,
  reprocessDocument,
  retryUtterance,
} from '../api'
import {
  ScribeSocket,
  withDocumentMutation,
  type ScribeSocketSnapshot,
  type UploadCompleteEvent,
} from '../audio/scribeSocket'
import { useAudioUploads } from '../audio/useAudioUploads'
import { canEditDocumentAccess } from '../lib/access'
import {
  describeProofreadError,
  isProofreadInFlight,
} from '../lib/proofread'
import {
  describeReprocessError,
  isDocumentBusy,
} from '../lib/reprocess'
import {
  currentDocument,
  selectUtterance,
  setConnectionState,
  setCurrentDocument,
  type ConnectionState,
} from '../store'
import type { DocumentDetailOut, UtteranceOut } from '../types'
import { AudioUploadButton, AudioUploadList } from './AudioUploads'
import { Icon } from './Icon'
import { RecordControls } from './RecordControls'
import { ReplicaItem } from './ReplicaItem'

export interface ReplicaPaneProps {
  document: DocumentDetailOut | null
  utterances: UtteranceOut[]
  selectedUtteranceId: number | null
  onSelectUtterance?: (id: number | null) => void
  connectionState?: ConnectionState
}

export interface ProofreadActionProps {
  disabled: boolean
  pending: boolean
  onProofread: () => void
}

export function ProofreadAction({
  disabled,
  pending,
  onProofread,
}: ProofreadActionProps) {
  return (
    <button
      type="button"
      className="btn btn--icon proofread-action__button"
      disabled={disabled}
      aria-busy={pending || undefined}
      title="Вычитать документ"
      aria-label="Вычитать документ"
      onClick={onProofread}
    >
      <Icon name="file-check" />
    </button>
  )
}

export interface ReprocessActionProps {
  disabled: boolean
  pending: boolean
  onReprocess: () => void
}

export function ReprocessAction({
  disabled,
  pending,
  onReprocess,
}: ReprocessActionProps) {
  return (
    <button
      type="button"
      className="btn btn--icon reprocess-action__button"
      disabled={disabled}
      aria-busy={pending || undefined}
      title="Повторная обработка: заново обработать все реплики текущим промптом и моделью"
      aria-label="Повторная обработка"
      onClick={onReprocess}
    >
      <Icon name="refresh" />
    </button>
  )
}

function describeReprocessRequestError(err: unknown): string {
  if (err instanceof ApiError) {
    if (
      err.code === 'document_busy' ||
      err.code === 'nothing_to_reprocess'
    ) {
      return describeReprocessError(err.code)
    }
    return describeApiError(err)
  }
  return describeReprocessError(null)
}

function describeProofreadRequestError(err: unknown): string {
  if (err instanceof ApiError) {
    if (
      err.code === 'proofread_in_progress' ||
      err.code === 'document_empty' ||
      err.code === 'doc_too_large'
    ) {
      return describeProofreadError(err.code)
    }
    return describeApiError(err)
  }
  return describeProofreadError(null)
}

const TERMINAL_UTTERANCE_STATUSES = new Set(['applied', 'noop', 'failed'])

function fallbackSnapshot(connection: ConnectionState): ScribeSocketSnapshot {
  return {
    connection,
    ready: false,
    recording: false,
    inputSource: 'microphone',
    documentRecording: false,
    documentPaused: false,
    activeSessions: 0,
    pausedSessions: 0,
    ownedRecording: false,
    ownedPaused: false,
    sessionId: null,
    paused: false,
    desiredRecording: false,
    desiredPaused: false,
    starting: false,
    stopPending: false,
    speech: false,
    lostBytes: 0,
    lostSeconds: 0,
    error: null,
    errorCode: null,
  }
}

export function ReplicaPane({
  document,
  utterances,
  selectedUtteranceId,
  onSelectUtterance,
  connectionState = 'disconnected',
}: ReplicaPaneProps) {
  const documentId = document?.id ?? null
  const canEdit = canEditDocumentAccess(document?.access)
  const managerRef = useRef<ScribeSocket | null>(null)
  const mountedRef = useRef(true)
  const listRef = useRef<HTMLDivElement>(null)
  const textAreaRef = useRef<HTMLTextAreaElement>(null)
  const nearBottomRef = useRef(true)
  const lastItemKeyRef = useRef('')
  const [snapshot, setSnapshot] = useState<ScribeSocketSnapshot | null>(null)
  const [retryingIds, setRetryingIds] = useState<Set<number>>(() => new Set())
  const [retryErrors, setRetryErrors] = useState<Record<number, string>>({})
  const [deletingIds, setDeletingIds] = useState<Set<number>>(() => new Set())
  const [deleteErrors, setDeleteErrors] = useState<Record<number, string>>({})
  const proofreadLockRef = useRef(false)
  const proofreadRequestRef = useRef(0)
  const [proofreadPending, setProofreadPending] = useState(false)
  const [proofreadError, setProofreadError] = useState<string | null>(null)
  const reprocessLockRef = useRef(false)
  const reprocessRequestRef = useRef(0)
  const [reprocessPending, setReprocessPending] = useState(false)
  const [reprocessError, setReprocessError] = useState<string | null>(null)
  const textSubmitLockRef = useRef(false)
  const textRequestRef = useRef(0)
  const [textDialogOpen, setTextDialogOpen] = useState(false)
  const [textDraft, setTextDraft] = useState('')
  const [textSubmitPending, setTextSubmitPending] = useState(false)
  const [textSubmitError, setTextSubmitError] = useState<string | null>(null)
  const uploadCompleteHandlerRef = useRef<
    ((event: UploadCompleteEvent) => void) | null
  >(null)
  const uploads = useAudioUploads(documentId, () => managerRef.current)

  useEffect(() => {
    uploadCompleteHandlerRef.current = uploads.handleUploadComplete
  }, [uploads.handleUploadComplete])

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
    }
  }, [])

  useEffect(() => {
    setRetryingIds(new Set())
    setRetryErrors({})
    setDeletingIds(new Set())
    setDeleteErrors({})
    proofreadRequestRef.current += 1
    proofreadLockRef.current = false
    setProofreadPending(false)
    setProofreadError(null)
    reprocessRequestRef.current += 1
    reprocessLockRef.current = false
    setReprocessPending(false)
    setReprocessError(null)
    textRequestRef.current += 1
    textSubmitLockRef.current = false
    setTextDialogOpen(false)
    setTextDraft('')
    setTextSubmitPending(false)
    setTextSubmitError(null)
    nearBottomRef.current = true
    lastItemKeyRef.current = ''
  }, [documentId])

  useEffect(() => {
    if (documentId === null) {
      setSnapshot(null)
      setConnectionState('disconnected')
      return
    }
    setSnapshot(null)
    const manager = new ScribeSocket(documentId, {
      heartbeatMs: 25_000,
      onUploadComplete: (event) => {
        uploadCompleteHandlerRef.current?.(event)
      },
    })
    managerRef.current = manager
    const unsubscribe = manager.subscribe((next) => {
      setSnapshot(next)
      setConnectionState(next.connection)
    })
    manager.connect()
    return () => {
      unsubscribe()
      manager.dispose()
      if (managerRef.current === manager) {
        managerRef.current = null
        setConnectionState('disconnected')
      }
    }
  }, [documentId])

  const sortedUtterances = [...utterances].sort((a, b) => a.seq - b.seq)
  const lastUtterance =
    sortedUtterances.length > 0
      ? sortedUtterances[sortedUtterances.length - 1]
      : null
  const lastItemKey = lastUtterance
    ? `${lastUtterance.id}:${lastUtterance.seq}`
    : ''
  const documentBusy = isDocumentBusy(utterances)

  useEffect(() => {
    const el = listRef.current
    if (!el) {
      return
    }
    if (lastItemKey === lastItemKeyRef.current) {
      return
    }
    const hadPrevious = lastItemKeyRef.current !== ''
    lastItemKeyRef.current = lastItemKey
    if (!lastItemKey) {
      return
    }
    if (!hadPrevious || nearBottomRef.current) {
      el.scrollTop = el.scrollHeight
      nearBottomRef.current = true
    }
  }, [lastItemKey])

  useEffect(() => {
    if (!textDialogOpen) {
      return
    }
    textAreaRef.current?.focus()
    function handleKeyDown(event: globalThis.KeyboardEvent): void {
      if (event.key === 'Escape' && !textSubmitPending) {
        resetTextDialog()
      }
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [textDialogOpen, textSubmitPending])

  function handleListScroll(): void {
    const el = listRef.current
    if (!el) {
      return
    }
    const distance = el.scrollHeight - el.scrollTop - el.clientHeight
    nearBottomRef.current = distance <= 80
  }

  function handleSelect(id: number): void {
    const next = selectedUtteranceId === id ? null : id
    if (onSelectUtterance) {
      onSelectUtterance(next)
    } else {
      selectUtterance(next)
    }
  }

  function resetTextDialog(): void {
    setTextDialogOpen(false)
    setTextDraft('')
    setTextSubmitError(null)
  }

  function openTextDialog(): void {
    if (!canEdit || textSubmitLockRef.current) {
      return
    }
    setTextDraft('')
    setTextSubmitError(null)
    setTextDialogOpen(true)
  }

  async function handleTextSubmit(
    event: FormEvent<HTMLFormElement>,
  ): Promise<void> {
    event.preventDefault()
    if (!canEdit || documentId === null || textSubmitLockRef.current) {
      return
    }
    const text = textDraft.trim()
    if (!text) {
      setTextSubmitError('Введите текст реплики.')
      return
    }
    const targetDocumentId = documentId
    const requestId = textRequestRef.current + 1
    textRequestRef.current = requestId
    textSubmitLockRef.current = true
    setTextSubmitPending(true)
    setTextSubmitError(null)
    try {
      const updated = await withDocumentMutation(targetDocumentId, () =>
        createTextUtterance(targetDocumentId, { text }),
      )
      if (currentDocument.get()?.id === targetDocumentId) {
        setCurrentDocument(updated)
        if (mountedRef.current && textRequestRef.current === requestId) {
          resetTextDialog()
        }
      }
    } catch (err) {
      if (
        mountedRef.current &&
        textRequestRef.current === requestId &&
        currentDocument.get()?.id === targetDocumentId
      ) {
        setTextSubmitError(describeApiError(err))
      }
    } finally {
      if (textRequestRef.current === requestId) {
        textSubmitLockRef.current = false
        if (mountedRef.current) {
          setTextSubmitPending(false)
        }
      }
    }
  }

  async function handleProofread(): Promise<void> {
    if (
      !canEdit ||
      documentId === null ||
      proofreadLockRef.current ||
      isProofreadInFlight(utterances)
    ) {
      return
    }
    const targetDocumentId = documentId
    const requestId = proofreadRequestRef.current + 1
    proofreadRequestRef.current = requestId
    proofreadLockRef.current = true
    setProofreadPending(true)
    setProofreadError(null)
    try {
      const updated = await withDocumentMutation(targetDocumentId, () =>
        proofreadDocument(targetDocumentId),
      )
      if (currentDocument.get()?.id === targetDocumentId) {
        setCurrentDocument(updated)
      }
    } catch (err) {
      if (
        mountedRef.current &&
        currentDocument.get()?.id === targetDocumentId
      ) {
        setProofreadError(describeProofreadRequestError(err))
      }
    } finally {
      if (proofreadRequestRef.current === requestId) {
        proofreadLockRef.current = false
        if (mountedRef.current) {
          setProofreadPending(false)
        }
      }
    }
  }

  async function handleReprocess(): Promise<void> {
    if (
      !canEdit ||
      documentId === null ||
      reprocessLockRef.current ||
      isDocumentBusy(utterances)
    ) {
      return
    }
    if (
      !window.confirm(
        'Повторно обработать все реплики текущим промптом и моделью? Документ будет возвращён к исходному состоянию и заново собран по репликам; прежние версии останутся в истории.',
      )
    ) {
      return
    }
    const targetDocumentId = documentId
    const requestId = reprocessRequestRef.current + 1
    reprocessRequestRef.current = requestId
    reprocessLockRef.current = true
    setReprocessPending(true)
    setReprocessError(null)
    try {
      const updated = await withDocumentMutation(targetDocumentId, () =>
        reprocessDocument(targetDocumentId),
      )
      if (currentDocument.get()?.id === targetDocumentId) {
        setCurrentDocument(updated)
      }
    } catch (err) {
      if (
        mountedRef.current &&
        currentDocument.get()?.id === targetDocumentId
      ) {
        setReprocessError(describeReprocessRequestError(err))
      }
    } finally {
      if (reprocessRequestRef.current === requestId) {
        reprocessLockRef.current = false
        if (mountedRef.current) {
          setReprocessPending(false)
        }
      }
    }
  }

  async function handleRetry(utterance: UtteranceOut): Promise<void> {
    if (!canEdit || documentId === null || retryingIds.has(utterance.id)) {
      return
    }
    const targetDocumentId = documentId
    setRetryingIds((previous) => {
      const next = new Set(previous)
      next.add(utterance.id)
      return next
    })
    setRetryErrors((previous) => {
      if (!(utterance.id in previous)) {
        return previous
      }
      const next = { ...previous }
      delete next[utterance.id]
      return next
    })
    try {
      const updated = await withDocumentMutation(targetDocumentId, () =>
        retryUtterance(targetDocumentId, utterance.id),
      )
      if (
        currentDocument.get()?.id === targetDocumentId
      ) {
        setCurrentDocument(updated)
      }
    } catch (err) {
      if (
        mountedRef.current &&
        currentDocument.get()?.id === targetDocumentId
      ) {
        setRetryErrors((previous) => ({
          ...previous,
          [utterance.id]: describeApiError(err),
        }))
      }
    } finally {
      if (mountedRef.current) {
        setRetryingIds((previous) => {
          const next = new Set(previous)
          next.delete(utterance.id)
          return next
        })
      }
    }
  }

  async function handleDelete(utterance: UtteranceOut): Promise<void> {
    if (!canEdit || documentId === null || deletingIds.has(utterance.id)) {
      return
    }
    if (
      !window.confirm(
        'Удалить последний шаг истории? Если он изменял документ, состояние будет откачено. Действие необратимо.',
      )
    ) {
      return
    }
    const targetDocumentId = documentId
    setDeletingIds((previous) => {
      const next = new Set(previous)
      next.add(utterance.id)
      return next
    })
    setDeleteErrors((previous) => {
      if (!(utterance.id in previous)) {
        return previous
      }
      const next = { ...previous }
      delete next[utterance.id]
      return next
    })
    try {
      const updated = await withDocumentMutation(targetDocumentId, () =>
        deleteUtterance(targetDocumentId, utterance.id),
      )
      if (currentDocument.get()?.id === targetDocumentId) {
        setCurrentDocument(updated)
      }
    } catch (err) {
      if (
        mountedRef.current &&
        currentDocument.get()?.id === targetDocumentId
      ) {
        setDeleteErrors((previous) => ({
          ...previous,
          [utterance.id]: describeApiError(err),
        }))
      }
    } finally {
      if (mountedRef.current) {
        setDeletingIds((previous) => {
          const next = new Set(previous)
          next.delete(utterance.id)
          return next
        })
      }
    }
  }

  if (!document || documentId === null) {
    return (
      <div className="pane-placeholder pane-placeholder--replica">
        <div className="placeholder-header">
          <h2>Реплики</h2>
          <span className="badge badge--muted">Нет документа</span>
        </div>
        <p>Выберите документ, чтобы увидеть журнал реплик и запись микрофона.</p>
      </div>
    )
  }

  const currentSnapshot = snapshot ?? fallbackSnapshot(connectionState)

  return (
    <div className="replica-pane">
      <RecordControls
        snapshot={currentSnapshot}
        canEdit={canEdit}
        onStart={() => {
          if (!canEdit) {
            return
          }
          void managerRef.current?.start()
        }}
        onPause={() => {
          if (canEdit) {
            managerRef.current?.pause()
          }
        }}
        onResume={() => {
          if (canEdit) {
            managerRef.current?.resume()
          }
        }}
        onStop={() => {
          if (canEdit) {
            managerRef.current?.stop()
          }
        }}
        uploadAction={
          <AudioUploadButton
            onFiles={(files) => {
              if (!canEdit) {
                return
              }
              uploads.addFiles(files)
            }}
          />
        }
        extraActions={
          <>
            <button
              type="button"
              className="btn btn--icon text-utterance-action__button"
              disabled={textSubmitPending}
              title="Добавить текстовую реплику"
              aria-label="Добавить текстовую реплику"
              onClick={openTextDialog}
            >
              <Icon name="pencil" />
            </button>
            <ProofreadAction
              disabled={
                proofreadPending || isProofreadInFlight(utterances)
              }
              pending={proofreadPending}
              onProofread={() => {
                void handleProofread()
              }}
            />
            <ReprocessAction
              disabled={reprocessPending || documentBusy}
              pending={reprocessPending}
              onReprocess={() => {
                void handleReprocess()
              }}
            />
          </>
        }
      />
      <AudioUploadList items={uploads.items} />
      {(proofreadError || reprocessError) && (
        <div className="replica-pane__action-errors">
          {proofreadError && (
            <div
              className="error-text proofread-action__error"
              role="alert"
            >
              {proofreadError}
            </div>
          )}
          {reprocessError && (
            <div
              className="error-text reprocess-action__error"
              role="alert"
            >
              {reprocessError}
            </div>
          )}
        </div>
      )}
      <div
        className="replica-list"
        ref={listRef}
        onScroll={handleListScroll}
        aria-label="Журнал реплик"
      >
        {sortedUtterances.length === 0 ? (
          <div className="empty-state replica-list__empty">
            Реплик пока нет. Начните запись с микрофона или загрузите аудиофайл.
          </div>
        ) : (
          <ul className="replica-list__items">
            {sortedUtterances.map((utterance) => (
              <ReplicaItem
                key={utterance.id}
                utterance={utterance}
                selected={utterance.id === selectedUtteranceId}
                retrying={retryingIds.has(utterance.id)}
                retryError={retryErrors[utterance.id] ?? null}
                deletable={
                  canEdit &&
                  lastUtterance?.id === utterance.id &&
                  TERMINAL_UTTERANCE_STATUSES.has(utterance.status) &&
                  !documentBusy
                }
                deleting={deletingIds.has(utterance.id)}
                deleteError={deleteErrors[utterance.id] ?? null}
                onSelect={handleSelect}
                onRetry={
                  canEdit
                    ? (item) => {
                        void handleRetry(item)
                      }
                    : undefined
                }
                onDelete={
                  canEdit
                    ? (item) => {
                        void handleDelete(item)
                      }
                    : undefined
                }
              />
            ))}
          </ul>
        )}
      </div>
      {textDialogOpen && canEdit && (
        <div
          className="modal-backdrop"
          role="presentation"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget && !textSubmitPending) {
              resetTextDialog()
            }
          }}
        >
          <div
            className="modal modal--text-utterance"
            role="dialog"
            aria-modal="true"
            aria-labelledby="text-utterance-title"
          >
            <div className="modal__header">
              <h2 id="text-utterance-title">Текстовая реплика</h2>
            </div>
            <div className="modal__body">
              <form
                id="text-utterance-form"
                onSubmit={(event) => {
                  void handleTextSubmit(event)
                }}
              >
                <label className="field text-utterance-dialog__field">
                  <span>Текст реплики</span>
                  <textarea
                    ref={textAreaRef}
                    value={textDraft}
                    onChange={(event) => setTextDraft(event.currentTarget.value)}
                    rows={9}
                    disabled={textSubmitPending}
                    placeholder="Введите текст, который нужно обработать как речь"
                  />
                </label>
              </form>
              {textSubmitError && (
                <div className="error-text" role="alert">
                  {textSubmitError}
                </div>
              )}
            </div>
            <div className="modal__footer">
              <button
                type="button"
                className="btn btn--ghost"
                onClick={resetTextDialog}
                disabled={textSubmitPending}
              >
                Отменить
              </button>
              <button
                type="submit"
                form="text-utterance-form"
                className="btn btn--primary"
                disabled={textSubmitPending || !textDraft.trim()}
              >
                {textSubmitPending ? 'Отправка…' : 'Отправить'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
