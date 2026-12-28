import { useCallback, useEffect, useRef, useState } from 'react'

import {
  ApiError,
  createManualOp,
  describeApiError,
  exportDocument,
  getDocument,
  putDocumentContent,
} from '../api'
import { withDocumentMutation } from '../audio/scribeSocket'
import { canEditDocumentAccess } from '../lib/access'
import { openEditLease } from '../lib/editLease'
import type { TextSelection, ToolbarTransform } from '../lib/mdToolbar'
import { saveMarkdownFile } from '../lib/save'
import {
  selectUtterance as selectUtteranceStore,
  setCurrentDocument,
  setViewMode as setViewModeStore,
  type ViewMode,
} from '../store'
import type {
  Block,
  DocumentDetailOut,
  UtteranceOut,
  VersionOut,
} from '../types'
import { BlockView } from './BlockView'
import { HistoryBanner } from './HistoryBanner'
import { Icon } from './Icon'
import { MdEditor, type MdEditorHandle } from './MdEditor'
import { Toolbar } from './Toolbar'

export interface DocumentPaneProps {
  document: DocumentDetailOut | null
  selectedUtteranceId: number | null
  viewMode: ViewMode
  loading?: boolean
  error?: string | null
  onViewModeChange?: (mode: ViewMode) => void
  onSelectUtterance?: (id: number | null) => void
  onDocumentUpdated?: (document: DocumentDetailOut) => void
}

function isAbortError(err: unknown): boolean {
  if (typeof DOMException !== 'undefined' && err instanceof DOMException) {
    return err.name === 'AbortError'
  }
  return (
    typeof err === 'object' &&
    err !== null &&
    'name' in err &&
    (err as { name?: unknown }).name === 'AbortError'
  )
}

function isHeadMovedError(err: unknown): boolean {
  return (
    err instanceof ApiError &&
    err.status === 409 &&
    (err.code === 'head_moved' || err.code === null)
  )
}

function describeSaveError(err: unknown): string {
  if (err instanceof ApiError) {
    if (isHeadMovedError(err)) {
      return 'Документ уже изменился. Выберите «Перезаписать» или «Отмена».'
    }
    if (err.code === 'invalid_operation') {
      return 'Операция отклонена: блок мог быть изменён или удалён.'
    }
  }
  return describeApiError(err)
}

function collectHighlightedBlockIds(
  utterance: UtteranceOut | null,
): Set<string> {
  const ids = new Set<string>()
  if (!utterance) {
    return ids
  }
  for (const edit of utterance.edits) {
    const op = edit.op
    if (typeof op.id === 'string') {
      ids.add(op.id)
    }
    if (Array.isArray(op.ids)) {
      for (const value of op.ids) {
        if (typeof value === 'string') {
          ids.add(value)
        }
      }
    }
    if (typeof op.before_id === 'string') {
      ids.add(op.before_id)
    }
  }
  return ids
}

interface BlockEditorProps {
  documentId: number
  block: Block
  currentHeadId: number | null
  canEdit: boolean
  onDocumentUpdated: (updated: DocumentDetailOut) => void
  onClose: () => void
  onDirtyChange: (dirty: boolean) => void
}

function BlockEditor({
  documentId,
  block,
  currentHeadId,
  canEdit,
  onDocumentUpdated,
  onClose,
  onDirtyChange,
}: BlockEditorProps) {
  const [draft, setDraft] = useState(block.md)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [conflict, setConflict] = useState(false)
  const [, setSelection] = useState<TextSelection>({ from: 0, to: 0 })
  const editorRef = useRef<MdEditorHandle | null>(null)
  const initialHeadIdRef = useRef(currentHeadId)

  useEffect(() => {
    onDirtyChange(draft !== block.md)
  }, [draft, block.md, onDirtyChange])

  useEffect(() => {
    return () => {
      onDirtyChange(false)
    }
  }, [onDirtyChange])

  function applyTransform(transform: ToolbarTransform): void {
    editorRef.current?.applyTransform(transform)
  }

  function handleCancel(): void {
    if (saving) {
      return
    }
    if (conflict) {
      setConflict(false)
      return
    }
    onClose()
  }

  async function handleSave(): Promise<void> {
    if (!canEdit || saving || conflict) {
      return
    }
    if (draft === block.md) {
      onClose()
      return
    }
    const baseVersionId = initialHeadIdRef.current
    if (baseVersionId === null) {
      setError('Текущая версия документа недоступна.')
      return
    }
    setSaving(true)
    setError(null)
    try {
      const updated = await withDocumentMutation(documentId, () =>
        createManualOp(documentId, {
          op: 'replace',
          id: block.id,
          md: draft,
          base_version_id: baseVersionId,
        }),
      )
      setSaving(false)
      onDocumentUpdated(updated)
      onClose()
    } catch (err) {
      setSaving(false)
      if (isHeadMovedError(err)) {
        setConflict(true)
      } else {
        setError(describeSaveError(err))
      }
    }
  }

  async function handleOverwrite(): Promise<void> {
    if (!canEdit || saving) {
      return
    }
    setSaving(true)
    setError(null)
    setConflict(false)
    try {
      const fresh = await getDocument(documentId)
      const headId = fresh.head_version_id ?? fresh.head_version?.id ?? null
      if (headId === null) {
        setSaving(false)
        setError('Текущая версия документа недоступна.')
        return
      }
      const updated = await withDocumentMutation(documentId, () =>
        createManualOp(documentId, {
          op: 'replace',
          id: block.id,
          md: draft,
          base_version_id: headId,
        }),
      )
      setSaving(false)
      onDocumentUpdated(updated)
      onClose()
    } catch (err) {
      setSaving(false)
      if (isHeadMovedError(err)) {
        setConflict(true)
      } else {
        setError(describeSaveError(err))
      }
    }
  }

  const disabled = saving || conflict || !canEdit

  return (
    <div className="doc-block-editor">
      <div className="doc-block-editor__header">
        <span className="muted">
          {canEdit
            ? 'Редактирование блока · Ctrl/⌘+Enter — сохранить'
            : 'Блок доступен только для чтения'}
        </span>
      </div>
      <Toolbar onTransform={applyTransform} disabled={disabled} />
      <MdEditor
        ref={editorRef}
        value={draft}
        onChange={(nextValue) => {
          setDraft(nextValue)
          if (error) {
            setError(null)
          }
        }}
        onSelectionChange={setSelection}
        readOnly={disabled}
        autoFocus
        ariaLabel="Редактор блока markdown"
        placeholder="Текст блока в markdown"
        onSave={() => void handleSave()}
        onCancel={handleCancel}
      />
      {conflict && canEdit && (
        <div className="conflict-banner" role="alertdialog" aria-label="Конфликт версий">
          <span>
            Документ уже изменился. Перезаписать изменения в этом блоке?
          </span>
          <div className="conflict-banner__actions">
            <button
              type="button"
              className="btn btn--small btn--danger"
              onClick={() => void handleOverwrite()}
              disabled={saving}
            >
              Перезаписать
            </button>
            <button
              type="button"
              className="btn btn--small"
              onClick={() => setConflict(false)}
              disabled={saving}
            >
              Отмена
            </button>
          </div>
        </div>
      )}
      {error && (
        <div className="error-text" role="alert">
          {error}
        </div>
      )}
      <div className="doc-block-editor__actions">
        {canEdit && (
          <button
            type="button"
            className="btn btn--small btn--primary"
            onClick={() => void handleSave()}
            disabled={disabled}
          >
            {saving ? 'Сохранение…' : 'Сохранить'}
          </button>
        )}
        <button
          type="button"
          className="btn btn--small btn--ghost"
          onClick={handleCancel}
          disabled={saving || (conflict && canEdit)}
        >
          Отмена
        </button>
      </div>
    </div>
  )
}

function DocumentView({
  document,
  selectedUtteranceId,
  viewMode,
  loading,
  error,
  onViewModeChange,
  onSelectUtterance,
  onDocumentUpdated,
}: DocumentPaneProps & { document: DocumentDetailOut }) {
  const [editingBlockId, setEditingBlockId] = useState<string | null>(null)
  const [blockDirty, setBlockDirty] = useState(false)
  const [rawHeadText, setRawHeadText] = useState('')
  const [rawHeadBaseline, setRawHeadBaseline] = useState('')
  const [rawHeadDirty, setRawHeadDirty] = useState(false)
  const [rawHeadLoaded, setRawHeadLoaded] = useState(false)
  const [rawHeadBaseVersionId, setRawHeadBaseVersionId] = useState<
    number | null
  >(null)
  const [rawHeadLoading, setRawHeadLoading] = useState(false)
  const [rawHeadError, setRawHeadError] = useState<string | null>(null)
  const [rawHistText, setRawHistText] = useState('')
  const [rawHistLoadedVersionId, setRawHistLoadedVersionId] = useState<
    number | null
  >(null)
  const [rawHistLoading, setRawHistLoading] = useState(false)
  const [rawHistError, setRawHistError] = useState<string | null>(null)
  const [rawSaving, setRawSaving] = useState(false)
  const [rawSaveError, setRawSaveError] = useState<string | null>(null)
  const [rawConflict, setRawConflict] = useState<{ markdown: string } | null>(
    null,
  )
  const [rawReloadToken, setRawReloadToken] = useState(0)
  const [leaseError, setLeaseError] = useState<string | null>(null)
  const [leaseEpoch, setLeaseEpoch] = useState(0)
  const [localSaving, setLocalSaving] = useState(false)
  const [localSaveError, setLocalSaveError] = useState<string | null>(null)
  const [localSaveNotice, setLocalSaveNotice] = useState<string | null>(null)
  const [, setRawSelection] = useState<TextSelection>({ from: 0, to: 0 })
  const rawEditorRef = useRef<MdEditorHandle | null>(null)

  const changeViewMode = useCallback(
    (mode: ViewMode) => {
      if (onViewModeChange) {
        onViewModeChange(mode)
      } else {
        setViewModeStore(mode)
      }
    },
    [onViewModeChange],
  )

  const changeSelection = useCallback(
    (id: number | null) => {
      if (onSelectUtterance) {
        onSelectUtterance(id)
      } else {
        selectUtteranceStore(id)
      }
    },
    [onSelectUtterance],
  )

  const applyDocumentUpdate = useCallback(
    (updated: DocumentDetailOut) => {
      if (onDocumentUpdated) {
        onDocumentUpdated(updated)
      } else {
        setCurrentDocument(updated)
      }
    },
    [onDocumentUpdated],
  )

  const headVersion: VersionOut | null =
    document.head_version ??
    document.versions.find((version) => version.id === document.head_version_id) ??
    null
  const selectedUtterance =
    selectedUtteranceId !== null
      ? (document.utterances.find(
          (utterance) => utterance.id === selectedUtteranceId,
        ) ?? null)
      : null
  const selectedVersion =
    selectedUtterance && selectedUtterance.version_id !== null
      ? (document.versions.find(
          (version) => version.id === selectedUtterance.version_id,
        ) ?? null)
      : null
  const displayedVersion = selectedVersion ?? headVersion
  const isHistorical =
    displayedVersion !== null &&
    (headVersion === null || displayedVersion.id !== headVersion.id)
  const blocks = displayedVersion?.content?.blocks ?? []
  const currentHeadId = document.head_version_id ?? headVersion?.id ?? null
  const canEditByAccess = canEditDocumentAccess(document.access)
  const canEditDocument =
    canEditByAccess &&
    !isHistorical &&
    displayedVersion !== null &&
    currentHeadId !== null
  const highlightedIds = collectHighlightedBlockIds(selectedUtterance)
  const editingBlock =
    !isHistorical && editingBlockId !== null
      ? (blocks.find((block) => block.id === editingBlockId) ?? null)
      : null
  const blockIdsKey = blocks.map((block) => block.id).join('\u0001')

  useEffect(() => {
    if (editingBlockId === null) {
      return
    }
    if (isHistorical || !blocks.some((block) => block.id === editingBlockId)) {
      setEditingBlockId(null)
      setBlockDirty(false)
    }
    // blockIdsKey tracks the block set for the displayed immutable version.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [editingBlockId, isHistorical, blockIdsKey])

  useEffect(() => {
    if (viewMode !== 'raw' || isHistorical || !displayedVersion) {
      return
    }
    const targetVersionId = displayedVersion.id
    if (
      rawHeadLoaded &&
      (rawHeadDirty || rawHeadBaseVersionId === targetVersionId)
    ) {
      return
    }
    let cancelled = false
    const controller = new AbortController()
    setRawHeadLoading(true)
    setRawHeadError(null)
    exportDocument(document.id, targetVersionId, controller.signal).then(
      (text) => {
        if (cancelled) {
          return
        }
        setRawHeadText(text)
        setRawHeadBaseline(text)
        setRawHeadBaseVersionId(targetVersionId)
        setRawHeadLoaded(true)
        setRawHeadDirty(false)
        setRawHeadLoading(false)
      },
      (err: unknown) => {
        if (cancelled || isAbortError(err)) {
          return
        }
        setRawHeadError(describeApiError(err))
        setRawHeadLoading(false)
      },
    )
    return () => {
      cancelled = true
      controller.abort()
    }
  }, [
    viewMode,
    isHistorical,
    displayedVersion?.id,
    rawHeadLoaded,
    rawHeadDirty,
    rawHeadBaseVersionId,
    rawReloadToken,
    document.id,
  ])

  useEffect(() => {
    if (viewMode !== 'raw' || !isHistorical || !displayedVersion) {
      return
    }
    if (rawHistLoadedVersionId === displayedVersion.id) {
      return
    }
    let cancelled = false
    const controller = new AbortController()
    setRawHistLoading(true)
    setRawHistError(null)
    exportDocument(document.id, displayedVersion.id, controller.signal).then(
      (text) => {
        if (cancelled) {
          return
        }
        setRawHistText(text)
        setRawHistLoadedVersionId(displayedVersion.id)
        setRawHistLoading(false)
      },
      (err: unknown) => {
        if (cancelled || isAbortError(err)) {
          return
        }
        setRawHistError(describeApiError(err))
        setRawHistLoading(false)
      },
    )
    return () => {
      cancelled = true
      controller.abort()
    }
  }, [
    viewMode,
    isHistorical,
    displayedVersion?.id,
    rawHistLoadedVersionId,
    rawReloadToken,
    document.id,
  ])

  // The interpreted lease key includes the current edit capability so a
  // downgrade to view closes the lease instead of keeping it alive.
  const leaseSessionKey =
    viewMode === 'interpreted'
      ? canEditDocument && editingBlock
        ? `block:${editingBlock.id}`
        : null
      : canEditDocument
        ? `raw:${document.id}`
        : null

  useEffect(() => {
    setLeaseError(null)
    if (!leaseSessionKey) {
      return
    }
    let disposed = false
    const controller = openEditLease(document.id, {
      onError: (message) => {
        if (!disposed) {
          setLeaseError(message)
        }
      },
    })
    return () => {
      disposed = true
      void controller.release()
    }
  }, [document.id, leaseSessionKey, leaseEpoch])

  function closeBlockEditor(): void {
    setEditingBlockId(null)
    setBlockDirty(false)
  }

  function beginBlockEdit(blockId: string): void {
    if (!canEditDocument || editingBlock !== null) {
      return
    }
    setBlockDirty(false)
    setEditingBlockId(blockId)
  }

  function handleViewModeChange(nextMode: ViewMode): void {
    if (nextMode === viewMode) {
      return
    }
    if (nextMode === 'raw' && editingBlock !== null) {
      if (
        blockDirty &&
        typeof window !== 'undefined' &&
        !window.confirm('Закрыть редактор блока без сохранения изменений?')
      ) {
        return
      }
      closeBlockEditor()
    }
    setLocalSaveError(null)
    setLocalSaveNotice(null)
    changeViewMode(nextMode)
  }

  function handleRawEditorChange(nextValue: string): void {
    setRawHeadText(nextValue)
    setRawHeadDirty(nextValue !== rawHeadBaseline)
    if (rawSaveError) {
      setRawSaveError(null)
    }
  }

  function discardRawChanges(): void {
    setRawHeadText(rawHeadBaseline)
    setRawHeadDirty(false)
    setRawSaveError(null)
    setRawConflict(null)
  }

  function finishRawSave(
    updated: DocumentDetailOut,
    markdown: string,
  ): void {
    applyDocumentUpdate(updated)
    setRawHeadText(markdown)
    setRawHeadBaseline(markdown)
    setRawHeadBaseVersionId(
      updated.head_version_id ?? updated.head_version?.id ?? null,
    )
    setRawHeadLoaded(true)
    setRawHeadDirty(false)
    setRawHeadLoading(false)
    setRawHeadError(null)
    setRawSaveError(null)
    setRawConflict(null)
    // The raw editor stays open; close the old lease and open a fresh one.
    setLeaseEpoch((value) => value + 1)
  }

  async function performRawSave(
    markdown: string,
    baseVersionId: number,
  ): Promise<void> {
    const updated = await withDocumentMutation(document.id, () =>
      putDocumentContent(document.id, {
        markdown,
        base_version_id: baseVersionId,
      }),
    )
    finishRawSave(updated, markdown)
  }

  async function handleRawSave(): Promise<void> {
    if (!canEditByAccess || rawSaving || isHistorical || !displayedVersion) {
      return
    }
    const markdown = rawHeadText
    if (markdown === rawHeadBaseline) {
      setRawHeadDirty(false)
      setRawSaveError(null)
      setRawConflict(null)
      return
    }
    if (rawHeadBaseVersionId === null) {
      setRawSaveError('Текущая версия документа недоступна.')
      return
    }
    setRawSaving(true)
    setRawSaveError(null)
    try {
      await performRawSave(markdown, rawHeadBaseVersionId)
    } catch (err) {
      if (isHeadMovedError(err)) {
        setRawConflict({ markdown })
      } else {
        setRawSaveError(describeSaveError(err))
      }
    } finally {
      setRawSaving(false)
    }
  }

  async function handleRawOverwrite(): Promise<void> {
    if (!canEditByAccess || !rawConflict || rawSaving) {
      return
    }
    const markdown = rawConflict.markdown
    setRawSaving(true)
    setRawSaveError(null)
    try {
      const fresh = await getDocument(document.id)
      const headId = fresh.head_version_id ?? fresh.head_version?.id ?? null
      if (headId === null) {
        setRawConflict(null)
        setRawSaveError('Текущая версия документа недоступна.')
        return
      }
      await performRawSave(markdown, headId)
    } catch (err) {
      if (isHeadMovedError(err)) {
        setRawConflict({ markdown })
        setRawSaveError('Документ снова изменился. Повторите перезапись.')
      } else {
        setRawConflict(null)
        setRawSaveError(describeSaveError(err))
      }
    } finally {
      setRawSaving(false)
    }
  }

  async function handleLocalSave(): Promise<void> {
    if (localSaving) {
      return
    }
    setLocalSaveError(null)
    setLocalSaveNotice(null)
    if (!displayedVersion) {
      setLocalSaveError('Версия документа недоступна.')
      return
    }
    setLocalSaving(true)
    try {
      let markdown: string
      if (viewMode === 'raw') {
        if (isHistorical) {
          if (
            rawHistError ||
            rawHistLoadedVersionId !== displayedVersion.id
          ) {
            setLocalSaveError(
              rawHistError ?? 'Markdown ещё не загружен.',
            )
            return
          }
          markdown = rawHistText
        } else {
          if (rawHeadError || !rawHeadLoaded) {
            setLocalSaveError(rawHeadError ?? 'Markdown ещё не загружен.')
            return
          }
          markdown = rawHeadText
        }
      } else {
        markdown = await exportDocument(document.id, displayedVersion.id)
      }
      const result = await saveMarkdownFile(document.title, markdown)
      if (result.status === 'saved') {
        setLocalSaveNotice(`Файл сохранён: ${result.filename}`)
      } else if (result.status === 'error') {
        setLocalSaveError(result.message)
      }
    } catch (err) {
      setLocalSaveError(
        `Не удалось получить markdown документа: ${describeApiError(err)}`,
      )
    } finally {
      setLocalSaving(false)
    }
  }

  function handleRestored(updated: DocumentDetailOut): void {
    applyDocumentUpdate(updated)
    changeSelection(null)
    closeBlockEditor()
    setRawConflict(null)
    setRawSaveError(null)
  }

  return (
    <div className="document-pane">
      <div className="doc-toolbar">
        <div
          className="doc-view-toggle"
          role="group"
          aria-label="Режим просмотра документа"
        >
          <button
            type="button"
            className={`btn btn--small${
              viewMode === 'interpreted' ? ' btn--primary' : ''
            }`}
            aria-pressed={viewMode === 'interpreted'}
            title="Интерпретированный"
            aria-label="Интерпретированный"
            onClick={() => handleViewModeChange('interpreted')}
          >
            <Icon name="eye" size={15} />
          </button>
          <button
            type="button"
            className={`btn btn--small${
              viewMode === 'raw' ? ' btn--primary' : ''
            }`}
            aria-pressed={viewMode === 'raw'}
            title="Исходный markdown"
            aria-label="Исходный markdown"
            onClick={() => handleViewModeChange('raw')}
          >
            <Icon name="code" size={15} />
          </button>
        </div>
        <div className="doc-toolbar__actions">
          <button
            type="button"
            className="btn btn--small btn--icon"
            onClick={() => void handleLocalSave()}
            disabled={localSaving || !displayedVersion}
            title={localSaving ? 'Сохранение…' : 'Сохранить .md'}
            aria-label={localSaving ? 'Сохранение…' : 'Сохранить .md'}
          >
            <Icon name={localSaving ? 'loader' : 'download'} size={15} />
          </button>
        </div>
      </div>

      {loading && <div className="muted doc-status">Загрузка документа…</div>}
      {error && (
        <div className="error-text doc-alert" role="alert">
          {error}
        </div>
      )}
      {isHistorical && displayedVersion && (
        <HistoryBanner
          document={document}
          version={displayedVersion}
          canRestore={canEditByAccess}
          onReturn={() => changeSelection(null)}
          onRestored={handleRestored}
        />
      )}
      {leaseError && (
        <div className="error-text doc-alert" role="alert">
          {leaseError}
        </div>
      )}
      {localSaveError && (
        <div className="error-text doc-alert" role="alert">
          {localSaveError}
        </div>
      )}
      {localSaveNotice && (
        <div className="success-text doc-alert">{localSaveNotice}</div>
      )}

      {!displayedVersion ? (
        <div className="error-text doc-alert" role="alert">
          Версия документа недоступна.
        </div>
      ) : viewMode === 'interpreted' ? (
        <div className="doc-interpreted">
          {isHistorical && (
            <div className="muted doc-readonly-note">
              Историческая версия доступна только для чтения.
            </div>
          )}
          {blocks.length === 0 && editingBlock === null && (
            <div className="empty-state">
              {canEditByAccess
                ? 'Документ пуст. Переключитесь в режим исходного markdown, чтобы добавить текст.'
                : 'Документ пуст.'}
            </div>
          )}
          {blocks.map((block) => {
            if (editingBlock && block.id === editingBlock.id) {
              return (
                <BlockEditor
                  key={block.id}
                  documentId={document.id}
                  block={block}
                  currentHeadId={currentHeadId}
                  canEdit={canEditByAccess}
                  onDocumentUpdated={applyDocumentUpdate}
                  onClose={closeBlockEditor}
                  onDirtyChange={setBlockDirty}
                />
              )
            }
            return (
              <BlockView
                key={block.id}
                block={block}
                highlighted={highlightedIds.has(block.id)}
                editable={canEditDocument && editingBlock === null}
                onClick={() => beginBlockEdit(block.id)}
              />
            )
          })}
        </div>
      ) : (
        <div className="doc-raw">
          {isHistorical ? (
            rawHistError ? (
              <div className="error-text doc-alert" role="alert">
                <span>
                  Не удалось загрузить markdown версии: {rawHistError}
                </span>
                <button
                  type="button"
                  className="btn btn--small"
                  onClick={() => setRawReloadToken((value) => value + 1)}
                >
                  Повторить
                </button>
              </div>
            ) : rawHistLoadedVersionId !== displayedVersion.id ||
              rawHistLoading ? (
              <div className="muted doc-status">Загрузка markdown…</div>
            ) : (
              <>
                <Toolbar onTransform={() => undefined} disabled />
                <MdEditor
                  ref={rawEditorRef}
                  value={rawHistText}
                  onChange={() => undefined}
                  onSelectionChange={setRawSelection}
                  readOnly
                  ariaLabel="Редактор markdown (только чтение)"
                  placeholder="Пустой документ"
                />
              </>
            )
          ) : rawHeadError && !rawHeadLoaded ? (
            <div className="error-text doc-alert" role="alert">
              <span>Не удалось загрузить markdown: {rawHeadError}</span>
              <button
                type="button"
                className="btn btn--small"
                onClick={() => setRawReloadToken((value) => value + 1)}
              >
                Повторить
              </button>
            </div>
          ) : !rawHeadLoaded ? (
            <div className="muted doc-status">Загрузка markdown…</div>
          ) : (
            <>
              <div className="doc-raw__actions">
                <span className="muted">
                  {rawHeadDirty
                    ? 'Есть несохранённые изменения'
                    : 'Изменений нет'}
                </span>
                {rawHeadDirty && canEditByAccess && (
                  <button
                    type="button"
                    className="btn btn--small btn--ghost"
                    onClick={discardRawChanges}
                    disabled={rawSaving || rawConflict !== null}
                  >
                    Отменить изменения
                  </button>
                )}
                {canEditByAccess && (
                  <button
                    type="button"
                    className="btn btn--small btn--primary"
                    onClick={() => void handleRawSave()}
                    disabled={rawSaving || rawConflict !== null}
                  >
                    {rawSaving ? 'Сохранение…' : 'Сохранить'}
                  </button>
                )}
              </div>
              {rawHeadLoading && (
                <div className="muted doc-status">Обновление markdown…</div>
              )}
              {rawHeadError && (
                <div className="error-text doc-alert" role="alert">
                  <span>Не удалось обновить markdown: {rawHeadError}</span>
                  <button
                    type="button"
                    className="btn btn--small"
                    onClick={() => setRawReloadToken((value) => value + 1)}
                  >
                    Повторить
                  </button>
                </div>
              )}
              {rawConflict && (
                <div
                  className="conflict-banner"
                  role="alertdialog"
                  aria-label="Конфликт версий"
                >
                  <span>
                    Документ уже изменился. Перезаписать текущие изменения?
                  </span>
                  <div className="conflict-banner__actions">
                    {canEditByAccess && (
                      <button
                        type="button"
                        className="btn btn--small btn--danger"
                        onClick={() => void handleRawOverwrite()}
                        disabled={rawSaving}
                      >
                        Перезаписать
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn btn--small"
                      onClick={() => setRawConflict(null)}
                      disabled={rawSaving}
                    >
                      Отмена
                    </button>
                  </div>
                </div>
              )}
              {rawSaveError && (
                <div className="error-text doc-alert" role="alert">
                  {rawSaveError}
                </div>
              )}
              <Toolbar
                onTransform={(transform) =>
                  rawEditorRef.current?.applyTransform(transform)
                }
                disabled={
                  rawSaving || rawConflict !== null || !canEditByAccess
                }
              />
              <MdEditor
                ref={rawEditorRef}
                value={rawHeadText}
                onChange={handleRawEditorChange}
                onSelectionChange={setRawSelection}
                readOnly={
                  rawSaving || rawConflict !== null || !canEditByAccess
                }
                ariaLabel="Редактор markdown документа"
                placeholder="Текст документа в markdown"
                onSave={() => void handleRawSave()}
              />
            </>
          )}
        </div>
      )}
    </div>
  )
}

export function DocumentPane({
  document,
  selectedUtteranceId,
  viewMode,
  loading = false,
  error = null,
  onViewModeChange,
  onSelectUtterance,
  onDocumentUpdated,
}: DocumentPaneProps) {
  if (!document) {
    return (
      <div className="pane-placeholder pane-placeholder--document">
        <div className="placeholder-header">
          <h2>Документ</h2>
          <span className="badge badge--muted">Заглушка</span>
        </div>
        <p>Выберите документ в списке или создайте новый.</p>
        <div className="placeholder-box">
          Здесь появится просмотр и редактирование markdown-документа.
        </div>
      </div>
    )
  }

  return (
    <DocumentView
      key={document.id}
      document={document}
      selectedUtteranceId={selectedUtteranceId}
      viewMode={viewMode}
      loading={loading}
      error={error}
      onViewModeChange={onViewModeChange}
      onSelectUtterance={onSelectUtterance}
      onDocumentUpdated={onDocumentUpdated}
    />
  )
}
