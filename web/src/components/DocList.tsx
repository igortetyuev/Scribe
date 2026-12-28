import {
  useEffect,
  useMemo,
  useState,
  type DragEvent,
  type KeyboardEvent,
} from 'react'
import { useStore } from '@nanostores/react'

import { describeApiError } from '../api'
import {
  buildVisibleItems,
  findSharedRootFolder,
  MAX_TITLE_LENGTH,
  resolveDrop,
  sortItems,
  UNNAMED_LABEL,
  type DraggedItem,
  type SortKey,
  type VisibleItem,
} from '../lib/filetree'
import {
  copyDocumentAction,
  createFolderAction,
  currentDocument,
  currentFolderId,
  deleteDocumentAction,
  deleteFolderAction,
  documentList,
  error as storeError,
  folderList,
  loading as storeLoading,
  moveDocumentAction,
  moveFolderAction,
  openDocument,
  patchDocumentTitleAction,
  refreshDocumentList,
  refreshFolderList,
  renameFolderAction,
  setCurrentFolderId,
  setSortKey,
  sortDirection,
  sortKey,
  toggleSortDirection,
} from '../store'
import type { DocumentAccess, FolderOut } from '../types'
import { DocListMenu, type DocListMenuItem } from './DocListMenu'
import { DocumentShareDialog } from './DocumentShareDialog'
import { Icon } from './Icon'

export const SHARED_ROOT_LABEL = 'Общие'

export type DocumentMenuKey = 'share' | 'copy' | 'rename' | 'delete'

const DOCUMENT_MENU_LABELS: Record<DocumentMenuKey, string> = {
  share: 'Поделиться',
  copy: 'Копировать',
  rename: 'Переименовать',
  delete: 'Удалить',
}

/**
 * The single source of truth for the document context-menu matrix. Missing
 * optional access is treated as owner for backward compatibility.
 */
export function documentMenuKeys(access?: DocumentAccess): DocumentMenuKey[] {
  const effective: DocumentAccess = access ?? 'owner'
  if (effective === 'owner') {
    return ['share', 'copy', 'rename', 'delete']
  }
  if (effective === 'edit') {
    return ['copy', 'rename']
  }
  return ['copy']
}

export interface DocListProps {
  open: boolean
  onClose: () => void
}

interface RenameTarget {
  kind: 'folder' | 'document'
  id: number
}

interface ShareTarget {
  id: number
  title: string | null
}

interface OpenMenu {
  key: string
  anchor: HTMLButtonElement
}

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
  return title?.trim() ? title : UNNAMED_LABEL
}

function itemKey(item: VisibleItem): string {
  return item.kind === 'folder' ? `folder-${item.folder.id}` : `doc-${item.document.id}`
}

function dropZoneKey(folderId: number | null): string {
  return folderId === null ? 'root' : `folder-${folderId}`
}

function draggedItemOf(item: VisibleItem): DraggedItem {
  return item.kind === 'folder'
    ? { kind: 'folder', id: item.folder.id }
    : { kind: 'document', id: item.document.id, folderId: item.document.folder_id ?? null }
}

function breadcrumbChain(
  folders: readonly FolderOut[],
  folderId: number | null,
): FolderOut[] {
  const byId = new Map(folders.map((folder) => [folder.id, folder]))
  const chain: FolderOut[] = []
  const seen = new Set<number>()
  let current = folderId === null ? null : (byId.get(folderId) ?? null)
  while (current !== null && !seen.has(current.id)) {
    seen.add(current.id)
    chain.unshift(current)
    current = current.parent_id === null ? null : (byId.get(current.parent_id) ?? null)
  }
  return chain
}

export function DocList({ open, onClose }: DocListProps) {
  const docs = useStore(documentList)
  const folders = useStore(folderList)
  const current = useStore(currentDocument)
  const openFolderId = useStore(currentFolderId)
  const loading = useStore(storeLoading)
  const loadError = useStore(storeError)
  const sortKeyValue = useStore(sortKey)
  const sortDirectionValue = useStore(sortDirection)
  const [busy, setBusy] = useState(false)
  const [actionError, setActionError] = useState<string | null>(null)
  const [confirmingDelete, setConfirmingDelete] = useState<RenameTarget | null>(null)
  const [openMenu, setOpenMenu] = useState<OpenMenu | null>(null)
  const [renaming, setRenaming] = useState<RenameTarget | null>(null)
  const [renameDraft, setRenameDraft] = useState('')
  const [renameError, setRenameError] = useState<string | null>(null)
  const [renamingBusy, setRenamingBusy] = useState(false)
  const [creatingFolder, setCreatingFolder] = useState(false)
  const [newFolderName, setNewFolderName] = useState('')
  const [dragging, setDragging] = useState<DraggedItem | null>(null)
  const [dropTarget, setDropTarget] = useState<string | null>(null)
  const [shareTarget, setShareTarget] = useState<ShareTarget | null>(null)

  const sharedRootId = useMemo(
    () => findSharedRootFolder(folders)?.id ?? null,
    [folders],
  )

  const visibleItems = useMemo(
    () =>
      sortItems(
        buildVisibleItems(folders, docs, openFolderId),
        sortKeyValue,
        sortDirectionValue,
      ),
    [folders, docs, openFolderId, sortKeyValue, sortDirectionValue],
  )

  const crumbs = useMemo(
    () => breadcrumbChain(folders, openFolderId),
    [folders, openFolderId],
  )

  useEffect(() => {
    if (!open) {
      return
    }
    setActionError(null)
    setConfirmingDelete(null)
    setOpenMenu(null)
    setRenaming(null)
    setRenameError(null)
    setRenamingBusy(false)
    setCreatingFolder(false)
    setNewFolderName('')
    setDragging(null)
    setDropTarget(null)
    setShareTarget(null)
    setBusy(false)
    void refreshDocumentList()
    void refreshFolderList()
  }, [open])

  useEffect(() => {
    if (!open) {
      return
    }
    function handleKeyDown(event: globalThis.KeyboardEvent): void {
      if (
        event.key === 'Escape' &&
        !busy &&
        confirmingDelete === null &&
        openMenu === null &&
        renaming === null &&
        shareTarget === null
      ) {
        onClose()
      }
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [open, busy, confirmingDelete, openMenu, renaming, shareTarget, onClose])

  if (!open) {
    return null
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

  async function handleDeleteDocument(id: number): Promise<void> {
    setBusy(true)
    setActionError(null)
    try {
      await deleteDocumentAction(id)
      setConfirmingDelete(null)
    } catch (err) {
      setActionError(describeApiError(err))
    } finally {
      setBusy(false)
    }
  }

  async function handleDeleteFolder(id: number): Promise<void> {
    setBusy(true)
    setActionError(null)
    try {
      // Failures (including non-empty folder) set the mapped server error
      // in the store error atom, which is rendered below.
      await deleteFolderAction(id)
      setConfirmingDelete(null)
    } finally {
      setBusy(false)
    }
  }

  async function handleCopy(id: number): Promise<void> {
    setActionError(null)
    // Single explicit request; failures surface via the store error atom.
    await copyDocumentAction(id)
  }

  async function handleCreateFolder(): Promise<void> {
    const name = newFolderName.trim()
    if (name === '') {
      setActionError('Укажите название папки.')
      return
    }
    if (name.length > MAX_TITLE_LENGTH) {
      setActionError(`Название папки слишком длинное (максимум ${MAX_TITLE_LENGTH} символов).`)
      return
    }
    setBusy(true)
    setActionError(null)
    try {
      const folder = await createFolderAction(name, openFolderId)
      if (folder !== null) {
        setCreatingFolder(false)
        setNewFolderName('')
      }
    } finally {
      setBusy(false)
    }
  }

  function beginRename(target: RenameTarget, currentLabel: string): void {
    setOpenMenu(null)
    setRenaming(target)
    setRenameDraft(currentLabel)
    setRenameError(null)
  }

  function cancelRename(): void {
    if (renamingBusy) {
      return
    }
    setRenaming(null)
    setRenameError(null)
  }

  async function commitRename(): Promise<void> {
    if (!renaming || renamingBusy) {
      return
    }
    const trimmed = renameDraft.trim()
    setRenameError(null)
    if (renaming.kind === 'document') {
      if (trimmed.length > MAX_TITLE_LENGTH) {
        setRenameError(`Название слишком длинное (максимум ${MAX_TITLE_LENGTH} символов).`)
        return
      }
      setRenamingBusy(true)
      try {
        await patchDocumentTitleAction(renaming.id, trimmed === '' ? null : trimmed)
        setRenaming(null)
      } catch (err) {
        setRenameError(describeApiError(err))
      } finally {
        setRenamingBusy(false)
      }
      return
    }
    if (trimmed === '') {
      setRenameError('Укажите название папки.')
      return
    }
    if (trimmed.length > MAX_TITLE_LENGTH) {
      setRenameError(`Название папки слишком длинное (максимум ${MAX_TITLE_LENGTH} символов).`)
      return
    }
    setRenamingBusy(true)
    try {
      // Failures set the mapped server error in the store error atom.
      const ok = await renameFolderAction(renaming.id, trimmed)
      if (ok) {
        setRenaming(null)
      }
    } finally {
      setRenamingBusy(false)
    }
  }

  function handleRenameKeyDown(event: KeyboardEvent<HTMLInputElement>): void {
    if (event.key === 'Enter') {
      event.preventDefault()
      event.stopPropagation()
      void commitRename()
    } else if (event.key === 'Escape') {
      event.preventDefault()
      event.stopPropagation()
      cancelRename()
    }
  }

  function handleDragStart(item: VisibleItem, event: DragEvent<HTMLElement>): void {
    if (busy) {
      event.preventDefault()
      return
    }
    event.dataTransfer.effectAllowed = 'move'
    event.dataTransfer.setData(
      'text/plain',
      item.kind === 'folder' ? `folder-${item.folder.id}` : `doc-${item.document.id}`,
    )
    setDragging(draggedItemOf(item))
  }

  function handleDragEnd(): void {
    setDragging(null)
    setDropTarget(null)
  }

  function handleDragOver(
    targetFolderId: number | null,
    event: DragEvent<HTMLElement>,
  ): void {
    if (!dragging) {
      return
    }
    const action = resolveDrop(dragging, targetFolderId, folders)
    if (action.type === 'noop') {
      return
    }
    event.preventDefault()
    event.dataTransfer.dropEffect = 'move'
    setDropTarget(dropZoneKey(targetFolderId))
  }

  function handleDragLeave(event: DragEvent<HTMLElement>): void {
    // dragleave also fires when the pointer enters a child element of the
    // row; only clear the highlight when the pointer truly left the zone.
    const related = event.relatedTarget as Node | null
    if (related !== null && event.currentTarget.contains(related)) {
      return
    }
    setDropTarget(null)
  }

  async function handleDrop(
    targetFolderId: number | null,
    event: DragEvent<HTMLElement>,
  ): Promise<void> {
    event.preventDefault()
    const dragged = dragging
    setDragging(null)
    setDropTarget(null)
    if (!dragged || busy) {
      return
    }
    const action = resolveDrop(dragged, targetFolderId, folders)
    if (action.type === 'noop') {
      return
    }
    setActionError(null)
    if (action.type === 'move-document') {
      await moveDocumentAction(action.documentId, action.folderId)
    } else {
      await moveFolderAction(action.folderId, action.parentId)
    }
  }

  function menuItemsFor(item: VisibleItem): DocListMenuItem[] {
    if (item.kind === 'folder') {
      const folder = item.folder
      return [
        {
          key: 'rename',
          label: 'Переименовать',
          onSelect: () => beginRename({ kind: 'folder', id: folder.id }, folder.name),
        },
        {
          key: 'delete',
          label: 'Удалить',
          danger: true,
          onSelect: () => setConfirmingDelete({ kind: 'folder', id: folder.id }),
        },
      ]
    }
    const doc = item.document
    const handlers: Record<DocumentMenuKey, () => void> = {
      share: () => setShareTarget({ id: doc.id, title: doc.title ?? null }),
      copy: () => void handleCopy(doc.id),
      rename: () =>
        beginRename(
          { kind: 'document', id: doc.id },
          doc.title?.trim() ? doc.title : '',
        ),
      delete: () => setConfirmingDelete({ kind: 'document', id: doc.id }),
    }
    return documentMenuKeys(doc.access).map((key) => ({
      key,
      label: DOCUMENT_MENU_LABELS[key],
      danger: key === 'delete',
      onSelect: handlers[key],
    }))
  }

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !busy && shareTarget === null) {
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
          <div className="doc-list__sort">
            <label className="field">
              <span>Сортировка</span>
              <select
                value={sortKeyValue}
                onChange={(event) => setSortKey(event.currentTarget.value as SortKey)}
                disabled={busy}
              >
                <option value="name">Название</option>
                <option value="created">Дата создания</option>
                <option value="updated">Дата изменения</option>
              </select>
            </label>
            <button
              type="button"
              className="btn btn--icon"
              onClick={toggleSortDirection}
              disabled={busy}
              aria-label={
                sortDirectionValue === 'asc'
                  ? 'Порядок сортировки: по возрастанию. Нажмите, чтобы сменить.'
                  : 'Порядок сортировки: по убыванию. Нажмите, чтобы сменить.'
              }
              title={
                sortDirectionValue === 'asc'
                  ? 'По возрастанию'
                  : 'По убыванию'
              }
            >
              <span
                className={
                  sortDirectionValue === 'asc'
                    ? 'doc-list__sort-direction doc-list__sort-direction--asc'
                    : 'doc-list__sort-direction'
                }
              >
                <Icon name="sort" />
              </span>
            </button>
            <button
              type="button"
              className="btn btn--icon doc-list__create-folder"
              onClick={() => {
                setCreatingFolder((value) => !value)
                setNewFolderName('')
                setActionError(null)
              }}
              disabled={busy}
              aria-label="Новая папка"
              title="Новая папка"
            >
              <Icon name="folder-plus" />
            </button>
          </div>

          <nav className="doc-list__breadcrumbs" aria-label="Папки">
            <button
              type="button"
              className="doc-list__crumb"
              onClick={() => setCurrentFolderId(null)}
              disabled={busy}
              onDragOver={(event) => {
                event.stopPropagation()
                handleDragOver(null, event)
              }}
              onDrop={(event) => {
                event.stopPropagation()
                void handleDrop(null, event)
              }}
            >
              <Icon name="folder" size={14} />
              Корень
            </button>
            {crumbs.map((crumb, index) => (
              <span key={crumb.id} className="doc-list__crumb-wrap">
                <Icon name="chevron-right" size={12} />
                {index === crumbs.length - 1 ? (
                  <span
                    className="doc-list__crumb doc-list__crumb--current"
                    aria-current="page"
                  >
                    {crumb.id === sharedRootId ? SHARED_ROOT_LABEL : crumb.name}
                  </span>
                ) : (
                  <button
                    type="button"
                    className={
                      dropTarget === dropZoneKey(crumb.id)
                        ? 'doc-list__crumb doc-list__breadcrumbs--drop'
                        : 'doc-list__crumb'
                    }
                    onClick={() => setCurrentFolderId(crumb.id)}
                    disabled={busy}
                    onDragOver={(event) => {
                      event.stopPropagation()
                      handleDragOver(crumb.id, event)
                    }}
                    onDragLeave={handleDragLeave}
                    onDrop={(event) => {
                      event.stopPropagation()
                      void handleDrop(crumb.id, event)
                    }}
                  >
                    {crumb.id === sharedRootId ? SHARED_ROOT_LABEL : crumb.name}
                  </button>
                )}
              </span>
            ))}
          </nav>

          {creatingFolder && (
            <div className="doc-list__folder-create">
              <label className="field field--grow">
                <span>Название новой папки</span>
                <input
                  type="text"
                  value={newFolderName}
                  onChange={(event) => setNewFolderName(event.currentTarget.value)}
                  placeholder="Например: Черновики"
                  autoFocus
                  disabled={busy}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter') {
                      event.preventDefault()
                      void handleCreateFolder()
                    } else if (event.key === 'Escape') {
                      event.preventDefault()
                      event.stopPropagation()
                      setCreatingFolder(false)
                      setNewFolderName('')
                    }
                  }}
                />
              </label>
              <button
                type="button"
                className="btn btn--primary"
                onClick={() => void handleCreateFolder()}
                disabled={busy}
              >
                Создать папку
              </button>
              <button
                type="button"
                className="btn btn--ghost"
                onClick={() => {
                  setCreatingFolder(false)
                  setNewFolderName('')
                }}
                disabled={busy}
              >
                Отмена
              </button>
            </div>
          )}

          <p className="hint">Новые папки создаются в открытой папке.</p>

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

          {loading && visibleItems.length === 0 && (
            <p className="muted">Загрузка документов…</p>
          )}
          {!loading && visibleItems.length === 0 && (
            <p className="empty-state">
              В этой папке пока пусто. Создайте папку или переместите сюда
              документ.
            </p>
          )}

          <ul className="doc-list">
            {visibleItems.map((item) => {
              const key = itemKey(item)
              const isMenuOpen = openMenu?.key === key
              const isRenaming =
                renaming !== null &&
                renaming.kind === item.kind &&
                renaming.id ===
                  (item.kind === 'folder' ? item.folder.id : item.document.id)
              const isConfirming =
                confirmingDelete !== null &&
                confirmingDelete.kind === item.kind &&
                confirmingDelete.id ===
                  (item.kind === 'folder' ? item.folder.id : item.document.id)
              const isDropTarget =
                item.kind === 'folder' && dropTarget === dropZoneKey(item.folder.id)
              const isDragging =
                dragging !== null &&
                dragging.kind === item.kind &&
                dragging.id ===
                  (item.kind === 'folder' ? item.folder.id : item.document.id)

              if (item.kind === 'folder') {
                const folder = item.folder
                const isSharedRoot = folder.id === sharedRootId
                const folderLabel = isSharedRoot ? SHARED_ROOT_LABEL : folder.name
                return (
                  <li
                    key={key}
                    className={
                      isDropTarget
                        ? 'doc-list__item doc-list__item--folder doc-list__item--drop'
                        : isDragging
                          ? 'doc-list__item doc-list__item--folder doc-list__item--dragging'
                          : 'doc-list__item doc-list__item--folder'
                    }
                    draggable={!busy && !isRenaming && !isSharedRoot}
                    onDragStart={(event) => handleDragStart(item, event)}
                    onDragEnd={handleDragEnd}
                    onDragOver={(event) => handleDragOver(folder.id, event)}
                    onDragLeave={handleDragLeave}
                    onDrop={(event) => void handleDrop(folder.id, event)}
                  >
                    <div className="doc-list__row">
                      {isRenaming ? (
                        <div className="doc-list__rename">
                          <input
                            className="doc-list__rename-input"
                            aria-label="Название папки"
                            value={renameDraft}
                            onChange={(event) => setRenameDraft(event.currentTarget.value)}
                            onKeyDown={handleRenameKeyDown}
                            autoFocus
                            disabled={renamingBusy}
                            aria-invalid={renameError ? true : undefined}
                          />
                          <button
                            type="button"
                            className="btn btn--small"
                            onClick={() => void commitRename()}
                            disabled={renamingBusy}
                          >
                            Сохранить
                          </button>
                          <button
                            type="button"
                            className="btn btn--small btn--ghost"
                            onClick={cancelRename}
                            disabled={renamingBusy}
                          >
                            Отмена
                          </button>
                        </div>
                      ) : (
                        <button
                          type="button"
                          className="doc-list__open"
                          onClick={() => setCurrentFolderId(folder.id)}
                          disabled={busy}
                        >
                          <span className="doc-list__title">
                            <Icon name="folder" size={14} />
                            {folderLabel}
                          </span>
                          <span className="doc-list__meta">
                            {formatTimestamp(folder.updated_at)}
                          </span>
                        </button>
                      )}
                      {!isSharedRoot && (
                        <button
                          type="button"
                          className="btn btn--small btn--icon doc-list__menu-btn"
                          aria-label={`Меню папки «${folderLabel}»`}
                          aria-haspopup="menu"
                          aria-expanded={isMenuOpen}
                          onClick={(event) =>
                            setOpenMenu(
                              isMenuOpen
                                ? null
                                : { key, anchor: event.currentTarget },
                            )
                          }
                          disabled={busy}
                        >
                          <Icon name="dots" />
                        </button>
                      )}
                      {isMenuOpen && (
                        <DocListMenu
                          anchor={openMenu.anchor}
                          items={menuItemsFor(item)}
                          onClose={() => setOpenMenu(null)}
                        />
                      )}
                    </div>
                    {isRenaming && renameError && (
                      <div className="error-text doc-list__rename-error" role="alert">
                        {renameError}
                      </div>
                    )}
                    {isConfirming && (
                      <div className="confirm-inline" role="alert">
                        <span>
                          Удалить папку «{folderLabel}»? Это действие нельзя
                          отменить.
                        </span>
                        <div className="confirm-inline__actions">
                          <button
                            type="button"
                            className="btn btn--small btn--danger"
                            onClick={() => void handleDeleteFolder(folder.id)}
                            disabled={busy}
                          >
                            Подтвердить удаление
                          </button>
                          <button
                            type="button"
                            className="btn btn--small btn--ghost"
                            onClick={() => setConfirmingDelete(null)}
                            disabled={busy}
                          >
                            Отмена
                          </button>
                        </div>
                      </div>
                    )}
                  </li>
                )
              }

              const doc = item.document
              const isCurrent = current?.id === doc.id
              const label = documentLabel(doc.title)
              return (
                <li
                  key={key}
                  className={
                    isDragging
                      ? 'doc-list__item doc-list__item--dragging'
                      : isCurrent
                        ? 'doc-list__item doc-list__item--active'
                        : 'doc-list__item'
                  }
                  draggable={!busy && !isRenaming}
                  onDragStart={(event) => handleDragStart(item, event)}
                  onDragEnd={handleDragEnd}
                >
                  <div className="doc-list__row">
                    {isRenaming ? (
                      <div className="doc-list__rename">
                        <input
                          className="doc-list__rename-input"
                          aria-label="Название документа"
                          value={renameDraft}
                          onChange={(event) => setRenameDraft(event.currentTarget.value)}
                          onKeyDown={handleRenameKeyDown}
                          autoFocus
                          disabled={renamingBusy}
                          aria-invalid={renameError ? true : undefined}
                        />
                        <button
                          type="button"
                          className="btn btn--small"
                          onClick={() => void commitRename()}
                          disabled={renamingBusy}
                        >
                          Сохранить
                        </button>
                        <button
                          type="button"
                          className="btn btn--small btn--ghost"
                          onClick={cancelRename}
                          disabled={renamingBusy}
                        >
                          Отмена
                        </button>
                      </div>
                    ) : (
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
                    )}
                    <button
                      type="button"
                      className="btn btn--small btn--icon doc-list__menu-btn"
                      aria-label={`Меню документа «${label}»`}
                      aria-haspopup="menu"
                      aria-expanded={isMenuOpen}
                      onClick={(event) =>
                        setOpenMenu(
                          isMenuOpen
                            ? null
                            : { key, anchor: event.currentTarget },
                        )
                      }
                      disabled={busy}
                    >
                      <Icon name="dots" />
                    </button>
                    {isMenuOpen && (
                      <DocListMenu
                        anchor={openMenu.anchor}
                        items={menuItemsFor(item)}
                        onClose={() => setOpenMenu(null)}
                      />
                    )}
                  </div>
                  {isRenaming && renameError && (
                    <div className="error-text doc-list__rename-error" role="alert">
                      {renameError}
                    </div>
                  )}
                  {isConfirming && (
                    <div className="confirm-inline" role="alert">
                      <span>
                        Удалить документ «{label}»? Это действие нельзя отменить.
                      </span>
                      <div className="confirm-inline__actions">
                        <button
                          type="button"
                          className="btn btn--small btn--danger"
                          onClick={() => void handleDeleteDocument(doc.id)}
                          disabled={busy}
                        >
                          Подтвердить удаление
                        </button>
                        <button
                          type="button"
                          className="btn btn--small btn--ghost"
                          onClick={() => setConfirmingDelete(null)}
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
      {shareTarget !== null && (
        <DocumentShareDialog
          open
          documentId={shareTarget.id}
          documentTitle={shareTarget.title}
          onClose={() => setShareTarget(null)}
        />
      )}
    </div>
  )
}
