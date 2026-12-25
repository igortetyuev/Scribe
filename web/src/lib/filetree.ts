import type { DocumentOut, FolderOut } from '../types'

export const UNNAMED_LABEL = 'Без названия'
export const ROOT_FOLDER_LABEL = 'Корень'
export const COPY_TITLE_SUFFIX = ' (копия)'
export const MAX_TITLE_LENGTH = 200

export type SortKey = 'name' | 'created' | 'updated'
export type SortDirection = 'asc' | 'desc'

export type VisibleItem =
  | { kind: 'folder'; folder: FolderOut }
  | { kind: 'document'; document: DocumentOut }

export type DraggedItem =
  | { kind: 'folder'; id: number }
  | { kind: 'document'; id: number; folderId: number | null }

export type DropAction =
  | { type: 'noop' }
  | { type: 'move-document'; documentId: number; folderId: number | null }
  | { type: 'move-folder'; folderId: number; parentId: number | null }

function documentLabel(document: DocumentOut): string {
  const title = document.title
  return title !== null && title.trim() !== '' ? title : UNNAMED_LABEL
}

function folderIds(folders: readonly FolderOut[]): Set<number> {
  return new Set(folders.map((folder) => folder.id))
}

/**
 * A folder whose parent_id references a missing folder is treated as a root
 * folder; a document whose folder_id references a missing folder is treated
 * as a root document. This keeps the visible list deterministic.
 */
function effectiveParentId(
  parentId: number | null,
  known: ReadonlySet<number>,
): number | null {
  return parentId !== null && known.has(parentId) ? parentId : null
}

export function buildVisibleItems(
  folders: readonly FolderOut[],
  documents: readonly DocumentOut[],
  currentFolderId: number | null,
): VisibleItem[] {
  const known = folderIds(folders)
  const items: VisibleItem[] = []
  for (const folder of folders) {
    if (effectiveParentId(folder.parent_id, known) === currentFolderId) {
      items.push({ kind: 'folder', folder })
    }
  }
  for (const document of documents) {
    if (effectiveParentId(document.folder_id ?? null, known) === currentFolderId) {
      items.push({ kind: 'document', document })
    }
  }
  return items
}

function itemSortLabel(item: VisibleItem): string {
  return item.kind === 'folder' ? item.folder.name : documentLabel(item.document)
}

function itemTimestamp(item: VisibleItem, key: 'created' | 'updated'): number {
  const field = key === 'created' ? 'created_at' : 'updated_at'
  const raw = item.kind === 'folder' ? item.folder[field] : item.document[field]
  const parsed = Date.parse(raw)
  return Number.isNaN(parsed) ? 0 : parsed
}

export function sortItems(
  items: readonly VisibleItem[],
  key: SortKey,
  direction: SortDirection,
): VisibleItem[] {
  const factor = direction === 'desc' ? -1 : 1
  return [...items].sort((a, b) => {
    // Folders always sort before documents within a level.
    if (a.kind !== b.kind) {
      return a.kind === 'folder' ? -1 : 1
    }
    let comparison = 0
    if (key === 'name') {
      comparison = itemSortLabel(a).localeCompare(itemSortLabel(b), 'ru')
    } else {
      comparison = itemTimestamp(a, key) - itemTimestamp(b, key)
    }
    if (comparison !== 0) {
      return comparison * factor
    }
    // Deterministic tie-breaker: ascending id, independent of direction.
    const idA = a.kind === 'folder' ? a.folder.id : a.document.id
    const idB = b.kind === 'folder' ? b.folder.id : b.document.id
    return idA - idB
  })
}

/**
 * True when moving `folderId` under `targetParentId` would place the folder
 * inside itself or one of its descendants.
 */
export function wouldCreateCycle(
  folders: readonly FolderOut[],
  folderId: number,
  targetParentId: number | null,
): boolean {
  if (targetParentId === null) {
    return false
  }
  const parents = new Map<number, number | null>(
    folders.map((folder) => [folder.id, folder.parent_id]),
  )
  const seen = new Set<number>()
  let current: number | null = targetParentId
  while (current !== null) {
    if (current === folderId) {
      return true
    }
    if (seen.has(current)) {
      return false
    }
    seen.add(current)
    current = parents.get(current) ?? null
  }
  return false
}

export function resolveDrop(
  dragged: DraggedItem,
  targetFolderId: number | null,
  folders: readonly FolderOut[] = [],
): DropAction {
  if (dragged.kind === 'folder') {
    if (targetFolderId === dragged.id) {
      return { type: 'noop' }
    }
    if (wouldCreateCycle(folders, dragged.id, targetFolderId)) {
      return { type: 'noop' }
    }
    const draggedFolder = folders.find((folder) => folder.id === dragged.id)
    if (draggedFolder && draggedFolder.parent_id === targetFolderId) {
      return { type: 'noop' }
    }
    return { type: 'move-folder', folderId: dragged.id, parentId: targetFolderId }
  }
  if (dragged.folderId === targetFolderId) {
    return { type: 'noop' }
  }
  return {
    type: 'move-document',
    documentId: dragged.id,
    folderId: targetFolderId,
  }
}

/** Mirrors the server copy-title rule: keep «(копия)» within the title limit. */
export function copyTitle(title: string | null): string | null {
  if (title === null) {
    return null
  }
  const candidate = title + COPY_TITLE_SUFFIX
  if (candidate.length > MAX_TITLE_LENGTH) {
    return title.slice(0, MAX_TITLE_LENGTH - COPY_TITLE_SUFFIX.length) + COPY_TITLE_SUFFIX
  }
  return candidate
}

export function folderLabel(folder: FolderOut | null): string {
  return folder === null ? ROOT_FOLDER_LABEL : folder.name
}