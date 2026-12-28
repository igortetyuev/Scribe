import { describe, expect, it } from 'vitest'

import {
  buildVisibleItems,
  copyTitle,
  findSharedRootFolder,
  folderLabel,
  isDocumentInSharedSubtree,
  isFolderInSharedSubtree,
  resolveDrop,
  sortItems,
  wouldCreateCycle,
  COPY_TITLE_SUFFIX,
  MAX_TITLE_LENGTH,
  ROOT_FOLDER_LABEL,
  UNNAMED_LABEL,
  type VisibleItem,
} from '../src/lib/filetree'
import type { DocumentOut, FolderOut } from '../src/types'

function folder(
  id: number,
  name: string,
  parentId: number | null = null,
  overrides: Partial<FolderOut> = {},
): FolderOut {
  return {
    id,
    name,
    parent_id: parentId,
    created_at: '2025-01-01T00:00:00Z',
    updated_at: '2025-01-01T00:00:00Z',
    ...overrides,
  }
}

function document(
  id: number,
  title: string | null,
  folderId: number | null = null,
  overrides: Partial<DocumentOut> = {},
): DocumentOut {
  return {
    id,
    title,
    head_version_id: null,
    folder_id: folderId,
    created_at: '2025-01-01T00:00:00Z',
    updated_at: '2025-01-01T00:00:00Z',
    ...overrides,
  }
}

function labels(items: readonly VisibleItem[]): string[] {
  return items.map((item) =>
    item.kind === 'folder' ? item.folder.name : item.document.title ?? UNNAMED_LABEL,
  )
}

describe('buildVisibleItems', () => {
  it('returns an empty list for an empty tree without crashing', () => {
    expect(buildVisibleItems([], [], null)).toEqual([])
    expect(buildVisibleItems([], [], 5)).toEqual([])
  })

  it('lists only items of the current folder level', () => {
    const folders = [folder(1, 'Корень папки'), folder(2, 'Вложенная', 1)]
    const docs = [document(10, 'В корне'), document(11, 'Во вложении', 2)]
    const items = buildVisibleItems(folders, docs, 1)
    expect(labels(items)).toEqual(['Вложенная'])
  })

  it('lists root items when currentFolderId is null', () => {
    const folders = [folder(1, 'Папка')]
    const docs = [document(10, 'Документ'), document(11, 'В папке', 1)]
    const items = buildVisibleItems(folders, docs, null)
    expect(labels(items)).toEqual(['Папка', 'Документ'])
  })

  it('treats a missing parent reference as root (documented behavior)', () => {
    const folders = [folder(1, 'Сирота', 999)]
    const docs = [document(10, 'Сирота-документ', 999)]
    expect(labels(buildVisibleItems(folders, docs, null))).toEqual([
      'Сирота',
      'Сирота-документ',
    ])
    expect(buildVisibleItems(folders, docs, 999)).toEqual([])
  })
})

describe('sortItems', () => {
  const items: VisibleItem[] = [
    { kind: 'document', document: document(1, 'яблоко') },
    { kind: 'folder', folder: folder(2, 'Абрикосы') },
    { kind: 'document', document: document(3, 'банан') },
    { kind: 'folder', folder: folder(4, 'вишня') },
  ]

  it('places folders before documents regardless of sort key', () => {
    for (const key of ['name', 'created', 'updated'] as const) {
      const sorted = sortItems(items, key, 'asc')
      const kinds = sorted.map((item) => item.kind)
      expect(kinds).toEqual(['folder', 'folder', 'document', 'document'])
    }
  })

  it('sorts by name with Russian collation, ascending', () => {
    const sorted = sortItems(items, 'name', 'asc')
    expect(labels(sorted)).toEqual(['Абрикосы', 'вишня', 'банан', 'яблоко'])
  })

  it('sorts by name descending', () => {
    const sorted = sortItems(items, 'name', 'desc')
    expect(labels(sorted)).toEqual(['вишня', 'Абрикосы', 'яблоко', 'банан'])
  })

  it('sorts by created and updated timestamps in both directions', () => {
    const older = document(1, 'старый', null, {
      created_at: '2024-01-01T00:00:00Z',
      updated_at: '2024-01-01T00:00:00Z',
    })
    const newer = document(2, 'новый', null, {
      created_at: '2025-06-01T00:00:00Z',
      updated_at: '2025-06-01T00:00:00Z',
    })
    const pair: VisibleItem[] = [
      { kind: 'document', document: newer },
      { kind: 'document', document: older },
    ]
    expect(labels(sortItems(pair, 'created', 'asc'))).toEqual(['старый', 'новый'])
    expect(labels(sortItems(pair, 'created', 'desc'))).toEqual(['новый', 'старый'])
    expect(labels(sortItems(pair, 'updated', 'asc'))).toEqual(['старый', 'новый'])
    expect(labels(sortItems(pair, 'updated', 'desc'))).toEqual(['новый', 'старый'])
  })

  it('uses a deterministic ascending-id tie-breaker for equal keys', () => {
    const same: VisibleItem[] = [
      { kind: 'document', document: document(7, 'одинаковые') },
      { kind: 'document', document: document(3, 'одинаковые') },
      { kind: 'document', document: document(5, 'одинаковые') },
    ]
    expect(sortItems(same, 'name', 'asc').map((i) => i.kind === 'document' ? i.document.id : -1)).toEqual([3, 5, 7])
    expect(sortItems(same, 'name', 'desc').map((i) => i.kind === 'document' ? i.document.id : -1)).toEqual([3, 5, 7])
  })

  it('sorts untitled documents by «Без названия»', () => {
    const mixed: VisibleItem[] = [
      { kind: 'document', document: document(1, null) },
      { kind: 'document', document: document(2, 'А') },
      { kind: 'document', document: document(3, 'я') },
    ]
    expect(labels(sortItems(mixed, 'name', 'asc'))).toEqual(['А', UNNAMED_LABEL, 'я'])
  })

  it('handles mixed-case Cyrillic deterministically', () => {
    const mixed: VisibleItem[] = [
      { kind: 'document', document: document(1, 'я') },
      { kind: 'document', document: document(2, 'А') },
      { kind: 'document', document: document(3, 'б') },
    ]
    expect(labels(sortItems(mixed, 'name', 'asc'))).toEqual(['А', 'б', 'я'])
  })
})

describe('wouldCreateCycle', () => {
  // Tree: 1 -> 2 -> 3 -> 4 (4 is a depth-3 descendant of 2)
  const folders = [
    folder(1, 'A'),
    folder(2, 'B', 1),
    folder(3, 'C', 2),
    folder(4, 'D', 3),
    folder(5, 'E'),
  ]

  it('rejects moving a folder onto itself', () => {
    expect(wouldCreateCycle(folders, 2, 2)).toBe(true)
  })

  it('rejects moving a folder onto its direct child', () => {
    expect(wouldCreateCycle(folders, 1, 3)).toBe(true)
  })

  it('rejects moving a folder onto a depth-3 descendant', () => {
    expect(wouldCreateCycle(folders, 2, 4)).toBe(true)
  })

  it('allows moving a folder to a non-descendant or root', () => {
    expect(wouldCreateCycle(folders, 2, 5)).toBe(false)
    expect(wouldCreateCycle(folders, 2, null)).toBe(false)
    expect(wouldCreateCycle(folders, 4, 1)).toBe(false)
  })
})

describe('resolveDrop', () => {
  const folders = [folder(1, 'A'), folder(2, 'B', 1), folder(3, 'C', 2)]

  it('no-ops when a document is dropped onto its current folder', () => {
    expect(resolveDrop({ kind: 'document', id: 10, folderId: 2 }, 2)).toEqual({
      type: 'noop',
    })
  })

  it('moves a document to another folder', () => {
    expect(resolveDrop({ kind: 'document', id: 10, folderId: 2 }, 1)).toEqual({
      type: 'move-document',
      documentId: 10,
      folderId: 1,
    })
  })

  it('moves a root document to a folder', () => {
    expect(resolveDrop({ kind: 'document', id: 10, folderId: null }, 1)).toEqual({
      type: 'move-document',
      documentId: 10,
      folderId: 1,
    })
  })

  it('moves a document to the root zone with folder_id null', () => {
    expect(resolveDrop({ kind: 'document', id: 10, folderId: 2 }, null)).toEqual({
      type: 'move-document',
      documentId: 10,
      folderId: null,
    })
  })

  it('rejects dropping a folder onto itself', () => {
    expect(resolveDrop({ kind: 'folder', id: 1 }, 1, folders)).toEqual({
      type: 'noop',
    })
  })

  it('rejects dropping a folder onto a depth-3 descendant', () => {
    expect(resolveDrop({ kind: 'folder', id: 1 }, 3, folders)).toEqual({
      type: 'noop',
    })
  })

  it('moves a folder to another folder or root', () => {
    expect(resolveDrop({ kind: 'folder', id: 3 }, 1, folders)).toEqual({
      type: 'move-folder',
      folderId: 3,
      parentId: 1,
    })
    expect(resolveDrop({ kind: 'folder', id: 2 }, null, folders)).toEqual({
      type: 'move-folder',
      folderId: 2,
      parentId: null,
    })
  })

  it('no-ops when a folder is dropped onto its current parent', () => {
    expect(resolveDrop({ kind: 'folder', id: 3 }, 2, folders)).toEqual({
      type: 'noop',
    })
  })

  it('no-ops when a root folder is dropped onto the root zone', () => {
    const withRoot = [...folders, folder(5, 'E')]
    expect(resolveDrop({ kind: 'folder', id: 5 }, null, withRoot)).toEqual({
      type: 'noop',
    })
  })

  it('moves a folder onto a different parent (no regression)', () => {
    expect(resolveDrop({ kind: 'folder', id: 3 }, 1, folders)).toEqual({
      type: 'move-folder',
      folderId: 3,
      parentId: 1,
    })
  })

  it('moves a folder with a parent to the root (no regression)', () => {
    expect(resolveDrop({ kind: 'folder', id: 2 }, null, folders)).toEqual({
      type: 'move-folder',
      folderId: 2,
      parentId: null,
    })
  })

  it('falls through to a move when the dragged folder is absent from the list', () => {
    expect(resolveDrop({ kind: 'folder', id: 99 }, 1, folders)).toEqual({
      type: 'move-folder',
      folderId: 99,
      parentId: 1,
    })
  })

  it('keeps document same-target behavior unchanged', () => {
    expect(resolveDrop({ kind: 'document', id: 10, folderId: 2 }, 2)).toEqual({
      type: 'noop',
    })
    expect(resolveDrop({ kind: 'document', id: 10, folderId: null }, null)).toEqual({
      type: 'noop',
    })
  })
})

describe('shared tree identity and strict drag rules', () => {
  // Tree: shared root 1 (kind shared) with inner shared folder 2;
  // private folders 3 (root) and 4 (inside 3); private folder 5 is named
  // «Общие» but has no shared kind (identity must use kind, not the name).
  const sharedFolders: FolderOut[] = [
    folder(1, 'Общие', null, { kind: 'shared' }),
    // Inner folders inside the shared subtree carry ordinary kind; they are
    // inside only by ancestry from the shared root.
    folder(2, 'Внутренняя', 1),
    folder(3, 'Личная'),
    folder(4, 'Вложенная личная', 3),
    folder(5, 'Общие'),
    folder(6, 'Глубже', 2),
  ]
  it('finds the shared root by kind, not by the «Общие» name', () => {
    expect(findSharedRootFolder(sharedFolders)?.id).toBe(1)
    // A private folder with the same display name is never the shared root.
    const withoutKind = sharedFolders.map((f) => ({ ...f, kind: undefined }))
    expect(findSharedRootFolder(withoutKind)).toBeNull()
  })

  it('detects shared-subtree membership by kind ancestry', () => {
    expect(isFolderInSharedSubtree(sharedFolders, 1)).toBe(true)
    expect(isFolderInSharedSubtree(sharedFolders, 2)).toBe(true)
    expect(isFolderInSharedSubtree(sharedFolders, 3)).toBe(false)
    expect(isFolderInSharedSubtree(sharedFolders, 4)).toBe(false)
    expect(isFolderInSharedSubtree(sharedFolders, 5)).toBe(false)
    expect(isFolderInSharedSubtree(sharedFolders, 999)).toBe(false)
    expect(isDocumentInSharedSubtree(sharedFolders, 1)).toBe(true)
    expect(isDocumentInSharedSubtree(sharedFolders, 2)).toBe(true)
    expect(isDocumentInSharedSubtree(sharedFolders, 3)).toBe(false)
    expect(isDocumentInSharedSubtree(sharedFolders, null)).toBe(false)
  })

  it('rejects dragging the system shared root anywhere', () => {
    for (const target of [null, 2, 3, 4, 5] as const) {
      expect(resolveDrop({ kind: 'folder', id: 1 }, target, sharedFolders)).toEqual({
        type: 'noop',
      })
    }
  })

  it('rejects private documents entering the shared subtree', () => {
    expect(
      resolveDrop({ kind: 'document', id: 13, folderId: null }, 1, sharedFolders),
    ).toEqual({ type: 'noop' })
    expect(
      resolveDrop({ kind: 'document', id: 13, folderId: null }, 2, sharedFolders),
    ).toEqual({ type: 'noop' })
    expect(
      resolveDrop({ kind: 'document', id: 12, folderId: 3 }, 1, sharedFolders),
    ).toEqual({ type: 'noop' })
  })

  it('rejects private folders entering the shared subtree', () => {
    expect(
      resolveDrop({ kind: 'folder', id: 3 }, 1, sharedFolders),
    ).toEqual({ type: 'noop' })
    expect(
      resolveDrop({ kind: 'folder', id: 4 }, 2, sharedFolders),
    ).toEqual({ type: 'noop' })
  })

  it('rejects shared documents leaving the shared subtree', () => {
    expect(
      resolveDrop({ kind: 'document', id: 11, folderId: 2 }, null, sharedFolders),
    ).toEqual({ type: 'noop' })
    expect(
      resolveDrop({ kind: 'document', id: 10, folderId: 1 }, 3, sharedFolders),
    ).toEqual({ type: 'noop' })
    expect(
      resolveDrop({ kind: 'document', id: 11, folderId: 2 }, 4, sharedFolders),
    ).toEqual({ type: 'noop' })
  })

  it('rejects shared folders leaving the shared subtree', () => {
    expect(
      resolveDrop({ kind: 'folder', id: 2 }, null, sharedFolders),
    ).toEqual({ type: 'noop' })
    expect(
      resolveDrop({ kind: 'folder', id: 2 }, 3, sharedFolders),
    ).toEqual({ type: 'noop' })
  })

  it('allows documents within the shared subtree, including into the root', () => {
    expect(
      resolveDrop({ kind: 'document', id: 11, folderId: 2 }, 1, sharedFolders),
    ).toEqual({ type: 'move-document', documentId: 11, folderId: 1 })
    expect(
      resolveDrop({ kind: 'document', id: 10, folderId: 1 }, 2, sharedFolders),
    ).toEqual({ type: 'move-document', documentId: 10, folderId: 2 })
  })

  it('no-ops a shared document dropped onto its current folder', () => {
    expect(
      resolveDrop({ kind: 'document', id: 11, folderId: 2 }, 2, sharedFolders),
    ).toEqual({ type: 'noop' })
  })

  it('allows inner shared folders to move within the shared subtree', () => {
    expect(
      resolveDrop({ kind: 'folder', id: 6 }, 1, sharedFolders),
    ).toEqual({ type: 'move-folder', folderId: 6, parentId: 1 })
    // Dropping an inner shared folder onto its current parent is a noop.
    expect(
      resolveDrop({ kind: 'folder', id: 6 }, 2, sharedFolders),
    ).toEqual({ type: 'noop' })
  })

  it('keeps private-to-private movement unchanged', () => {
    expect(
      resolveDrop({ kind: 'document', id: 13, folderId: null }, 3, sharedFolders),
    ).toEqual({ type: 'move-document', documentId: 13, folderId: 3 })
    expect(
      resolveDrop({ kind: 'document', id: 12, folderId: 3 }, null, sharedFolders),
    ).toEqual({ type: 'move-document', documentId: 12, folderId: null })
    expect(
      resolveDrop({ kind: 'folder', id: 4 }, null, sharedFolders),
    ).toEqual({ type: 'move-folder', folderId: 4, parentId: null })
    expect(
      resolveDrop({ kind: 'folder', id: 3 }, 5, sharedFolders),
    ).toEqual({ type: 'move-folder', folderId: 3, parentId: 5 })
  })

  it('treats a same-named private folder as an ordinary target', () => {
    // Folder 5 is named «Общие» but is private: private docs may enter it.
    expect(
      resolveDrop({ kind: 'document', id: 13, folderId: null }, 5, sharedFolders),
    ).toEqual({ type: 'move-document', documentId: 13, folderId: 5 })
    // And shared items still cannot enter it.
    expect(
      resolveDrop({ kind: 'document', id: 11, folderId: 2 }, 5, sharedFolders),
    ).toEqual({ type: 'noop' })
  })

  it('keeps cycle and same-target rules inside the shared subtree', () => {
    // Moving folder 1 under its own descendant 2 would be a cycle, but the
    // shared-root drag rule already rejects it; a non-root shared folder
    // still respects cycles.
    expect(
      resolveDrop({ kind: 'folder', id: 2 }, 6, sharedFolders),
    ).toEqual({ type: 'noop' })
    expect(
      resolveDrop({ kind: 'folder', id: 6 }, 1, sharedFolders),
    ).toEqual({ type: 'move-folder', folderId: 6, parentId: 1 })
  })

  it('keeps missing-folder references deterministic', () => {
    // A dragged folder absent from the list is treated as private: it may
    // not enter the shared subtree, and shared targets reject it.
    expect(
      resolveDrop({ kind: 'folder', id: 99 }, 1, sharedFolders),
    ).toEqual({ type: 'noop' })
    expect(
      resolveDrop({ kind: 'folder', id: 99 }, 3, sharedFolders),
    ).toEqual({ type: 'move-folder', folderId: 99, parentId: 3 })
    // A document in a missing folder is treated as root (outside shared).
    expect(
      resolveDrop({ kind: 'document', id: 13, folderId: 999 }, 1, sharedFolders),
    ).toEqual({ type: 'noop' })
  })

  it('preserves existing behavior when no shared root exists', () => {
    const plain = sharedFolders.filter((f) => f.kind !== 'shared')
    expect(
      resolveDrop({ kind: 'document', id: 13, folderId: null }, 3, plain),
    ).toEqual({ type: 'move-document', documentId: 13, folderId: 3 })
    expect(
      resolveDrop({ kind: 'folder', id: 4 }, null, plain),
    ).toEqual({ type: 'move-folder', folderId: 4, parentId: null })
  })
})

describe('copyTitle', () => {
  it('keeps null titles null', () => {
    expect(copyTitle(null)).toBeNull()
  })

  it('appends the copy suffix for short titles', () => {
    expect(copyTitle('Заметка')).toBe(`Заметка${COPY_TITLE_SUFFIX}`)
  })

  it('truncates a 200-char title while preserving «(копия)»', () => {
    const title = 'ы'.repeat(MAX_TITLE_LENGTH)
    const result = copyTitle(title)
    expect(result).not.toBeNull()
    expect(result).toHaveLength(MAX_TITLE_LENGTH)
    expect(result?.endsWith(COPY_TITLE_SUFFIX)).toBe(true)
    expect(result?.startsWith('ыыы')).toBe(true)
  })

  it('handles the exact boundary without truncation', () => {
    const title = 'ы'.repeat(MAX_TITLE_LENGTH - COPY_TITLE_SUFFIX.length)
    expect(copyTitle(title)).toBe(`${title}${COPY_TITLE_SUFFIX}`)
  })
})

describe('folderLabel', () => {
  it('labels the root zone and folder names', () => {
    expect(folderLabel(null)).toBe(ROOT_FOLDER_LABEL)
    expect(folderLabel(folder(1, 'Мои папки'))).toBe('Мои папки')
  })
})