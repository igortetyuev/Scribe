import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { afterEach, describe, expect, it } from 'vitest'

import { chooseDocListMenuPlacement, DocListMenu } from '../src/components/DocListMenu'
import { DocList, documentMenuKeys, SHARED_ROOT_LABEL } from '../src/components/DocList'
import {
  currentDocument,
  documentList,
  folderList,
  setCurrentFolderId,
  setSortDirection,
  setSortKey,
} from '../src/store'
import type { DocumentOut, FolderOut } from '../src/types'

function folder(overrides: Partial<FolderOut> & { id: number; name: string }): FolderOut {
  return {
    parent_id: null,
    created_at: '2025-01-01T00:00:00Z',
    updated_at: '2025-01-02T00:00:00Z',
    ...overrides,
  }
}

function document(overrides: Partial<DocumentOut> & { id: number }): DocumentOut {
  return {
    title: null,
    head_version_id: null,
    created_at: '2025-01-01T00:00:00Z',
    updated_at: '2025-01-02T00:00:00Z',
    ...overrides,
  }
}

function renderDocList(): string {
  return renderToStaticMarkup(
    createElement(DocList, { open: true, onClose: () => undefined }),
  )
}

afterEach(() => {
  folderList.set([])
  documentList.set([])
  currentDocument.set(null)
  setCurrentFolderId(null)
  setSortKey('updated')
  setSortDirection('desc')
})

const testAnchor = {} as HTMLElement

describe('DocListMenu', () => {
  it('renders every menu item as a focusable button', () => {
    const markup = renderToStaticMarkup(
      createElement(DocListMenu, {
        anchor: testAnchor,
        items: [
          { key: 'copy', label: 'Копировать', onSelect: () => undefined },
          { key: 'rename', label: 'Переименовать', onSelect: () => undefined },
          { key: 'delete', label: 'Удалить', danger: true, onSelect: () => undefined },
        ],
        onClose: () => undefined,
      }),
    )

    expect(markup).toContain('role="menu"')
    expect(markup).toContain('Копировать')
    expect(markup).toContain('Переименовать')
    expect(markup).toContain('Удалить')
    expect(markup.match(/role="menuitem"/g)?.length).toBe(3)
    expect(markup.match(/<button/g)?.length).toBe(3)
  })

  it('marks destructive items with the danger variant', () => {
    const markup = renderToStaticMarkup(
      createElement(DocListMenu, {
        anchor: testAnchor,
        items: [
          { key: 'rename', label: 'Переименовать', onSelect: () => undefined },
          { key: 'delete', label: 'Удалить', danger: true, onSelect: () => undefined },
        ],
        onClose: () => undefined,
      }),
    )

    expect(markup).toContain('doc-list-menu__item--danger')
    // The non-danger item must not carry the danger class.
    expect(markup.match(/doc-list-menu__item--danger/g)?.length).toBe(1)
  })
})

describe('documentMenuKeys', () => {
  it('gives owners share/copy/rename/delete', () => {
    expect(documentMenuKeys('owner')).toEqual(['share', 'copy', 'rename', 'delete'])
  })

  it('treats missing optional access as owner', () => {
    expect(documentMenuKeys(undefined)).toEqual(['share', 'copy', 'rename', 'delete'])
  })

  it('gives editors copy/rename without share or delete', () => {
    expect(documentMenuKeys('edit')).toEqual(['copy', 'rename'])
  })

  it('gives viewers copy only', () => {
    expect(documentMenuKeys('view')).toEqual(['copy'])
  })

  it('exposes «Поделиться» only in the owner matrix', () => {
    const owner = documentMenuKeys('owner')
    expect(owner).toContain('share')
    expect(documentMenuKeys('edit')).not.toContain('share')
    expect(documentMenuKeys('view')).not.toContain('share')
  })
})

describe('DocList shared root behavior', () => {
  it('renders the system shared root as «Общие» by kind, without menu button and without dragging', () => {
    folderList.set([folder({ id: 1, name: 'Root Shared', kind: 'shared' })])
    const markup = renderDocList()

    expect(markup).toContain(SHARED_ROOT_LABEL)
    expect(markup).not.toContain('Root Shared')
    expect(markup).not.toContain('Меню папки')
    expect(markup).not.toContain('draggable="true"')
  })

  it('does not treat a same-named private folder as the system root', () => {
    folderList.set([folder({ id: 1, name: SHARED_ROOT_LABEL, kind: 'user' })])
    const markup = renderDocList()

    expect(markup).toContain(`Меню папки «${SHARED_ROOT_LABEL}»`)
    expect(markup).toContain('draggable="true"')
  })

  it('renders a shared document placed in an inner recipient folder when that folder is open', () => {
    folderList.set([
      folder({ id: 1, name: 'Root Shared', kind: 'shared' }),
      folder({ id: 2, name: 'Получатель', parent_id: 1 }),
    ])
    documentList.set([
      document({ id: 10, title: 'Общий документ', folder_id: 2, access: 'view' }),
    ])
    setCurrentFolderId(2)
    const markup = renderDocList()

    expect(markup).toContain('Общий документ')
  })
})

describe('chooseDocListMenuPlacement', () => {
  it('opens downward when there is enough room below the row', () => {
    expect(
      chooseDocListMenuPlacement({
        boundaryTop: 0,
        boundaryBottom: 500,
        anchorTop: 300,
        anchorBottom: 350,
        menuHeight: 110,
      }),
    ).toBe('down')
  })

  it('flips upward when there is not enough room below in the viewport', () => {
    expect(
      chooseDocListMenuPlacement({
        boundaryTop: 30,
        boundaryBottom: 489,
        anchorTop: 365,
        anchorBottom: 464,
        menuHeight: 110,
      }),
    ).toBe('up')
  })

  it('chooses the side with more room when the menu fits neither way', () => {
    const base = {
      boundaryTop: 0,
      boundaryBottom: 200,
      menuHeight: 150,
    }

    expect(
      chooseDocListMenuPlacement({
        ...base,
        anchorTop: 60,
        anchorBottom: 120,
      }),
    ).toBe('down')
    expect(
      chooseDocListMenuPlacement({
        ...base,
        anchorTop: 120,
        anchorBottom: 140,
      }),
    ).toBe('up')
  })
})
