import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import { chooseDocListMenuPlacement, DocListMenu } from '../src/components/DocListMenu'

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
