import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import { DocListMenu } from '../src/components/DocListMenu'

describe('DocListMenu', () => {
  it('renders every menu item as a focusable button', () => {
    const markup = renderToStaticMarkup(
      createElement(DocListMenu, {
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