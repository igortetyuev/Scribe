import { useEffect, useRef } from 'react'

export interface DocListMenuItem {
  key: string
  label: string
  danger?: boolean
  onSelect: () => void
}

export interface DocListMenuProps {
  items: DocListMenuItem[]
  onClose: () => void
}

/**
 * A small dropdown menu anchored inside a list row. Closes on outside
 * pointer-down and on Escape (Escape is stopped so the surrounding modal
 * does not close at the same time).
 */
export function DocListMenu({ items, onClose }: DocListMenuProps) {
  const ref = useRef<HTMLDivElement>(null)

  useEffect(() => {
    function handlePointerDown(event: globalThis.MouseEvent): void {
      if (ref.current && !ref.current.contains(event.target as Node)) {
        onClose()
      }
    }
    function handleKeyDown(event: globalThis.KeyboardEvent): void {
      if (event.key === 'Escape') {
        event.stopPropagation()
        onClose()
      }
    }
    document.addEventListener('mousedown', handlePointerDown)
    document.addEventListener('keydown', handleKeyDown)
    return () => {
      document.removeEventListener('mousedown', handlePointerDown)
      document.removeEventListener('keydown', handleKeyDown)
    }
  }, [onClose])

  return (
    <div className="doc-list-menu" role="menu" ref={ref}>
      {items.map((item) => (
        <button
          key={item.key}
          type="button"
          role="menuitem"
          className={
            item.danger
              ? 'doc-list-menu__item doc-list-menu__item--danger'
              : 'doc-list-menu__item'
          }
          onClick={() => {
            onClose()
            item.onSelect()
          }}
        >
          {item.label}
        </button>
      ))}
    </div>
  )
}