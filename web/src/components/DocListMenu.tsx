import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'

export interface DocListMenuItem {
  key: string
  label: string
  danger?: boolean
  onSelect: () => void
}

export interface DocListMenuProps {
  anchor: HTMLElement
  items: DocListMenuItem[]
  onClose: () => void
}

type DocListMenuPlacement = 'down' | 'up'

export interface DocListMenuPlacementInput {
  boundaryTop: number
  boundaryBottom: number
  anchorTop: number
  anchorBottom: number
  menuHeight: number
  gap?: number
  padding?: number
}

interface DocListMenuPosition {
  top: number
  left: number
}

const MENU_GAP_PX = 6
const MENU_VIEWPORT_PADDING_PX = 8

export function chooseDocListMenuPlacement({
  boundaryTop,
  boundaryBottom,
  anchorTop,
  anchorBottom,
  menuHeight,
  gap = MENU_GAP_PX,
  padding = MENU_VIEWPORT_PADDING_PX,
}: DocListMenuPlacementInput): DocListMenuPlacement {
  const roomBelow = boundaryBottom - anchorBottom - gap - padding
  const roomAbove = anchorTop - boundaryTop - gap - padding

  if (roomBelow >= menuHeight) {
    return 'down'
  }
  if (roomAbove >= menuHeight) {
    return 'up'
  }
  return roomAbove > roomBelow ? 'up' : 'down'
}

/**
 * A small dropdown menu anchored to a list row button. Closes on outside
 * pointer-down and on Escape (Escape is stopped so the surrounding modal
 * does not close at the same time).
 */
export function DocListMenu({ anchor, items, onClose }: DocListMenuProps) {
  const ref = useRef<HTMLDivElement>(null)
  const [position, setPosition] = useState<DocListMenuPosition | null>(null)

  useLayoutEffect(() => {
    const menu = ref.current
    if (!menu) {
      return
    }

    let animationFrame: number | null = null

    function updatePosition(): void {
      if (!menu) {
        return
      }
      const anchorRect = anchor.getBoundingClientRect()
      const menuHeight = menu.offsetHeight
      const menuWidth = menu.offsetWidth
      const placement = chooseDocListMenuPlacement({
        boundaryTop: 0,
        boundaryBottom: window.innerHeight,
        anchorTop: anchorRect.top,
        anchorBottom: anchorRect.bottom,
        menuHeight,
      })
      const top =
        placement === 'down'
          ? anchorRect.bottom + MENU_GAP_PX
          : anchorRect.top - menuHeight - MENU_GAP_PX
      const preferredLeft = anchorRect.right - menuWidth
      const maxLeft = window.innerWidth - menuWidth - MENU_VIEWPORT_PADDING_PX
      const left = Math.max(
        MENU_VIEWPORT_PADDING_PX,
        Math.min(preferredLeft, maxLeft),
      )
      setPosition((current) =>
        current !== null && current.top === top && current.left === left
          ? current
          : { top, left },
      )
    }

    function schedulePositionUpdate(): void {
      if (animationFrame !== null) {
        window.cancelAnimationFrame(animationFrame)
      }
      animationFrame = window.requestAnimationFrame(() => {
        animationFrame = null
        updatePosition()
      })
    }

    updatePosition()
    window.addEventListener('resize', schedulePositionUpdate)
    document.addEventListener('scroll', schedulePositionUpdate, true)
    return () => {
      if (animationFrame !== null) {
        window.cancelAnimationFrame(animationFrame)
      }
      window.removeEventListener('resize', schedulePositionUpdate)
      document.removeEventListener('scroll', schedulePositionUpdate, true)
    }
  }, [anchor])

  useEffect(() => {
    function handlePointerDown(event: globalThis.MouseEvent): void {
      const target = event.target as Node
      if (
        ref.current &&
        !ref.current.contains(target) &&
        !anchor.contains(target)
      ) {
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
  }, [anchor, onClose])

  const menu = (
    <div
      className="doc-list-menu"
      role="menu"
      ref={ref}
      style={{
        top: position?.top ?? 0,
        left: position?.left ?? 0,
        visibility: position === null ? 'hidden' : 'visible',
      }}
    >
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

  if (typeof document === 'undefined') {
    return menu
  }
  return createPortal(menu, document.body)
}
