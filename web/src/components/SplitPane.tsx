import { useRef, useState, type CSSProperties, type KeyboardEvent, type PointerEvent, type ReactNode } from 'react'

import {
  DEFAULT_SPLIT_RATIO,
  MAX_SPLIT_RATIO,
  MIN_SPLIT_RATIO,
  clampSplitRatio,
  loadSplitRatio,
  paneFractions,
  ratioFromPointer,
  saveSplitRatio,
} from '../lib/splitRatio'

export interface SplitPaneProps {
  left: ReactNode
  right: ReactNode
  className?: string
  onRatioChange?: (ratio: number) => void
}

export function SplitPane({ left, right, className, onRatioChange }: SplitPaneProps) {
  const containerRef = useRef<HTMLDivElement>(null)
  const dragPointerRef = useRef<number | null>(null)
  const ratioRef = useRef(0)
  const [ratio, setRatio] = useState(() => {
    const initial = loadSplitRatio()
    ratioRef.current = initial
    return initial
  })

  function updateRatio(next: number, persist: boolean): void {
    const clamped = clampSplitRatio(next)
    ratioRef.current = clamped
    setRatio(clamped)
    if (persist) {
      saveSplitRatio(clamped)
    }
    onRatioChange?.(clamped)
  }

  function handlePointerDown(event: PointerEvent<HTMLDivElement>): void {
    if (event.pointerType === 'mouse' && event.button !== 0) {
      return
    }
    event.preventDefault()
    dragPointerRef.current = event.pointerId
    event.currentTarget.setPointerCapture(event.pointerId)
    event.currentTarget.focus()
  }

  function handlePointerMove(event: PointerEvent<HTMLDivElement>): void {
    if (dragPointerRef.current !== event.pointerId) {
      return
    }
    const container = containerRef.current
    if (!container) {
      return
    }
    const rect = container.getBoundingClientRect()
    updateRatio(ratioFromPointer(event.clientX, rect.left, rect.width), false)
  }

  function endDrag(event: PointerEvent<HTMLDivElement>): void {
    if (dragPointerRef.current !== event.pointerId) {
      return
    }
    dragPointerRef.current = null
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId)
    }
    saveSplitRatio(ratioRef.current)
  }

  function handleKeyDown(event: KeyboardEvent<HTMLDivElement>): void {
    const step = event.shiftKey ? 0.1 : 0.02
    let next = ratioRef.current
    if (event.key === 'ArrowLeft') {
      next -= step
    } else if (event.key === 'ArrowRight') {
      next += step
    } else if (event.key === 'Home') {
      next = MIN_SPLIT_RATIO
    } else if (event.key === 'End') {
      next = MAX_SPLIT_RATIO
    } else {
      return
    }
    event.preventDefault()
    updateRatio(next, true)
  }

  const fractions = paneFractions(ratio)
  const style = {
    '--split-left': `${fractions.left}fr`,
    '--split-right': `${fractions.right}fr`,
  } as CSSProperties

  return (
    <div
      ref={containerRef}
      className={className ? `split-pane ${className}` : 'split-pane'}
      style={style}
    >
      <section className="split-pane__pane split-pane__pane--left" aria-label="Реплики">
        {left}
      </section>
      <div
        className="split-pane__divider"
        role="separator"
        aria-orientation="vertical"
        aria-label="Изменить ширину панелей"
        aria-valuemin={Math.round(MIN_SPLIT_RATIO * 100)}
        aria-valuemax={Math.round(MAX_SPLIT_RATIO * 100)}
        aria-valuenow={Math.round(ratio * 100)}
        aria-valuetext={`${Math.round(ratio * 100)}% ширины слева`}
        tabIndex={0}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        onKeyDown={handleKeyDown}
        onDoubleClick={() => updateRatio(DEFAULT_SPLIT_RATIO, true)}
      />
      <section className="split-pane__pane split-pane__pane--right" aria-label="Документ">
        {right}
      </section>
    </div>
  )
}
