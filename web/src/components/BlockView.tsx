import type { KeyboardEvent } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

import type { Block } from '../types'

export interface BlockViewProps {
  block: Block
  highlighted?: boolean
  editable?: boolean
  onClick?: () => void
}

const REMARK_PLUGINS = [remarkGfm]

export function BlockView({
  block,
  highlighted = false,
  editable = false,
  onClick,
}: BlockViewProps) {
  function handleKeyDown(event: KeyboardEvent<HTMLDivElement>): void {
    if (!editable || !onClick) {
      return
    }
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault()
      onClick()
    }
  }

  const classes = [
    'doc-block',
    editable ? 'doc-block--editable' : 'doc-block--readonly',
    highlighted ? 'doc-block--highlighted' : '',
  ]
    .filter(Boolean)
    .join(' ')

  return (
    <div
      className={classes}
      onClick={editable ? onClick : undefined}
      onKeyDown={handleKeyDown}
      role={editable ? 'button' : undefined}
      tabIndex={editable ? 0 : undefined}
      title={editable ? 'Нажмите, чтобы редактировать блок' : undefined}
    >
      <ReactMarkdown remarkPlugins={REMARK_PLUGINS}>{block.md}</ReactMarkdown>
    </div>
  )
}
