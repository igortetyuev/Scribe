import type { MouseEvent } from 'react'

import {
  bold,
  bulletList,
  heading1,
  heading2,
  heading3,
  inlineCode,
  insertImage,
  insertTable,
  italic,
  numberedList,
  strikethrough,
  type ToolbarTransform,
} from '../lib/mdToolbar'

export interface ToolbarProps {
  onTransform: (transform: ToolbarTransform) => void
  disabled?: boolean
  className?: string
}

interface ToolbarButton {
  label: string
  title: string
  transform: ToolbarTransform
}

const BUTTONS: ToolbarButton[] = [
  { label: 'Ж', title: 'Жирный', transform: bold },
  { label: 'К', title: 'Курсив', transform: italic },
  { label: 'З', title: 'Зачёркнутый', transform: strikethrough },
  { label: 'Код', title: 'Встроенный код', transform: inlineCode },
  { label: 'H1', title: 'Заголовок 1', transform: heading1 },
  { label: 'H2', title: 'Заголовок 2', transform: heading2 },
  { label: 'H3', title: 'Заголовок 3', transform: heading3 },
  { label: '• Список', title: 'Маркированный список', transform: bulletList },
  { label: '1. Список', title: 'Нумерованный список', transform: numberedList },
  { label: 'Таблица', title: 'Вставить таблицу', transform: insertTable },
]

export function Toolbar({
  onTransform,
  disabled = false,
  className,
}: ToolbarProps) {
  function preventFocusLoss(event: MouseEvent<HTMLButtonElement>): void {
    event.preventDefault()
  }

  function run(transform: ToolbarTransform): void {
    if (disabled) {
      return
    }
    onTransform(transform)
  }

  function insertImageFromPrompt(): void {
    if (disabled || typeof window === 'undefined') {
      return
    }
    const enteredUrl = window.prompt('Адрес изображения (URL):')
    if (enteredUrl === null) {
      return
    }
    const url = enteredUrl.trim()
    if (!url) {
      return
    }
    const enteredAlt = window.prompt('Альтернативный текст изображения:', '')
    const alt = enteredAlt === null ? '' : enteredAlt
    onTransform((text, selection) => insertImage(text, selection, url, alt))
  }

  return (
    <div
      className={`md-toolbar${className ? ` ${className}` : ''}`}
      role="toolbar"
      aria-label="Форматирование markdown"
    >
      {BUTTONS.map((button) => (
        <button
          key={button.label}
          type="button"
          className="btn btn--small md-toolbar__btn"
          title={button.title}
          aria-label={button.title}
          disabled={disabled}
          onMouseDown={preventFocusLoss}
          onClick={() => run(button.transform)}
        >
          {button.label}
        </button>
      ))}
      <button
        type="button"
        className="btn btn--small md-toolbar__btn"
        title="Вставить изображение по URL"
        aria-label="Вставить изображение по URL"
        disabled={disabled}
        onMouseDown={preventFocusLoss}
        onClick={insertImageFromPrompt}
      >
        Изображение
      </button>
    </div>
  )
}
