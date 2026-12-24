import { useRef } from 'react'

import type { AudioUploadItem, AudioUploadStatus } from '../audio/useAudioUploads'
import { Icon } from './Icon'

export interface AudioUploadButtonProps {
  disabled?: boolean
  onFiles: (files: FileList) => void
}

export function AudioUploadButton({
  disabled = false,
  onFiles,
}: AudioUploadButtonProps) {
  const inputRef = useRef<HTMLInputElement>(null)

  return (
    <>
      <input
        ref={inputRef}
        type="file"
        accept="audio/*,.mp3,.wav,.m4a,.aac,.ogg,.opus,.flac,.webm"
        multiple
        hidden
        onChange={(event) => {
          const files = event.currentTarget.files
          if (files && files.length > 0) {
            onFiles(files)
          }
          event.currentTarget.value = ''
        }}
      />
      <button
        type="button"
        className="btn btn--icon"
        disabled={disabled}
        aria-label="Загрузить аудиофайлы"
        title="Загрузить аудиофайлы для распознавания"
        onClick={() => inputRef.current?.click()}
      >
        <Icon name="upload" />
      </button>
    </>
  )
}

const STATUS_LABELS: Record<AudioUploadStatus, string> = {
  queued: 'В очереди',
  decoding: 'Декодирование',
  waiting: 'Ожидание записи',
  sending: 'Передача аудио',
  transcribing: 'Распознавание речи',
  processing: 'Обработка реплик',
  done: 'Готово',
  error: 'Ошибка',
}

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) {
    return ''
  }
  if (bytes < 1024) {
    return `${bytes} Б`
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} КБ`
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} МБ`
}

export interface AudioUploadListProps {
  items: AudioUploadItem[]
}

export function AudioUploadList({ items }: AudioUploadListProps) {
  if (items.length === 0) {
    return null
  }

  return (
    <div className="audio-uploads" aria-label="Загрузка аудиофайлов">
      {items.map((item) => {
        const percent = Math.round(item.progress * 100)
        return (
          <div
            key={item.id}
            className={`audio-uploads__item audio-uploads__item--${item.status}`}
          >
            <div className="audio-uploads__topline">
              <span className="audio-uploads__name" title={item.name}>
                {item.name}
              </span>
              <span className="audio-uploads__size">{formatBytes(item.size)}</span>
              <span className={`badge audio-uploads__status audio-uploads__status--${item.status}`}>
                {STATUS_LABELS[item.status]}
              </span>
            </div>
            <div
              className="audio-uploads__progress"
              role="progressbar"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={percent}
              aria-label={`Прогресс обработки ${item.name}`}
            >
              <div
                className="audio-uploads__progress-fill"
                style={{ width: `${percent}%` }}
              />
            </div>
            <div className="audio-uploads__meta">
              <span>{percent}%</span>
              {item.status === 'processing' && item.utteranceCount > 0 && (
                <span>
                  реплик готово: {item.terminalCount} из {item.utteranceCount}
                </span>
              )}
              {item.note && <span>{item.note}</span>}
            </div>
            {item.error && (
              <div className="error-text audio-uploads__error" role="alert">
                {item.error}
              </div>
            )}
          </div>
        )
      })}
    </div>
  )
}
