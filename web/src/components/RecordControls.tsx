import {
  PCM_BYTES_PER_SECOND,
  microphoneBlockedReason,
  type ScribeSocketSnapshot,
} from '../audio/scribeSocket'
import type { ReactNode } from 'react'

import type { ConnectionState } from '../store'
import { Icon } from './Icon'

export interface RecordControlsProps {
  snapshot: ScribeSocketSnapshot
  canEdit?: boolean
  onStart: () => void
  onPause: () => void
  onResume: () => void
  onStop: () => void
  uploadAction?: ReactNode
  extraActions?: ReactNode
}

const CONNECTION_LABELS: Record<ConnectionState, string> = {
  disconnected: 'не подключено',
  connecting: 'подключение…',
  connected: 'подключено',
  reconnecting: 'переподключение…',
  error: 'ошибка соединения',
}

export function formatLostSeconds(lostBytes: number): string {
  const seconds = lostBytes / PCM_BYTES_PER_SECOND
  if (!Number.isFinite(seconds) || seconds <= 0) {
    return '0'
  }
  const rounded = Math.round(seconds * 10) / 10
  if (rounded <= 0) {
    return '0.1'
  }
  return String(rounded)
}

export function recordingStateLabel(snapshot: ScribeSocketSnapshot): string {
  if (snapshot.desiredRecording) {
    if (snapshot.inputSource === 'file') {
      return 'Загрузка аудиофайла'
    }
    if (snapshot.ownedRecording) {
      if (snapshot.ownedPaused || snapshot.desiredPaused) {
        return 'Пауза'
      }
      return snapshot.activeSessions > 1
        ? 'Идёт запись (и в других окнах)'
        : 'Идёт запись'
    }
    if (snapshot.starting) {
      return 'Включение микрофона…'
    }
    return snapshot.desiredPaused ? 'Пауза (ожидание сессии)' : 'Запуск записи…'
  }
  if (snapshot.ownedRecording) {
    return 'Остановка…'
  }
  if (snapshot.recording) {
    return snapshot.documentPaused
      ? 'Пауза (другое окно)'
      : 'Идёт запись (другое окно)'
  }
  return 'Запись не идёт'
}

export function RecordControls({
  snapshot,
  canEdit = true,
  onStart,
  onPause,
  onResume,
  onStop,
  uploadAction,
  extraActions,
}: RecordControlsProps) {
  const blockedReason = microphoneBlockedReason()
  const connection = snapshot.connection
  const connecting =
    connection === 'connecting' || connection === 'reconnecting'
  const isActive = snapshot.desiredRecording
  const paused = snapshot.desiredPaused
  const speech = snapshot.speech
  const isFileUpload = snapshot.inputSource === 'file'
  const stopLabel =
    isFileUpload && isActive
      ? 'Остановить загрузку аудиофайла'
      : 'Остановить запись и освободить микрофон'
  const startDisabled =
    blockedReason !== null ||
    snapshot.starting ||
    snapshot.ownedRecording ||
    connecting
  const badgePaused = snapshot.ownedRecording
    ? snapshot.ownedPaused || snapshot.desiredPaused
    : snapshot.documentPaused

  return (
    <div className="record-controls" aria-label="Управление записью">
      <div className="record-controls__status" role="status" aria-live="polite">
        <span
          className={`badge record-controls__connection record-controls__connection--${connection}`}
        >
          Соединение: {CONNECTION_LABELS[connection]}
        </span>
        <span
          className={`badge record-controls__state${
            snapshot.recording && !badgePaused
              ? ' record-controls__state--recording'
              : ''
          }${snapshot.recording && badgePaused ? ' record-controls__state--paused' : ''}`}
        >
          {recordingStateLabel(snapshot)}
        </span>
        <span
          className={`badge vad-indicator${
            speech ? ' vad-indicator--speech' : ''
          }`}
          role="status"
          aria-live="polite"
          aria-label={speech ? 'Речь обнаружена' : 'Речь не обнаружена'}
        >
          <span className="vad-indicator__dot" aria-hidden="true" />
          {speech ? 'Речь' : 'Тишина'}
        </span>
      </div>

      {canEdit && (
        <div className="record-controls__actions">
          {!isActive && (
            <button
              type="button"
              className="btn btn--primary btn--icon"
              onClick={onStart}
              disabled={startDisabled}
              aria-label="Начать запись"
              title={
                blockedReason ??
                (connecting
                  ? 'Подождите подключения к серверу'
                  : 'Начать запись с микрофона')
              }
            >
              <Icon name="mic" />
            </button>
          )}
          {uploadAction}
          {isActive && !paused && !isFileUpload && (
            <button
              type="button"
              className="btn"
              onClick={onPause}
              disabled={snapshot.starting}
              aria-label="Приостановить запись"
              title="Приостановить запись (микрофон остаётся включённым)"
            >
              Пауза
            </button>
          )}
          {isActive && paused && !isFileUpload && (
            <button
              type="button"
              className="btn btn--primary"
              onClick={onResume}
              disabled={snapshot.starting}
              aria-label="Продолжить запись"
              title="Продолжить запись"
            >
              Продолжить
            </button>
          )}
          {(isActive || snapshot.ownedRecording) && (
            <button
              type="button"
              className="btn btn--danger"
              onClick={onStop}
              aria-label={stopLabel}
              title={stopLabel}
            >
              Стоп
            </button>
          )}
          {extraActions}
        </div>
      )}

      {snapshot.lostBytes > 0 && (
        <div className="record-controls__lost" role="status">
          потеряно {formatLostSeconds(snapshot.lostBytes)} с
        </div>
      )}
      {blockedReason && (
        <div className="error-text record-controls__blocked" role="alert">
          {blockedReason}
        </div>
      )}
      {snapshot.error && (
        <div className="error-text record-controls__error" role="alert">
          {snapshot.error}
        </div>
      )}
    </div>
  )
}
