import type { UtteranceOut } from '../types'
import { Icon } from './Icon'
import { ThoughtBlock } from './ThoughtBlock'

export interface ReplicaItemProps {
  utterance: UtteranceOut
  selected: boolean
  retrying?: boolean
  retryError?: string | null
  deletable?: boolean
  deleting?: boolean
  deleteError?: string | null
  onSelect: (id: number) => void
  onRetry?: (utterance: UtteranceOut) => void
  onDelete?: (utterance: UtteranceOut) => void
}

const TIME_FORMATTER = new Intl.DateTimeFormat('ru', {
  hour: '2-digit',
  minute: '2-digit',
  hour12: false,
})

const KIND_LABELS: Record<string, string> = {
  manual: '✎ ручное',
  manual_trigger: '✎ учёт правки',
  import: '📄 импорт',
  restore: '↺ восстановление',
  proofread: '✓ вычитка',
  reprocess: '⟳ повторная обработка',
}

const STATUS_LABELS: Record<string, string> = {
  collecting: 'сбор…',
  pending: 'ожидает',
  processing: 'обработка…',
  applied: 'применено',
  noop: 'без изменений',
  failed: 'ошибка',
}

const MANUAL_CONFLICT_MESSAGE =
  'Ручная правка не применена: документ уже изменился.'

const FAILED_MESSAGES: Record<string, string> = {
  llm_key_missing: 'Ключ LLM не задан.',
  llm_auth: 'Ошибка авторизации LLM.',
  llm_failed: 'Не удалось получить ответ LLM.',
  llm_invalid_output: 'Некорректный ответ LLM.',
  llm_timeout: 'Превышено время ожидания LLM.',
  llm_bad_request:
    'Запрос отклонён. Проверьте точное имя модели, совместимость эндпоинта и лимиты.',
  llm_unavailable: 'Эндпоинт недоступен или не отвечает.',
  llm_protocol: 'Эндпоинт вернул неожиданный формат протокола.',
  llm_key_unreadable: 'Сохранённый ключ не удалось расшифровать или прочитать.',
  invalid_operation: 'Операция LLM отклонена.',
  quota_exceeded: 'Превышен лимит LLM. Попробуйте позже.',
  stt_failed: 'Не удалось распознать речь.',
  stt_auth: 'Ошибка авторизации STT.',
  doc_too_large:
    'Документ слишком большой для вычитки. Увеличьте лимит в настройках.',
  conflict: 'Документ изменился во время обработки.',
  editor_error: 'Внутренняя ошибка обработки.',
  manual_transfer_failed: 'Не удалось перенести ручную правку.',
  manual_trigger_failed: 'Не удалось учесть ручную правку в контексте документа.',
}

const DETAIL_LIMIT = 160
const DETAIL_CODES = new Set([
  'llm_bad_request',
  'llm_unavailable',
  'llm_protocol',
])

function formatFailureDetail(
  errorCode: string | null,
  errorDetail: string | null,
): string | null {
  if (!errorCode || !DETAIL_CODES.has(errorCode) || !errorDetail) {
    return null
  }
  const trimmed = errorDetail.trim()
  if (!trimmed) {
    return null
  }
  return trimmed.length > DETAIL_LIMIT
    ? `${trimmed.slice(0, DETAIL_LIMIT)}…`
    : trimmed
}

export function isUnappliedManualConflict(
  utterance: Pick<
    UtteranceOut,
    'kind' | 'status' | 'error_code' | 'error_detail' | 'version_id'
  >,
): boolean {
  return (
    utterance.kind === 'manual' &&
    utterance.status === 'failed' &&
    utterance.error_code === 'conflict' &&
    utterance.error_detail === 'manual_edit_not_applied' &&
    utterance.version_id === null
  )
}

export function formatUtteranceTime(iso: string | null | undefined): string {
  if (!iso) {
    return '--:--'
  }
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) {
    return '--:--'
  }
  return TIME_FORMATTER.format(date)
}

export function ReplicaItem({
  utterance,
  selected,
  retrying = false,
  retryError = null,
  deletable = false,
  deleting = false,
  deleteError = null,
  onSelect,
  onRetry,
  onDelete,
}: ReplicaItemProps) {
  const timestamp = utterance.started_at ?? utterance.created_at
  const formattedTime = formatUtteranceTime(timestamp)
  const kindLabel = KIND_LABELS[utterance.kind] ?? null
  const statusLabel = STATUS_LABELS[utterance.status] ?? utterance.status
  const isFailed = utterance.status === 'failed'
  const isConflict = utterance.error_code === 'conflict'
  const unappliedManualConflict = isUnappliedManualConflict(utterance)
  const failedMessage = utterance.error_code
    ? unappliedManualConflict
      ? MANUAL_CONFLICT_MESSAGE
      : (FAILED_MESSAGES[utterance.error_code] ?? 'Ошибка обработки.')
    : null
  const failureDetail = formatFailureDetail(
    utterance.error_code,
    utterance.error_detail,
  )

  return (
    <li
      className={`replica-item${selected ? ' replica-item--selected' : ''}${
        isFailed ? ' replica-item--failed' : ''
      }`}
      data-utterance-id={utterance.id}
    >
      <div className="replica-item__main">
        <button
          type="button"
          className="replica-item__select"
          aria-pressed={selected}
          aria-label={`Реплика ${utterance.seq}${selected ? ', выбрана' : ''}`}
          onClick={() => onSelect(utterance.id)}
        >
          <time
            className="replica-item__time"
            dateTime={timestamp ?? undefined}
            title={timestamp ?? undefined}
          >
            {formattedTime}
          </time>
          <span
            className={`replica-item__text${
              utterance.text ? '' : ' replica-item__text--empty'
            }`}
          >
            {utterance.text || 'Текст появится после распознавания…'}
          </span>
          <span className="replica-item__badges">
            {kindLabel && (
              <span className="badge replica-item__kind">{kindLabel}</span>
            )}
            <span
              className={`badge replica-item__status replica-item__status--${utterance.status}`}
            >
              {statusLabel}
            </span>
            {isConflict && (
              <span className="badge replica-item__status replica-item__status--failed">
                ⚠ конфликт
              </span>
            )}
          </span>
        </button>
        {isFailed && !unappliedManualConflict && onRetry && (
          <button
            type="button"
            className="btn btn--small btn--danger replica-item__retry"
            disabled={retrying || deleting}
            onClick={(event) => {
              event.stopPropagation()
              onRetry(utterance)
            }}
            aria-label={`Повторить обработку реплики ${utterance.seq}`}
            title="Повторить обработку реплики"
          >
            {retrying ? 'Повтор…' : 'Повторить'}
          </button>
        )}
        {deletable && onDelete && (
          <button
            type="button"
            className="btn btn--small btn--icon btn--danger replica-item__delete"
            disabled={deleting || retrying}
            onClick={(event) => {
              event.stopPropagation()
              onDelete(utterance)
            }}
            aria-label={`Удалить последний шаг истории ${utterance.seq}`}
            title="Удалить последний шаг истории"
          >
            <Icon name={deleting ? 'loader' : 'trash'} size={14} />
          </button>
        )}
      </div>
      {isFailed && failedMessage && (
        <div className="replica-item__failure-note">
          {failedMessage}
          {failureDetail ? ` ${failureDetail}` : ''}
        </div>
      )}
      {retryError && (
        <div className="error-text replica-item__error" role="alert">
          {retryError}
        </div>
      )}
      {deleteError && (
        <div className="error-text replica-item__error" role="alert">
          {deleteError}
        </div>
      )}
      <ThoughtBlock utterance={utterance} />
    </li>
  )
}
