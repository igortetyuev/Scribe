import type { UtteranceOut } from '../types'

export const REPROCESS_ERROR_MESSAGES: Record<string, string> = {
  document_busy:
    'Документ занят: дождитесь окончания записи и обработки реплик.',
  nothing_to_reprocess: 'В документе нет реплик для повторной обработки.',
}

export const REPROCESS_FALLBACK_ERROR =
  'Не удалось запустить повторную обработку.'

const BUSY_STATUSES = new Set(['collecting', 'pending', 'processing'])

export function isDocumentBusy(
  utterances: ReadonlyArray<Pick<UtteranceOut, 'kind' | 'status'>>,
): boolean {
  return utterances.some((utterance) => BUSY_STATUSES.has(utterance.status))
}

export function describeReprocessError(
  code: string | null | undefined,
): string {
  if (
    code &&
    Object.prototype.hasOwnProperty.call(REPROCESS_ERROR_MESSAGES, code)
  ) {
    return REPROCESS_ERROR_MESSAGES[code]
  }
  return REPROCESS_FALLBACK_ERROR
}
