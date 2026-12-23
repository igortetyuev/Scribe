import type { UtteranceOut } from '../types'

export const PROOFREAD_ERROR_MESSAGES: Record<string, string> = {
  proofread_in_progress:
    'Вычитка уже выполняется. Дождитесь завершения текущей вычитки.',
  document_empty: 'В документе нет текста для вычитки.',
  doc_too_large:
    'Документ слишком большой для вычитки. Увеличьте лимит в настройках.',
}

export const PROOFREAD_FALLBACK_ERROR =
  'Не удалось выполнить вычитку документа.'

export function isProofreadInFlight(
  utterances: ReadonlyArray<Pick<UtteranceOut, 'kind' | 'status'>>,
): boolean {
  return utterances.some(
    (utterance) =>
      utterance.kind === 'proofread' &&
      (utterance.status === 'pending' || utterance.status === 'processing'),
  )
}

export function describeProofreadError(
  code: string | null | undefined,
): string {
  if (
    code &&
    Object.prototype.hasOwnProperty.call(PROOFREAD_ERROR_MESSAGES, code)
  ) {
    return PROOFREAD_ERROR_MESSAGES[code]
  }
  return PROOFREAD_FALLBACK_ERROR
}
