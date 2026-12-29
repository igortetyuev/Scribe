import { PROOFREAD_ERROR_MESSAGES } from './lib/proofread'
import { REPROCESS_ERROR_MESSAGES } from './lib/reprocess'
import type {
  ContentUpdateRequest,
  DocumentCreateRequest,
  DocumentDetailOut,
  DocumentImportRequest,
  DocumentOut,
  DocumentPatchRequest,
  EffectiveSettings,
  FolderCreateRequest,
  FolderOut,
  FolderPatchRequest,
  AuthUser,
  KeyStatus,
  LeaseOut,
  LlmKeyRequest,
  LoginRequest,
  PasswordChangeRequest,
  ManualOpRequest,
  RestoreRequest,
  SemanticCheckResult,
  SettingsUpdate,
  ShareCreateRequest,
  ShareOut,
  SharePermissionRequest,
  SharingOverview,
  TextUtteranceCreateRequest,
  VersionOut,
} from './types'

export class ApiError extends Error {
  readonly status: number
  readonly code: string | null

  constructor(status: number, message: string, code: string | null = null) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
  }
}

export interface ApiRequestOptions {
  method?: 'GET' | 'POST' | 'PUT' | 'PATCH' | 'DELETE'
  body?: unknown
  headers?: Record<string, string>
  signal?: AbortSignal
}

export const EDIT_LEASE_TOKEN_HEADER = 'X-Scribe-Edit-Lease-Token'

export function withBasePath(
  path: string,
  base: string = import.meta.env.BASE_URL,
): string {
  if (!base || base === '/') {
    return path
  }
  const prefix = base.endsWith('/') ? base.slice(0, -1) : base
  return `${prefix}${path}`
}

const ERROR_MESSAGES: Record<string, string> = {
  document_not_found: 'Документ не найден.',
  version_not_found: 'Версия не найдена.',
  utterance_not_found: 'Реплика не найдена.',
  utterance_not_failed: 'Повторить можно только неудачную реплику.',
  utterance_not_last: 'Можно удалить только последний шаг истории.',
  utterance_not_deletable:
    'Этот шаг нельзя удалить без нарушения истории документа.',
  head_moved: 'Документ уже изменился. Обновите данные и повторите действие.',
  title_too_long: 'Название слишком длинное (максимум 200 символов).',
  invalid_title: 'Название содержит недопустимые символы.',
  filename_required: 'Не указано имя файла.',
  invalid_filename: 'Имя файла содержит недопустимые символы.',
  document_too_large: 'Документ слишком большой (максимум 1 000 000 символов).',
  block_too_large: 'Блок слишком большой.',
  invalid_document_text: 'Текст документа содержит недопустимые символы.',
  utterance_text_required: 'Введите текст реплики.',
  utterance_text_too_large:
    'Текст реплики слишком длинный (максимум 20 000 символов).',
  invalid_utterance_text: 'Текст реплики содержит недопустимые символы.',
  folder_not_found: 'Папка не найдена.',
  folder_not_empty: 'Нельзя удалить папку, пока она содержит документы или вложенные папки.',
  folder_cycle:
    'Нельзя переместить папку в саму себя или в одну из своих вложенных папок.',
  folder_name_required: 'Укажите название папки.',
  folder_name_too_long:
    'Название папки слишком длинное (максимум 200 символов).',
  invalid_folder_name: 'Название папки содержит недопустимые символы.',
  invalid_folder: 'Указана несуществующая папка.',
  empty_patch: 'Нет изменений для сохранения.',
  edit_lease_not_active: 'Блокировка редактирования больше не активна.',
  too_many_edit_leases:
    'Слишком много активных блокировок редактирования. Закройте лишние вкладки.',
  invalid_api_key: 'Некорректный ключ API.',
  secret_key_not_configured:
    'Сервер не настроен для хранения ключей (не задан SCRIBE_SECRET_KEY).',
  csrf_required: 'Запрос отклонён защитой сервера (нужен заголовок X-Scribe).',
  unsupported_media_type: 'Сервер ожидает JSON-запрос.',
  body_too_large: 'Запрос слишком большой.',
  invalid_host: 'Недопустимый адрес хоста.',
  llm_key_missing: 'Ключ LLM не задан для текущего base_url.',
  llm_key_unreadable: 'Сохранённый ключ LLM не удаётся расшифровать. Введите ключ заново.',
  invalid_credentials: 'Неверное имя пользователя или пароль.',
  authentication_required: 'Сессия истекла. Войдите заново.',
  invalid_current_password: 'Текущий пароль неверен.',
  too_many_attempts: 'Слишком много попыток входа. Подождите и повторите позже.',
  quota_exceeded:
    'Превышен лимит запросов к языковой модели. Подождите и повторите попытку позже.',
  admin_required: 'Действие доступно только администратору.',
  invalid_password: 'Пароль должен содержать от 12 до 256 символов и хотя бы 2 из 4 типов символов.',
  share_recipient_unavailable:
    'Получатель недоступен. Проверьте имя пользователя и повторите попытку.',
  invalid_username: 'Некорректное имя пользователя.',
  invalid_permission: 'Недопустимый уровень доступа.',
  self_share: 'Нельзя расшарить документ самому себе.',
  permission_conflict:
    'У этого получателя уже есть доступ к документу с другим уровнем.',
  share_not_pending: 'Приглашение больше не ожидает ответа.',
  share_not_accepted: 'Этот общий доступ ещё не принят.',
  must_leave_first:
    'Сначала выйдите из общего документа, затем заблокируйте отправителя.',
  share_not_found: 'Общий доступ не найден.',
  block_not_found: 'Блокировка отправителя не найдена.',
  system_folder_protected:
    'Системную папку нельзя переименовывать, перемещать или удалять.',
  shared_folder_boundary:
    'Нельзя перемещать элементы между личным и общим деревом.',
  mixed_shared_patch_unsupported:
    'Общий документ нельзя одновременно переименовывать и перемещать.',
  edit_access_required: 'Для этого действия нужен доступ на редактирование.',
  ...PROOFREAD_ERROR_MESSAGES,
  ...REPROCESS_ERROR_MESSAGES,
}

export function describeApiError(err: unknown): string {
  if (err instanceof ApiError) {
    if (err.code && ERROR_MESSAGES[err.code]) {
      return ERROR_MESSAGES[err.code]
    }
    if (err.status === 422) {
      return 'Сервер отклонил данные (422). Проверьте значения полей.'
    }
    if (err.status === 413) {
      return ERROR_MESSAGES.body_too_large
    }
    if (err.status === 404) {
      return 'Запись не найдена.'
    }
    if (err.status === 403) {
      return 'Запрос отклонён защитой сервера.'
    }
    if (err.status === 503) {
      return 'Сервис временно недоступен.'
    }
    if (err.status >= 500) {
      return 'Сервер временно недоступен или произошла внутренняя ошибка.'
    }
    return `Ошибка запроса (${err.status}).`
  }
  if (err instanceof TypeError) {
    return 'Сервер недоступен. Проверьте подключение и запущен ли backend.'
  }
  if (err instanceof Error && err.message) {
    return err.message
  }
  return 'Неизвестная ошибка.'
}

function extractErrorInfo(payload: unknown, status: number): {
  message: string
  code: string | null
} {
  let message = `HTTP ${status}`
  let code: string | null = null
  if (payload && typeof payload === 'object' && 'detail' in payload) {
    const detail = (payload as { detail: unknown }).detail
    if (typeof detail === 'string') {
      message = detail
    } else if (Array.isArray(detail)) {
      code = 'validation_error'
      message = 'validation_error'
    } else if (detail && typeof detail === 'object') {
      const record = detail as Record<string, unknown>
      if (typeof record.code === 'string') {
        code = record.code
        message = record.code
      }
      if (typeof record.message === 'string') {
        message = record.message
      }
    }
  }
  return { message, code }
}

let authenticationRequiredHandler: (() => void) | null = null

/**
 * Registers a callback invoked whenever any API request fails with
 * 401 `authentication_required`. The store uses this to centrally clear
 * auth state for direct component API calls. The handler must be a no-op
 * when auth state is already unknown/unauthenticated to avoid loops.
 */
export function setAuthenticationRequiredHandler(
  handler: (() => void) | null,
): void {
  authenticationRequiredHandler = handler
}

async function requestRaw(
  path: string,
  options: ApiRequestOptions = {},
): Promise<Response> {
  const method = options.method ?? 'GET'
  const headers = new Headers()
  headers.set('X-Scribe', '1')
  if (options.headers) {
    for (const [name, value] of Object.entries(options.headers)) {
      headers.set(name, value)
    }
  }
  if (method === 'POST' || method === 'PUT' || method === 'PATCH') {
    headers.set('Content-Type', 'application/json')
  }
  const hasBody = options.body !== undefined
  const response = await fetch(withBasePath(path), {
    method,
    headers,
    body: hasBody ? JSON.stringify(options.body) : undefined,
    signal: options.signal,
    credentials: 'same-origin',
  })
  if (!response.ok) {
    let payload: unknown = null
    try {
      payload = await response.json()
    } catch {
      payload = null
    }
    const info = extractErrorInfo(payload, response.status)
    if (response.status === 401 && info.code === 'authentication_required') {
      if (authenticationRequiredHandler) {
        authenticationRequiredHandler()
      }
    }
    throw new ApiError(response.status, info.message, info.code)
  }
  return response
}

export async function apiFetch<T>(
  path: string,
  options: ApiRequestOptions = {},
): Promise<T> {
  const response = await requestRaw(path, options)
  if (response.status === 204) {
    return undefined as T
  }
  return (await response.json()) as T
}

async function apiFetchText(
  path: string,
  options: ApiRequestOptions = {},
): Promise<string> {
  const response = await requestRaw(path, options)
  return response.text()
}

export async function listDocuments(signal?: AbortSignal): Promise<DocumentOut[]> {
  return apiFetch<DocumentOut[]>('/api/documents', { signal })
}

export async function createDocument(
  payload: DocumentCreateRequest = {},
  signal?: AbortSignal,
): Promise<DocumentDetailOut> {
  return apiFetch<DocumentDetailOut>('/api/documents', {
    method: 'POST',
    body: payload,
    signal,
  })
}

export async function getDocument(
  documentId: number,
  signal?: AbortSignal,
): Promise<DocumentDetailOut> {
  return apiFetch<DocumentDetailOut>(`/api/documents/${documentId}`, { signal })
}

export async function patchDocument(
  documentId: number,
  payload: DocumentPatchRequest,
  signal?: AbortSignal,
): Promise<DocumentOut> {
  return apiFetch<DocumentOut>(`/api/documents/${documentId}`, {
    method: 'PATCH',
    body: payload,
    signal,
  })
}

export async function deleteDocument(documentId: number): Promise<void> {
  await apiFetch<void>(`/api/documents/${documentId}`, { method: 'DELETE' })
}

export async function copyDocument(
  documentId: number,
  signal?: AbortSignal,
): Promise<DocumentOut> {
  return apiFetch<DocumentOut>(`/api/documents/${documentId}/copy`, {
    method: 'POST',
    signal,
  })
}

export async function listFolders(signal?: AbortSignal): Promise<FolderOut[]> {
  return apiFetch<FolderOut[]>('/api/folders', { signal })
}

export async function createFolder(
  payload: FolderCreateRequest,
  signal?: AbortSignal,
): Promise<FolderOut> {
  return apiFetch<FolderOut>('/api/folders', {
    method: 'POST',
    body: payload,
    signal,
  })
}

export async function patchFolder(
  folderId: number,
  payload: FolderPatchRequest,
  signal?: AbortSignal,
): Promise<FolderOut> {
  return apiFetch<FolderOut>(`/api/folders/${folderId}`, {
    method: 'PATCH',
    body: payload,
    signal,
  })
}

export async function deleteFolder(folderId: number): Promise<void> {
  await apiFetch<void>(`/api/folders/${folderId}`, { method: 'DELETE' })
}

export async function importDocument(
  payload: DocumentImportRequest,
  signal?: AbortSignal,
): Promise<DocumentDetailOut> {
  return apiFetch<DocumentDetailOut>('/api/documents/import', {
    method: 'POST',
    body: payload,
    signal,
  })
}

export async function getDocumentVersion(
  documentId: number,
  versionId: number,
  signal?: AbortSignal,
): Promise<VersionOut> {
  return apiFetch<VersionOut>(`/api/documents/${documentId}/versions/${versionId}`, {
    signal,
  })
}

export async function exportDocument(
  documentId: number,
  versionId?: number,
  signal?: AbortSignal,
): Promise<string> {
  const query = versionId !== undefined ? `?version_id=${versionId}` : ''
  return apiFetchText(`/api/documents/${documentId}/export${query}`, { signal })
}

export async function createManualOp(
  documentId: number,
  payload: ManualOpRequest,
  signal?: AbortSignal,
): Promise<DocumentDetailOut> {
  return apiFetch<DocumentDetailOut>(`/api/documents/${documentId}/manual-op`, {
    method: 'POST',
    body: payload,
    signal,
  })
}

export async function putDocumentContent(
  documentId: number,
  payload: ContentUpdateRequest,
  signal?: AbortSignal,
): Promise<DocumentDetailOut> {
  return apiFetch<DocumentDetailOut>(`/api/documents/${documentId}/content`, {
    method: 'PUT',
    body: payload,
    signal,
  })
}

export async function restoreVersion(
  documentId: number,
  versionId: number,
  payload: RestoreRequest = {},
  signal?: AbortSignal,
): Promise<DocumentDetailOut> {
  return apiFetch<DocumentDetailOut>(
    `/api/documents/${documentId}/restore/${versionId}`,
    {
      method: 'POST',
      body: payload,
      signal,
    },
  )
}

export async function createTextUtterance(
  documentId: number,
  payload: TextUtteranceCreateRequest,
  signal?: AbortSignal,
): Promise<DocumentDetailOut> {
  return apiFetch<DocumentDetailOut>(`/api/documents/${documentId}/utterances`, {
    method: 'POST',
    body: payload,
    signal,
  })
}

export async function retryUtterance(
  documentId: number,
  utteranceId: number,
  signal?: AbortSignal,
): Promise<DocumentDetailOut> {
  return apiFetch<DocumentDetailOut>(
    `/api/documents/${documentId}/utterances/${utteranceId}/retry`,
    {
      method: 'POST',
      signal,
    },
  )
}

export async function deleteUtterance(
  documentId: number,
  utteranceId: number,
  signal?: AbortSignal,
): Promise<DocumentDetailOut> {
  return apiFetch<DocumentDetailOut>(
    `/api/documents/${documentId}/utterances/${utteranceId}`,
    {
      method: 'DELETE',
      signal,
    },
  )
}

export async function proofreadDocument(
  documentId: number,
  signal?: AbortSignal,
): Promise<DocumentDetailOut> {
  return apiFetch<DocumentDetailOut>(
    `/api/documents/${documentId}/proofread`,
    {
      method: 'POST',
      signal,
    },
  )
}

export async function reprocessDocument(
  documentId: number,
  signal?: AbortSignal,
): Promise<DocumentDetailOut> {
  return apiFetch<DocumentDetailOut>(
    `/api/documents/${documentId}/reprocess`,
    {
      method: 'POST',
      signal,
    },
  )
}

export async function createEditLease(
  documentId: number,
  leaseToken?: string,
  signal?: AbortSignal,
): Promise<LeaseOut> {
  const headers =
    leaseToken === undefined
      ? undefined
      : { [EDIT_LEASE_TOKEN_HEADER]: leaseToken }
  return apiFetch<LeaseOut>(`/api/documents/${documentId}/edit-lease`, {
    method: 'POST',
    headers,
    signal,
  })
}

export async function deleteEditLease(
  documentId: number,
  leaseToken: string,
  signal?: AbortSignal,
): Promise<void> {
  await apiFetch<void>(`/api/documents/${documentId}/edit-lease`, {
    method: 'DELETE',
    headers: { [EDIT_LEASE_TOKEN_HEADER]: leaseToken },
    signal,
  })
}

export async function getSettings(signal?: AbortSignal): Promise<EffectiveSettings> {
  return apiFetch<EffectiveSettings>('/api/settings', { signal })
}

export async function updateSettings(
  payload: SettingsUpdate,
  signal?: AbortSignal,
): Promise<EffectiveSettings> {
  return apiFetch<EffectiveSettings>('/api/settings', {
    method: 'PUT',
    body: payload,
    signal,
  })
}

export async function setLlmKey(
  apiKey: string,
  signal?: AbortSignal,
): Promise<KeyStatus> {
  const payload: LlmKeyRequest = { api_key: apiKey }
  return apiFetch<KeyStatus>('/api/settings/llm-key', {
    method: 'PUT',
    body: payload,
    signal,
  })
}

export async function deleteLlmKey(signal?: AbortSignal): Promise<KeyStatus> {
  return apiFetch<KeyStatus>('/api/settings/llm-key', {
    method: 'DELETE',
    signal,
  })
}

export async function checkSemantic(
  query?: string,
  signal?: AbortSignal,
): Promise<SemanticCheckResult> {
  return apiFetch<SemanticCheckResult>('/api/semantic/check', {
    method: 'POST',
    body: query === undefined ? undefined : { query },
    signal,
  })
}

export async function loginRequest(
  payload: LoginRequest,
  signal?: AbortSignal,
): Promise<AuthUser> {
  return apiFetch<AuthUser>('/api/auth/login', {
    method: 'POST',
    body: payload,
    signal,
  })
}

export async function logoutRequest(): Promise<void> {
  await apiFetch<void>('/api/auth/logout', { method: 'POST' })
}

export async function fetchCurrentUser(
  signal?: AbortSignal,
): Promise<AuthUser> {
  return apiFetch<AuthUser>('/api/auth/me', { signal })
}

export async function changePassword(
  payload: PasswordChangeRequest,
  signal?: AbortSignal,
): Promise<void> {
  await apiFetch<void>('/api/auth/password', {
    method: 'POST',
    body: payload,
    signal,
  })
}

export async function listDocumentShares(
  documentId: number,
  signal?: AbortSignal,
): Promise<ShareOut[]> {
  return apiFetch<ShareOut[]>(`/api/documents/${documentId}/shares`, { signal })
}

export async function createDocumentShare(
  documentId: number,
  payload: ShareCreateRequest,
  signal?: AbortSignal,
): Promise<ShareOut> {
  return apiFetch<ShareOut>(`/api/documents/${documentId}/shares`, {
    method: 'POST',
    body: payload,
    signal,
  })
}

export async function updateDocumentShare(
  documentId: number,
  shareId: number,
  payload: SharePermissionRequest,
  signal?: AbortSignal,
): Promise<ShareOut> {
  return apiFetch<ShareOut>(`/api/documents/${documentId}/shares/${shareId}`, {
    method: 'PATCH',
    body: payload,
    signal,
  })
}

export async function deleteDocumentShare(
  documentId: number,
  shareId: number,
): Promise<void> {
  await apiFetch<void>(`/api/documents/${documentId}/shares/${shareId}`, {
    method: 'DELETE',
  })
}

export async function getSharingOverview(
  signal?: AbortSignal,
): Promise<SharingOverview> {
  return apiFetch<SharingOverview>('/api/sharing/overview', { signal })
}

export async function acceptShare(
  shareId: number,
  signal?: AbortSignal,
): Promise<ShareOut> {
  return apiFetch<ShareOut>(`/api/shares/${shareId}/accept`, {
    method: 'POST',
    signal,
  })
}

export async function declineShare(
  shareId: number,
  signal?: AbortSignal,
): Promise<ShareOut> {
  return apiFetch<ShareOut>(`/api/shares/${shareId}/decline`, {
    method: 'POST',
    signal,
  })
}

export async function blockShare(
  shareId: number,
  signal?: AbortSignal,
): Promise<ShareOut> {
  return apiFetch<ShareOut>(`/api/shares/${shareId}/block`, {
    method: 'POST',
    signal,
  })
}

export async function leaveShare(shareId: number): Promise<void> {
  await apiFetch<void>(`/api/shares/${shareId}`, { method: 'DELETE' })
}

export async function unblockSender(blockId: number): Promise<void> {
  await apiFetch<void>(`/api/sharing/blocks/${blockId}`, { method: 'DELETE' })
}

export function documentSocketUrl(documentId: number): string {
  const scheme = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  const path = withBasePath(`/api/documents/${documentId}/ws`)
  return `${scheme}//${window.location.host}${path}`
}
