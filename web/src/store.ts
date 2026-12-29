import { atom, computed } from 'nanostores'

import {
  acceptShare as acceptShareApi,
  ApiError,
  blockShare as blockShareApi,
  changePassword as changePasswordApi,
  copyDocument as copyDocumentApi,
  createDocument as createDocumentApi,
  createFolder as createFolderApi,
  declineShare as declineShareApi,
  deleteDocument as deleteDocumentApi,
  deleteFolder as deleteFolderApi,
  describeApiError,
  fetchCurrentUser,
  getDocument as getDocumentApi,
  getSharingOverview as getSharingOverviewApi,
  importDocument as importDocumentApi,
  leaveShare as leaveShareApi,
  listDocuments as listDocumentsApi,
  listFolders as listFoldersApi,
  loginRequest,
  logoutRequest,
  patchDocument as patchDocumentApi,
  patchFolder as patchFolderApi,
  setAuthenticationRequiredHandler,
  unblockSender as unblockSenderApi,
} from './api'
import { wouldCreateCycle, type SortDirection, type SortKey } from './lib/filetree'
import type {
  AuthUser,
  DocumentDetailOut,
  DocumentOut,
  FolderOut,
  SharingOverview,
  UtteranceOut,
  VersionOut,
} from './types'

export type ViewMode = 'interpreted' | 'raw'
export type ConnectionState =
  | 'disconnected'
  | 'connecting'
  | 'connected'
  | 'reconnecting'
  | 'error'

export const documentList = atom<DocumentOut[]>([])
export const currentDocument = atom<DocumentDetailOut | null>(null)
export const utterances = computed(currentDocument, (doc) => doc?.utterances ?? [])
export const versions = computed(currentDocument, (doc) => doc?.versions ?? [])
export const headVersion = computed(currentDocument, (doc) => doc?.head_version ?? null)
export const selectedUtteranceId = atom<number | null>(null)
export const viewMode = atom<ViewMode>('interpreted')
export const connectionState = atom<ConnectionState>('disconnected')
export const loading = atom<boolean>(false)
export const error = atom<string | null>(null)
export const folderList = atom<FolderOut[]>([])
export const currentFolderId = atom<number | null>(null)

export type AuthState = 'unknown' | 'unauthenticated' | 'authenticated' | 'error'

export const authState = atom<AuthState>('unknown')
export const authUser = atom<AuthUser | null>(null)
export const authError = atom<string | null>(null)

export const sharingOverview = atom<SharingOverview | null>(null)
export const sharingLoading = atom<boolean>(false)
export const sharingError = atom<string | null>(null)

export const pendingInvitationCount = computed(
  sharingOverview,
  (overview) => overview?.invitations.length ?? 0,
)

export const canManageSettings = computed(
  authUser,
  (user) => user !== null && user.is_admin,
)

const SORT_STORAGE_KEY = 'scribe.fileSort'
const DEFAULT_SORT_KEY: SortKey = 'updated'
const DEFAULT_SORT_DIRECTION: SortDirection = 'desc'

function readSortPreference(): { key: SortKey; direction: SortDirection } {
  const fallback = { key: DEFAULT_SORT_KEY, direction: DEFAULT_SORT_DIRECTION }
  try {
    if (typeof localStorage === 'undefined') {
      return fallback
    }
    const raw = localStorage.getItem(SORT_STORAGE_KEY)
    if (!raw) {
      return fallback
    }
    const parsed = JSON.parse(raw) as { key?: unknown; direction?: unknown }
    const key =
      parsed.key === 'name' || parsed.key === 'created' || parsed.key === 'updated'
        ? parsed.key
        : DEFAULT_SORT_KEY
    const direction = parsed.direction === 'asc' ? 'asc' : DEFAULT_SORT_DIRECTION
    return { key, direction }
  } catch {
    return fallback
  }
}

function writeSortPreference(key: SortKey, direction: SortDirection): void {
  try {
    if (typeof localStorage === 'undefined') {
      return
    }
    localStorage.setItem(SORT_STORAGE_KEY, JSON.stringify({ key, direction }))
  } catch {
    // Storage unavailable; sorting stays in-memory only.
  }
}

const initialSort = readSortPreference()
export const sortKey = atom<SortKey>(initialSort.key)
export const sortDirection = atom<SortDirection>(initialSort.direction)

function documentSummary(detail: DocumentDetailOut): DocumentOut {
  return {
    id: detail.id,
    title: detail.title,
    head_version_id: detail.head_version_id,
    folder_id: detail.folder_id,
    created_at: detail.created_at,
    updated_at: detail.updated_at,
    access: detail.access,
    owner_username: detail.owner_username,
    share_id: detail.share_id,
  }
}

export function setDocumentList(docs: DocumentOut[]): void {
  documentList.set(docs)
}

export function setCurrentDocument(detail: DocumentDetailOut | null): void {
  currentDocument.set(detail)
  if (detail === null) {
    selectedUtteranceId.set(null)
    return
  }
  const selected = selectedUtteranceId.get()
  if (selected !== null && !detail.utterances.some((item) => item.id === selected)) {
    selectedUtteranceId.set(null)
  }
}

export function selectUtterance(id: number | null): void {
  selectedUtteranceId.set(id)
}

export function setViewMode(mode: ViewMode): void {
  viewMode.set(mode)
}

export function setConnectionState(state: ConnectionState): void {
  connectionState.set(state)
}

export function setLoading(value: boolean): void {
  loading.set(value)
}

export function setError(message: string | null): void {
  error.set(message)
}

export function clearError(): void {
  error.set(null)
}

export function upsertUtterance(utterance: UtteranceOut): void {
  const doc = currentDocument.get()
  if (!doc || doc.id !== utterance.document_id) {
    return
  }
  const exists = doc.utterances.some((item) => item.id === utterance.id)
  const nextUtterances = (
    exists
      ? doc.utterances.map((item) => (item.id === utterance.id ? utterance : item))
      : [...doc.utterances, utterance]
  ).sort((a, b) => a.seq - b.seq)
  currentDocument.set({ ...doc, utterances: nextUtterances })
}

export function upsertVersion(version: VersionOut): void {
  const doc = currentDocument.get()
  if (!doc || doc.id !== version.document_id) {
    return
  }
  const existing = doc.versions.find((item) => item.id === version.id)
  if (existing) {
    currentDocument.set({
      ...doc,
      versions: doc.versions.map((item) =>
        item.id === version.id ? version : item,
      ),
    })
    return
  }
  const maxSeq = doc.versions.reduce((max, item) => Math.max(max, item.seq), -1)
  if (version.seq <= maxSeq) {
    return
  }
  const nextVersions = [...doc.versions, version].sort((a, b) => a.seq - b.seq)
  const head =
    doc.head_version === null || version.seq > doc.head_version.seq
      ? version
      : doc.head_version
  currentDocument.set({
    ...doc,
    versions: nextVersions,
    head_version: head,
    head_version_id: head.id,
  })
}

/**
 * Clears all sensitive in-memory document/folder state so a different user
 * never sees stale data after re-login. Auth user is cleared by callers.
 */
export function clearSessionState(): void {
  documentList.set([])
  setCurrentDocument(null)
  folderList.set([])
  currentFolderId.set(null)
  selectedUtteranceId.set(null)
  error.set(null)
  loading.set(false)
  connectionState.set('disconnected')
  sharingOverview.set(null)
  sharingLoading.set(false)
  sharingError.set(null)
}

// Central 401 handling for direct component API calls (SettingsDialog,
// DocumentPane, ReplicaPane, DocList, edit lease). No-op unless currently
// authenticated, so startup `me` 401 and login failures never loop.
setAuthenticationRequiredHandler(() => {
  if (authState.get() !== 'authenticated') {
    return
  }
  authState.set('unauthenticated')
  authUser.set(null)
  clearSessionState()
})

/**
 * Initializes the document workspace after successful authentication:
 * refreshes the document list and opens the first document when none is
 * current. Kept outside React rendering so it stays testable.
 */
export async function initializeDocumentWorkspace(): Promise<void> {
  await refreshDocumentList()
  const docs = documentList.get()
  if (!currentDocument.get() && docs.length > 0 && docs[0]) {
    await openDocument(docs[0].id)
  }
  // One-shot sharing overview refresh so the pending invitation badge can
  // appear on fresh login/startup. Non-blocking: sharing errors are captured
  // internally and never affect document initialization.
  void refreshSharingOverview()
}

/**
 * Startup auth check. Calls GET /api/auth/me before any document
 * initialization. Unauthenticated means no document list refresh/open.
 * Network failure is a recoverable error state with retry, not silent
 * access and not a credential failure.
 */
export async function startAuth(): Promise<void> {
  authState.set('unknown')
  authError.set(null)
  try {
    const user = await fetchCurrentUser()
    authUser.set(user)
    authState.set('authenticated')
    await initializeDocumentWorkspace()
  } catch (err) {
    if (
      err instanceof ApiError &&
      err.status === 401 &&
      err.code === 'authentication_required'
    ) {
      authUser.set(null)
      authState.set('unauthenticated')
      return
    }
    authError.set(describeApiError(err))
    authState.set('error')
  }
}

export interface LoginResult {
  ok: boolean
  message: string | null
}

/**
 * Attempts login. Success sets the user/state and initializes documents.
 * Invalid credentials (and any other failure) stay an inline login error
 * and never clear/reset auth state recursively.
 */
export async function loginAction(
  username: string,
  password: string,
): Promise<LoginResult> {
  try {
    const user = await loginRequest({ username, password })
    authUser.set(user)
    authState.set('authenticated')
    authError.set(null)
    await initializeDocumentWorkspace()
    return { ok: true, message: null }
  } catch (err) {
    return { ok: false, message: describeApiError(err) }
  }
}

/**
 * Logs out. Local auth and document/folder state are cleared after the
 * server logout completes. On network failure the client-side logout still
 * proceeds (honest UX: the UI returns to login); the stale server cookie
 * expires by TTL. Returns whether the server call succeeded.
 */
export async function logoutAction(): Promise<boolean> {
  try {
    await logoutRequest()
    return true
  } catch {
    return false
  } finally {
    authState.set('unauthenticated')
    authUser.set(null)
    authError.set(null)
    clearSessionState()
  }
}

/**
 * Client-side password-change validation. The confirm field is checked
 * locally only and is never sent to the server.
 */
export function validatePasswordChange(
  current: string,
  next: string,
  confirm: string,
): string | null {
  if (current === '') {
    return 'Введите текущий пароль.'
  }
  if (next === '') {
    return 'Введите новый пароль.'
  }
  if (next.length < 12 || next.length > 256) {
    return 'Новый пароль должен содержать от 12 до 256 символов.'
  }
  // Character class check: at least 2 of 4 classes.
  // Unicode-aware: use \p{Ll} for lowercase, \p{Lu} for uppercase, \p{N} for digits.
  let classes = 0
  if (/\p{Ll}/u.test(next)) classes++
  if (/\p{Lu}/u.test(next)) classes++
  if (/\p{N}/u.test(next)) classes++
  if (!/^[\p{L}\p{N}]+$/u.test(next)) classes++
  if (classes < 2) {
    return 'Новый пароль должен содержать хотя бы 2 из 4 типов символов (строчные, заглавные, цифры, спецсимволы).'
  }
  if (next === current) {
    return 'Новый пароль должен отличаться от текущего.'
  }
  if (next !== confirm) {
    return 'Пароли не совпадают.'
  }
  return null
}

/**
 * Sends the password change (current/new only; confirm is never sent).
 * Returns a localized error message or null on success.
 */
export async function changePasswordAction(
  current: string,
  next: string,
): Promise<string | null> {
  try {
    await changePasswordApi({ current_password: current, new_password: next })
    return null
  } catch (err) {
    return describeApiError(err)
  }
}

export async function refreshDocumentList(): Promise<void> {
  loading.set(true)
  error.set(null)
  try {
    const docs = await listDocumentsApi()
    documentList.set(docs)
  } catch (err) {
    error.set(describeApiError(err))
  } finally {
    loading.set(false)
  }
}

export async function openDocument(id: number): Promise<boolean> {
  loading.set(true)
  error.set(null)
  try {
    const detail = await getDocumentApi(id)
    setCurrentDocument(detail)
    return true
  } catch (err) {
    error.set(describeApiError(err))
    return false
  } finally {
    loading.set(false)
  }
}

export async function createDocumentAction(
  title: string | null,
): Promise<DocumentDetailOut> {
  setLoading(true)
  try {
    const payload = title === null || title.trim() === '' ? {} : { title }
    const detail = await createDocumentApi(payload)
    const summary = documentSummary(detail)
    documentList.set([
      summary,
      ...documentList.get().filter((item) => item.id !== summary.id),
    ])
    setCurrentDocument(detail)
    return detail
  } finally {
    setLoading(false)
  }
}

export async function deleteDocumentAction(id: number): Promise<void> {
  setLoading(true)
  try {
    await deleteDocumentApi(id)
    documentList.set(documentList.get().filter((item) => item.id !== id))
    if (currentDocument.get()?.id === id) {
      setCurrentDocument(null)
    }
  } finally {
    setLoading(false)
  }
}

export async function importDocumentAction(
  filename: string,
  content: string,
): Promise<DocumentDetailOut> {
  setLoading(true)
  try {
    const detail = await importDocumentApi({ filename, content })
    const summary = documentSummary(detail)
    documentList.set([
      summary,
      ...documentList.get().filter((item) => item.id !== summary.id),
    ])
    setCurrentDocument(detail)
    return detail
  } finally {
    setLoading(false)
  }
}

export async function patchDocumentTitleAction(
  documentId: number,
  title: string | null,
): Promise<DocumentOut> {
  const updated = await patchDocumentApi(documentId, { title })
  documentList.set(
    documentList
      .get()
      .map((item) => (item.id === updated.id ? { ...item, ...updated } : item)),
  )
  const current = currentDocument.get()
  if (current && current.id === updated.id) {
    currentDocument.set({ ...current, ...updated })
  }
  return updated
}

export function setSortKey(key: SortKey): void {
  sortKey.set(key)
  writeSortPreference(key, sortDirection.get())
}

export function setSortDirection(direction: SortDirection): void {
  sortDirection.set(direction)
  writeSortPreference(sortKey.get(), direction)
}

export function toggleSortDirection(): void {
  setSortDirection(sortDirection.get() === 'asc' ? 'desc' : 'asc')
}

export function setCurrentFolderId(id: number | null): void {
  currentFolderId.set(id)
}

export async function refreshFolderList(): Promise<void> {
  error.set(null)
  try {
    const folders = await listFoldersApi()
    folderList.set(folders)
  } catch (err) {
    error.set(describeApiError(err))
  }
}

export async function createFolderAction(
  name: string,
  parentId: number | null = null,
): Promise<FolderOut | null> {
  setLoading(true)
  error.set(null)
  try {
    const payload =
      parentId === null ? { name } : { name, parent_id: parentId }
    const folder = await createFolderApi(payload)
    await refreshFolderList()
    return folder
  } catch (err) {
    error.set(describeApiError(err))
    return null
  } finally {
    setLoading(false)
  }
}

export async function renameFolderAction(
  folderId: number,
  name: string,
): Promise<boolean> {
  setLoading(true)
  error.set(null)
  try {
    await patchFolderApi(folderId, { name })
    await refreshFolderList()
    return true
  } catch (err) {
    error.set(describeApiError(err))
    return false
  } finally {
    setLoading(false)
  }
}

export async function moveFolderAction(
  folderId: number,
  parentId: number | null,
): Promise<boolean> {
  if (wouldCreateCycle(folderList.get(), folderId, parentId)) {
    error.set('Нельзя переместить папку в саму себя или в одну из своих вложенных папок.')
    return false
  }
  setLoading(true)
  error.set(null)
  try {
    await patchFolderApi(folderId, { parent_id: parentId })
    await refreshFolderList()
    return true
  } catch (err) {
    error.set(describeApiError(err))
    return false
  } finally {
    setLoading(false)
  }
}

export async function deleteFolderAction(folderId: number): Promise<boolean> {
  setLoading(true)
  error.set(null)
  try {
    await deleteFolderApi(folderId)
    if (currentFolderId.get() === folderId) {
      currentFolderId.set(null)
    }
    await refreshFolderList()
    return true
  } catch (err) {
    error.set(describeApiError(err))
    return false
  } finally {
    setLoading(false)
  }
}

export async function moveDocumentAction(
  documentId: number,
  folderId: number | null,
): Promise<boolean> {
  const existing = documentList.get().find((item) => item.id === documentId)
  if (existing && (existing.folder_id ?? null) === folderId) {
    return true
  }
  setLoading(true)
  error.set(null)
  try {
    await patchDocumentApi(documentId, { folder_id: folderId })
    await refreshDocumentList()
    return true
  } catch (err) {
    error.set(describeApiError(err))
    return false
  } finally {
    setLoading(false)
  }
}

/**
 * Refreshes the recipient sharing overview. Failures set a localized
 * sharing error and keep the previous overview untouched.
 */
export async function refreshSharingOverview(): Promise<void> {
  sharingLoading.set(true)
  sharingError.set(null)
  try {
    const overview = await getSharingOverviewApi()
    sharingOverview.set(overview)
  } catch (err) {
    sharingError.set(describeApiError(err))
  } finally {
    sharingLoading.set(false)
  }
}

/**
 * Runs a sharing mutation, refreshing the overview on success (plus document
 * and folder lists when membership/placement can change). Failures set a
 * localized sharing error and never mutate local sharing state.
 */
async function runSharingMutation(
  mutate: () => Promise<unknown>,
  refreshLists: boolean,
): Promise<boolean> {
  sharingError.set(null)
  try {
    await mutate()
    await refreshSharingOverview()
    if (refreshLists) {
      await refreshDocumentList()
      await refreshFolderList()
    }
    return true
  } catch (err) {
    sharingError.set(describeApiError(err))
    return false
  }
}

export function acceptShareAction(shareId: number): Promise<boolean> {
  return runSharingMutation(() => acceptShareApi(shareId), true)
}

export function declineShareAction(shareId: number): Promise<boolean> {
  return runSharingMutation(() => declineShareApi(shareId), false)
}

export function blockShareAction(shareId: number): Promise<boolean> {
  return runSharingMutation(() => blockShareApi(shareId), false)
}

export function leaveShareAction(shareId: number): Promise<boolean> {
  return runSharingMutation(() => leaveShareApi(shareId), true)
}

export function unblockSenderAction(blockId: number): Promise<boolean> {
  return runSharingMutation(() => unblockSenderApi(blockId), false)
}

export async function copyDocumentAction(documentId: number): Promise<DocumentOut | null> {
  setLoading(true)
  error.set(null)
  try {
    const copy = await copyDocumentApi(documentId)
    await refreshDocumentList()
    return copy
  } catch (err) {
    error.set(describeApiError(err))
    return null
  } finally {
    setLoading(false)
  }
}
