import { atom, computed } from 'nanostores'

import {
  copyDocument as copyDocumentApi,
  createDocument as createDocumentApi,
  createFolder as createFolderApi,
  deleteDocument as deleteDocumentApi,
  deleteFolder as deleteFolderApi,
  describeApiError,
  getDocument as getDocumentApi,
  importDocument as importDocumentApi,
  listDocuments as listDocumentsApi,
  listFolders as listFoldersApi,
  patchDocument as patchDocumentApi,
  patchFolder as patchFolderApi,
} from './api'
import { wouldCreateCycle, type SortDirection, type SortKey } from './lib/filetree'
import type {
  DocumentDetailOut,
  DocumentOut,
  FolderOut,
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
