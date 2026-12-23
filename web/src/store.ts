import { atom, computed } from 'nanostores'

import {
  createDocument as createDocumentApi,
  deleteDocument as deleteDocumentApi,
  describeApiError,
  getDocument as getDocumentApi,
  importDocument as importDocumentApi,
  listDocuments as listDocumentsApi,
  patchDocument as patchDocumentApi,
} from './api'
import type {
  DocumentDetailOut,
  DocumentOut,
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

function documentSummary(detail: DocumentDetailOut): DocumentOut {
  return {
    id: detail.id,
    title: detail.title,
    head_version_id: detail.head_version_id,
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
