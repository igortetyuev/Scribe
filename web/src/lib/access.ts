import type { DocumentAccess } from '../types'

/**
 * Client-side edit capability derived from authoritative document metadata.
 * UI visibility is UX only; server authorization remains authoritative.
 * Missing access means owner (backward compatibility).
 */
export function canEditDocumentAccess(access?: DocumentAccess): boolean {
  return access !== 'view'
}