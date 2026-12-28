export type BlockType =
  | 'heading'
  | 'paragraph'
  | 'list'
  | 'table'
  | 'code'
  | 'quote'
  | 'html'
  | 'rule'
  | 'raw'

export interface Block {
  id: string
  type: BlockType
  level?: number | null
  md: string
}

export interface BlockDocument {
  schema: 1
  blocks: Block[]
}

export type DocumentAccess = 'owner' | 'view' | 'edit'

export type FolderKind = 'user' | 'shared'

export interface DocumentOut {
  id: number
  title: string | null
  head_version_id: number | null
  folder_id?: number | null
  created_at: string
  updated_at: string
  access?: DocumentAccess
  owner_username?: string | null
  share_id?: number | null
}

export interface FolderOut {
  id: number
  name: string
  parent_id: number | null
  created_at: string
  updated_at: string
  kind?: FolderKind
}

export interface VersionOut {
  id: number
  document_id: number
  seq: number
  parent_id: number | null
  utterance_id: number | null
  content: BlockDocument
  created_at: string
}

export interface EditOut {
  ord: number
  op: Record<string, unknown>
}

export interface UtteranceOut {
  id: number
  document_id: number
  seq: number
  kind: string
  status: string
  text: string
  started_at: string | null
  ended_at: string | null
  understanding: string | null
  reasoning: string | null
  error_code: string | null
  error_detail: string | null
  version_id: number | null
  created_at: string
  edits: EditOut[]
}

export interface DocumentDetailOut extends DocumentOut {
  head_version: VersionOut | null
  versions: VersionOut[]
  utterances: UtteranceOut[]
}

export interface DocumentStateEvent {
  type: 'document_state'
  recording: boolean
  paused: boolean
  active_sessions?: number
  paused_sessions?: number
}

export interface ReadyEvent {
  type: 'ready'
  recording: boolean
  paused?: boolean
  active_sessions?: number
  paused_sessions?: number
  session_id?: number
}

export interface StateEvent {
  type: 'state'
  recording: boolean
  paused: boolean
  session_id?: number
}

export interface VadEvent {
  type: 'vad'
  speech: boolean
  session_id?: number
}

export type DocumentChangedReason =
  | 'metadata'
  | 'manual_edit'
  | 'restore'
  | 'utterance_delete'
  | 'sharing_access'

export interface DocumentChangedEvent {
  type: 'document_changed'
  document_id: number
  reason: DocumentChangedReason
}

export interface DocumentCreateRequest {
  title?: string | null
}

export interface DocumentPatchRequest {
  title?: string | null
  folder_id?: number | null
}

export interface FolderCreateRequest {
  name: string
  parent_id?: number | null
}

export interface FolderPatchRequest {
  name?: string | null
  parent_id?: number | null
}

export interface DocumentImportRequest {
  filename: string
  content: string
  title?: string | null
}

export interface ContentUpdateRequest {
  markdown: string
  base_version_id: number
}

export type ManualOpRequest =
  | {
      op: 'replace'
      id: string
      md: string
      base_version_id: number
    }
  | {
      op: 'delete'
      id: string
      base_version_id: number
    }

export interface RestoreRequest {
  base_version_id?: number | null
}

export interface TextUtteranceCreateRequest {
  text: string
}

export interface LeaseOut {
  document_id: number
  active: boolean
  ttl_seconds: number
  lease_token: string
}

export type StreamingMode = 'auto' | 'on' | 'off'

export interface SttSettings {
  base_url: string
  model: string
  language: string
  chunk_ms: number
  streaming: StreamingMode
}

export interface LlmSettings {
  base_url: string
  model: string
  temperature: number
  max_tokens: number
  timeout_s: number
  system_prompt: string
  context_replicas: number
}

export interface VadSettings {
  pause_s: number
  segment_silence_ms: number
  max_segment_s: number
  max_utterance_s: number
}

export interface ProofreadSettings {
  auto_pause_s: number
  max_doc_chars: number
}

export type SemanticEmbeddingApi = 'ollama' | 'openai'

export interface SearchCollection {
  collection: string
  vector_name: string
  enabled: boolean
}

export interface SemanticSettings {
  enabled: boolean
  retrieval_enabled: boolean
  indexing_enabled: boolean
  qdrant_url: string
  embedding_api: SemanticEmbeddingApi
  embedding_base_url: string
  embedding_model: string
  embedding_timeout_s: number
  search_collections: SearchCollection[]
  index_collection: string
  index_vector_name: string
  top_k: number
  max_context_chars: number
  index_debounce_s: number
}

export interface SemanticCheckEmbedding {
  ok: boolean
  dimension: number | null
  error_code: string | null
}

export interface SemanticCheckQdrant {
  ok: boolean
  version: string | null
  error_code: string | null
}

export interface SemanticCheckCollection {
  collection: string
  vector_name: string
  role: string
  exists: boolean
  vector_found: boolean
  size: number | null
  compatible: boolean
  error_code: string | null
}

export interface SemanticCheckSearchHit {
  score: number
  document_id?: number | string
  title?: string
}

export interface SemanticCheckSearchEntry {
  collection: string
  hits: SemanticCheckSearchHit[]
  error_code?: string | null
}

export interface SemanticCheckResult {
  embedding: SemanticCheckEmbedding
  qdrant: SemanticCheckQdrant
  collections: SemanticCheckCollection[]
  search?: SemanticCheckSearchEntry[]
}

export interface SemanticRetrievalStatus {
  at: string | null
  hits: number
  chars: number
  error_code: string | null
}

export interface SemanticStatus {
  started: boolean
  full_dirty_count: number
  cleanup_dirty_count: number
  claimed_count: number
  retrying_count: number
  last_error_code: string | null
  last_error_at: string | null
  last_success_at: string | null
  last_retrieval: SemanticRetrievalStatus
}

export type LlmKeySource = 'db' | 'env' | 'none'

export interface KeyStatus {
  configured: boolean
  source: LlmKeySource
  origin_matches: boolean
}

export interface EffectiveSettings {
  stt: SttSettings
  llm: LlmSettings
  vad: VadSettings
  proofread: ProofreadSettings
  semantic: SemanticSettings
  llm_key: KeyStatus
}

export interface SettingsUpdate {
  stt?: SttSettings
  llm?: LlmSettings
  vad?: VadSettings
  proofread?: ProofreadSettings
  semantic?: SemanticSettings
}

export interface LlmKeyRequest {
  api_key: string
}

export interface AuthUser {
  id: number
  username: string
  is_admin: boolean
}

export interface LoginRequest {
  username: string
  password: string
}

export interface PasswordChangeRequest {
  current_password: string
  new_password: string
}

export type SharePermission = 'view' | 'edit'

export type ShareStatus = 'pending' | 'accepted' | 'declined'

export interface ShareOut {
  id: number
  document_id: number
  recipient_username: string
  permission: SharePermission
  status: ShareStatus
  folder_id: number | null
  created_at: string
  updated_at: string
}

export interface ShareCreateRequest {
  username: string
  permission: SharePermission
}

export interface SharePermissionRequest {
  permission: SharePermission
}

export interface InvitationOut {
  share_id: number
  document_id: number
  document_title: string | null
  owner_username: string
  permission: SharePermission
  created_at: string
  updated_at: string
}

export interface SharedDocumentOut extends InvitationOut {
  folder_id: number | null
}

export interface BlockedSenderOut {
  block_id: number
  sender_username: string
  created_at: string
}

export interface SharingOverview {
  invitations: InvitationOut[]
  shared_documents: SharedDocumentOut[]
  blocked_senders: BlockedSenderOut[]
}
