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

export interface DocumentOut {
  id: number
  title: string | null
  head_version_id: number | null
  created_at: string
  updated_at: string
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
}

export interface DocumentCreateRequest {
  title?: string | null
}

export interface DocumentPatchRequest {
  title: string | null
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
  llm_key: KeyStatus
}

export interface SettingsUpdate {
  stt?: SttSettings
  llm?: LlmSettings
  vad?: VadSettings
  proofread?: ProofreadSettings
}

export interface LlmKeyRequest {
  api_key: string
}
