import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'

import type { ScribeSocketSnapshot } from '../src/audio/scribeSocket'
import { DocumentPane } from '../src/components/DocumentPane'
import { HistoryBanner } from '../src/components/HistoryBanner'
import { RecordControls } from '../src/components/RecordControls'
import { ReplicaPane } from '../src/components/ReplicaPane'
import { TitleEditor } from '../src/components/TitleEditor'
import { canEditDocumentAccess } from '../src/lib/access'
import type {
  Block,
  DocumentAccess,
  DocumentDetailOut,
  UtteranceOut,
  VersionOut,
} from '../src/types'

const noop = (): void => undefined

const EDITABLE_FIXTURES: Array<DocumentAccess | undefined> = [
  'owner',
  'edit',
  undefined,
]

function makeBlock(id: string, md: string): Block {
  return { id, type: 'paragraph', md }
}

function makeVersion(
  documentId: number,
  id: number,
  seq: number,
  blocks: Block[],
): VersionOut {
  return {
    id,
    document_id: documentId,
    seq,
    parent_id: null,
    utterance_id: null,
    content: { schema: 1, blocks },
    created_at: '2026-01-01T10:00:00Z',
  }
}

function makeUtterance(
  overrides: Partial<UtteranceOut> & Pick<UtteranceOut, 'id' | 'seq'>,
): UtteranceOut {
  return {
    document_id: 1,
    kind: 'speech',
    status: 'applied',
    text: `Текст ${overrides.id}`,
    started_at: '2026-01-01T10:00:00Z',
    ended_at: null,
    understanding: null,
    reasoning: null,
    error_code: null,
    error_detail: null,
    version_id: null,
    created_at: '2026-01-01T10:00:00Z',
    edits: [],
    ...overrides,
  }
}

function makeDocument(
  access?: DocumentAccess,
  utterances: UtteranceOut[] = [],
): DocumentDetailOut {
  const version = makeVersion(1, 10, 1, [makeBlock('b1', 'Первый блок')])
  return {
    id: 1,
    title: 'Документ',
    head_version_id: 10,
    created_at: '2026-01-01T10:00:00Z',
    updated_at: '2026-01-01T10:00:00Z',
    access,
    head_version: version,
    versions: [version],
    utterances,
  }
}

function makeReplicaDocument(access?: DocumentAccess): DocumentDetailOut {
  const failed = makeUtterance({
    id: 1,
    seq: 1,
    status: 'failed',
    error_code: 'llm_failed',
  })
  const applied = makeUtterance({ id: 2, seq: 2, status: 'applied' })
  return makeDocument(access, [failed, applied])
}

function makeSnapshot(
  overrides: Partial<ScribeSocketSnapshot> = {},
): ScribeSocketSnapshot {
  return {
    connection: 'connected',
    ready: true,
    recording: false,
    inputSource: 'microphone',
    documentRecording: false,
    documentPaused: false,
    activeSessions: 0,
    pausedSessions: 0,
    ownedRecording: false,
    ownedPaused: false,
    sessionId: null,
    paused: false,
    desiredRecording: false,
    desiredPaused: false,
    starting: false,
    stopPending: false,
    speech: false,
    lostBytes: 0,
    lostSeconds: 0,
    error: null,
    errorCode: null,
    ...overrides,
  }
}

describe('canEditDocumentAccess helper', () => {
  it('allows owner, edit, and missing access; denies view', () => {
    expect(canEditDocumentAccess('owner')).toBe(true)
    expect(canEditDocumentAccess('edit')).toBe(true)
    expect(canEditDocumentAccess(undefined)).toBe(true)
    expect(canEditDocumentAccess('view')).toBe(false)
  })
})

describe('TitleEditor access visibility', () => {
  it('renders an editable control for owner, edit, and missing access', () => {
    for (const access of EDITABLE_FIXTURES) {
      const markup = renderToStaticMarkup(
        createElement(TitleEditor, { docId: 1, title: 'Название', access }),
      )
      expect(markup).toContain('title-editor__display')
      expect(markup).toContain('<button')
      expect(markup).not.toContain('title-editor__display--readonly')
    }
  })

  it('renders a non-interactive title for viewers', () => {
    const markup = renderToStaticMarkup(
      createElement(TitleEditor, {
        docId: 1,
        title: 'Название',
        access: 'view',
      }),
    )
    expect(markup).toContain('title-editor__display--readonly')
    expect(markup).toContain('Название')
    expect(markup).not.toContain('<button')
  })
})

describe('HistoryBanner restore visibility', () => {
  const document = makeDocument()
  const version = document.versions[0]!

  it('shows the restore action for owner, edit, and missing access', () => {
    for (const access of EDITABLE_FIXTURES) {
      const markup = renderToStaticMarkup(
        createElement(HistoryBanner, {
          document,
          version,
          canRestore: canEditDocumentAccess(access),
          onReturn: noop,
        }),
      )
      expect(markup).toContain('Восстановить эту версию')
      expect(markup).toContain('Вернуться к текущему')
    }
  })

  it('hides restore for viewers while keeping the return action', () => {
    const markup = renderToStaticMarkup(
      createElement(HistoryBanner, {
        document,
        version,
        canRestore: false,
        onReturn: noop,
      }),
    )
    expect(markup).not.toContain('Восстановить эту версию')
    expect(markup).toContain('Вернуться к текущему')
  })
})

describe('DocumentPane interpreted block editability', () => {
  it('renders editable blocks for owner, edit, and missing access', () => {
    for (const access of EDITABLE_FIXTURES) {
      const markup = renderToStaticMarkup(
        createElement(DocumentPane, {
          document: makeDocument(access),
          selectedUtteranceId: null,
          viewMode: 'interpreted',
        }),
      )
      expect(markup).toContain('doc-block--editable')
      expect(markup).not.toContain('doc-block--readonly')
    }
  })

  it('renders readonly blocks for viewers and keeps the export action', () => {
    const markup = renderToStaticMarkup(
      createElement(DocumentPane, {
        document: makeDocument('view'),
        selectedUtteranceId: null,
        viewMode: 'interpreted',
      }),
    )
    expect(markup).toContain('doc-block--readonly')
    expect(markup).not.toContain('doc-block--editable')
    expect(markup).not.toContain('role="button"')
    // Read/export path stays available for viewers.
    expect(markup).toContain('Сохранить .md')
  })
})

describe('RecordControls edit capability', () => {
  it('hides mutation controls for viewers while keeping status display', () => {
    const markup = renderToStaticMarkup(
      createElement(RecordControls, {
        snapshot: makeSnapshot(),
        canEdit: false,
        onStart: noop,
        onPause: noop,
        onResume: noop,
        onStop: noop,
        uploadAction: createElement(
          'span',
          { className: 'upload-slot' },
          'upload',
        ),
        extraActions: createElement(
          'span',
          { className: 'extra-slot' },
          'extra',
        ),
      }),
    )
    expect(markup).not.toContain('record-controls__actions')
    expect(markup).not.toContain('aria-label="Начать запись"')
    expect(markup).not.toContain('upload-slot')
    expect(markup).not.toContain('extra-slot')
    expect(markup).toContain('Соединение:')
    expect(markup).toContain('Запись не идёт')
    expect(markup).toContain('vad-indicator')
  })

  it('keeps mutation controls for owner, edit, and the default', () => {
    for (const canEdit of [true, undefined]) {
      const markup = renderToStaticMarkup(
        createElement(RecordControls, {
          snapshot: makeSnapshot(),
          canEdit,
          onStart: noop,
          onPause: noop,
          onResume: noop,
          onStop: noop,
          uploadAction: createElement(
            'span',
            { className: 'upload-slot' },
            'upload',
          ),
          extraActions: createElement(
            'span',
            { className: 'extra-slot' },
            'extra',
          ),
        }),
      )
      expect(markup).toContain('record-controls__actions')
      expect(markup).toContain('aria-label="Начать запись"')
      expect(markup).toContain('upload-slot')
      expect(markup).toContain('extra-slot')
    }
  })
})

describe('ReplicaPane viewer mutation controls', () => {
  it('hides recording, upload, text, proofread, reprocess, retry, and delete controls for viewers', () => {
    const document = makeReplicaDocument('view')
    const markup = renderToStaticMarkup(
      createElement(ReplicaPane, {
        document,
        utterances: document.utterances,
        selectedUtteranceId: null,
        connectionState: 'connected',
      }),
    )
    expect(markup).not.toContain('aria-label="Начать запись"')
    expect(markup).not.toContain('aria-label="Загрузить аудиофайлы"')
    expect(markup).not.toContain('aria-label="Добавить текстовую реплику"')
    expect(markup).not.toContain('aria-label="Вычитать документ"')
    expect(markup).not.toContain('aria-label="Повторная обработка"')
    expect(markup).not.toContain('Повторить обработку реплики')
    expect(markup).not.toContain('Удалить последний шаг истории')
    // Read-only realtime status and utterance selection remain available.
    expect(markup).toContain('Соединение:')
    expect(markup).toContain('replica-item__select')
  })

  it('keeps mutation controls for owner, edit, and missing access fixtures', () => {
    for (const access of EDITABLE_FIXTURES) {
      const document = makeReplicaDocument(access)
      const markup = renderToStaticMarkup(
        createElement(ReplicaPane, {
          document,
          utterances: document.utterances,
          selectedUtteranceId: null,
          connectionState: 'connected',
        }),
      )
      expect(markup).toContain('aria-label="Начать запись"')
      expect(markup).toContain('aria-label="Загрузить аудиофайлы"')
      expect(markup).toContain('aria-label="Добавить текстовую реплику"')
      expect(markup).toContain('aria-label="Вычитать документ"')
      expect(markup).toContain('aria-label="Повторная обработка"')
      expect(markup).toContain('Повторить обработку реплики')
      expect(markup).toContain('Удалить последний шаг истории')
    }
  })
})