import { useEffect, useState } from 'react'
import { useStore } from '@nanostores/react'

import { DocList } from './components/DocList'
import { DocumentPane } from './components/DocumentPane'
import { Icon } from './components/Icon'
import { ReplicaPane } from './components/ReplicaPane'
import { SettingsDialog } from './components/SettingsDialog'
import { SplitPane } from './components/SplitPane'
import { TitleEditor } from './components/TitleEditor'
import {
  clearError,
  connectionState,
  currentDocument,
  documentList,
  error,
  loading,
  openDocument,
  refreshDocumentList,
  selectedUtteranceId,
  utterances,
  viewMode,
} from './store'

export default function App() {
  const docCount = useStore(documentList).length
  const document = useStore(currentDocument)
  const utteranceList = useStore(utterances)
  const selectedId = useStore(selectedUtteranceId)
  const mode = useStore(viewMode)
  const connection = useStore(connectionState)
  const isLoading = useStore(loading)
  const appError = useStore(error)
  const [listOpen, setListOpen] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)

  useEffect(() => {
    let cancelled = false
    async function initialize(): Promise<void> {
      await refreshDocumentList()
      if (cancelled) {
        return
      }
      const docs = documentList.get()
      if (!currentDocument.get() && docs.length > 0 && docs[0]) {
        await openDocument(docs[0].id)
      }
    }
    void initialize()
    return () => {
      cancelled = true
    }
  }, [])

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="app-brand">
          <span className="app-brand__mark" aria-hidden="true">
            S
          </span>
          <div>
            <h1>Scribe</h1>
            <p>Документ и реплики</p>
          </div>
        </div>
        <div className="app-actions">
          {isLoading && <span className="muted app-loading">Загрузка…</span>}
          <button
            type="button"
            className="btn btn--icon"
            title={`Документы (${docCount})`}
            aria-label={`Документы (${docCount})`}
            onClick={() => setListOpen(true)}
          >
            <Icon name="files" />
            <span className="btn__count">{docCount}</span>
          </button>
          <button
            type="button"
            className="btn btn--icon"
            title="Настройки"
            aria-label="Настройки"
            onClick={() => setSettingsOpen(true)}
          >
            <Icon name="settings" />
          </button>
        </div>
      </header>

      {appError && (
        <div className="banner banner--error" role="alert">
          <span>{appError}</span>
          <button
            type="button"
            className="btn btn--small btn--ghost"
            onClick={() => clearError()}
          >
            Скрыть
          </button>
        </div>
      )}

      <main className="workspace">
        <SplitPane
          left={
            <div className="pane-column">
              <div className="pane-column__header">
                <span className="pane-column__label">Реплики</span>
                {document && (
                  <span className="muted">Реплик: {utteranceList.length}</span>
                )}
              </div>
              <div className="pane-column__body">
                <ReplicaPane
                  document={document}
                  utterances={utteranceList}
                  selectedUtteranceId={selectedId}
                  onSelectUtterance={(id) => selectedUtteranceId.set(id)}
                  connectionState={connection}
                />
              </div>
            </div>
          }
          right={
            <div className="pane-column">
              <div className="pane-column__header">
                {document ? (
                  <TitleEditor
                    key={document.id}
                    docId={document.id}
                    title={document.title}
                  />
                ) : (
                  <span className="pane-column__label">Документ</span>
                )}
              </div>
              <div className="pane-column__body">
                <DocumentPane
                  document={document}
                  selectedUtteranceId={selectedId}
                  viewMode={mode}
                  loading={isLoading}
                  error={appError}
                />
              </div>
            </div>
          }
        />
      </main>

      <DocList open={listOpen} onClose={() => setListOpen(false)} />
      <SettingsDialog open={settingsOpen} onClose={() => setSettingsOpen(false)} />
    </div>
  )
}
