import { useEffect, useRef, useState, type ChangeEvent } from 'react'
import { useStore } from '@nanostores/react'

import { describeApiError } from './api'
import { DocList } from './components/DocList'
import { DocumentPane } from './components/DocumentPane'
import { Icon } from './components/Icon'
import { LoginForm } from './components/LoginForm'
import { ReplicaPane } from './components/ReplicaPane'
import { SettingsDialog } from './components/SettingsDialog'
import { SharingCenterDialog } from './components/SharingCenterDialog'
import { SplitPane } from './components/SplitPane'
import { TitleEditor } from './components/TitleEditor'
import {
  authError,
  authState,
  authUser,
  canManageSettings,
  clearError,
  connectionState,
  createDocumentAction,
  currentDocument,
  documentList,
  error,
  importDocumentAction,
  loading,
  logoutAction,
  pendingInvitationCount,
  selectedUtteranceId,
  setError,
  startAuth,
  utterances,
  viewMode,
} from './store'

const MAX_IMPORT_BYTES = 1024 * 1024
const MAX_IMPORT_CHARS = 1_000_000
const ACCEPTED_FILE_PATTERN = /\.(md|txt)$/i

export default function App() {
  const auth = useStore(authState)
  const user = useStore(authUser)
  const startupError = useStore(authError)
  const isAdmin = useStore(canManageSettings)
  const docCount = useStore(documentList).length
  const pendingInvites = useStore(pendingInvitationCount)
  const document = useStore(currentDocument)
  const utteranceList = useStore(utterances)
  const selectedId = useStore(selectedUtteranceId)
  const mode = useStore(viewMode)
  const connection = useStore(connectionState)
  const isLoading = useStore(loading)
  const appError = useStore(error)
  const [listOpen, setListOpen] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [sharingOpen, setSharingOpen] = useState(false)
  const [documentActionBusy, setDocumentActionBusy] = useState(false)
  const fileInputRef = useRef<HTMLInputElement>(null)

  async function handleCreateDocument(): Promise<void> {
    if (documentActionBusy) {
      return
    }
    setDocumentActionBusy(true)
    setError(null)
    try {
      await createDocumentAction(null)
    } catch (err) {
      setError(describeApiError(err))
    } finally {
      setDocumentActionBusy(false)
    }
  }

  async function handleImportFileChange(
    event: ChangeEvent<HTMLInputElement>,
  ): Promise<void> {
    const input = event.currentTarget
    const file = input.files?.[0]
    input.value = ''
    if (!file) {
      return
    }
    setError(null)
    if (!ACCEPTED_FILE_PATTERN.test(file.name)) {
      setError('Можно импортировать только файлы .md и .txt.')
      return
    }
    if (file.size > MAX_IMPORT_BYTES) {
      setError('Файл больше 1 МБ — импорт невозможен.')
      return
    }
    setDocumentActionBusy(true)
    try {
      const buffer = await file.arrayBuffer()
      let text: string
      try {
        text = new TextDecoder('utf-8', { fatal: true }).decode(buffer)
      } catch {
        setError('Файл не является корректным UTF-8. Выберите текстовый файл в UTF-8.')
        return
      }
      if (text.length > MAX_IMPORT_CHARS) {
        setError('Файл содержит больше 1 000 000 символов.')
        return
      }
      await importDocumentAction(file.name, text)
    } catch (err) {
      setError(describeApiError(err))
    } finally {
      setDocumentActionBusy(false)
    }
  }

  useEffect(() => {
    void startAuth()
  }, [])

  if (auth === 'unknown') {
    return (
      <div className="app-shell">
        <div className="login-screen">
          <p className="muted">Загрузка…</p>
        </div>
      </div>
    )
  }

  if (auth === 'error') {
    return (
      <div className="app-shell">
        <div className="login-screen">
          <div className="login-form">
            <p className="error-text" role="alert">
              {startupError ?? 'Не удалось проверить сессию.'}
            </p>
            <button
              type="button"
              className="btn btn--primary"
              onClick={() => void startAuth()}
            >
              Повторить
            </button>
          </div>
        </div>
      </div>
    )
  }

  if (auth === 'unauthenticated' || !user) {
    return (
      <div className="app-shell">
        <LoginForm />
      </div>
    )
  }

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
            title="Новый документ"
            aria-label="Новый документ"
            onClick={() => void handleCreateDocument()}
            disabled={documentActionBusy}
          >
            <Icon name="file" />
          </button>
          <button
            type="button"
            className="btn btn--icon"
            title="Импортировать .md/.txt"
            aria-label="Импортировать .md/.txt"
            onClick={() => fileInputRef.current?.click()}
            disabled={documentActionBusy}
          >
            <Icon name="upload" />
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".md,.txt,text/markdown,text/plain"
            hidden
            onChange={(event) => void handleImportFileChange(event)}
          />
          <button
            type="button"
            className="btn btn--icon"
            title="Настройки"
            aria-label="Настройки"
            onClick={() => setSettingsOpen(true)}
          >
            <Icon name="settings" />
          </button>
          <button
            type="button"
            className="btn btn--icon"
            title="Общий доступ"
            aria-label={
              pendingInvites > 0
                ? `Общий доступ, приглашения: ${pendingInvites}`
                : 'Общий доступ'
            }
            onClick={() => setSharingOpen(true)}
          >
            <Icon name="share" />
            {pendingInvites > 0 && (
              <span className="btn__count">{pendingInvites}</span>
            )}
          </button>
          <span className="app-user muted" title={user.username}>
            {user.username}
          </span>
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
                    access={document.access}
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
      <SettingsDialog
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        isAdmin={isAdmin}
        username={user.username}
        onLogout={() => void logoutAction()}
      />
      <SharingCenterDialog
        open={sharingOpen}
        onClose={() => setSharingOpen(false)}
      />
    </div>
  )
}
