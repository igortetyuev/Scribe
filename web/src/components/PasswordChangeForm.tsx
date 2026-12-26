import { useState, type FormEvent } from 'react'

import { changePasswordAction, validatePasswordChange } from '../store'

export function PasswordChangeForm() {
  const [editing, setEditing] = useState(false)
  const [current, setCurrent] = useState('')
  const [next, setNext] = useState('')
  const [confirm, setConfirm] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  function reset(): void {
    setCurrent('')
    setNext('')
    setConfirm('')
    setError(null)
  }

  function beginEdit(): void {
    reset()
    setNotice(null)
    setEditing(true)
  }

  function cancel(): void {
    if (busy) {
      return
    }
    reset()
    setEditing(false)
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault()
    if (busy) {
      return
    }
    // Confirm is validated client-side only and never sent to the server.
    const validationError = validatePasswordChange(current, next, confirm)
    if (validationError) {
      setError(validationError)
      return
    }
    setBusy(true)
    setError(null)
    const message = await changePasswordAction(current, next)
    setBusy(false)
    if (message) {
      setError(message)
      return
    }
    reset()
    setEditing(false)
    setNotice('Пароль изменён. Остальные сессии завершены.')
  }

  return (
    <div className="password-change">
      {notice && (
        <div className="success-text" role="status">
          {notice}
        </div>
      )}
      {!editing ? (
        <button type="button" className="btn" onClick={beginEdit}>
          Сменить пароль
        </button>
      ) : (
        <form className="password-change__form" onSubmit={(event) => void handleSubmit(event)}>
          <div className="field-grid">
            <label className="field">
              <span>Текущий пароль</span>
              <input
                type="password"
                value={current}
                autoComplete="current-password"
                maxLength={256}
                required
                onChange={(event) => setCurrent(event.currentTarget.value)}
              />
            </label>
            <label className="field">
              <span>Новый пароль</span>
              <input
                type="password"
                value={next}
                autoComplete="new-password"
                maxLength={256}
                required
                onChange={(event) => setNext(event.currentTarget.value)}
              />
            </label>
            <label className="field">
              <span>Повторите новый пароль</span>
              <input
                type="password"
                value={confirm}
                autoComplete="new-password"
                maxLength={256}
                required
                onChange={(event) => setConfirm(event.currentTarget.value)}
              />
            </label>
          </div>
          {error && (
            <p className="error-text" role="alert">
              {error}
            </p>
          )}
          <div className="password-change__actions">
            <button type="submit" className="btn btn--primary" disabled={busy}>
              {busy ? 'Сохранение…' : 'Сохранить пароль'}
            </button>
            <button
              type="button"
              className="btn btn--ghost"
              onClick={cancel}
              disabled={busy}
            >
              Отмена
            </button>
          </div>
        </form>
      )}
    </div>
  )
}
