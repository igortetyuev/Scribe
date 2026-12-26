import { useState, type FormEvent } from 'react'

import { loginAction } from '../store'

export function LoginForm() {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function handleSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault()
    if (busy) {
      return
    }
    setBusy(true)
    setError(null)
    const result = await loginAction(username, password)
    setBusy(false)
    if (!result.ok) {
      setError(result.message)
    }
  }

  return (
    <div className="login-screen">
      <form
        className="login-form"
        onSubmit={(event) => void handleSubmit(event)}
        aria-label="Вход в аккаунт"
      >
        <div className="app-brand">
          <span className="app-brand__mark" aria-hidden="true">
            S
          </span>
          <div>
            <h1>Scribe</h1>
            <p>Вход в аккаунт</p>
          </div>
        </div>
        <label className="field">
          <span>Имя пользователя</span>
          <input
            type="text"
            value={username}
            autoComplete="username"
            maxLength={64}
            required
            onChange={(event) => setUsername(event.currentTarget.value)}
          />
        </label>
        <label className="field">
          <span>Пароль</span>
          <input
            type="password"
            value={password}
            autoComplete="current-password"
            maxLength={256}
            required
            onChange={(event) => setPassword(event.currentTarget.value)}
          />
        </label>
        {error && (
          <p className="error-text" role="alert">
            {error}
          </p>
        )}
        <button
          type="submit"
          className="btn btn--primary"
          disabled={busy}
        >
          {busy ? 'Вход…' : 'Войти'}
        </button>
      </form>
    </div>
  )
}