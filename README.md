# Scribe

**English** | [Русский](README.ru.md)

Scribe is a self-hosted web app that turns speech into a structured Markdown document. You speak in the browser, Scribe transcribes your speech through an OpenAI-compatible STT service, and an LLM applies each utterance to the document: it extends sections, refines wording, and keeps the structure and numbering consistent. A live feed of utterances sits next to the document. You can edit the document by hand, restore earlier versions, proofread it, and export it to `.md`.

The UI is currently available in Russian only. Speech recognition defaults to Russian; STT and LLM endpoints and models are configurable.

> [!WARNING]
> Scribe is designed to run on a single machine or inside a trusted local network. It has password login, per-user documents, and document sharing, and it has been security-audited; however, internet exposure remains outside the documented trust model. Do not expose it to untrusted networks without your own hardening. See [docs/operations.md](docs/operations.md) for details.

## Features

- **Voice to document.** Record from the microphone or upload an audio file, with pause detection and streaming recognition. The LLM changes the document through a limited set of validated block operations instead of rewriting it wholesale.
- **Manual editing.** Edits to individual blocks or to the whole Markdown apply immediately. The LLM then treats them as clarified context and reconciles the rest of the text (names, terms, numbering) without reverting the user's edit.
- **Version history.** Every change is stored as a version, and any version can be restored. Utterances can be reprocessed, and documents can be exported to Markdown.
- **Proofreading.** Conservative whole-document proofreading, either manual or automatic after a pause in speech. Original transcripts are preserved, and the result can be rolled back.
- **Folders.** Nested folders, drag and drop, renaming, copying, and sorting.
- **Sharing.** The owner invites users with view or edit access. Changes sync in real time across tabs and users, and several participants can record into the same document at once.
- **Semantic context (optional).** Documents can be indexed in Qdrant, and relevant fragments are added to the LLM context. Disabled by default.
- **Settings in the UI.** STT, LLM, voice activity detection, proofreading, and semantic-layer parameters can be changed without a restart (admin only).
- **Privacy.** Audio is processed in memory only and never stored. Transcripts, document text, and keys are never logged. The LLM API key is stored encrypted in the database.

## How it works

```text
Browser (React + Vite)
  microphone (PCM16, 16 kHz) + REST/WebSocket
        │
        ▼
Backend (FastAPI) ──► OpenAI-compatible STT
  │   │
  │   └──► OpenAI-compatible LLM (chat completions)
  ▼
PostgreSQL or SQLite           (optional: Qdrant + embeddings)
```

| Directory | Contents |
| --- | --- |
| [`web/`](web) | Frontend: React, TypeScript, Vite |
| [`server/`](server) | Backend: FastAPI, async SQLAlchemy, Alembic, the `scribe` CLI |
| [`deploy/`](deploy) | Deployment scripts: systemd, PostgreSQL, Caddy |
| [`docs/operations.md`](docs/operations.md) | Operations guide |

The backend keeps a processing queue per document: STT turns finished speech segments into utterances, the LLM turns utterances into document operations, and every change is committed as a new version with a conflict check.

## Requirements

- Python 3.12+ and [uv](https://docs.astral.sh/uv/)
- Node.js (current LTS) and [pnpm](https://pnpm.io/)
- An OpenAI-compatible STT service (defaults to `http://127.0.0.1:8300`, model `gigaam-v4`)
- An OpenAI-compatible LLM endpoint and API key (defaults to DeepSeek)
- PostgreSQL for production. SQLite is enough for a local run.

## Quick start

### 1. Backend

```bash
cd server
uv sync
cp .env.example .env

# Generate an encryption key and put it into .env as SCRIBE_SECRET_KEY
uv run python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"

# Set the admin username in .env (lowercase Latin letters),
# e.g. SCRIBE_ADMIN_USERNAME=admin, and check the STT/LLM URLs
$EDITOR .env

uv run alembic upgrade head
uv run scribe user add admin   # prompts for the password
uv run scribe                  # http://127.0.0.1:8765
```

The username must match `SCRIBE_ADMIN_USERNAME`. Nobody can log in until a user exists. If no admin is configured, settings are closed to everyone. To pass the password from a script, use `--password-stdin`.

### 2. Frontend

In another terminal:

```bash
cd web
pnpm install
pnpm dev
```

Open <http://127.0.0.1:5173> and log in. Vite proxies `/api` and WebSocket traffic to `http://127.0.0.1:8765` (override with `VITE_API_TARGET`). Browsers allow microphone access on `localhost` without HTTPS.

### 3. LLM key

Enter the key in the settings UI (as the admin) or via the CLI. The CLI reads the key from stdin only, so it never ends up in your shell history:

```bash
cd server
uv run scribe set-llm-key < /path/to/llm-key-file
```

The key is encrypted with `SCRIBE_SECRET_KEY` and bound to the LLM endpoint URL: if the URL changes, set the key again. The `SCRIBE_LLM_API_KEY` and `SCRIBE_STT_API_KEY` environment variables are supported as a fallback.

## Configuration

The backend is configured through `SCRIBE_`-prefixed environment variables (`server/.env`, template: [`server/.env.example`](server/.env.example)). The main ones:

| Variable | Default | Purpose |
| --- | --- | --- |
| `SCRIBE_DATABASE_URL` | `sqlite+aiosqlite:///./scribe.db` | Database (async SQLAlchemy URL) |
| `SCRIBE_HOST` / `SCRIBE_PORT` | `127.0.0.1` / `8765` | Backend bind address |
| `SCRIBE_SECRET_KEY` | — | Fernet key used to encrypt the stored LLM key |
| `SCRIBE_ALLOWED_HOSTS` | loopback | Allowed `Host` header values, comma-separated |
| `SCRIBE_ADMIN_USERNAME` | — | Admin user; without it, settings are unavailable to everyone |
| `SCRIBE_COOKIE_SECURE` | `auto` | `Secure` flag on the session cookie: `auto` / `always` / `never` |
| `SCRIBE_EGRESS_ALLOWED_PRIVATE_CIDRS` | `127.0.0.0/8,::1/128,192.168.1.0/24` | Private CIDRs provider URLs may resolve to |
| `SCRIBE_STT_BASE_URL` | `http://127.0.0.1:8300` | STT endpoint |
| `SCRIBE_STT_MODEL` | `gigaam-v4` | STT model |
| `SCRIBE_LLM_BASE_URL` | `https://api.deepseek.com` | LLM endpoint |
| `SCRIBE_LLM_MODEL` | `deepseek-v4-pro` | LLM model |
| `SCRIBE_WEB_DIST` | `web/dist` | Path to the built frontend |

PostgreSQL example:

```dotenv
SCRIBE_DATABASE_URL=postgresql+asyncpg://scribe:<password>@127.0.0.1:5432/scribe
```

Most runtime parameters (models, timeouts, voice activity detection, proofreading, semantic layer) can be changed later by the admin in the UI; environment variables only set the defaults. Semantic-layer variables (`SCRIBE_SEMANTIC_*`) are described in `.env.example` and [docs/operations.md](docs/operations.md).

### CLI

| Command | Purpose |
| --- | --- |
| `scribe` | Start the server |
| `scribe user add\|list\|edit\|delete` | Manage users (passwords are entered interactively or via stdin only) |
| `scribe user adopt-unowned <user>` | Assign documents created before authentication existed to a user |
| `scribe set-llm-key` | Store the LLM key read from stdin |
| `scribe semantic-check` / `scribe reindex-semantic` | Check and reindex the semantic layer |

Help: `uv run scribe --help`.

## Development and tests

Backend (tests need no PostgreSQL, STT, LLM, or network access):

```bash
cd server
uv run ruff check .
uv run mypy src
uv run pytest -q
```

Frontend:

```bash
cd web
pnpm lint
pnpm test
pnpm build
```

Additional checks outside the standard suite:

- **PostgreSQL integration tests.** The test database must be named exactly `scribe_test`; its contents will be wiped:
  ```bash
  SCRIBE_TEST_PG_URL='postgresql+asyncpg://scribe:<password>@127.0.0.1:5432/scribe_test' uv run pytest -m pg -q
  ```
- **End-to-end browser tests:** `node tests/e2e-local.cjs` and `node tests/e2e-sharing-local.cjs` (run from `web/`). They start a server on a temporary SQLite database with fake STT/LLM services and drive several Google Chrome contexts through playwright-core; no external services are needed. They cover real-time sync, concurrent recording, edit conflicts, and sharing.
- **Smoke test for a deployed instance:** `web/tests/e2e-live.cjs`. It requires a running HTTPS instance with real STT and LLM services.

## Deployment

[`deploy/`](deploy) contains `provision.sh` and `deploy.sh` for deploying to a Linux server:

- a dedicated unprivileged `scribe` user and a sandboxed systemd service (`NoNewPrivileges`, `ProtectSystem=strict`, `ProtectHome`, `PrivateTmp`, restricted address families);
- PostgreSQL (with `ProtectSystem=strict` it is the supported deployment database; SQLite needs a deliberate writable-path setup — see [docs/operations.md](docs/operations.md));
- secrets in `/etc/scribe/.env` with mode `0600`, including the generated proxy token that authenticates Caddy's forwarding to the backend — never printed or committed;
- Caddy as an HTTPS reverse proxy on `/scribe`, restricted to configured subnets;
- migrations, health checks, and rollback of the Caddy configuration on failure.

Copy `deploy/.env.example` to `deploy/.env` (not tracked by git) and fill it in. **Read [docs/operations.md](docs/operations.md) before running the scripts:** they need passwordless sudo on the target host and modify `/etc/caddy/Caddyfile` (after taking a backup). This is a reference setup for one specific configuration, not a general-purpose installer.

## Limitations

- Only a single backend instance is supported: recording state, WebSocket connections, and edit locks live in process memory. With PostgreSQL, a second instance refuses to start.
- LLM/STT usage quotas and concurrency caps are process-local and reset on backend restart.
- After a backend restart, an active recording has to be started again.
- Real-time events are delivered best-effort; after a disconnect, the client reconnects and reloads the document.
- The document list and the sharing center refresh on open and on user actions, not in real time.
- There is no admin web UI: users are managed through the CLI.
- There is no conflict-merge UI: a stale manual edit is rejected and the user sees a warning.

## Security

- Keep the backend bound to `127.0.0.1` and expose it only through a proxy you control. In the reference deployment, the backend trusts forwarding headers only from the proxy presenting a shared token; login throttling is durable in the database.
- New passwords must be at least 12 characters spanning 2 of 4 character classes (Argon2id hashing; older hashes are transparently rehashed on login). Sessions expire after 12 hours of inactivity and 7 days at most.
- LLM/STT usage is limited per user, and outbound provider requests are validated: redirects are never followed and private-network egress is restricted to loopback plus explicitly approved CIDRs.
- The UI's Content-Security-Policy allows images only from the app itself and `data:`/`blob:` sources, so externally embedded images in documents intentionally do not render.
- Use HTTPS in production: browsers do not grant microphone access without it. If the certificate is issued by an internal CA, install its root certificate on client devices.
- Never commit `.env` files, `SCRIBE_SECRET_KEY`, `SCRIBE_PROXY_TOKEN`, database dumps, or API keys.
- Audio and text are sent to the STT and LLM providers you choose and are processed under their terms. For full privacy, use local models.

## License

[MIT](LICENSE)
