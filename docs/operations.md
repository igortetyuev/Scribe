# Scribe Operations Runbook

This runbook covers repeatable deployment of Scribe on a LAN server behind an existing Caddy internal-HTTPS site at `https://<server-host>/scribe`, PostgreSQL on localhost, and a dedicated `scribe` systemd service. All examples use placeholders (`<server-alias>`, `<server-host>`, `<stt-host>`, `<pw>`, `<trusted-cidr>`). Never commit real hostnames, SSH aliases, IP addresses, subnets, usernames, passwords, keys, or tokens.

> **No authentication:** Scribe has no login or per-user authorization. Anyone who can reach the service can read/modify/delete all documents and change settings. The production LAN restriction on the `/scribe` route is part of the security boundary; do not expose it to untrusted networks or the internet.

## Deployment layout and model

- Backend runs as system user `scribe` from `/srv/scribe/app/server` (configurable via `SCRIBE_DEST`), bound to `127.0.0.1:8765`.
- Caddy serves `https://<server-host>/scribe` inside an existing `tls internal` HTTPS site. A `handle_path /scribe/*` route strips the `/scribe` prefix and proxies to `127.0.0.1:8765`. If another application on the same site installs a root-scoped service worker, that worker must keep `/scribe` in its `navigateFallbackDenylist`; otherwise it can intercept Scribe navigations and serve the other application shell from cache.
- Caddy aborts `/scribe` requests from outside loopback plus `SCRIBE_TRUSTED_SUBNETS` (`<trusted-cidr>`), enforces security headers/CSP/body cap, and serves the internal-CA root certificate at `/scribe/root.crt` after deployment when the standard Caddy local CA file is present.
- `/etc/scribe/.env` holds runtime configuration and secrets with mode `0600`, owned by `scribe:scribe`, inside `/etc/scribe` mode `0700`.
- PostgreSQL role `scribe` owns databases `scribe` (production data) and `scribe_test` (scratch/integration tests only). The production backend uses `scribe`.
- systemd unit `/etc/systemd/system/scribe.service` runs the backend with `EnvironmentFile=/etc/scribe/.env`. PostgreSQL's session advisory lock prevents a second backend instance from running.

**SSH tunnels are only for workstation development/tests against loopback PostgreSQL (for example the opt-in scratch tests). Production access is HTTPS at `/scribe` on the existing HTTPS site.**

## Prerequisites and preflight

Local workstation tools used by the scripts:

- `ssh`, `scp`, `sed` for `deploy/provision.sh`
- `ssh`, `rsync`, `sed`, `pnpm`, `uv` (for local tests) for `deploy/deploy.sh`
- An SSH config alias `<server-alias>` that can log in non-interactively (`BatchMode=yes`) with passwordless sudo (`sudo -n true`).

Remote server prerequisites:

- PostgreSQL service active, with `sudo -n -u postgres psql` usable.
- Caddy service active, `/etc/caddy/Caddyfile` valid, and `caddy` binary available.
- Python `>=3.12` installed in a system path executable by the `scribe` user (not only under a deploy user's home).
- `curl` and `rsync`/standard shell tools available.
- The existing HTTPS Caddy site covers every `SCRIBE_SITE_ADDRESSES` entry; `deploy.sh` inserts its managed `/scribe` route there. If route ordering or a shared CSP conflicts with an existing application on that site, configure `SCRIBE_CADDY_IMPORT_ANCHOR` and optionally `SCRIBE_CADDY_PATCH_SNIPPET` (below). No additional public port is opened.
- Persistent firewall (if present) should allow the existing HTTPS port only from the intended LAN/VPN networks. The scripts do **not** modify host firewall rules; Caddy `remote_ip` is always enforced for `/scribe` and scripts print warnings when firewalld/nftables/iptables state is unclear.

Run these read-only preflight checks before provisioning:

```bash
ssh -o BatchMode=yes <server-alias> 'sudo -n true && echo sudo-ok'
ssh <server-alias> 'systemctl is-active postgresql caddy; command -v caddy; command -v curl; python3 --version'
ssh <server-alias> 'sudo -n -u postgres psql -tAc "SELECT 1"'
ssh <server-alias> 'sudo -n caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile'
```

## Configure `deploy/.env`

```bash
cd deploy
cp .env.example .env
$EDITOR .env
```

Fill in the git-ignored `deploy/.env`:

| Variable | Meaning |
| --- | --- |
| `SCRIBE_REMOTE` | SSH alias of the server, e.g. `<server-alias>` |
| `SCRIBE_SITE_ADDRESSES` | Comma-separated hostnames/IPs without ports, e.g. `<server-host>`. They must already be covered by the existing HTTPS Caddy site; provisioning derives the backend Host allowlist plus loopback. |
| `SCRIBE_TRUSTED_SUBNETS` | Space/comma-separated IP/CIDR values allowed by Caddy `remote_ip`, e.g. `<trusted-cidr>`. Loopback is always also allowed. |
| `SCRIBE_DEST` | Install directory on the server; default `/srv/scribe/app`. |
| `SCRIBE_STT_BASE_URL` | Optional STT base URL, e.g. `http://<stt-host>:8300`. Leave empty to use the backend default. |
| `SCRIBE_STT_MODEL`, `SCRIBE_LLM_BASE_URL`, `SCRIBE_LLM_MODEL` | Optional non-secret runtime fallbacks written into `/etc/scribe/.env` on first provision. |
| `SCRIBE_CADDY_IMPORT_ANCHOR` | Optional exact line inside the covering Caddy site before which the Scribe import is inserted (leading whitespace ignored). Leave empty to insert the route near the beginning of the site block. |
| `SCRIBE_CADDY_PATCH_SNIPPET` | Optional shared Caddy snippet name whose legacy CSP must exclude `/scribe`. Leave empty unless an existing shared snippet is known to impose a conflicting CSP. |
| `SCRIBE_CADDY_LEGACY_SNIPPET` | Optional absolute path to a legacy standalone Scribe Caddy snippet to remove after the path-mounted route is installed. Leave empty for a fresh installation. |
| `SCRIBE_ALLOWED_HOSTS` | Optional explicit backend `Host` allowlist. Leave empty to derive from `SCRIBE_SITE_ADDRESSES` plus loopback. |
| `SCRIBE_LLM_KEY_FILE` | Optional local path to a file containing the LLM API key; `deploy.sh` pipes it through stdin to `scribe set-llm-key`. Leave empty to install later manually. |

Do not put the LLM API key in `deploy/.env` or any tracked file. `deploy/.env` is git-ignored.

## One-time provisioning

```bash
./deploy/provision.sh
```

The script is idempotent and performs preflight checks (SSH/sudo, PostgreSQL, Caddy baseline, Python/uv), then on the server:

1. Ensures system group/user `scribe` exists (no-login system user) and creates `/srv/scribe` plus `$SCRIBE_DEST/{server,web,web/dist,deploy}` with deploy-user ownership and `scribe` group access.
2. Creates `/etc/scribe` mode `0700` owned by `scribe:scribe`.
3. Creates `/etc/scribe/.env` only if it is absent. On first creation it generates:
   - a random hex database password and URL `postgresql+asyncpg://scribe:<pw>@127.0.0.1:5432/scribe`
   - a fresh Fernet `SCRIBE_SECRET_KEY` (for encrypting the stored LLM key)
   - `SCRIBE_HOST=127.0.0.1`, `SCRIBE_PORT=8765`
   - `SCRIBE_ALLOWED_HOSTS` derived from `SCRIBE_SITE_ADDRESSES` plus loopback, unless explicitly set
   - optional STT/LLM base URL/model values from `deploy/.env`

   If `/etc/scribe/.env` already exists, it is preserved byte-for-byte; no password or secret is rotated or printed. The file is then enforced to mode `0600`, owner `scribe:scribe`.
4. PostgreSQL role and databases, idempotently:
   - Creates role `scribe` with `LOGIN` and a SCRAM-SHA-256 password matching `/etc/scribe/.env` (the newly generated password on first run, or the password parsed from an existing env file if the role is missing). If the role already exists while a new env file was just created, the role password is updated to match.
   - Creates `scribe` and `scribe_test` databases owned by `scribe` if they do not exist.
   - Equivalent SQL (the actual script runs this as the `postgres` OS user with `ON_ERROR_STOP=1`):

     ```sql
     SET password_encryption = 'scram-sha-256';
     CREATE ROLE scribe LOGIN PASSWORD '<pw>';
     CREATE DATABASE scribe OWNER scribe;
     CREATE DATABASE scribe_test OWNER scribe;
     ```

5. Warns if a persistent host firewall is present or could not be detected; it does not change firewall rules. No additional port is opened; keep the existing HTTPS port restricted to intended networks at the firewall if the host has one. Caddy's `remote_ip` remains the enforced Scribe LAN gate.
6. Installs `/etc/systemd/system/scribe.service`, runs `systemctl daemon-reload`, and enables (but does not start) the service.

## First deploy and internal-CA root certificate

```bash
./deploy/deploy.sh
```

`deploy.sh`:

1. Runs local and remote preflight checks.
2. Builds the frontend locally with base path `/scribe/` (`pnpm install --frozen-lockfile` and `VITE_BASE_PATH=/scribe/ pnpm build`).
3. Syncs `server/`, `web/dist/`, and `deploy/` to the server while preserving remote `.venv`, `.env`, caches, and `web/dist/root.crt`.
4. Runs `uv sync --frozen --no-dev`; reapplies group read/execute permissions and removes world permissions.
5. Runs `alembic upgrade head` as the `scribe` user with `/etc/scribe/.env` loaded.
6. Installs the rendered systemd unit and copies Caddy's internal-CA root from `/var/lib/caddy/.local/share/caddy/pki/authorities/local/root.crt` to `$SCRIBE_DEST/web/dist/root.crt` (served at `/scribe/root.crt` through the backend).
7. Backs up `/etc/caddy/Caddyfile`, optionally makes a configured shared snippet CSP conditional so it does not cover HTTPS `/scribe`, inserts exactly one `import /etc/caddy/scribe-route.caddy` into the covering HTTPS site block (near the beginning by default, or before `SCRIBE_CADDY_IMPORT_ANCHOR` when configured), installs the rendered route fragment, optionally removes `SCRIBE_CADDY_LEGACY_SNIPPET` when configured, validates the full Caddy config, and reloads Caddy. On validation failure it restores all mutated Caddy files and does not reload a broken config. If another application sharing the same site is redeployed from its own template, ensure that template preserves any needed conditional-CSP shape.
8. Enables/restarts `scribe.service`, verifies it is active, and polls `http://127.0.0.1:8765/api/healthz` until `{"db":"ok"}` (up to 30 seconds).
9. If `SCRIBE_LLM_KEY_FILE` is set, pipes the key file over SSH stdin into `scribe set-llm-key`; otherwise prints how to install the key later.

### Install/trust the internal CA root

Browser microphone capture requires a secure context, so browsers must trust the internal CA. On a trusted LAN client (including the server's admin workstation):

```bash
# Fetch the root cert from the server. After bootstrap trust and deployment it is
# also available as https://<server-host>/scribe/root.crt.
ssh <server-alias> 'sudo -n cat /var/lib/caddy/.local/share/caddy/pki/authorities/local/root.crt' > root.crt
```

Install `root.crt` as a trusted root CA in each browser/OS trust store, then fully restart the browser. For example on macOS:

```bash
sudo security add-trusted-cert -d -r trustRoot -k /Library/Keychains/System.keychain root.crt
```

On Linux, add it to the system trust store (for example `/usr/local/share/ca-certificates/scribe-root.crt` followed by `sudo update-ca-certificates`) or the browser's certificate manager. Firefox may use its own trust store. Access the site using an address listed in `SCRIBE_SITE_ADDRESSES` (exactly `<server-host>` or the configured address, without a port suffix), not an unlisted alias. If accessing by IP, that IP must be configured in `SCRIBE_SITE_ADDRESSES` so the certificate and Host allowlist cover it.

Verify HTTPS and health with the root cert:

```bash
curl --cacert root.crt https://<server-host>/scribe/api/healthz
# => {"db":"ok"}
curl --cacert root.crt https://<server-host>/scribe/root.crt -o /dev/null
```

HTTPS on the existing site with a trusted certificate is required for reliable microphone access. The managed Scribe route is installed only in the covering HTTPS site; use `https://<server-host>/scribe`.

## `/etc/scribe/.env` permissions and key settings

`/etc/scribe` is mode `0700`; `/etc/scribe/.env` is mode `0600`, owned by `scribe:scribe`. Only root and the `scribe` service user can read it. Never copy real values into tracked files or logs.

Important keys:

- `SCRIBE_DATABASE_URL` — `postgresql+asyncpg://scribe:<pw>@127.0.0.1:5432/scribe`. Generated on the server; keep in sync with the PostgreSQL role password. Do not change only the URL without updating the role, or vice versa.
- `SCRIBE_SECRET_KEY` — Fernet key generated on the server. Required to encrypt/decrypt the LLM key stored in `app_settings`. If lost or changed, the stored LLM key becomes unreadable (`llm_key_unreadable`) and must be installed again; back it up with the env file and protect it.
- `SCRIBE_HOST=127.0.0.1`, `SCRIBE_PORT=8765` — keep the backend loopback-only; public access is only through Caddy at `/scribe` on the existing HTTPS site.
- `SCRIBE_ALLOWED_HOSTS` — comma-separated exact hostnames/IPs accepted by the backend `Host` middleware; provision derives it from `SCRIBE_SITE_ADDRESSES` plus loopback on first env creation. Provision preserves an existing env byte-for-byte, so if site addresses change later, update `SCRIBE_ALLOWED_HOSTS` in `/etc/scribe/.env` (as root, preserving mode `0600`) and restart `scribe.service`; also update `deploy/.env` and redeploy for Caddy.
- `SCRIBE_LLM_API_KEY`, `SCRIBE_STT_API_KEY` — optional environment fallbacks. Prefer installing the LLM key into the encrypted DB via stdin; the STT key fallback is read from the environment.
- `SCRIBE_LLM_BASE_URL`, `SCRIBE_LLM_MODEL`, `SCRIBE_LLM_TIMEOUT_S` — optional LLM endpoint/model/timeout defaults (editable at runtime in the UI/API settings as well).
- `SCRIBE_STT_BASE_URL`, `SCRIBE_STT_MODEL`, `SCRIBE_STT_TIMEOUT_S` — STT endpoint (for example `http://<stt-host>:8300`), model, and timeout.
- `SCRIBE_WEB_DIST` — optional override for built web assets; normally empty to use the repository `web/dist`.

### Install or rotate the LLM key (stdin only)

The CLI reads the key from standard input only. **Never** pass the key as a command-line argument, environment variable on a shared host, or in a tracked file.

```bash
# From a local file, piping stdin through the SSH command:
ssh <server-alias> "sudo -n -u scribe bash -c 'set -euo pipefail; set -a; . /etc/scribe/.env; set +a; cd /srv/scribe/app/server; exec .venv/bin/scribe set-llm-key'" < /path/to/llm-key-file
```

(`deploy.sh` does the same when `SCRIBE_LLM_KEY_FILE` is set.) The key is trimmed/validated, encrypted with `SCRIBE_SECRET_KEY`, stored in `app_settings` with the origin of the configured LLM base URL, and never echoed. Changing `SCRIBE_LLM_BASE_URL` to a different origin makes the stored key `origin_matches=false` and requires installing the key again for the new origin. Verify key status through the UI or `GET /api/settings`; do not inspect or log the secret.

## Migrations

`deploy.sh` runs migrations as `scribe` after syncing code and before restarting the service:

```bash
sudo -n -u scribe bash -c '
set -euo pipefail
set -a
. /etc/scribe/.env
set +a
cd /srv/scribe/app/server
exec .venv/bin/alembic upgrade head
'
```

For a manual production migration, take a `pg_dump` backup first (see below), then run the same command over SSH:

```bash
ssh <server-alias> "sudo -n -u scribe bash -c 'set -euo pipefail; set -a; . /etc/scribe/.env; set +a; cd /srv/scribe/app/server; exec .venv/bin/alembic upgrade head'"
```

Useful read-only checks: `alembic current` and `alembic history` in the same environment. `alembic downgrade base` is destructive for this schema (revision `0001` drops all application tables) and must never be used on production as a routine rollback. Scratch migration verification uses the separate `scribe_test` database only.

### Proofreading: migration 0002 rollout and rollback

Revision `0002` adds the `proofread` value to the `utterances.kind` check constraint. Proofreading settings live in the `app_settings` row key `proofread`; that row requires no migration, older code ignores it, and existing deployments get defaults when the row is absent.

- **Rollout:** deploy the new code and run `alembic upgrade head` before starting/restarting the new service. `deploy.sh` follows this order automatically (sync code, `uv sync`, `alembic upgrade head` as `scribe` with `/etc/scribe/.env` loaded, then restart). For a manual rollout, take a `pg_dump` backup first, run the same `alembic upgrade head` command above, then start the new code.
- **Rollback:** stop `scribe.service`, run `alembic downgrade 0001` in the same environment, and only then deploy/start the previous code revision. Downgrade `0002` -> `0001` is non-destructive to rows: it converts every `kind='proofread'` row to `kind='manual'` and marks pending/processing/collecting proofread rows as failed with error code/detail `proofread_unsupported`. It does not delete rows. Do not run old code before downgrading, because the old kind constraint does not allow `proofread` rows. The leftover `proofread` settings row is inert under old code; no settings cleanup is needed. Never use `alembic downgrade base` on production.

```bash
ssh <server-alias> "sudo -n -u scribe bash -c 'set -euo pipefail; set -a; . /etc/scribe/.env; set +a; cd /srv/scribe/app/server; exec .venv/bin/alembic downgrade 0001'"
```

## Proofreading

Scribe supports conservative whole-document proofreading of the current document version. It has two triggers:

- **Manual:** the «Вычитать документ» button in the UI or `POST /api/documents/{id}/proofread` with the normal `X-Scribe: 1` header. It is allowed while recording; requests are queued in FIFO order and appear as `kind='proofread'` utterances with text «Вычитка документа». A manual request is rejected with 404 for a missing document, 422 `document_empty` for an empty document, 422 `doc_too_large` over the current `proofread.max_doc_chars`, and 409 `proofread_in_progress` when another proofread is already pending/processing.
- **Automatic pause-triggered:** after each finalized speech replica, a per-document timer is armed with `proofread.auto_pause_s` as a lower bound. If speech recognition or a generation is still active at the deadline, the timer waits and polls until that work clears; if it becomes a new replica, cancellation and re-arming win, and if discarded noise clears without producing a replica, the original fire can proceed. When it fires, it attempts to enqueue an automatic row with text «Автовычитка документа» (no UI action required).

Proofreading is conservative and is not a semantic correctness guarantee:

- When a pass makes its initial LLM request, it sends the whole current document (all blocks, including non-editable blocks as context) with a fixed, non-editable prompt; the custom LLM `system_prompt` setting does not apply. The model is asked to correct only confidently identified speech-recognition errors (including terminology and context-confirmed sound-alike errors), accepted spellings of terms, punctuation, casing, sentence boundaries, and obvious typos, without changing meaning, facts, style, structure, or language.
- Digit runs, URLs, and inline code are immutable: the server rejects any reply that changes them. Non-editable block types are not edited, replacements must preserve block type (and heading level), doubtful places are left unchanged and returned in the `uncertain` list, and a reply is limited to constrained per-block `replace` ops or a single `noop`. Validation also rejects a reply that edits more than about 35% of a block (minimum 40 characters) or changes a block's length by more than 30% (minimum 40 characters); a rejected reply gets one corrective retry.
- One applied pass creates one document version and per-op edit rows; a no-op pass creates no version and leaves a terminal `noop` utterance row visible. Failed passes create no version.
- Raw stored STT transcripts (`utterances.text` for speech rows) are never rewritten by proofreading, restores, or retries. Proofreading changes only document versions.
- Undo a proofread pass by restoring the previous version (`POST /api/documents/{id}/restore/{version_id}` or the UI version history). Restore creates a new `restore` version and does not alter any speech transcript.
- Failed proofread rows can be retried from the UI or `POST /api/documents/{id}/utterances/{utterance_id}/retry`; retry moves the same row back to `pending` and re-runs it against the then-current head and settings.

### Proofreading settings

Both settings are in the «Вычитка» group of the settings UI and in `GET/PUT /api/settings` under `proofread` (stored in the `app_settings` row key `proofread`):

| Setting | Default | Bounds | Meaning |
| --- | --- | --- | --- |
| `proofread.auto_pause_s` | `60` | `0` disables; otherwise integer `10`–`3600` | Delay after a finalized speech replica before the automatic pass fires |
| `proofread.max_doc_chars` | `60_000` | integer `1_000`–`200_000` | Maximum total block markdown characters accepted for a proofread pass |

`auto_pause_s` trigger semantics:

- The threshold is snapshotted when recording starts and refreshed on Resume. The pause is counted from finalization/end of the speech replica, not from the last spoken word. For a normal VAD-finalized replica, finalization itself follows `vad.pause_s` of silence, so effective end-to-end silence is approximately `vad.pause_s + proofread.auto_pause_s` (about 65 s with defaults). Explicit Pause, Stop, and disconnect finalize immediately, so pre-finalization silence can be shorter and the practical end-to-end interval can be closer to `proofread.auto_pause_s`.
- The threshold is a lower bound: if speech recognition or generation is still active at the deadline, the timer polls until it clears. The timer fires at most once per finalized replica; continued silence does not re-fire it, and a newer replica cancels and re-arms it. If active work clears without becoming a new replica (for example discarded noise), the original timer may proceed and fire. Pause finalizes the current replica and the timer keeps running while paused.
- The timer survives Stop and disconnect, so the last dictated replica can still be proofread after the threshold. Starting a new recording does not cancel it; only the next new replica cancels and re-arms it. Deleting/closing the document or backend shutdown cancels it.
- Turning `auto_pause_s` to `0` before the timer fires skips the pass (`disabled`); other threshold changes take effect at the next Start/Resume. Manual proofread remains available regardless.
- Automatic timers are in-memory only: after a backend restart they are lost and there is no catch-up pass. The manual button remains available.
- Duplicate suppression: an automatic pass is skipped when a proofread is already pending/processing (`in_progress`), when the newest non-failed proofread is newer than the newest speech row (`up_to_date`), when the document is empty, when no suitable LLM key is configured at fire time, or when the document exceeds the cap. Manual edits and restores do not count as new speech.

`max_doc_chars` timing:

- Checked at enqueue/fire time using current settings, and again at processing time using the then-current settings; the total input is the sum of markdown characters of all blocks because non-editable blocks are still sent as LLM context.
- A manual request over the limit returns 422 `doc_too_large` without creating a row; an automatic fire over the limit is a log-only skip. If the document grows or the limit is lowered after a row is queued, the worker fails the row with `doc_too_large` before resolving credentials for the proofread LLM request and before any HTTP call (loading effective settings can read and potentially decrypt the stored key before the proofreader's cap check); retrying uses the then-current limit.

### Key status, cost, and limits

- LLM key status is re-checked at automatic fire time and again at processing time: a missing/unreadable key or a key bound to a different LLM base URL origin skips the automatic pass with `llm_key_missing` (log-only, no row or error event). A queued manual or automatic row that reaches processing without a valid key fails with `llm_key_missing` or `llm_key_unreadable`; `llm_auth` means the endpoint rejected the key.
- Cost and latency: each proofread pass that reaches the LLM starts with a whole-document request over all blocks (up to the character cap, roughly 15–30K input tokens for a 60K-character document), so a pass is not bounded to a single logical LLM request. A rejected reply can trigger one corrective contract retry of the whole document; retryable transport errors can each be retried by the client up to 2 times with backoff; and if the document head moved with changed or missing proofread targets, the worker can re-ask proofreading on the new head, adding further whole-document request(s) with the same retry behavior. `llm.timeout_s` (default 60 s) applies per HTTP attempt; within each response-format mode (`json_object`, `json_schema`, `none`) the client may make up to 3 attempts for retryable errors with backoff between them. The transient retry budget is per response-format mode, not per logical request: in a pathological mixed case where retryable errors precede an explicit unsupported-format rejection, one logical LLM request (one client call) can traverse up to 3 response-format modes with up to 3 attempts each, taking up to `9 × llm.timeout_s` plus per-mode retry backoff before considering the corrective contract retry or a head-move reask. Output is capped by `llm.max_tokens` (default 8192); truncated output (`finish_reason=length`) is rejected and can end as `llm_invalid_output`. Actual token cost and latency can therefore be a multiple of one logical whole-document request. Because the per-document worker queue is FIFO, a speech replica spoken after an automatic proofread fires waits behind that pass. `auto_pause_s=0` is the main cost control, alongside duplicate suppression and `max_doc_chars`.
- Response-format discovery cost: on the first structured LLM call per normalized base URL + model in each backend process, if the provider rejects `response_format`, fallback (`json_object → json_schema → none`) can add at most two extra HTTP requests. The discovered mode is cached in process memory, so subsequent calls for that endpoint + model avoid repeated discovery requests; the cache resets on restart.
- Operator-level outcomes:
  - Automatic log-only skips (`proofread_auto_skipped`): `disabled`, `in_progress`, `up_to_date`, `document_empty`, `doc_too_large`, `llm_key_missing`, `document_not_found`. Skips create no utterance row and no error event.
  - Failed proofread rows use the existing error codes such as `doc_too_large`, `llm_key_missing`, `llm_key_unreadable`, `llm_auth`, `llm_bad_request`, `llm_unavailable` (timeouts/rate limits/server errors), `llm_protocol`, `llm_invalid_output`, `conflict`, or `editor_error`; details avoid keys, prompts, transcripts, and document text. Failed rows can be retried once the cause (key, cap, document size) is fixed.

## systemd startup, status, and logs

```bash
ssh <server-alias> 'sudo -n systemctl status scribe.service --no-pager'
ssh <server-alias> 'sudo -n systemctl restart scribe.service'
ssh <server-alias> 'sudo -n journalctl -u scribe.service -n 100 --no-pager'
ssh <server-alias> 'sudo -n journalctl -u scribe.service -f'
```

The unit runs as `User=scribe`, loads `/etc/scribe/.env`, starts `$SCRIBE_DEST/server/.venv/bin/scribe`, restarts on failure, and limits memory to `1G`. At startup the backend acquires the PostgreSQL advisory lock, recovers `collecting`/`processing` utterances to `pending`, and resumes pending work. If another backend instance holds the lock, startup fails with `advisory_lock_unavailable` rather than running a second instance. Logs intentionally avoid transcripts, document text, API keys, and Fernet tokens.

Health checks:

```bash
ssh <server-alias> 'curl -fsS http://127.0.0.1:8765/api/healthz'
curl --cacert root.crt https://<server-host>/scribe/api/healthz
```

`/api/healthz` returns `{"db":"ok"}` (HTTP 200) or `{"db":"error"}` (HTTP 503) if a database query fails.

## Deploying updates

1. Update `deploy/.env` if site addresses, trusted subnets, or runtime fallbacks changed (remember existing `/etc/scribe/.env` is not rewritten by provision/deploy; edit it separately if needed and restart).
2. Optionally run read-only preflight checks.
3. Run `./deploy/deploy.sh`.

The script rebuilds the web assets, syncs code, updates dependencies, runs Alembic migrations, validates and reloads Caddy (restoring previous Caddy config on failure), restarts Scribe, and performs the local health check. Remote-only `server/.venv`, `server/.env`, caches, and `web/dist/root.crt` are preserved. If `SCRIBE_LLM_KEY_FILE` is set, the key is reinstalled from stdin after a successful deploy.

## Backup, data-preserving recovery, and rollback

Back up PostgreSQL and `/etc/scribe/.env` (the env contains secrets; protect or encrypt the copy, never commit it). The database backup preserves encrypted LLM key material, but restoring and decrypting it also requires the matching `SCRIBE_SECRET_KEY` from the env backup.

Manual `pg_dump` backup:

```bash
# Custom-format dump streamed to the local workstation.
ssh <server-alias> "sudo -n -u postgres pg_dump -Fc -d scribe" > "scribe-$(date +%Y%m%d-%H%M%S).dump"

# Verify the dump archive is readable.
pg_restore --list scribe-YYYYMMDD-HHMMSS.dump > /dev/null

# Back up the env file separately with strict local permissions if needed:
umask 077
ssh <server-alias> "sudo -n cat /etc/scribe/.env" > etc-scribe.env
```

### Data-preserving operational recovery

Use this when a deploy, bad migration, or database fault must be recovered **without discarding user data**:

1. Stop the service to prevent writes: `ssh <server-alias> 'sudo -n systemctl stop scribe.service'`.
2. Take a safety `pg_dump` of the current state before changing anything.
3. Restore the chosen dump. Restoring **over** `scribe` is destructive to current database contents but restores backed-up data; `--clean --if-exists` replaces objects:
   ```bash
   scp scribe-YYYYMMDD-HHMMSS.dump <server-alias>:/tmp/scribe-restore.dump
   ssh <server-alias> 'sudo -n chown postgres:postgres /tmp/scribe-restore.dump && sudo -n chmod 600 /tmp/scribe-restore.dump'
   ssh <server-alias> 'sudo -n -u postgres pg_restore --clean --if-exists --no-owner --role=scribe --exit-on-error -d scribe /tmp/scribe-restore.dump'
   ssh <server-alias> 'sudo -n rm -f /tmp/scribe-restore.dump'
   ```
   For a less risky restore, restore into a new database (for example `scribe_recovery`) owned by `scribe`, verify it, then point the service at it only if you intend to replace the production database.
4. Restore the matching `/etc/scribe/.env` if the secret key was lost (or reinstall the LLM key via stdin if `SCRIBE_SECRET_KEY` changed), then start/restart the service and verify health and documents.
5. Code rollback: deploy/restore the previous application revision and run `deploy.sh` or the equivalent manual steps. Do not assume an Alembic downgrade is data-preserving; for revision `0001`, `downgrade base` drops all tables. If DB schema/data recovery is needed, use the dump restore above.

### Destructive fresh-install rollback (uninstall / reset)

This path permanently **deletes all Scribe data and configuration**. Use it only for a failed first installation before real data exists, or when data loss is explicitly accepted.

```bash
# Stop and remove the service.
ssh <server-alias> 'sudo -n systemctl disable --now scribe.service'
ssh <server-alias> 'sudo -n rm -f /etc/systemd/system/scribe.service && sudo -n systemctl daemon-reload'

# Remove the Caddy route import/file, validate, and reload. If a legacy snippet
# was configured in SCRIBE_CADDY_LEGACY_SNIPPET and still exists, remove that path too.
ssh <server-alias> 'sudo -n sed -i "\#^\s*import /etc/caddy/scribe-route[.]caddy\s*$#d" /etc/caddy/Caddyfile'
ssh <server-alias> 'sudo -n rm -f /etc/caddy/scribe-route.caddy'
ssh <server-alias> 'sudo -n caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile && sudo -n systemctl reload caddy'

# Optional: delete databases and role (destructive; terminate connections first).
ssh <server-alias> "sudo -n -u postgres psql -v ON_ERROR_STOP=1" <<'SQL'
DROP DATABASE IF EXISTS scribe WITH (FORCE);
DROP DATABASE IF EXISTS scribe_test WITH (FORCE);
DROP ROLE IF EXISTS scribe;
SQL

# Optional: remove configuration and application directories.
ssh <server-alias> 'sudo -n rm -rf /etc/scribe /srv/scribe'
```

## Troubleshooting and preflight commands

- **Health reports `{"db":"error"}` (503):** PostgreSQL is down, credentials in `/etc/scribe/.env` and role `scribe` disagree, or the DB is unreachable. Check `systemctl is-active postgresql`, `sudo -n -u postgres psql -tAc "SELECT 1"`, `journalctl -u scribe.service`, and verify the URL/role password. On a workstation dev tunnel, verify the SSH tunnel is up; production never uses a tunnel.
- **Recording refuses to start with `recording_unavailable`:**
  - `settings_unavailable` means DB/settings load failed (see health above).
  - `stt_configuration_invalid` or STT probe/batch errors (`stt_failed` / `stt_auth`) mean the STT base URL/model/key is wrong or `<stt-host>` is unreachable from the server. Verify `SCRIBE_STT_BASE_URL`, `SCRIBE_STT_MODEL`, `SCRIBE_STT_API_KEY`, and network access to `http://<stt-host>:8300`.
- **No microphone access / browser warns about certificate:** Use `https://<server-host>/scribe` with an address listed in `SCRIBE_SITE_ADDRESSES`, install `root.crt` as a trusted root CA, restart the browser, and grant microphone permission. Verify `curl --cacert root.crt https://<server-host>/scribe/api/healthz`; do not use plain HTTP.
- **Backend returns 400 `invalid_host`:** The browser/API Host header is not in `SCRIBE_ALLOWED_HOSTS`. Access using a configured site address, or add the hostname to `/etc/scribe/.env` (and `deploy/.env` + redeploy for Caddy) and restart the service.
- **Backend returns 403 `csrf_required` or 415 `unsupported_media_type`:** Non-GET API requests must send `X-Scribe: 1`; body-writing requests must use `Content-Type: application/json`. The bundled UI does this automatically; direct API clients must follow it.
- **Connection refused/reset from LAN or request aborted by Caddy:** Confirm the client is inside `<trusted-cidr>` and in `SCRIBE_TRUSTED_SUBNETS`, the existing HTTPS port is open in any host firewall only for the intended LAN/VPN networks, and Caddy is active/reloaded. Loopback is always allowed for local health checks.
- **WebSocket closes with 4403/4404/1011:** `4403` is an Origin/Host mismatch (use the same configured host); `4404` means the document ID does not exist; `1011` indicates a backend/database check failure.
- **Service fails with `advisory_lock_unavailable`:** Another backend process still holds the PostgreSQL advisory lock. Stop duplicate/old processes and start only one `scribe.service` instance.
- **LLM key not working:** Check `/api/settings` key status. `llm_key_missing` means no key configured; `llm_key_unreadable` means `SCRIBE_SECRET_KEY` changed or the encrypted row cannot be decrypted (reinstall via stdin); origin mismatch after changing `SCRIBE_LLM_BASE_URL` also requires reinstalling the key. Never print or log the key.
- **LLM request fails with `llm_bad_request` / `http_400`:** With GigaChat or gpt2giga endpoints this may mean the provider rejected `response_format`. Scribe falls back in the order `json_object → json_schema → none`, caching the discovered mode per process by normalized base URL + model. Other HTTP 400 errors (for example an invalid model name, `max_tokens`, or other parameters) are not response-format fallback failures and should be fixed in the settings. For GigaChat, set maximum output tokens to `8192` or lower; this limits the response length, not the model context window (approximately 128K tokens).
- **Caddy config validation fails during deploy:** The script restores the previous Caddy config and does not reload. Inspect the validation error, run `sudo -n caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile`, and fix before redeploying.
- **PostgreSQL integration tests skipped or refused:** By default `pytest -q` and `pytest -m pg -q` skip the PostgreSQL module when `SCRIBE_TEST_PG_URL` is unset. When set, the module accepts only a `postgresql+asyncpg` URL whose database name is exactly `scribe_test` and refuses other names (including `scribe`) before running any destructive migration or downgrade. Connection errors are surfaced, and only the scratch database is touched.
