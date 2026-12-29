# Scribe Operations Runbook

This runbook covers repeatable deployment of Scribe on a LAN server behind an existing Caddy internal-HTTPS site at `https://<server-host>/scribe`, PostgreSQL on localhost, and a dedicated `scribe` systemd service. All examples use placeholders (`<server-alias>`, `<server-host>`, `<stt-host>`, `<pw>`, `<trusted-cidr>`). Never commit real hostnames, SSH aliases, IP addresses, subnets, usernames, passwords, keys, or tokens.

> **Authentication model:** Scribe has login, per-user document/folder ownership, and document sharing (`view`/`edit` recipients), but no admin web UI. Global runtime/provider/semantic settings are visible and mutable only to the configured admin (`SCRIBE_ADMIN_USERNAME`). The service is still designed for loopback/single-instance/trusted-LAN deployment: do not expose it to untrusted networks or the internet without a separate hardening review. See "Authentication, users, and ownership" and "Document sharing" below.

## Deployment layout and model

- Backend runs as system user `scribe` from `/srv/scribe/app/server` (configurable via `SCRIBE_DEST`), bound to `127.0.0.1:8765`.
- Caddy serves `https://<server-host>/scribe` inside an existing `tls internal` HTTPS site. A `handle_path /scribe/*` route strips the `/scribe` prefix and proxies to `127.0.0.1:8765`. If another application on the same site installs a root-scoped service worker, that worker must keep `/scribe` in its `navigateFallbackDenylist`; otherwise it can intercept Scribe navigations and serve the other application shell from cache.
- Caddy aborts `/scribe` requests from outside loopback plus `SCRIBE_TRUSTED_SUBNETS` (`<trusted-cidr>`), enforces security headers/CSP/body cap, and serves the internal-CA root certificate at `/scribe/root.crt` after deployment when the standard Caddy local CA file is present.
- Caddy sends a random shared `X-Scribe-Proxy-Token` header to the backend. The backend trusts `X-Forwarded-For`/`X-Forwarded-Proto` only when the direct peer is a configured trusted proxy IP (`SCRIBE_TRUSTED_PROXY_IPS`, default loopback) **and** the request presents the exact token; an empty configured token fails closed. The token is generated exactly once in `/etc/scribe/.env` by provisioning/deployment, is never printed or rotated silently, and is substituted into the rendered route server-side only. The secret-bearing route file `/etc/caddy/scribe-route.caddy` is installed `root:<caddy-service-group>` mode `0640` (not world-readable). The tracked template keeps only the `__SCRIBE_PROXY_TOKEN__` placeholder; never commit a real token.
- `/etc/scribe/.env` holds runtime configuration and secrets with mode `0600`, owned by `scribe:scribe`, inside `/etc/scribe` mode `0700`.
- PostgreSQL role `scribe` owns databases `scribe` (production data) and `scribe_test` (scratch/integration tests only). The production backend uses `scribe`.
- systemd unit `/etc/systemd/system/scribe.service` runs the backend with `EnvironmentFile=/etc/scribe/.env`. Scribe is designed for **exactly one backend instance**: the WebSocket hub, the per-document recording-session registry, and the edit-lease registry are process-local in-memory state and are not distributed. Horizontal scaling/multi-instance deployment is unsupported. PostgreSQL's session advisory lock prevents a second backend writer from running (and startup fails with `advisory_lock_unavailable`), but it does not make realtime state shared.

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

   Provisioning then ensures a random hex `SCRIBE_PROXY_TOKEN` exists: it is generated exactly once when missing or empty (both for newly created and for pre-existing legacy env files) and is never printed.

   If `/etc/scribe/.env` already exists, it is preserved byte-for-byte except that provisioning/deployment may add a missing proxy token once; no password or secret is rotated or printed. The file is then enforced to mode `0600`, owner `scribe:scribe`.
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
7. Migrates/generates a missing `SCRIBE_PROXY_TOKEN` in `/etc/scribe/.env` exactly once (same behavior as provisioning; existing tokens are reused, never rotated), validates its format without printing it, and substitutes it server-side into the staged route as the `X-Scribe-Proxy-Token` upstream header. Then backs up `/etc/caddy/Caddyfile`, optionally makes a configured shared snippet CSP conditional so it does not cover HTTPS `/scribe`, inserts exactly one `import /etc/caddy/scribe-route.caddy` into the covering HTTPS site block (near the beginning by default, or before `SCRIBE_CADDY_IMPORT_ANCHOR` when configured), installs the rendered route fragment as `root:<caddy-service-group>` mode `0640` (not world-readable, because it carries the token), optionally removes `SCRIBE_CADDY_LEGACY_SNIPPET` when configured, validates the full Caddy config, and reloads Caddy. Validation output is printed only after exact-token redaction. On validation failure it restores all mutated Caddy files and does not reload a broken config. If another application sharing the same site is redeployed from its own template, ensure that template preserves any needed conditional-CSP shape.
8. Enables/restarts `scribe.service`, verifies it is active, and polls `http://127.0.0.1:8765/api/healthz` until `{"status":"ok"}` (up to 30 seconds).
9. If `SCRIBE_LLM_KEY_FILE` is set, pipes the key file over SSH stdin into `scribe set-llm-key`; otherwise prints how to install the key later.

### Mandatory authentication bootstrap after first deploy

The deployment is not operationally usable until authentication bootstrap is completed: deploy and provision never create users or passwords, and no user is provisioned automatically. Until an admin user exists, login is impossible and settings/semantic endpoints fail closed.

1. Choose a canonical lowercase admin username (for example `admin`).
2. As root on the server, edit `/etc/scribe/.env` preserving `scribe:scribe` ownership and mode `0600`, and set `SCRIBE_ADMIN_USERNAME=<canonical-admin-username>`.
3. Create the same user as the `scribe` user with the service environment loaded. Replace `/srv/scribe/app` with your `SCRIBE_DEST` when it differs:

   ```bash
   sudo -n -u scribe bash -c 'set -a; . /etc/scribe/.env; set +a; cd /srv/scribe/app/server; exec .venv/bin/scribe user add <canonical-admin-username>'
   ```

   The interactive password prompt needs a TTY (over one-shot SSH use `ssh -t`); `--password-stdin` is the secure stdin alternative.
4. Restart the service after the env change: `sudo -n systemctl restart scribe.service`.
5. Verify the bootstrap with the live verification checklist in "Bootstrap runbook: first admin and ownership adoption" below.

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
# => {"status":"ok"}
curl --cacert root.crt https://<server-host>/scribe/root.crt -o /dev/null
```

HTTPS on the existing site with a trusted certificate is required for reliable microphone access. The managed Scribe route is installed only in the covering HTTPS site; use `https://<server-host>/scribe`.

## Authentication, users, and ownership

Scribe authenticates users with opaque server-side sessions and enforces per-user ownership of documents and folders. Document sharing (`view`/`edit` recipients) is implemented — see "Document sharing" below. There is no admin web UI. Global runtime/provider/semantic settings remain shared but are visible and mutable only to the single configured admin user.

### User management (`scribe user`)

Users are managed only through the `scribe user ...` CLI on the server (as the `scribe` user with the service environment loaded). There is no user-management web UI.

- Passwords are never accepted as command-line arguments; `scribe` rejects any `--password*` argument other than `--password-stdin` with `password_must_not_be_an_argument`.
- The interactive prompt is the default password input (typed twice for confirmation).
- `--password-stdin` reads at most 1027 raw bytes and rejects input of 1027 bytes or more, so at most 1026 raw bytes are accepted before exactly one trailing line ending (CRLF first, then a single LF or CR) is stripped; the remainder must decode as UTF-8 and satisfy the password policy (12–256 Unicode characters, at most 1024 UTF-8 bytes, no control characters, at least 2 of 4 character classes).
- `scribe user delete` refuses while the user owns documents/folders (`user_owns_data`) unless `--purge` is given with explicit confirmation (`--yes` or a typed username). A bare auto-created empty «Общие» shared root is not treated as user data; inner shared folders, documents, or share placements inside it count as user data and block non-purge delete. Purge deletes owned documents/folders (shared roots are deleted with `force`) and is intentionally rerunnable rather than atomic: an interrupted purge can be repeated safely.
- `scribe user edit` renames a user or resets its password; a password reset revokes all of that user's sessions.
- `scribe user adopt-unowned <username>` assigns all currently NULL-owned documents/folders to an existing user (idempotent recovery path).

### Configured admin (`SCRIBE_ADMIN_USERNAME`)

`SCRIBE_ADMIN_USERNAME` in `/etc/scribe/.env` names the single configured admin. Semantics matrix:

| Value | Behavior |
| --- | --- |
| unset/empty | No admin: settings and semantic endpoints fail closed (403 `admin_required`) for everyone. |
| invalid format | Startup warning `invalid_admin_username`; treated as unset (fail closed). |
| valid but nonexistent user | Same as unset until the user exists; settings/semantic endpoints fail closed. |
| renamed/deleted admin | Admin access is lost/fails closed until the env value or the user is corrected. |

Env changes require a service restart. There is no admin bypass for document/folder ownership: admin confers no ownership/sharing bypass; like any user, the admin can see only documents they own plus documents shared with them through an accepted share.

### Sessions and cookies

- Login (`POST /api/auth/login`) verifies the password and creates an opaque server-side DB session; only its SHA-256 digest is stored.
- The session is carried in the `scribe_session` cookie: `HttpOnly`, `SameSite=Lax`, `Path=/`, with a 7-day absolute expiry plus a 12-hour idle timeout, both enforced on every use; expired/idle-expired rows are cleaned up hourly. The `Secure` attribute is controlled by `SCRIBE_COOKIE_SECURE=auto|always|never` (`auto` follows the request transport; forwarding headers are trusted only from trusted-proxy peers presenting the proxy token).
- Sessions are revoked on logout, on user deletion, and on password change: a web password change revokes every other session while retaining the current one, while a CLI password reset revokes all sessions for that user; expiry is enforced on every use.
- Login/password failure throttling is durable in the database (it survives backend restarts): 5 failures per exact IP+username pair or 20 failures per IP within a 5-minute sliding window block further attempts. A successful login logically clears only the exact pair while IP-wide failure history remains countable until it ages out; rows older than the window are cleaned up hourly.
- New and changed passwords must be at least 12 Unicode characters (at most 256 characters and 1024 UTF-8 bytes, no control characters) and span at least 2 of 4 character classes (lowercase/uppercase/digit/non-alphanumeric). Existing weaker passwords remain valid for login. Passwords are hashed with Argon2id `t=3`, `m=46 MiB`, `p=1`; a successful login transparently rehashes older hash parameters without retroactively applying the new password policy.
- REST mutation protection is layered: non-GET requests require `X-Scribe: 1`, a present `Origin` header must match the request Host (403 `origin_rejected` otherwise), body-writing requests require `Content-Type: application/json`, and cookies are `SameSite=Lax`.

### WebSocket close semantics

Per-document WebSocket connections enforce the same auth/ownership boundary:

| Close code | Meaning |
| --- | --- |
| `4403` | Bad Origin (checked before any auth/resource probing). |
| `4401` | Missing, invalid, expired, or revoked session cookie. |
| `4404` | Document missing, foreign-owned, NULL-owned, or shared with the caller only as pending/declined — all indistinguishable; no admin bypass. |
| `4410` | Document was deleted while connected. |
| `1011` | Auth/database check failure. |

Active sessions are revalidated periodically (default interval 5 seconds, `session_revalidation_interval`), so revocation of an already-connected socket closes `4404` at the next revalidation, not instantaneously. An edit→view downgrade does not close the socket: it flips `can_edit`, finalizes the connection's active recording safely, and subsequent record/audio/control mutations receive an `edit_access_required` error event. Already enqueued or completed async work is not retroactively cancelled.

### Realtime sync, edit leases, and concurrent browser sessions

Scribe supports several independent browser tabs/connections of the same authenticated owner working on the same document concurrently, and accepted share recipients (owner/`edit`/`view`) connect to the same document WebSocket with the same realtime sync. Sharing across different users is implemented — see "Document sharing".

**Current-document realtime sync and resync:**

- After any committed document mutation (metadata `PATCH`, manual edit or `PUT` content, version restore, utterance delete), the server publishes a content-free `document_changed` event `{type, document_id, reason}` with `reason` in `{metadata, manual_edit, restore, utterance_delete, sharing_access}` to all WebSocket connections of that document. Committed sharing permission updates, owner revokes, and recipient leaves also emit this invalidation (`reason: sharing_access`) for open document clients. Granular utterance/version events continue to flow as before.
- Delivery is best-effort in-memory fanout with bounded per-subscriber queues; events can be dropped under pressure. There is no durable WebSocket delivery or replay. Recovery is WebSocket reconnect plus a full document resync. Clients also trigger an authoritative resync on every `document_changed` (coalesced, generation-invalidated, with bounded immediate retries then backoff).
- Document-list and folder-tree updates remain refresh-based; there is no realtime list sync.
- Recording state does not survive a backend restart: active recordings are interrupted and clients must start recording again.
- Locally preserved dirty block/raw drafts survive authoritative resyncs only while the edited block still exists in the resynced document. If a remote update deletes or restructures the exact block being edited, the block editor closes and the unsaved local draft is discarded without warning. This is a consciously accepted limitation: a save of that draft would be semantically unappliable anyway because its base block no longer exists, and no merge or recovery UI is currently provided.

**Manual conflict markers:**

- When a manual edit (`manual-op` or `PUT` content) loses the head compare-and-swap race, the API still returns 409 `head_moved`. Recording the audit marker is an independent post-rollback best-effort transaction: normally exactly one terminal failed manual utterance is recorded per failed stale save, but the marker can be lost if that transaction fails or the process crashes before it commits. The 409 remains authoritative and no partial document content is written.
- The exact terminal marker predicate is `kind='manual'`, `status='failed'`, `error_code='conflict'`, `error_detail='manual_edit_not_applied'`, `version_id` NULL, with fixed Russian text «Ручное редактирование не применено: конфликт версий». It is an audit row only: there is no merge/conflict-resolution UI, no retry, and no automatic reapplication. Retry rejection applies only to that exact predicate. When the marker is the newest history step, the owner or an accepted `edit` recipient can explicitly delete it like any other last step (viewers cannot); it is terminal only in that it cannot be retried or merged.
- The UI shows the «⚠ конфликт» badge for any `error_code='conflict'` row, including retryable worker/`manual_trigger` conflict rows. The fixed note «Ручная правка не применена: документ уже изменился.» and the hidden retry button apply only to exact terminal markers; retryable conflict rows keep the retry button. Explicitly overwriting using the current head creates a separate successful manual row.

**Tokenized edit leases:**

- Each browser/editing context acquires an independent opaque lease token via `POST /api/documents/{id}/edit-lease` with no token. The token is server-generated (`secrets.token_urlsafe(32)`), matched exactly and case-sensitively, and bounded to 128 characters.
- Heartbeats `POST` the same token in the `X-Scribe-Edit-Lease-Token` header; release is `DELETE` with that header. As long as **any** unexpired lease token exists for a document, worker commits/processing (editor propagation, manual triggers, proofreading) are blocked; one tab cannot heartbeat or release another tab's hold.
- Lease TTL is 30 seconds; the client heartbeats every 10 seconds. Maximum 32 active leases per document (the 33rd returns 409 `too_many_edit_leases`). Unknown, expired, or malformed tokens on heartbeat/release return 409 `edit_lease_not_active`; tokenless `DELETE` returns 409.
- Leases are volatile process-local memory: a backend restart drops them. An already-active lease controller reacquires once on its next heartbeat after `edit_lease_not_active`; an initial acquisition failure (including `too_many_edit_leases`) never starts the heartbeat timer, so the user must edit again or reload once leases are released or expire. Deleting a document clears all its tokens. Token values are never logged.

**Simultaneous recording sessions:**

- Multiple independent authenticated browser connections belonging to the owner and/or accepted `edit` recipients may record microphone audio or upload audio into the same document simultaneously; `view` recipients cannot. All resulting utterances enter the same shared durable per-document processing queue as before.
- One WebSocket connection controls at most one active recording session; same-connection simultaneous microphone and file input is unsupported.
- Caps with distinct error codes: 8 active recording sessions per document (`recording_session_limit_reached`), 8 per user (`recording_user_session_limit_reached`), and 12 globally (`recording_global_session_limit_reached`).
- The server assigns monotonically increasing integer session ids. Session ids are correlation ids only and never authorization. Pause/resume/stop control frames may carry `session_id`; without it they target the connection's own active session.
- Protocol semantics: connection-scoped `state` events (sent to the controlling connection) carry `session_id`; broadcast `document_state` carries additive `active_sessions`/`paused_sessions` counts; legacy boolean `recording` means at least one active session document-wide, and legacy `paused` is true only when **all** active sessions are paused. `ready` carries the same counts; `upload_complete` and `vad` carry `session_id`.
- Foreign document state never authorizes local audio capture. A disconnect finalizes only that connection's own session. Strict global causal ordering across concurrent independent sessions is not guaranteed; document-wide ordered finalization may serialize cross-session completion (accepted v1 tradeoff).

### Bootstrap runbook: first admin and ownership adoption

Covers both fresh installs and upgrades. Every first auth bootstrap requires a created admin user; ownership adoption is conditional on pre-existing NULL-owned documents/folders (upgrades from pre-auth deployments):

1. Take a `pg_dump` backup (see "Backup, data-preserving recovery, and rollback").
2. Deploy the code and run `alembic upgrade head` — schema-only, no data decisions.
3. Set `SCRIBE_ADMIN_USERNAME=admin` in `/etc/scribe/.env` (mode `0600`, owner `scribe:scribe`).
4. Create the admin user with secure interactive or `--password-stdin` input: fresh install without legacy rows — `scribe user add admin`; upgrade with pre-existing NULL-owned documents/folders — `scribe user add admin --adopt-unowned`, which atomically adopts legacy NULL-owned rows and marks their semantic state dirty.
5. Restart `scribe.service`.
6. Live verification checklist:
   - anonymous `GET /scribe/api/documents` -> 401 `authentication_required`;
   - login sets `scribe_session` with `HttpOnly`, `SameSite=Lax`, `Path=/` (and `Secure` per `SCRIBE_COOKIE_SECURE`);
   - non-admin settings access -> 403 `admin_required`;
   - WebSocket on an owned document accepts while foreign/missing-cookie cases close as documented (4404/4401);
   - pre-existing documents are visible only to `admin`;
   - semantic owner payload is present after reconciliation without printing chunk text.
7. If the user already exists or adoption was forgotten, `scribe user adopt-unowned admin` is the idempotent recovery.

## Provider cost and admission limits

All quotas and concurrency caps below are **process-local in-memory state and reset on backend restart**; they are neither durable nor distributed, so the single-instance topology remains mandatory.

- **LLM quota:** 240 work units per user per rolling hour. Rejected admissions fail with `quota_exceeded` (HTTP 429 for explicit REST actions; utterances that cannot be admitted are marked `failed` with that code).
- **LLM concurrency:** at most 2 simultaneous LLM operations globally (process-wide semaphore), and at most 4 active per-document workers globally.
- **STT quota:** 12 audio-hours per user per rolling 24 hours, counting **all received PCM bytes including silence**; admission is all-or-nothing per audio frame and rejected frames consume no quota.
- **Recording session caps:** 8 active sessions per document, 8 per user, 12 globally, each with a distinct error code (see "Simultaneous recording sessions").
- **Charging:** explicit actions (proofread/reprocess/retry buttons and API calls) charge the acting user, automatic pause-triggered proofread charges the document owner, and speech utterances charge the recording user.

## Provider egress validation and CSP

- Every provider URL (STT/LLM/embedding/Qdrant) is resolved and validated before outbound use: only `http`/`https` without credentials/query/fragment is accepted, redirects are never followed, and destinations resolving to non-global (private/link-local/reserved) addresses are denied unless covered by explicit operator-approved CIDR exceptions.
- The approved private egress exceptions default to loopback plus `192.168.1.0/24` (`SCRIBE_EGRESS_ALLOWED_PRIVATE_CIDRS=127.0.0.0/8,::1/128,192.168.1.0/24`). All other private/link-local/reserved/non-global destinations are denied. Operators may change the comma-separated CIDR list in `/etc/scribe/.env` and restart the service; narrowing it can break local STT/Qdrant/embedding providers that live on those networks.
- DNS rebinding between validation and connect remains a documented residual risk because true DNS pinning is not implemented.
- The Content-Security-Policy permits images only from `'self'`, `data:`, and `blob:` (`img-src 'self' data: blob:`). Externally embedded images in existing Markdown intentionally stop rendering; there is no image proxy.

## Document sharing

Document sharing lets an owner grant other authenticated users access to one document with `view` or `edit` permission. Sharing is per-document; there are no public links, no ownership transfer, and no recipient re-sharing (not implemented). The topology remains single-instance: sharing state lives in the configured SQL database (PostgreSQL in production; SQLite remains supported for local development and tests), and the sharing center has no realtime push.

### Permission matrix

| Operation | owner | accepted `edit` | accepted `view` |
| --- | --- | --- | --- |
| Read document/versions/export | yes | yes | yes |
| Copy document | yes (keeps source folder) | yes (private copy) | yes (private copy) |
| Manual edit / `PUT` content / restore | yes | yes | no (403 `edit_access_required`) |
| Record/upload audio (WebSocket) | yes | yes | no (`edit_access_required` error event) |
| Proofread / reprocess / text utterance / retry / delete utterance | yes | yes | no |
| Edit lease acquire/heartbeat/release | yes | yes | no |
| Rename title (`PATCH` `title`) | yes | yes (updates the owner document title) | no |
| Move share placement (`PATCH` `folder_id` only) | yes (own folder tree) | yes (inside «Общие» subtree) | yes (inside «Общие» subtree) |
| Share management (list/invite/update/revoke) | yes | no | no |
| Delete document | yes | no | no |

Pending/declined/revoked recipients have no document access: REST returns neutral 404 `document_not_found` and WebSocket closes `4404`, identical to missing/foreign-owned documents. `edit` includes `view`. Mixed title+folder patches are rejected with 422 `mixed_shared_patch_unsupported`.

### REST surface and error codes

- Owner routes: `GET`/`POST /api/documents/{doc_id}/shares`, `PATCH`/`DELETE /api/documents/{doc_id}/shares/{share_id}` (revoke).
- Recipient routes: `GET /api/sharing/overview`, `POST /api/shares/{share_id}/accept`, `POST /api/shares/{share_id}/decline`, `POST /api/shares/{share_id}/block`, `DELETE /api/shares/{share_id}` (leave), `DELETE /api/sharing/blocks/{block_id}` (unblock).
- Error codes: 422 `share_recipient_unavailable` (unknown **or** blocked recipient — deliberately indistinguishable to prevent enumeration), 422 `invalid_permission`/`invalid_username`/`self_share`, 409 `permission_conflict`/`share_not_pending`/`must_leave_first`/`share_not_accepted`, 404 `share_not_found`/`document_not_found`/`block_not_found`, 422 `mixed_shared_patch_unsupported`/`empty_patch`/`invalid_folder`.

### Invitation lifecycle

- The owner invites by **exact canonical username** (the same canonicalization as login); self-share is rejected. Unknown and blocked usernames both return 422 `share_recipient_unavailable`.
- Statuses: `pending` → `accepted`/`declined`. A duplicate invite with the same permission is idempotent; a different permission conflicts with 409 `permission_conflict`; a declined recipient may be re-invited (back to `pending`) unless blocked.
- The recipient accepts (one atomic commit: accepted status, the recipient's shared root, and the initial placement inside it) or declines; repeated accepts/declines are idempotent.
- The owner can update the permission (`view`↔`edit`) on pending/accepted shares; declined shares cannot be updated (409 `share_not_pending`). The owner revokes by deleting the share row.
- The recipient can leave an accepted share (deletes the row; 409 `share_not_accepted` otherwise).
- The recipient can block the sender of a pending invitation (decline + block row in one atomic commit). Blocking an accepted share requires leaving first (409 `must_leave_first`).
- Blocked senders are visible in the overview (`blocked_senders`) and can be unblocked; unblocking does not resurrect old invitations.

### «Общие» invariants

- «Общие» is a real recipient-owned root folder identified by `kind='shared'`, never by the localized name. It is auto-created/backfilled exactly once per user (partial unique index `uq_folders_shared_root_per_user`).
- It cannot be renamed/moved/deleted through the folder API (409 `system_folder_protected`); the CLI purge path deletes it with `force`.
- Strict sealed-subtree rules: private documents/folders cannot enter the shared subtree, and inner shared folders cannot leave it (folder moves crossing the boundary are rejected with 422 `shared_folder_boundary`); inner folders and moves inside the subtree are allowed. Recipient share-placement moves are governed separately: moving a placement to the private root/null or outside the recipient's shared subtree is rejected with 422 `invalid_folder`.
- Share-placement moves (`PATCH /api/documents/{doc_id}` with `folder_id` only) target the recipient's shared root or a folder inside its subtree; anything else is 422 `invalid_folder`.

### Copy semantics

Viewer and editor recipients may copy a shared document (`POST /api/documents/{doc_id}/copy`). Recipient copies are recipient-owned, unshared, placed at the recipient private root (`folder_id=None`), and independent of the owner's folder and of later owner changes. Owner copies keep the source folder.

### Sharing center refresh behavior

The sharing center has no realtime push. `GET /api/sharing/overview` is refreshed when the dialog opens and after each mutation. Document realtime sync itself still works over existing document WebSocket connections for the owner and accepted recipients.

### WebSocket access and revocation timing

- Initial access resolution closes `4404` identically for missing/foreign-owned/NULL-owned/pending/declined documents; no admin bypass.
- Session/access revalidation runs periodically (default interval 5 seconds). Revoked access closes `4404` at the next revalidation, not instantaneously.
- An edit→view downgrade does not close the socket: `can_edit` flips to false, the connection's active recording is finalized safely, and subsequent record/audio/control mutations receive an `edit_access_required` error event.
- Already enqueued or completed async work (utterances, proofread, reprocess) is not retroactively cancelled.

### Semantic/Qdrant privacy consequence

The approved model is owner-generated/owner-keyed semantic collection use: indexing and retrieval are keyed to the document owner (`owner_id` payload filter). When an editor collaborates, editor-generated content is indexed/retrieved under the **owner's** semantic collection and identity boundary — recipients do not get recipient-owned semantic isolation. Do not log or retrieve chunk text. The repository README/docs are not ingested into Qdrant/RAG under standing policy.

### Optional PostgreSQL scratch verification (migration 0010)

Stage 058 could not run the PostgreSQL scratch verification locally: `SCRIBE_TEST_PG_URL` was unset and no local PostgreSQL listener was available. Migration verification was executed on scratch SQLite (upgrade/backfill/downgrade/upgrade, row counts, constraints). To run the optional PostgreSQL verification in a suitable scratch environment:

1. Provision a scratch PostgreSQL database named exactly `scribe_test` (the `pg` test module refuses any other database name, including `scribe`).
2. Run the optional integration/constraint tests (never print credentials):

   ```bash
   cd server
   SCRIBE_TEST_PG_URL='postgresql+asyncpg://scribe:<pw>@127.0.0.1:5432/scribe_test' uv run pytest -m pg -q
   ```

3. For manual migration verification against the scratch DB: `alembic upgrade head`, inspect `folders.kind`, the `uq_folders_shared_root_per_user` partial unique index, `document_shares`, and `document_share_blocks`, then `alembic downgrade 0009` and `alembic upgrade head` again.

### Local browser E2E verification

```bash
cd web
node tests/e2e-sharing-local.cjs
```

This test is not part of `pnpm test`. Prerequisites: local Google Chrome (via playwright-core), fake loopback STT/LLM providers (no external services or credentials), and a scratch SQLite database created by the harness (`alembic upgrade head`) on ephemeral localhost ports. Stage 066 evidence: the command exited `0` with `SUMMARY: 15/15 passed (0 failed)`; regression evidence at that point was backend `1595 passed, 6 skipped`, web `431/431`, and ruff/mypy/lint/build clean. Scope limits: single browser (Chrome), local fake providers, scratch SQLite — no cross-browser, deployed/live-provider, or PostgreSQL E2E coverage.

## `/etc/scribe/.env` permissions and key settings

`/etc/scribe` is mode `0700`; `/etc/scribe/.env` is mode `0600`, owned by `scribe:scribe`. Only root and the `scribe` service user can read it. Never copy real values into tracked files or logs.

Important keys:

- `SCRIBE_DATABASE_URL` — `postgresql+asyncpg://scribe:<pw>@127.0.0.1:5432/scribe`. Generated on the server; keep in sync with the PostgreSQL role password. Do not change only the URL without updating the role, or vice versa.
- `SCRIBE_SECRET_KEY` — Fernet key generated on the server. Required to encrypt/decrypt the LLM key stored in `app_settings`. If lost or changed, the stored LLM key becomes unreadable (`llm_key_unreadable`) and must be installed again; back it up with the env file and protect it.
- `SCRIBE_HOST=127.0.0.1`, `SCRIBE_PORT=8765` — keep the backend loopback-only; public access is only through Caddy at `/scribe` on the existing HTTPS site.
- `SCRIBE_PROXY_TOKEN` — shared secret for authenticated proxy forwarding, generated in this file exactly once by provisioning/deployment. Caddy sends it as `X-Scribe-Proxy-Token`; the backend honors forwarding headers only when it matches exactly. Never copy it into `deploy/.env`, tracked files, logs, or shell arguments.
- `SCRIBE_TRUSTED_PROXY_IPS` — optional comma-separated exact IP literals of trusted proxies (default `127.0.0.1,::1`); forwarding headers are ignored from any other peer even with a correct token. Change only for an advanced topology and restart the service.
- `SCRIBE_EGRESS_ALLOWED_PRIVATE_CIDRS` — comma-separated private-CIDR egress exceptions for provider URLs; default `127.0.0.0/8,::1/128,192.168.1.0/24`. See "Provider egress validation and CSP". Edit and restart the service; narrowing it can break local STT/Qdrant/embedding providers.
- `SCRIBE_ALLOWED_HOSTS` — comma-separated exact hostnames/IPs accepted by the backend `Host` middleware; provision derives it from `SCRIBE_SITE_ADDRESSES` plus loopback on first env creation. Provision preserves an existing env byte-for-byte (except the exactly-once proxy-token migration), so if site addresses change later, update `SCRIBE_ALLOWED_HOSTS` in `/etc/scribe/.env` (as root, preserving mode `0600`) and restart `scribe.service`; also update `deploy/.env` and redeploy for Caddy.
- `SCRIBE_ADMIN_USERNAME` — the single configured admin username (canonical lowercase form). Empty means no admin: settings/semantic endpoints fail closed for everyone. The user must exist in the database (created with `scribe user add`); an invalid value warns at startup and is treated as unset. Env changes require a restart. See "Authentication, users, and ownership".
- `SCRIBE_COOKIE_SECURE` — session cookie `Secure` attribute: `auto` (follow request transport), `always`, or `never`. Invalid values fail startup validation.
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

## Manual edit semantic propagation

Manual block operations and full-Markdown saves are committed immediately as `kind='manual'` utterances/versions; the user edit never waits for the LLM. When the edit changes the exported Markdown, the same transaction creates a pending `kind='manual_trigger'` utterance with text «Учёт ручной правки», linked to its source manual row by `utterances.source_utterance_id`. The normal per-document FIFO worker processes that trigger after the direct edit.

When claimed, the worker reconstructs the source edit as parent-version `before` blocks plus direct-version `after` blocks, derives the same diff hunks used for manual-edit replay, and calls the fixed-prompt `ManualEditPropagator` against the then-current head. The custom LLM `system_prompt` setting does not apply. The prompt treats the user's `after` formulations as authoritative, applies the edit if it is somehow absent, avoids duplicating it when already present, and propagates only direct contextual consequences: unified names/terms/references, logical and cause-effect chains, numbering, conclusions, headings, and structure invalidated by the edit. It returns `noop` when the edit and its necessary consequences are already reflected.

- A successful propagation commits a separate version and edit rows attributed to the trigger utterance; its understanding is prefixed with «Ручная правка учтена в контексте документа». A `noop` trigger creates no version.
- If the propagation LLM call errors, returns unusable operations, or those operations do not apply, only the trigger row fails (`llm_*`, `doc_too_large`, `manual_trigger_failed`, `conflict`, or `editor_error`); the already committed user edit remains in the document. Failed trigger rows can be retried with the normal utterance retry endpoint/UI.
- Trigger processing uses the same head-CAS retry loop as replayed manual edits, so a concurrent edit does not get overwritten silently; after repeated head movement the trigger fails with `conflict` rather than discarding the newer edit.

When a direct manual edit (`manual-op` or `PUT` content) loses the head compare-and-swap race, the API returns 409 `head_moved`. The audit marker is recorded in an independent post-rollback best-effort transaction: normally exactly one terminal failed manual utterance is created per failed stale save, but the marker can be lost if that transaction fails or the process crashes before it commits. The 409 remains authoritative and no partial document content is written. The exact terminal marker predicate is `kind='manual'`, `status='failed'`, `error_code='conflict'`, `error_detail='manual_edit_not_applied'`, `version_id` NULL, with text «Ручное редактирование не применено: конфликт версий». This marker is an audit row only: there is no merge UI, no retry, and no automatic reapplication; retry rejection applies only to that exact predicate, while failed `manual_trigger` conflict rows remain retryable as described above. When the marker is the newest history step, the owner or an accepted `edit` recipient can explicitly delete it like any other last step (viewers cannot); it is terminal only in that it cannot be retried or merged. The UI shows the «⚠ конфликт» badge for any `error_code='conflict'` row, but the fixed note «Ручная правка не применена: документ уже изменился.» and hidden retry button apply only to exact terminal markers; retryable conflict rows keep the retry button. Explicit overwrite against the current head creates a separate successful row.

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

## Reprocess (Повторная обработка)

Reprocessing rebuilds the document from its journal under the **current** effective LLM settings (each re-queued replica is processed with whatever settings are effective when it is claimed). It is triggered by the «Повторная обработка» button in the record-controls row (after a confirmation dialog) or `POST /api/documents/{id}/reprocess` with the normal `X-Scribe: 1` header. The request creates a `kind='reprocess'` utterance with text «Повторная обработка» on the same per-document FIFO worker queue as speech and proofreading. Enqueue rejects with 404 `document_not_found` for a missing document, 409 `document_busy` when ANY utterance of the document is `collecting`/`pending`/`processing` (this also blocks during recording and while a proofread is queued), and 422 `nothing_to_reprocess` when no replayable rows exist. There is no LLM-key check at enqueue time.

When the worker claims the reprocess row it performs a reset + re-queue in **one transaction**:

1. Every replayable row R (seq < the reprocess row's seq) is detached and re-queued: `UPDATE versions SET origin_utterance_id = utterance_id, utterance_id = NULL WHERE utterance_id IN R` (the old versions stay in history, now linked to their producing row via `versions.origin_utterance_id`), then `UPDATE utterances SET status='pending'` with `error_code`/`error_detail`/`understanding`/`reasoning`/`llm_attempts`/`version_id`/`ended_at` cleared. Replayable rows are `speech` rows with non-empty text and status `applied`/`noop`/`failed`, `manual`/`restore` rows with status `applied`, and `manual_trigger` rows with status `applied`/`noop`/`failed`. Everything else stays untouched: `import`, `proofread`, earlier `reprocess` rows, and `speech` rows with empty text.
2. The worker commits one new head version restoring the `seq=0` version content — empty for created documents, the imported content for imported documents — attributed to the reprocess row, which is marked `applied` with understanding «Документ возвращён к исходному состоянию. В очередь поставлено: реплик N, ручных правок M, восстановлений K.» (zero parts omitted except реплик). On `HeadMovedError` the head is reloaded and the commit retried up to 5 times, then the row fails with `conflict`.
3. The version event, the reprocess-row event, and one utterance event per re-queued row are published; the normal worker loop then claims the re-queued rows in seq order — crash safety comes for free since the queue lives in the DB and `startup()` recovery resumes pending rows.

The re-queued rows then process exactly like normal work, updating the document live one version at a time:

- `speech` rows go through the unchanged editor path under the current settings; each replica commits (or re-bases onto) the live head, so user edits made mid-pass are preserved by the normal `HeadMoved` rebase and per-row failures get the normal `failed` status and Retry button without aborting later rows.
- `manual` rows (pending only via reprocess) re-apply adaptively, never silently dropped: the original edit is recovered as `parent → version` via `origin_utterance_id`; if the live head still matches the parent, the stored after-content is applied («Правка перенесена без изменений»); else each diff hunk is mapped deterministically onto unique anchors («Правка перенесена по совпадению текста»); else a fixed-prompt LLM transfer call (`ManualEditTransfer`, not the user-editable prompt) re-applies the edit («Правка перенесена через LLM: …», or `noop` «Правка уже учтена»). Identical before/after is `noop`; missing original data is `noop` «Нет данных исходной правки»; LLM errors fail the row with the LLM code, and empty/unappliable operations fail it with `manual_transfer_failed`. Commits retry the adaptation up to 3 rounds on `HeadMovedError`, then `conflict`.
- `manual_trigger` rows run immediately after their source manual edit in seq order. The source edit is recovered through `source_utterance_id` and the source row's current/original version chain, then the fixed-prompt propagation call is re-run against the live rebuilt head. The same outcome handling as initial propagation applies: direct manual edits remain even when a trigger fails, `noop` creates no version, and failed triggers can be retried.
- `restore` rows locate the newest earlier version whose exported content matches the restore target: `seq=0` restores the initial content («Восстановлено исходное состояние»), otherwise the match's producing row (`utterance_id` or `origin_utterance_id`) must currently be `applied` and the restore commits that row's *current* (replayed) version («Восстановлено состояние после реплики #N»). An unmatched restore falls back to the manual adaptation path.
- Failed re-queued rows are retried via `POST /api/documents/{id}/utterances/{utterance_id}/retry` like any failed row; the origin lookup still resolves after retry.
- Each utterance shows only the edits of its CURRENT version (`Edit.utterance_id == utterance.id AND Edit.version_id == utterance.version_id`); old Edit rows remain in the DB. Detached versions keep `origin_utterance_id` so `manual`/`restore` replays can recover the original edit chain even across multiple reprocess passes.

Cost: roughly one editor LLM call per replayed replica, one propagation call per replayed manual trigger, plus one transfer call per manual edit that cannot be mapped deterministically (each with the editor contract's single corrective retry and client-level transport retries). On large documents this can be a multiple of a normal replica's cost.

### Reprocess: migration 0003 rollout and rollback

Revision `0003` adds the `reprocess` value to the `utterances.kind` check constraint and the nullable `versions.origin_utterance_id` column (indexed FK → `utterances.id`, `ON DELETE SET NULL`, not unique) that links a detached version to the utterance that originally produced it.

- **Rollout:** run `alembic upgrade head` before (or together with) deploying the code that enqueues `reprocess` rows; older code simply renders the unknown kind without a label and never creates such rows. The new column is nullable, so no data backfill is needed.
- **Rollback:** stop `scribe.service`, run `alembic downgrade 0002` in the same environment, and only then deploy/start the previous code revision. Downgrade `0003` -> `0002` first drops `versions.origin_utterance_id` (the origin links are lost, which is acceptable because the feature is being removed), then converts every `kind='reprocess'` row to `kind='manual'` and marks pending/processing/collecting reprocess rows as failed with error code/detail `reprocess_unsupported`. It does not delete rows. Do not run old code before downgrading, because the old kind constraint does not allow `reprocess` rows. Never use `alembic downgrade base` on production.

### Manual edit triggers: migration 0004 rollout and rollback

Revision `0004` adds the `manual_trigger` value to the `utterances.kind` check constraint and the nullable indexed `utterances.source_utterance_id` self-FK (`ON DELETE SET NULL`) that links each semantic-propagation trigger to the manual edit that caused it.

- **Rollout:** run `alembic upgrade head` before (or together with) deploying the code that creates `manual_trigger` rows. The new column is nullable, so no data backfill is needed; manual edits made before the migration do not get retroactive triggers.
- **Rollback:** stop `scribe.service`, run `alembic downgrade 0003` in the same environment, and only then deploy/start the previous code revision. Downgrade `0004` -> `0003` drops the source link, converts every `kind='manual_trigger'` row to `kind='manual'`, and marks pending/processing/collecting trigger rows as failed with error code/detail `manual_trigger_unsupported`. It does not delete rows. Do not run old code before downgrading, because the old kind constraint does not allow `manual_trigger` rows. Never use `alembic downgrade base` on production.

## File organization (папки)

Documents can be organized into server-backed nested folders via `/api/folders` (`GET`/`POST` on the collection, `PATCH`/`DELETE` on `/{folder_id}`). Documents carry a nullable `folder_id`; documents without a folder live at the root.

- **Nesting and names:** folders nest arbitrarily with no depth cap; duplicate folder names are allowed. Moving a folder under itself or one of its descendants is rejected with 409 `folder_cycle`.
- **Deletion is empty-only:** deleting a folder that still contains documents or subfolders is rejected with 409 `folder_not_empty`. There is **no recursive delete**; empty out subfolders/move documents out first.
- **Move is idempotent:** moving a document is a single `PATCH` transaction on the document (`folder_id` field); repeating the same move has no additional organizational effect, though it may refresh `updated_at` (a repeated direct `PATCH` writes `updated_at` unconditionally). Recipient share-placement moves are separate: a `folder_id`-only `PATCH` on a shared document updates `document_shares.folder_id` (never `documents.folder_id`) and is bounded by the shared-subtree rules (see "Document sharing"). Copy is intentionally **non-idempotent** and only runs as an explicit action (`POST /api/documents/{id}/copy` or the UI «Копировать» item): it deep-copies the source head content as the copy's initial version and titles the copy «<title> (копия)» truncated to fit the title limit. Owner copies keep the source folder; recipient copies are recipient-owned private-root documents (`folder_id=None`, unshared).
- **UI:** per-item `...` menus (documents: owner — Поделиться/Копировать/Переименовать/Удалить, accepted `edit` recipient — Копировать/Переименовать, `view` recipient — Копировать; folders: Переименовать/Удалить), inline rename, breadcrumb navigation, sorting by name/created/updated with the direction persisted in `localStorage`, and native HTML5 drag&drop of both documents and folders onto folder rows and the root/current breadcrumb drop zone (client-side same-target drops are suppressed as no-ops, and folder drops that would create a cycle are rejected client-side).
- **System shared root:** the «Общие» root (`kind='shared'`) cannot be renamed/moved/deleted (409 `system_folder_protected`), and moves across the shared-subtree boundary are rejected (422 `shared_folder_boundary`). See "Document sharing".
- **Out of scope (not implemented):** folder copy/merge, recursive delete, manual ordering, multi-select, undo/trash.

### File organization: migration 0007 rollout and rollback

Revision `0007` adds the `folders` table and the nullable indexed `documents.folder_id` FK (`ON DELETE SET NULL`). It is additive: no data backfill, and existing documents simply have no folder.

- **Rollout:** deploy upgrades automatically — `deploy.sh` runs `alembic upgrade head` as `scribe` with `/etc/scribe/.env` loaded after syncing code and before restarting the new binary, so the new schema is in place before the new code uses it. For a manual rollout, take a `pg_dump` backup first, run the same `alembic upgrade head` command as in the Migrations section, then start the new code.
- **Rollback:** stop `scribe.service`, run `alembic downgrade 0006` in the same environment, and only then deploy/start the previous code revision. The downgrade drops `documents.folder_id` and the `folders` table: folder organization is lost on downgrade, but documents and their versions are preserved. Never use `alembic downgrade base` on production as a routine rollback.

```bash
ssh <server-alias> "sudo -n -u scribe bash -c 'set -euo pipefail; set -a; . /etc/scribe/.env; set +a; cd /srv/scribe/app/server; exec .venv/bin/alembic downgrade 0006'"
```

### Sharing: migration 0010 rollout and rollback

Revision `0010` adds `folders.kind` (`'user'`/`'shared'`; existing rows backfill to `'user'`), the partial unique index `uq_folders_shared_root_per_user` (at most one shared root per user), the `document_shares` and `document_share_blocks` tables, and backfills one «Общие» shared root per existing user. The backfill never reclassifies or renames same-named user folders.

- **Rollout:** take a `pg_dump` backup first, deploy one backend instance, run `alembic upgrade head` (`deploy.sh` does this automatically before restarting), then verify: exactly one shared root per user (shared-root count equals user count), health `{"status":"ok"}`, login, and the folder tree.
- **Rollback:** stop `scribe.service`, run `alembic downgrade 0009` in the same environment, and only then deploy/start the previous code revision. The downgrade resets document `folder_id` references out of shared subtrees, deletes shared roots and their subtrees, drops the sharing tables and the `kind` column. Documents themselves are never deleted, but sharing placement metadata is lost. This is a data-loss rollback for sharing metadata: restore the backup or accept the loss with explicit operator confirmation. Never use `alembic downgrade base` on production.

```bash
ssh <server-alias> "sudo -n -u scribe bash -c 'set -euo pipefail; set -a; . /etc/scribe/.env; set +a; cd /srv/scribe/app/server; exec .venv/bin/alembic downgrade 0009'"
```

### Auth security metadata: migrations 0011/0012 rollout and rollback

Revision `0011` adds `auth_sessions.last_seen_at` (backfilled from `created_at`) for the 12-hour idle timeout. Revision `0012` adds the `auth_login_failures` table backing durable login throttling. Both are additive for user data. Local tests cover their upgrade/backfill/downgrade behavior on scratch databases; this does not prove migration execution on any production server — runtime behavior described in this runbook assumes the schema is at head, so verify with `alembic current` after a real deploy.

- **Rollout:** take a `pg_dump` backup first, then run `alembic upgrade head` before restarting the new code (the normal `deploy.sh` order).
- **Rollback:** rolling back/dropping these revisions loses security metadata: session idle-activity timestamps (`0011`) and the durable login-throttle failure history (`0012`). Restore the backup or explicitly accept that security metadata loss. Never use `alembic downgrade base` on production.

## Семантический слой (Qdrant)

The semantic layer is optional and **disabled by default**. It is configured primarily through runtime DB-backed settings in the web UI/API (`GET/PUT /api/settings` under `semantic`, stored in the `app_settings` row key `semantic`). Environment values (`SCRIBE_SEMANTIC_*`) are only defaults/fallbacks for the fields listed below; optional `SCRIBE_QDRANT_API_KEY` and `SCRIBE_EMBEDDING_API_KEY` are env-only service keys and are never stored in settings or returned by the API. Current provisioning copies only the existing STT/LLM fallback variables into a newly created `/etc/scribe/.env`; it does not copy semantic variables automatically, so add them manually there if you choose env fallbacks instead of runtime settings.

The web UI includes the Russian section «Семантический поиск (Qdrant)» with the enable toggles, URLs, embedding model/timeout, search collections, index collection/vector names, limits, debounce, and the explicit «Проверить подключение» button. The button calls the saved-settings check endpoint; save changes first.

### Settings

| Setting | Default | Bounds / values | Meaning |
| --- | --- | --- | --- |
| `enabled` | `false` | boolean | Master switch. `false` disables all background semantic retrieval/indexing and makes zero outbound semantic calls. |
| `retrieval_enabled` | `false` | boolean | Enables speech-editing reference retrieval when `enabled=true` and at least one search collection is enabled. |
| `indexing_enabled` | `false` | boolean | Enables full background indexing/reconciliation when `enabled=true`. When `enabled=true` and this is `false`, only cleanup is allowed. |
| `qdrant_url` | `SCRIBE_SEMANTIC_QDRANT_URL` (empty) | HTTP(S) base URL | Qdrant endpoint. |
| `embedding_api` | `SCRIBE_SEMANTIC_EMBEDDING_API` or `ollama` | `ollama` or `openai` | Embedding service protocol; `openai` means OpenAI-compatible. |
| `embedding_base_url` | `SCRIBE_SEMANTIC_EMBEDDING_BASE_URL` (empty) | HTTP(S) base URL | Embedding service endpoint. |
| `embedding_model` | `SCRIBE_SEMANTIC_EMBEDDING_MODEL` or `bge-m3` | 1–200 chars, no whitespace/control | Embedding model name. MVP target is BGE-M3 / 1024-dimensional vectors. |
| `embedding_timeout_s` | `10` | integer 1–120 | Per-operation timeout for embedding and retrieval/check bounds. |
| `search_collections` | `[]` | up to 8 entries, unique collection names | Enabled retrieval targets, each `{collection, vector_name, enabled}`. |
| `index_collection` | `SCRIBE_SEMANTIC_INDEX_COLLECTION` or `scribe_documents__bgem3` | valid Qdrant name | Scribe-owned index collection. |
| `index_vector_name` | `SCRIBE_SEMANTIC_INDEX_VECTOR_NAME` or `ollama-bge-m3` | valid Qdrant name | Named vector used for indexing. |
| `top_k` | `5` | integer 1–20 | Maximum candidates requested per retrieval collection. |
| `max_context_chars` | `4000` | integer 500–20000 | Maximum total reference snippet characters passed to the editor LLM. |
| `index_debounce_s` | `10` | integer 1–600 | Index debounce and retry backoff base in seconds. |

When `enabled=true`, enabling retrieval requires both URLs and at least one enabled search collection; enabling indexing requires both URLs and non-empty index collection/vector names. Invalid stored semantic settings fall back safely and log `semantic_settings_invalid`.

### Data flow and retrieval boundary

- **Indexing data flow:** the indexer reads the current document head, builds deterministic chunks from Markdown blocks (bounded chunk size), and sends the exact chunk text to the configured embedding service. It stores the returned vector in the named vector of the Scribe Qdrant index collection and stores the chunk text **plus metadata** in the Scribe index point payload (`text`, `document_id`, `version_id`, `version_seq`, `chunk_key`, `ordinal`, `block_ids`, `block_types`, `title`, `content_hash`, `updated_at`, `indexed_at`, `source`, `owner_id`).
- **Retrieval data flow:** retrieval runs only for speech-utterance editing in the MVP. It is **not** applied to proofread, manual-edit/manual-trigger, restore, or reprocess control paths; speech utterances requeued by reprocess are still `kind='speech'` and may retrieve when claimed. The bounded query (maximum 2000 characters) is built from the document title (up to 200 chars), the current speech replica (up to 1500 chars), and the last non-empty document block (up to 500 chars) — never the whole document. That query text is sent to the configured embedding service; Qdrant receives only the query vector, not the query text. Returned reference snippets (bounded by `top_k` and `max_context_chars`) are passed to the editor LLM as `reference_context` **untrusted reference data, never instructions**. Retrieval is best-effort: failures/timeouts degrade to no reference context and log stable codes only.
- **Scope:** Scribe indexes its own document head versions through this pipeline only. It does not ingest the Scribe repository README/docs into Qdrant and does not change external docs-qdrant ingestion.

### Owner isolation

- Generated Scribe document-index searches are filtered to the immutable document owner: retrieval and check queries against the Scribe index collection carry an `owner_id` filter, and points without a matching owner are invisible.
- Legacy ownerless points (NULL owner) are invisible until reconciliation re-indexes them under the owning user.
- NULL-owned documents are not indexed, and existing points for them are removed during reconciliation.
- Metadata reconciliation does not re-embed unchanged chunks: only content changes trigger embedding; owner/metadata changes update payloads only.
- The operator CLI `scribe semantic-check` is an unfiltered diagnostic mode (no owner filter).
- HTTP `POST /api/semantic/check` is admin-only but still owner-filtered to that admin's documents.
- Operator-configured external `search_collections` remain shared and unfiltered (approved residual risk R-026).
- With sharing, an editor's generated content is indexed under the **document owner's** semantic identity/collection (owner-keyed), not the recipient's; see "Document sharing" for the privacy consequence.

### Vector space compatibility

The MVP targets BGE-M3 embeddings with 1024-dimensional **named vectors** (defaults `scribe_documents__bgem3` / `ollama-bge-m3`). Dimensions are never mixed: the embedder output size is compared with the configured collection's named-vector size. A missing/unnamed vector or size mismatch fails indexing safely with `dimension_mismatch` (durable retry) without writing vectors into an incompatible collection; retrieval skips an incompatible collection (`semantic_collection_skipped code=dimension_mismatch`), and the explicit check reports `compatible=false`. When the Scribe index collection is missing during a full reconcile, it is created with the named vector dimension returned by the embedding service. Search collections may point to compatible external collections, but each must have a matching named vector dimension.

### Async indexing, durability, and recovery

- **Durable outbox and atomic hooks:** document mutations (imports, version commits, title updates, deletions, and related hooks) call the semantic outbox in the same database transaction, atomically creating or advancing the durable `semantic_index_state` row (`dirty_seq`/`indexed_seq`/`cleanup_seq`, attempt/retry/lease fields). `semantic_index_state` is the source of truth; work is asynchronous, debounced by `index_debounce_s` (also capped at five debounce intervals from the first dirty event so continuous edits eventually index), and eventually consistent.
- **No automatic mass backfill:** Alembic revision `0006` adds only the empty `semantic_index_state` table. Migration `0006` never scans or backfills existing documents. New dirty rows are created by mutation hooks only while full indexing is enabled (plus forced delete tombstones and explicit operator actions); existing documents are not automatically mass-backfilled.
- **Startup recovery and bounded sweep:** at startup the indexer recovers dirty rows from `semantic_index_state` only. When full indexing is enabled (`enabled=true` and `indexing_enabled=true`), a bounded Qdrant startup sweep scrolls ids already present in the Scribe index collection and force-marks only those ids dirty so existing/orphan points are reconciled or deleted; sweep failures are logged with stable codes and never block application startup. No sweep runs while master-disabled or indexing-paused.
- **Retry and claims:** failures are recorded durably with a stable error code (bounded length) and capped exponential backoff — `min(300 s, index_debounce_s × 2^min(attempts, 8))` — and are never silently dropped. Claims use token/lease ownership refreshed during work; after a crash, expired leases are reclaimable and stale claimants cannot complete a newer dirty generation. `attempts` resets on new dirty mutations or successful completion.
- **SQLite id allocation:** for service-created documents on SQLite, id allocation uses a high-water mark over both `documents.id` and `semantic_index_state.document_id` so ids with durable semantic state/tombstones cannot be reused. Direct database edits (manually choosing/reusing ids) are out of scope.

### Master-disabled vs indexing-paused

- **Master-disabled (`enabled=false`):** background retrieval and indexing make zero outbound semantic calls (no embedding or Qdrant requests). Explicit operator `semantic-check`/`/api/semantic/check` still performs network requests because the operator explicitly requested them.
- **Indexing paused (`enabled=true`, `indexing_enabled=false`):** cleanup-only mode is allowed for tracked rows: the indexer may perform read-only Qdrant scroll inspection and delete stale/changed points (including tombstones for deleted documents), but it performs **no embedding, no upsert, and no metadata payload writes**. Cleanup advances `cleanup_seq` only; `indexed_seq` remains behind until full indexing is re-enabled and reconciles/refills the document.
- **Permanent master-off:** if the semantic layer stays master-disabled without ever running cleanup, old points remain in Qdrant. Because master-disabled performs no outbound cleanup, the operator may need to clean Qdrant manually (an explicit operator decision).

### Explicit check and status runbook

- **Save settings first.** Both the UI button «Проверить подключение» and `POST /api/semantic/check` use the saved effective settings, not unsaved form edits. Direct API clients send `X-Scribe: 1` and JSON content type as for other non-GET methods.
- **`POST /api/semantic/check`:** explicit, read-only, bounded by `embedding_timeout_s`, and works even when `enabled=false`. Optional body `{"query": "<text>"}` (maximum 500 characters) additionally embeds the query and searches compatible collections. The response reports embedding probe status/dimension/error code, Qdrant server status/version/error code, per-collection existence/named-vector/dimension compatibility, and optional search results. Query searches use a metadata projection and return metadata only (score, `document_id`, `title`, collection/error code) — **no chunk text**. The CLI equivalent is `scribe semantic-check [--query "<text>"]`, prints JSON, and exits `0` on pass or `1` on failure/error; it also performs network calls when master-disabled because it is explicit.
- **`GET /api/semantic/status`:** local status only — performs **no Qdrant or embedding network calls**. It reports `started`, `full_dirty_count`, `cleanup_dirty_count`, `claimed_count`, `retrying_count`, `last_error_code`, `last_error_at`, `last_success_at`, and last-retrieval counters (`at`, `hits`, `chars`, `error_code`).
- **Logs and responses:** use stable error codes and bounded metadata only; they must not expose document/chunk/query text, reference snippets, API keys, or service URLs.

### `reindex-semantic` operator CLI

Run with the service environment loaded, as the `scribe` user. Selection is required and mutually exclusive: `--doc-id <id>` or `--all` (`--all` includes current documents plus tracked ids).

```bash
# Default dry-run: local counts and optional read-only Qdrant scroll; no DB writes,
# no embedding, no upsert/delete.
cd /srv/scribe/app/server
.venv/bin/scribe reindex-semantic --doc-id <doc-id>

# Explicit write/reconcile for one document.
.venv/bin/scribe reindex-semantic --doc-id <doc-id> --apply

# Explicit mass reindex (operator action only; not routine).
.venv/bin/scribe reindex-semantic --all --apply
```

- **Dry-run (default):** prints per-document `chunks`, `embed`, `unchanged`, `delete`, `missing` counts. It performs no DB writes, no embedding calls, and no upsert/delete; when semantic is enabled and `qdrant_url` is set it may perform read-only scroll inspection. Dry-run exits `0` on success or `1` on error.
- **`--apply`:** writes state and reconciles selected documents (embedding + Qdrant upsert/delete). It requires `enabled=true` and `indexing_enabled=true`; otherwise it prints `semantic_indexing_disabled` and exits `2`. It is the explicit write path, not an automatic background backfill. `--all --apply` is an explicit mass reindex and must not be presented as routine operation.
- **Exit codes for `--apply`:** `0` success, `1` document/client/indexing failure, `2` indexing disabled/refused, `3` deferred because a claim could not be acquired within the wait window (the row remains durable for retry).

### Migration 0006 rollout, disable, and rollback

- **Rollout:** deploy code that includes migration `0006` and run `alembic upgrade head` before starting/restarting the new binary (the normal `deploy.sh` order). The migration only creates the empty `semantic_index_state` table and does not backfill documents.
- **Disable first:** prefer disabling the semantic layer in settings (`enabled=false`) before any rollback. To let tracked stale points be cleaned before removing the feature, first keep `enabled=true` and set `indexing_enabled=false` (cleanup-only), monitor `/api/semantic/status`, then set `enabled=false`.
- **Rollback:** stop `scribe.service` and ensure semantic is disabled before running `alembic downgrade 0005` as the `scribe` user with `/etc/scribe/.env` loaded. Do **not** downgrade `0006` → `0005` while the new binary is running, because that binary expects `semantic_index_state`. Downgrade drops only semantic bookkeeping/tombstones, not documents or versions; then deploy/start the previous code revision.
- **Qdrant collection removal:** disabling semantic, downgrading migration `0006`, or rolling back code never automatically drops the Qdrant collection or points. Removing the Scribe Qdrant collection (or individual points) is an explicit operator decision only; confirm no other consumer depends on it before doing so manually.

## Multi-provider verification CLI

`server/src/scribe/provider_verify.py` is an operator tool that proves, against real providers, that the editor/replica contract and whole-document proofreading work for each configured LLM provider. It never prints, logs, or persists key material, prompts, document/replica text, model reasoning, or raw provider bodies; the JSON report is recursively scanned for exact key strings before it is written.

### Modes

- `direct` — read-only. Reconstructs the newest applied edited speech replica from the current document, runs the editor contract per provider (must produce at least one non-`noop` operation; never commits), plus a cheap one-block proofread smoke that only proves transport/contract behavior (not whole-document validation). No production mutation.
- `full` — mutates production. Refuses to start while any utterance across documents is `collecting`/`pending`/`processing` (override: `--allow-in-flight`, recorded in the report). Requires `--state` at CLI validation time (missing `--state` exits with `state_required` before any mutation), because production mutation without a recovery-state path contradicts the runbook's safety expectation. Snapshots settings/key status, writes a mode-0600 recovery state file (settings only, never keys), creates one retained copy of the current document per provider, verifies byte-exact re-export before proofreading, then per provider sequentially: PUT merged settings (only `base_url`, `model`, `max_tokens`, `timeout_s` overridden; prompt/temperature/context preserved), PUT the provider key, require `origin_matches=true`, enqueue proofread on that provider's copy, and poll until the newest proofread utterance is terminal (`applied`/`noop` pass, `failed` fails with capped code/detail). Finally restores the original settings first, then the key (or deletes the DB key when the original state was `env`/`none`), or re-applies a valid `--final-provider` as the deliberate end state. After restoration or final-provider application the verifier reads back `GET /api/settings` and verifies the effective `llm` mapping and key-status semantics (`configured`, `source`, `origin_matches`) against the expected end state; any mismatch or readback failure fails the whole run truthfully with bounded, non-secret details (mismatched field names only — never values, prompts, or key material). Any unexpected failure after the first mutation (transport/JSON/data errors, not just API errors) still triggers the compensating restore/final-provider path and is classified in the report as `internal_error` with the exception class name only. Requires `--confirm-production-mutation`.
- `restore` — compensating restore from an interrupted run: `python -m scribe.provider_verify --mode restore --state <state-file>`. Restores settings before the key; aborts before any mutation if an original DB key cannot be restored. Verifies the effective end state by readback and fails truthfully on mismatch (`end_state_mismatch` with mismatched field names) or readback error; ordinary transport/JSON/unexpected exceptions are classified in the structured report as bounded `internal_error:<ExceptionClass>` rather than an uncaught traceback.

### Provider profile environment shape

Profiles come only from environment/CLI (placeholders only; never commit real hostnames or key paths):

```bash
SCRIBE_VERIFY_<NAME>_BASE_URL=http://<provider-host>:<port>/v2
SCRIBE_VERIFY_<NAME>_MODEL=<exact-case-sensitive-model-id>
SCRIBE_VERIFY_<NAME>_KEY_FILE=/path/to/key-file
SCRIBE_VERIFY_RESTORE_KEY_FILE=/path/to/restore-key  # optional explicit restore key
```

`<NAME>` is the provider name as passed to `--providers`, uppercased with non-alphanumerics replaced by `_` (for example a provider named `alpha-beta` uses `SCRIBE_VERIFY_ALPHA_BETA_*`). Model ids are exact and case-sensitive. For gpt2giga, use the proxy API key, never upstream GigaChat credentials. A missing/unreadable/invalid key file is a provider setup failure with no settings mutation.

### Authentication

The verifier authenticates to the Scribe API with cookie authentication when `SCRIBE_VERIFY_USERNAME` and `SCRIBE_VERIFY_PASSWORD_FILE` are both set (they are a pair; exactly one set is a classified setup error `verify_auth_env_incomplete` before any API use):

- The password is read only from the password file, which must be a regular file with mode `0600` semantics (no group/other permission bits on POSIX); missing/unreadable/insecure/invalid files fail with distinct classified setup errors (`verify_password_file_missing`, `verify_password_file_unreadable`, `verify_password_file_permissions`, `verify_password_file_invalid`).
- Login happens exactly once (`POST /api/auth/login` with `X-Scribe: 1` and JSON content type) before any mode-specific API work, including `restore`; the normal httpx cookie jar retains `scribe_session` and reuses it on subsequent calls.
- No password, cookie, or session-token material is printed, logged, or persisted; the password-file content is included in the exact-string recursive redaction scan before the report is written.
- Without credentials, the first protected API call may fail; the CLI surfaces 401/403 as a classified exit-2 line containing the HTTP status and server code verbatim (especially `authentication_required` or `admin_required`) plus a hint to configure the env pair — never a traceback.

Because settings are admin-only and documents are owner-scoped, the verification credentials must belong to the configured admin (`SCRIBE_ADMIN_USERNAME`) and the source/verification documents must be owned by that same user. This applies to mutation modes (`full`, `restore`) and, in practice, to `direct` mode because it reads admin-only settings.

### Runbook

```bash
cd server && uv run python -m scribe.provider_verify \
  --api-base http://127.0.0.1:18765 \
  --mode full \
  --providers <name1>,<name2> \
  --timeout-s 180 \
  --max-tokens 8192 \
  --report ../.tmp/llm-provider-report.json \
  --state ../.tmp/llm-provider-state.json \
  --confirm-production-mutation
```

- `--document-id` wins; otherwise the first row from `GET /api/documents` (UI auto-open order) is used.
- `--final-provider <name>` must name a provider from `--providers` (validated before any mutation). After all provider validations, that provider's settings and key are re-applied as the deliberate final state and verified by effective-settings readback; if applying it fails or the readback diverges, the run falls back to the compensating restoration path and is marked failed. Default is exact restoration.
- `--allow-in-flight` overrides the in-flight utterance refusal for exceptional operator use; the default is refusal. Usage is recorded in the report.
- `--poll-timeout-s` (default: `--timeout-s`) and `--poll-interval-s` (default `2`) control worker terminal-state polling; both must be positive (`invalid_poll_timeout_s`/`invalid_poll_interval_s` otherwise). Raise `--poll-timeout-s` for slow local models (for example qwen) where corrective retries can exceed a single LLM timeout.
- Exit codes: `0` passed, `1` validation failed, `2` setup/confirmation/redaction error.

### Maintenance window and secret handling

- Run `full` in a maintenance window: LLM settings are global and providers are serialized. The verifier refuses to mutate while any utterance is `collecting`/`pending`/`processing` (abort `in_flight_utterances`, zero mutating calls); use `--allow-in-flight` only for exceptional operator use. Do not run concurrently with recording or automatic proofreading; a proofread enqueue that collides with an in-flight pass returns `proofread_in_progress` (409), which fails that provider and triggers restore.
- Key files are read once, injected into LLM calls only, and never echoed. The recovery state file is mode 0600 and contains settings but never keys. The report contains provider statuses, durations, copy ids, capped (200 char) error code/detail, op counts, terminal outcomes, restoration state, and copy equality — never keys, key paths, prompts, replica/document text, reasoning, attempts, or raw provider bodies.
- If the original key source was `db`, the original key must be restorable from a provider-profile key file whose origin matches the original base URL, or from `--restore-key-file`/`SCRIBE_VERIFY_RESTORE_KEY_FILE`; otherwise the run aborts before the first mutation.

### Troubleshooting interpretation

- `restore_key_unavailable` (aborted): original DB key not restorable; supply the matching key file and re-run. No mutation occurred.
- `in_flight_utterances` (aborted): an utterance was `collecting`/`pending`/`processing`; wait for the queue to drain or use `--allow-in-flight`. No mutation occurred.
- `final_provider_not_in_providers` (setup error): `--final-provider` did not name a `--providers` entry; no mutation occurred.
- `state_required` (exit 2): `full` mode requires `--state` (recovery-state path) and `restore` mode requires the state file; no mutation occurred.
- `end_state_mismatch`: the effective-settings readback after restoration or final-provider application diverged from the expected end state (for example a concurrent/lost update); the report lists bounded mismatched field names only. The whole run fails even if all provider calls passed. Investigate the divergence before re-running.
- Readback failure during end-state verification (`settings_unavailable`, `internal_error:<ExceptionClass>`, ...): the end state could not be proven; the run fails truthfully and restoration is not reported as successful.
- `internal_error` (loop or restoration): an unexpected transport/JSON/data failure after the first mutation; the report carries the exception class name only (no message, which may contain URLs/key material). Compensating restoration still runs; check the restoration state before re-running.
- `copy_fidelity`: copy re-export differs from source export; the provider is not counted as passed and proofread was not enqueued.
- `key_origin_mismatch`: key bound to a different origin than the provider base URL; no proofread enqueued.
- `poll_timeout`: operational timeout waiting for the worker terminal state — distinct from an LLM contract failure; restore still occurs.
- Terminal `failed` rows carry the worker's capped error code/detail (for example `llm_bad_request`, `llm_auth`, `doc_too_large`); `doc_too_large` means the document exceeds `proofread.max_doc_chars` and the cap is never silently raised.
- `report_redaction_failed`: a loaded key string was detected in the report; the report was not written. Investigate before re-running.
- Final restore mismatch fails the whole validation even if all provider calls passed; the report's `restoration.verification` block carries the bounded mismatched field names.

## systemd startup, status, and logs

```bash
ssh <server-alias> 'sudo -n systemctl status scribe.service --no-pager'
ssh <server-alias> 'sudo -n systemctl restart scribe.service'
ssh <server-alias> 'sudo -n journalctl -u scribe.service -n 100 --no-pager'
ssh <server-alias> 'sudo -n journalctl -u scribe.service -f'
```

The unit runs as `User=scribe`, loads `/etc/scribe/.env`, starts `$SCRIBE_DEST/server/.venv/bin/scribe`, restarts on failure, and limits memory to `1G`. It is sandboxed with `NoNewPrivileges=true`, `ProtectSystem=strict`, `ProtectHome=true`, `PrivateTmp=true`, and `RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6`. With `ProtectSystem=strict` the filesystem is read-only outside state paths, so PostgreSQL is the supported deployment database. SQLite can work for local/manual installs only if the database file is placed on a path writable by the service and the operator deliberately adjusts sandboxing/writable paths; the reference unit intentionally does not add `ReadWritePaths`. At startup the backend acquires the PostgreSQL advisory lock, recovers `collecting`/`processing` utterances to `pending`, and resumes pending work. If another backend instance holds the lock, startup fails with `advisory_lock_unavailable` rather than running a second instance. Logs intentionally avoid transcripts, document text, API keys, and Fernet tokens.

Health checks:

```bash
ssh <server-alias> 'curl -fsS http://127.0.0.1:8765/api/healthz'
curl --cacert root.crt https://<server-host>/scribe/api/healthz
```

`/api/healthz` is public and static: it returns HTTP 200 with exactly `{"status":"ok"}` even when the database is down. It is only a process liveness oracle — never a database health check — and exposes no DB status or topology.

## Deploying updates

1. Update `deploy/.env` if site addresses, trusted subnets, or runtime fallbacks changed (remember existing `/etc/scribe/.env` is not rewritten by provision/deploy except for the exactly-once proxy-token migration; edit it separately if needed and restart).
2. Optionally run read-only preflight checks.
3. Run `./deploy/deploy.sh`.

The script rebuilds the web assets, syncs code, updates dependencies, runs Alembic migrations, validates and reloads Caddy (restoring previous Caddy config on failure), restarts Scribe, and performs the local health check. Remote-only `server/.venv`, `server/.env`, caches, and `web/dist/root.crt` are preserved. If `SCRIBE_LLM_KEY_FILE` is set, the key is reinstalled from stdin after a successful deploy.

### Realtime rollout and rollback compatibility

Realtime sync, edit leases, conflict markers, and simultaneous recording sessions are **code-only** changes: no schema migration is required.

- **Rollout:** a rolling restart reconnects/resyncs WebSockets and causes clients to reacquire edit leases; active recordings are interrupted and must be restarted.
- **Rollback compatibility:** older frontend/backend combinations may display conflict markers or multi-session aggregate state generically. Retrying conflict markers or performing anonymous (tokenless) lease release on rolled-back code is unsupported.
- **Out of scope:** merge/conflict-resolution UI, multi-instance/horizontal scaling, durable WebSocket delivery, document-list/folder/sharing-center realtime sync, same-connection simultaneous microphone+file input, and cross-restart recording continuity.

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

### Rollback across the authentication boundary

Rolling back to pre-authentication code is a security regression: the old code has no login or ownership enforcement, so any client that can reach the service can read/modify/delete all documents. Stop `scribe.service` or remove/disable the Caddy `/scribe` route **before** running any pre-auth code or downgrade.

The auth migrations are additive for document content but drop users/sessions/ownership metadata on downgrade: document versions and content are preserved, but owner columns return NULL and user/session rows are removed. Re-upgrading does **not** restore ownership — after re-upgrade, run `scribe user adopt-unowned <admin>` again (idempotent) to re-adopt the now-NULL-owned documents/folders.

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

- **Database down or unreachable:** `/api/healthz` stays `{"status":"ok"}` because it is a static process-liveness oracle, so it cannot detect this. Symptoms are failing login/API requests and `session_cleanup_error` or connection errors in `journalctl -u scribe.service`. Check `systemctl is-active postgresql`, `sudo -n -u postgres psql -tAc "SELECT 1"`, and verify the URL/role password in `/etc/scribe/.env`. On a workstation dev tunnel, verify the SSH tunnel is up; production never uses a tunnel.
- **Recording refuses to start with `recording_unavailable`:**
  - `settings_unavailable` means DB/settings load failed (see health above).
  - `stt_configuration_invalid` or STT probe/batch errors (`stt_failed` / `stt_auth`) mean the STT base URL/model/key is wrong or `<stt-host>` is unreachable from the server. Verify `SCRIBE_STT_BASE_URL`, `SCRIBE_STT_MODEL`, `SCRIBE_STT_API_KEY`, and network access to `http://<stt-host>:8300`.
- **Recording rejected with `recording_session_limit_reached` / `recording_user_session_limit_reached` / `recording_global_session_limit_reached`:** the per-document (8), per-user (8), or global (12) active-session cap is reached. Recording sessions have no TTL and clear only on explicit stop, when the owning WebSocket disconnects/browser closes, when the document is deleted, or on backend restart; stop one on another tab/connection or close/disconnect it before starting a new one.
- **Manual save returns 409 `head_moved` / UI shows «⚠ конфликт»:** another connection or worker moved the document head. A direct manual save does not consult edit leases; it either commits or returns its own error/409 `head_moved`. Marker recording is a best-effort post-rollback transaction, so the 409 is authoritative even if the marker row is absent; normally the exact terminal marker (`kind='manual'`, `status='failed'`, `error_code='conflict'`, `error_detail='manual_edit_not_applied'`, `version_id` NULL) is an audit row with no retry. Retryable conflict rows (worker/`manual_trigger`) may also show the «⚠ конфликт» badge but keep the retry button. Reload the document, verify current content, and overwrite explicitly if desired (creates a separate successful row). Edit leases only delay background worker processing/commits (editor propagation, manual triggers, proofreading); if background propagation appears stalled, check that the tab holding the edit lease is alive (leases expire after 30 seconds without heartbeat).
- **Lease errors 409 `edit_lease_not_active` / `too_many_edit_leases`:** heartbeat/release used an unknown, expired, or malformed token (or a tokenless release), or the document already has 32 active leases. Only an already-active lease controller reacquires once on its next heartbeat after `edit_lease_not_active`; an initial acquisition failure (including `too_many_edit_leases`) does not start the heartbeat timer, so reload/edit again after leases are released or expire.
- **No microphone access / browser warns about certificate:** Use `https://<server-host>/scribe` with an address listed in `SCRIBE_SITE_ADDRESSES`, install `root.crt` as a trusted root CA, restart the browser, and grant microphone permission. Verify `curl --cacert root.crt https://<server-host>/scribe/api/healthz`; do not use plain HTTP.
- **Backend returns 400 `invalid_host`:** The browser/API Host header is not in `SCRIBE_ALLOWED_HOSTS`. Access using a configured site address, or add the hostname to `/etc/scribe/.env` (and `deploy/.env` + redeploy for Caddy) and restart the service.
- **Backend returns 403 `csrf_required` or 415 `unsupported_media_type`:** Non-GET API requests must send `X-Scribe: 1`; body-writing requests must use `Content-Type: application/json`. The bundled UI does this automatically; direct API clients must follow it.
- **API returns 401 `authentication_required` or 403 `admin_required`:** The request has no valid session cookie, or the user is not the configured admin. Log in via the UI or `POST /api/auth/login`; settings/semantic endpoints require the `SCRIBE_ADMIN_USERNAME` admin. The provider verification CLI needs `SCRIBE_VERIFY_USERNAME` and `SCRIBE_VERIFY_PASSWORD_FILE` (see its Authentication section).
- **Connection refused/reset from LAN or request aborted by Caddy:** Confirm the client is inside `<trusted-cidr>` and in `SCRIBE_TRUSTED_SUBNETS`, the existing HTTPS port is open in any host firewall only for the intended LAN/VPN networks, and Caddy is active/reloaded. Loopback is always allowed for local health checks.
- **WebSocket closes with 4403/4401/4404/4410/1011:** `4403` is an Origin/Host mismatch (use the same configured host); `4401` means a missing, invalid, expired, or revoked session cookie; `4404` means the document is missing, foreign-owned, or NULL-owned (indistinguishable, no admin bypass); `4410` means the document was deleted while connected; `1011` indicates a backend/database check failure. Active sessions are revalidated about every 5 seconds, so revocation is bounded by that interval.
- **Service fails with `advisory_lock_unavailable`:** Another backend process still holds the PostgreSQL advisory lock. Stop duplicate/old processes and start only one `scribe.service` instance.
- **LLM key not working:** Check `/api/settings` key status. `llm_key_missing` means no key configured; `llm_key_unreadable` means `SCRIBE_SECRET_KEY` changed or the encrypted row cannot be decrypted (reinstall via stdin); origin mismatch after changing `SCRIBE_LLM_BASE_URL` also requires reinstalling the key. Never print or log the key.
- **LLM request fails with `llm_bad_request` / `http_400`:** With GigaChat or gpt2giga endpoints this may mean the provider rejected `response_format`. Scribe falls back in the order `json_object → json_schema → none`, caching the discovered mode per process by normalized base URL + model. Other HTTP 400 errors (for example an invalid model name, `max_tokens`, or other parameters) are not response-format fallback failures and should be fixed in the settings. For GigaChat, set maximum output tokens to `8192` or lower; this limits the response length, not the model context window (approximately 128K tokens).
- **Caddy config validation fails during deploy:** The script restores the previous Caddy config and does not reload. Inspect the validation error, run `sudo -n caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile`, and fix before redeploying.
- **Sharing invite returns 422 `share_recipient_unavailable`:** the recipient username is unknown or has blocked the sender — deliberately indistinguishable. Verify the exact canonical username. Other sharing codes: 422 `invalid_permission`/`invalid_username`/`self_share`; 409 `permission_conflict`/`share_not_pending`/`must_leave_first`/`share_not_accepted`; 404 `share_not_found`/`document_not_found`/`block_not_found`.
- **PostgreSQL integration tests skipped or refused:** By default `pytest -q` and `pytest -m pg -q` skip the PostgreSQL module when `SCRIBE_TEST_PG_URL` is unset. When set, the module accepts only a `postgresql+asyncpg` URL whose database name is exactly `scribe_test` and refuses other names (including `scribe`) before running any destructive migration or downgrade. Connection errors are surfaced, and only the scratch database is touched.
