#!/usr/bin/env bash
# Deploy Scribe to the app server: preflight -> build web -> rsync server,
# web/dist and deploy -> uv sync -> alembic -> install unit/Caddy route ->
# validate and reload Caddy -> restart Scribe -> health check -> optional key.
set -euo pipefail
set -f

DEPLOY_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$DEPLOY_DIR/.." && pwd)"
if [ -f "$DEPLOY_DIR/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    . "$DEPLOY_DIR/.env"
    set +a
fi

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

REMOTE="${SCRIBE_REMOTE:?set SCRIBE_REMOTE in deploy/.env}"
SITE_ADDRESSES_RAW="${SCRIBE_SITE_ADDRESSES:?set SCRIBE_SITE_ADDRESSES in deploy/.env}"
TRUSTED_SUBNETS_RAW="${SCRIBE_TRUSTED_SUBNETS:?set SCRIBE_TRUSTED_SUBNETS in deploy/.env}"
DEST_INPUT="${SCRIBE_DEST:-/srv/scribe/app}"

validate_dest() {
    local dest="$1"
    dest="${dest%/}"
    [ -n "$dest" ] || fail "SCRIBE_DEST must not be empty"
    case "$dest" in
        /*) ;;
        *) fail "SCRIBE_DEST must be an absolute path" ;;
    esac
    case "$dest" in
        *[!A-Za-z0-9._/-]*) fail "SCRIBE_DEST contains unsupported characters" ;;
    esac
    case "/$dest/" in
        */../*|*/./*) fail "SCRIBE_DEST must not contain . or .. path components" ;;
    esac
    printf '%s' "$dest"
}

normalize_site_addresses() {
    local input="$1"
    local result=""
    local item=""
    case "$input" in
        *$'\n'*|*$'\r'*) fail "SCRIBE_SITE_ADDRESSES must be a single line" ;;
    esac
    local old_ifs="$IFS"
    IFS=','
    for item in $input; do
        IFS="$old_ifs"
        item="$(printf '%s' "$item" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"
        [ -n "$item" ] || continue
        case "$item" in
            *[!A-Za-z0-9._-]*)
                fail "invalid SCRIBE_SITE_ADDRESSES entry '$item' (use hostnames/IPv4 only, no ports)"
                ;;
        esac
        if [ -z "$result" ]; then
            result="$item"
        else
            result="$result,$item"
        fi
    done
    IFS="$old_ifs"
    [ -n "$result" ] || fail "SCRIBE_SITE_ADDRESSES must contain at least one hostname or IPv4 address"
    printf '%s' "$result"
}

normalize_trusted_subnets() {
    local input="$1"
    local cleaned=""
    local result=""
    case "$input" in
        *$'\n'*|*$'\r'*) fail "SCRIBE_TRUSTED_SUBNETS must be a single line" ;;
    esac
    local token=""
    local old_ifs="$IFS"
    cleaned="$(printf '%s' "$input" | tr ',\t' '  ')"
    IFS=' '
    for token in $cleaned; do
        IFS="$old_ifs"
        printf '%s\n' "$token" | grep -Eq '^[0-9A-Fa-f:.]+(/[0-9]{1,3})?$' \
            || fail "invalid SCRIBE_TRUSTED_SUBNETS entry '$token' (use IP/CIDR values)"
        if [ -z "$result" ]; then
            result="$token"
        else
            result="$result $token"
        fi
    done
    IFS="$old_ifs"
    [ -n "$result" ] || fail "SCRIBE_TRUSTED_SUBNETS must contain at least one CIDR range"
    printf '%s' "$result"
}

DEST="$(validate_dest "$DEST_INPUT")"
SITE_ADDRESSES="$(normalize_site_addresses "$SITE_ADDRESSES_RAW")"
TRUSTED_SUBNETS="$(normalize_trusted_subnets "$TRUSTED_SUBNETS_RAW")"

CADDY_IMPORT_ANCHOR="${SCRIBE_CADDY_IMPORT_ANCHOR:-}"
CADDY_PATCH_SNIPPET="${SCRIBE_CADDY_PATCH_SNIPPET:-}"
CADDY_LEGACY_SNIPPET="${SCRIBE_CADDY_LEGACY_SNIPPET:-}"
case "$CADDY_IMPORT_ANCHOR" in
    *$'\n'*|*$'\r'*) fail "SCRIBE_CADDY_IMPORT_ANCHOR must be a single line" ;;
esac
case "$CADDY_PATCH_SNIPPET" in
    *$'\n'*|*$'\r'*) fail "SCRIBE_CADDY_PATCH_SNIPPET must be a single line" ;;
esac
case "$CADDY_LEGACY_SNIPPET" in
    *$'\n'*|*$'\r'*) fail "SCRIBE_CADDY_LEGACY_SNIPPET must be a single line" ;;
esac
if [ -n "$CADDY_LEGACY_SNIPPET" ]; then
    case "$CADDY_LEGACY_SNIPPET" in
        /*) ;;
        *) fail "SCRIBE_CADDY_LEGACY_SNIPPET must be an absolute path" ;;
    esac
    case "$CADDY_LEGACY_SNIPPET" in
        *[!A-Za-z0-9._/-]*) fail "SCRIBE_CADDY_LEGACY_SNIPPET contains unsupported characters" ;;
    esac
fi

LLM_KEY_FILE="${SCRIBE_LLM_KEY_FILE:-}"
if [ -n "$LLM_KEY_FILE" ]; then
    case "$LLM_KEY_FILE" in
        "~/"*) LLM_KEY_FILE="${HOME}/${LLM_KEY_FILE#\~/}" ;;
    esac
    [ -f "$LLM_KEY_FILE" ] || fail "SCRIBE_LLM_KEY_FILE does not point to a regular file: $LLM_KEY_FILE"
    [ -r "$LLM_KEY_FILE" ] || fail "SCRIBE_LLM_KEY_FILE is not readable: $LLM_KEY_FILE"
    [ -s "$LLM_KEY_FILE" ] || fail "SCRIBE_LLM_KEY_FILE is empty: $LLM_KEY_FILE"
fi

[ -f "$DEPLOY_DIR/scribe.caddy" ] || fail "missing deploy/scribe.caddy"
[ -f "$DEPLOY_DIR/scribe.service" ] || fail "missing deploy/scribe.service"

# Local tools and noninteractive SSH/sudo preflight.
for tool in pnpm rsync ssh sed base64; do
    command -v "$tool" >/dev/null 2>&1 || fail "required local tool not found: $tool"
done

SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10)
RSYNC_SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"
if ! ssh "${SSH_OPTS[@]}" "$REMOTE" 'sudo -n true' </dev/null; then
    fail "cannot reach '$REMOTE' with noninteractive ssh and passwordless sudo. Check ~/.ssh/config, authenticate once interactively, and verify NOPASSWD sudo for the deploy user."
fi

# Remote preflight: provision state, existing-site/Caddy baseline, Python/uv
# availability, curl. No changes are made here.
ssh "${SSH_OPTS[@]}" "$REMOTE" "bash -s -- '$DEST'" <<'REMOTE_PREFLIGHT'
set -euo pipefail
set -f
DEST="$1"

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

sudo -n true || fail "passwordless sudo is required for the deploy user"
id -u scribe >/dev/null 2>&1 || fail "scribe system user is missing; run deploy/provision.sh first"
sudo -n -u scribe true || fail "sudo -n -u scribe is required for migrations and key installation"
sudo -n test -f /etc/scribe/.env || fail "/etc/scribe/.env is missing; run deploy/provision.sh first"
sudo -n test -d "$DEST" || fail "$DEST is missing; run deploy/provision.sh first"
sudo -n test -d /etc/caddy || fail "/etc/caddy is missing; install Caddy first"
CADDY_BIN="$(command -v caddy 2>/dev/null || true)"
if [ -z "$CADDY_BIN" ]; then
    for p in /usr/sbin/caddy /usr/bin/caddy /sbin/caddy; do
        if sudo -n test -x "$p"; then
            CADDY_BIN="$p"
            break
        fi
    done
fi
[ -n "$CADDY_BIN" ] || fail "caddy binary not found on the remote host"
sudo -n systemctl is-active --quiet caddy || fail "caddy.service is not active on the remote host"
sudo -n test -f /etc/caddy/Caddyfile || fail "/etc/caddy/Caddyfile is missing"
if ! sudo -n "$CADDY_BIN" validate --config /etc/caddy/Caddyfile --adapter caddyfile >/dev/null 2>&1; then
    fail "existing /etc/caddy/Caddyfile does not validate; fix Caddy before deploying Scribe"
fi

PYTHON_BIN=""
for candidate in /usr/bin/python3.12 /usr/bin/python3 /usr/local/bin/python3.12 /usr/local/bin/python3 python3.12 python3 python3.13 python3.14; do
    case "$candidate" in
        /*) [ -x "$candidate" ] || continue; py="$candidate" ;;
        *) py="$(command -v "$candidate" 2>/dev/null || true)"; [ -n "$py" ] || continue ;;
    esac
    if "$py" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' >/dev/null 2>&1; then
        PYTHON_BIN="$py"
        break
    fi
done
[ -n "$PYTHON_BIN" ] || fail "Python >=3.12 is required on the remote host"
sudo -n -u scribe "$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' >/dev/null 2>&1 \
    || fail "selected Python ($PYTHON_BIN) is not executable by the scribe user; install system Python >=3.12"

if command -v uv >/dev/null 2>&1; then
    UV_BIN="$(command -v uv)"
elif [ -x "$HOME/.local/bin/uv" ]; then
    UV_BIN="$HOME/.local/bin/uv"
else
    fail "uv is missing on the remote host; run deploy/provision.sh first"
fi
[ -x "$UV_BIN" ] || fail "uv is not executable on the remote host"
command -v curl >/dev/null 2>&1 || fail "curl is required on the remote host for health checks"
command -v base64 >/dev/null 2>&1 || fail "base64 is required on the remote host"
echo "preflight: ok"
REMOTE_PREFLIGHT

echo "Building web..."
(
    cd "$REPO_ROOT/web"
    pnpm install --frozen-lockfile
    VITE_BASE_PATH=/scribe/ pnpm build
)

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/scribe-deploy.XXXXXX")"
REMOTE_STAGE_CREATED=0
cleanup_local() {
    local rc=$?
    trap - EXIT
    rm -rf "$TMP_DIR"
    if [ "${REMOTE_STAGE_CREATED:-0}" -eq 1 ]; then
        ssh "${SSH_OPTS[@]}" "$REMOTE" 'rm -rf ~/scribe-deploy-stage' </dev/null >/dev/null 2>&1 || true
    fi
    exit "$rc"
}
trap cleanup_local EXIT

sed -e "s|__TRUSTED_SUBNETS__|${TRUSTED_SUBNETS}|g" \
    "$DEPLOY_DIR/scribe.caddy" > "$TMP_DIR/scribe.caddy"
# __SCRIBE_PROXY_TOKEN__ is substituted server-side only; every other
# placeholder must already be resolved here.
if grep -Eo '__[A-Z0-9_]+__' "$TMP_DIR/scribe.caddy" \
    | grep -vx '__SCRIBE_PROXY_TOKEN__' | grep -q .; then
    fail "unreplaced placeholder in rendered scribe.caddy"
fi
sed -e "s|__SCRIBE_DEST__|${DEST}|g" \
    "$DEPLOY_DIR/scribe.service" > "$TMP_DIR/scribe.service"
if grep -Eq '__[A-Z0-9_]+__' "$TMP_DIR/scribe.service"; then
    fail "unreplaced placeholder in rendered scribe.service"
fi

REMOTE_STAGE_CREATED=1
ssh "${SSH_OPTS[@]}" "$REMOTE" 'rm -rf ~/scribe-deploy-stage && mkdir -m 700 ~/scribe-deploy-stage' </dev/null
rsync -az -e "$RSYNC_SSH" "$TMP_DIR/" "$REMOTE:scribe-deploy-stage/"

# Preserve remote-only files: server/.venv, server/.env, caches/egg-info,
# web/dist/root.crt, and deploy/.env (deploy/ is synced without --delete).
rsync -az --delete -e "$RSYNC_SSH" \
    --exclude '.venv' \
    --exclude '__pycache__' \
    --exclude '.pytest_cache' \
    --exclude '.mypy_cache' \
    --exclude '.ruff_cache' \
    --exclude '*.egg-info' \
    --exclude '.env' \
    --exclude '*.db' \
    --exclude '*.sqlite3' \
    "$REPO_ROOT/server/" "$REMOTE:$DEST/server/"

rsync -az --delete -e "$RSYNC_SSH" \
    --exclude '/root.crt' \
    "$REPO_ROOT/web/dist/" "$REMOTE:$DEST/web/dist/"

rsync -az -e "$RSYNC_SSH" \
    --exclude '.env' \
    "$DEPLOY_DIR/" "$REMOTE:$DEST/deploy/"

encode_b64() {
    printf '%s' "$1" | base64 | tr -d '\n'
}
CADDY_IMPORT_ANCHOR_B64="$(encode_b64 "$CADDY_IMPORT_ANCHOR")"
CADDY_PATCH_SNIPPET_B64="$(encode_b64 "$CADDY_PATCH_SNIPPET")"
CADDY_LEGACY_SNIPPET_B64="$(encode_b64 "$CADDY_LEGACY_SNIPPET")"

ssh "${SSH_OPTS[@]}" "$REMOTE" "bash -s -- '$DEST' '$SITE_ADDRESSES' '$CADDY_IMPORT_ANCHOR_B64' '$CADDY_PATCH_SNIPPET_B64' '$CADDY_LEGACY_SNIPPET_B64'" <<'REMOTE_DEPLOY'
set -euo pipefail
set -f
umask 027
DEST="$1"
SITE_ADDRESSES_CSV="$2"
CADDY_IMPORT_ANCHOR="$(printf '%s' "$3" | base64 -d)"
CADDY_PATCH_SNIPPET="$(printf '%s' "$4" | base64 -d)"
LEGACY_SNIPPET="$(printf '%s' "$5" | base64 -d)"
STAGE_DIR="$HOME/scribe-deploy-stage"
CADDYFILE=/etc/caddy/Caddyfile
ROUTE_FILE=/etc/caddy/scribe-route.caddy
ROUTE_IMPORT='import /etc/caddy/scribe-route.caddy'
CADDY_DIRTY=0
LEGACY_SNIPPET_EXISTED=0
ROUTE_FILE_EXISTED=0

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

rollback_caddy() {
    if [ "$ROUTE_FILE_EXISTED" -eq 1 ] && [ -f "$STAGE_DIR/scribe-route.caddy.bak" ]; then
        sudo -n tee "$ROUTE_FILE" < "$STAGE_DIR/scribe-route.caddy.bak" >/dev/null || true
    else
        sudo -n rm -f "$ROUTE_FILE" || true
    fi
    if [ -n "$LEGACY_SNIPPET" ]; then
        if [ "$LEGACY_SNIPPET_EXISTED" -eq 1 ] && [ -f "$STAGE_DIR/scribe.caddy.bak" ]; then
            sudo -n tee "$LEGACY_SNIPPET" < "$STAGE_DIR/scribe.caddy.bak" >/dev/null || true
        else
            sudo -n rm -f "$LEGACY_SNIPPET" || true
        fi
    fi
    if [ -f "$STAGE_DIR/Caddyfile.bak" ]; then
        sudo -n tee "$CADDYFILE" < "$STAGE_DIR/Caddyfile.bak" >/dev/null || true
    fi
    CADDY_DIRTY=0
}

cleanup_remote() {
    local rc=$?
    trap - EXIT
    if [ "${CADDY_DIRTY:-0}" -eq 1 ]; then
        echo "ERROR: deployment failed; restoring previous Caddy configuration" >&2 || true
        rollback_caddy || true
    fi
    rm -rf "$STAGE_DIR" || true
    exit "$rc"
}
trap cleanup_remote EXIT

DEPLOY_USER="$(id -un)"
sudo -n true || fail "passwordless sudo is required"
id -u scribe >/dev/null 2>&1 || fail "scribe system user is missing; run deploy/provision.sh first"
sudo -n test -f /etc/scribe/.env || fail "/etc/scribe/.env is missing; run deploy/provision.sh first"
sudo -n test -d "$DEST" || fail "$DEST is missing; run deploy/provision.sh first"

PYTHON_BIN=""
for candidate in /usr/bin/python3.12 /usr/bin/python3 /usr/local/bin/python3.12 /usr/local/bin/python3 python3.12 python3 python3.13 python3.14; do
    case "$candidate" in
        /*) [ -x "$candidate" ] || continue; py="$candidate" ;;
        *) py="$(command -v "$candidate" 2>/dev/null || true)"; [ -n "$py" ] || continue ;;
    esac
    if "$py" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' >/dev/null 2>&1; then
        PYTHON_BIN="$py"
        break
    fi
done
[ -n "$PYTHON_BIN" ] || fail "Python >=3.12 is required on the remote host"

if command -v uv >/dev/null 2>&1; then
    UV_BIN="$(command -v uv)"
elif [ -x "$HOME/.local/bin/uv" ]; then
    UV_BIN="$HOME/.local/bin/uv"
else
    fail "uv is missing on the remote host; run deploy/provision.sh first"
fi
[ -x "$UV_BIN" ] || fail "uv is not executable on the remote host"

CADDY_BIN="$(command -v caddy 2>/dev/null || true)"
if [ -z "$CADDY_BIN" ]; then
    for p in /usr/sbin/caddy /usr/bin/caddy /sbin/caddy; do
        if sudo -n test -x "$p"; then
            CADDY_BIN="$p"
            break
        fi
    done
fi
[ -n "$CADDY_BIN" ] || fail "caddy binary not found on the remote host"
command -v curl >/dev/null 2>&1 || fail "curl is required on the remote host"

# Use the preflighted Python and forbid uv from downloading another interpreter.
export UV_PYTHON="$PYTHON_BIN"
export UV_PYTHON_DOWNLOADS=never
export UV_PYTHON_PREFERENCE=only-system

echo "Syncing backend dependencies..."
(
    cd "$DEST/server"
    "$UV_BIN" sync --frozen --no-dev
)

# The runtime scribe user must be able to read/execute app files while the
# deploy user keeps ownership. Reapply group read/traverse and drop world bits.
sudo -n chgrp -Rh scribe "$DEST"
sudo -n chmod -R g+rX,o-rwx "$DEST"
sudo -n -u scribe "$DEST/server/.venv/bin/python" -c 'import sys' >/dev/null \
    || fail "the created virtualenv Python is not executable by the scribe user; verify that the preflighted Python path is system-accessible"

echo "Running database migrations as scribe..."
sudo -n -u scribe bash -c '
set -euo pipefail
set -a
. /etc/scribe/.env
set +a
cd "$1"
exec .venv/bin/alembic upgrade head
' bash "$DEST/server"

# Install the rendered unit and copy the internal-CA root into the static web root.
sudo -n install -m 644 "$STAGE_DIR/scribe.service" /etc/systemd/system/scribe.service
sudo -n systemctl daemon-reload

ROOT_CERT_SRC=/var/lib/caddy/.local/share/caddy/pki/authorities/local/root.crt
if sudo -n test -f "$ROOT_CERT_SRC"; then
    sudo -n install -m 644 -o "$DEPLOY_USER" -g scribe \
        "$ROOT_CERT_SRC" "$DEST/web/dist/root.crt"
    echo "root.crt: installed"
else
    echo "warning: caddy root CA not found at $ROOT_CERT_SRC; skipping root.crt copy" >&2
fi

# Caddy: back up, insert the Scribe route into the covering HTTPS site block,
# install the route fragment, and optionally remove a configured legacy snippet.
# Validation failure restores all mutated files.
sudo -n test -f "$CADDYFILE" || fail "/etc/caddy/Caddyfile is missing"

# Determine the strictest group ownership compatible with the Caddy service
# for the secret-bearing route file before mutating any Caddy files: the
# service group when set, the service user's primary group otherwise, and
# root when the service runs as root or unspecified.
CADDY_SVC_USER="$(systemctl show caddy.service -p User --value 2>/dev/null || true)"
CADDY_SVC_GROUP="$(systemctl show caddy.service -p Group --value 2>/dev/null || true)"
if [ -z "$CADDY_SVC_USER" ] || [ "$CADDY_SVC_USER" = "root" ]; then
    ROUTE_GROUP="root"
elif [ -n "$CADDY_SVC_GROUP" ]; then
    ROUTE_GROUP="$CADDY_SVC_GROUP"
else
    ROUTE_GROUP="$(id -gn "$CADDY_SVC_USER" 2>/dev/null || true)"
fi
[ -n "$ROUTE_GROUP" ] \
    || fail "cannot determine the Caddy service group for the secret-bearing route file"
case "$ROUTE_GROUP" in
    *[!A-Za-z0-9._-]*)
        fail "Caddy service group name has unsupported characters; refusing to install the secret-bearing route file"
        ;;
esac
getent group "$ROUTE_GROUP" >/dev/null 2>&1 \
    || fail "Caddy service group does not exist; cannot install the secret-bearing route file"

# Generate/migrate SCRIBE_PROXY_TOKEN in /etc/scribe/.env exactly once,
# validate its format, and substitute it into the staged route. The token is
# never printed, never passed in argv, and never written to logs.
sudo -n "$PYTHON_BIN" - /etc/scribe/.env "$STAGE_DIR/scribe.caddy" <<'PROXY_TOKEN_PY'
import os
import re
import secrets
import sys
from pathlib import Path

KEY = "SCRIBE_PROXY_TOKEN"
TOKEN_RE = re.compile(r"[A-Za-z0-9._~-]{32,128}")
PLACEHOLDER_RE = re.compile(r"__[A-Z0-9_]+__")
PROXY_PLACEHOLDER = "__SCRIBE_PROXY_TOKEN__"


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def unquote(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
        return raw[1:-1]
    return raw


def effective_token(text: str) -> str:
    # The last assignment wins, matching shell/systemd env semantics —
    # including an empty last assignment, which means effectively no token.
    value = ""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(KEY + "="):
            value = unquote(stripped[len(KEY) + 1:].strip())
    return value


env_path = Path(sys.argv[1])
route_path = Path(sys.argv[2])

text = env_path.read_text()
token = effective_token(text)
if not token:
    # Exactly-once migration for legacy env files: generate one token and
    # normalize all assignment lines to it (or append the key), so duplicate
    # assignments cannot diverge between backend and Caddy; every other line
    # is preserved byte-for-byte.
    token = secrets.token_hex(32)
    out = []
    saw_key = False
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith(KEY + "="):
            saw_key = True
            out.append(f"{KEY}={token}\n")
        else:
            out.append(line)
    if not saw_key:
        if text and not text.endswith("\n"):
            out.append("\n")
        out.append(f"{KEY}={token}\n")
    env_path.write_text("".join(out))
    print("proxy token: generated once in /etc/scribe/.env (not shown)")

if not TOKEN_RE.fullmatch(token):
    fail(
        "SCRIBE_PROXY_TOKEN in /etc/scribe/.env has an unsupported format; "
        "use 32-128 characters from the set [A-Za-z0-9._~-]. "
        "Fix the file as root; the token is never printed."
    )

content = route_path.read_text()
others = [m for m in PLACEHOLDER_RE.findall(content) if m != PROXY_PLACEHOLDER]
if others:
    fail("unreplaced placeholder in rendered scribe.caddy before proxy token substitution")
if PROXY_PLACEHOLDER not in content:
    fail("proxy token placeholder missing in rendered scribe.caddy")
content = content.replace(PROXY_PLACEHOLDER, token)
# No template placeholder may survive substitution; excise the token itself
# first so a token containing uppercase/underscore runs is not misfound.
survivors = PLACEHOLDER_RE.findall(content.replace(token, ""))
if survivors:
    fail("unreplaced placeholder survived proxy token substitution in rendered scribe.caddy")
# Tighten permissions before writing the secret so the token never exists in
# a world-readable file.
os.chmod(route_path, 0o600)
route_path.write_text(content)
print("proxy token: injected into the staged Caddy route (not shown)")
PROXY_TOKEN_PY

sudo -n cat "$CADDYFILE" > "$STAGE_DIR/Caddyfile.bak"
if sudo -n test -f "$ROUTE_FILE"; then
    ROUTE_FILE_EXISTED=1
    sudo -n cat "$ROUTE_FILE" > "$STAGE_DIR/scribe-route.caddy.bak"
fi
if [ -n "$LEGACY_SNIPPET" ] && sudo -n test -f "$LEGACY_SNIPPET"; then
    LEGACY_SNIPPET_EXISTED=1
    sudo -n cat "$LEGACY_SNIPPET" > "$STAGE_DIR/scribe.caddy.bak"
fi

sudo -n cat "$CADDYFILE" > "$STAGE_DIR/Caddyfile.orig"
cp "$STAGE_DIR/Caddyfile.orig" "$STAGE_DIR/Caddyfile.new"

"$PYTHON_BIN" - "$STAGE_DIR/Caddyfile.new" "$SITE_ADDRESSES_CSV" "$CADDY_IMPORT_ANCHOR" "$CADDY_PATCH_SNIPPET" <<'CADDY_ROUTE_PY'
import re
import sys
from pathlib import Path

path = Path(sys.argv[1])
targets = [item.strip() for item in sys.argv[2].split(",") if item.strip()]
import_anchor = sys.argv[3].strip()
patch_snippet = sys.argv[4].strip()
import_line = "import /etc/caddy/scribe-route.caddy"


def patch_shared_csp(lines: list[str], snippet_name: str) -> None:
    """Optionally keep a shared snippet's CSP off the HTTPS /scribe tree.

    Some existing Caddyfiles apply a restrictive application CSP from a shared
    snippet. Deferral ordering can make that outer policy win over the Scribe
    fragment, so the CSP must be conditional at the source when the operator
    opts into this compatibility patch. Plain-HTTP /scribe still receives the
    shared CSP because Scribe is intentionally not mounted there.
    """
    if not snippet_name:
        return
    if any(line.strip().startswith("@not_scribe_path ") for line in lines):
        return

    header_name = snippet_name if snippet_name.startswith("(") else f"({snippet_name})"
    snippet_header = f"{header_name} {{"
    snippet_start = None
    for index, line in enumerate(lines):
        if line.strip() == snippet_header:
            snippet_start = index
            break
    if snippet_start is None:
        raise SystemExit(f"the Caddyfile does not contain the configured {header_name} snippet")

    depth = lines[snippet_start].count("{") - lines[snippet_start].count("}")
    snippet_end = None
    for index in range(snippet_start + 1, len(lines)):
        depth += lines[index].count("{") - lines[index].count("}")
        if depth == 0:
            snippet_end = index
            break
    if snippet_end is None:
        raise SystemExit(f"unterminated {header_name} snippet in Caddyfile")

    header_start = None
    for index in range(snippet_start + 1, snippet_end):
        if lines[index].strip() == "header {":
            header_start = index
            break
    if header_start is None:
        raise SystemExit(f"the {header_name} snippet does not contain the expected header block")

    depth = lines[header_start].count("{") - lines[header_start].count("}")
    header_end = None
    csp_index = None
    csp_value = None
    csp_re = re.compile(r'^\s*Content-Security-Policy\s+("(?:[^"\\]|\\.)*")\s*$')
    for index in range(header_start + 1, len(lines)):
        match = csp_re.match(lines[index].rstrip("\n"))
        if match:
            csp_index = index
            csp_value = match.group(1)
        depth += lines[index].count("{") - lines[index].count("}")
        if depth == 0:
            header_end = index
            break
    if header_end is None or csp_index is None or csp_value is None:
        raise SystemExit(f"could not find a CSP line in the {header_name} header block")

    del lines[csp_index]
    indent = lines[header_start][: len(lines[header_start]) - len(lines[header_start].lstrip())]
    patch_lines = [
        f"{indent}@not_scribe_path not path /scribe /scribe/*\n",
        f"{indent}@scribe_http {{\n",
        f"{indent}\tpath /scribe /scribe/*\n",
        f"{indent}\tprotocol http\n",
        f"{indent}}}\n",
        "\n",
        f"{indent}header @not_scribe_path >Content-Security-Policy {csp_value}\n",
        f"{indent}header @scribe_http >Content-Security-Policy {csp_value}\n",
        "\n",
    ]
    lines[header_start:header_start] = patch_lines


def normalize_host(token: str) -> str:
    value = token.strip()
    for scheme in ("https://", "http://"):
        if value.startswith(scheme):
            value = value[len(scheme):]
    if value.count(":") == 1:
        value = value.split(":", 1)[0]
    return value


def site_hosts(header: str) -> list[str]:
    return [normalize_host(part) for part in header.split(",") if part.strip()]


lines = path.read_text().splitlines(keepends=True)
lines = [line for line in lines if line.strip() != import_line]
patch_shared_csp(lines, patch_snippet)
if not targets:
    raise SystemExit("SCRIBE_SITE_ADDRESSES is empty")

block_start = None
for index, line in enumerate(lines):
    stripped = line.strip()
    if not stripped.endswith("{") or stripped.startswith("("):
        continue
    hosts = site_hosts(stripped[:-1])
    if hosts and all(host in hosts for host in targets):
        block_start = index
        break
if block_start is None:
    raise SystemExit(
        "no Caddy HTTPS site block covers all SCRIBE_SITE_ADDRESSES; "
        "add the hosts to the existing HTTPS site or fix deploy/.env"
    )

depth = lines[block_start].count("{") - lines[block_start].count("}")
block_end = None
for index in range(block_start + 1, len(lines)):
    depth += lines[index].count("{") - lines[index].count("}")
    if depth == 0:
        block_end = index
        break
if block_end is None:
    raise SystemExit("unterminated Caddy site block")

insert_at = None
indent = "\t"
for index in range(block_start + 1, block_end):
    if lines[index].strip():
        indent = lines[index][: len(lines[index]) - len(lines[index].lstrip())]
        break

if import_anchor:
    for index in range(block_start + 1, block_end):
        if lines[index].strip() == import_anchor:
            # Keep the managed route visually anchored to the configured import.
            # Actual route precedence comes from the handle matchers; any CSP
            # interaction is handled by patch_shared_csp above when enabled.
            insert_at = index
            indent = lines[index][: len(lines[index]) - len(lines[index].lstrip())]
            break
    if insert_at is None:
        raise SystemExit(
            "the covering Caddy site block does not contain the configured "
            f"SCRIBE_CADDY_IMPORT_ANCHOR line: {import_anchor}"
        )
else:
    # Put the route first by default: handle blocks are mutually exclusive, so
    # a later catch-all application handler must not shadow /scribe.
    insert_at = block_start + 1

lines.insert(insert_at, f"{indent}{import_line}\n")
path.write_text("".join(lines))
CADDY_ROUTE_PY

CADDY_DIRTY=1
if ! cmp -s "$STAGE_DIR/Caddyfile.orig" "$STAGE_DIR/Caddyfile.new"; then
    sudo -n tee "$CADDYFILE" < "$STAGE_DIR/Caddyfile.new" >/dev/null
fi
# The route file carries the proxy token: install it not world-readable,
# owned root:<effective-caddy-group> so only root and the Caddy service can read it.
sudo -n install -m 0640 -o root -g "$ROUTE_GROUP" "$STAGE_DIR/scribe.caddy" "$ROUTE_FILE"
if [ -n "$LEGACY_SNIPPET" ]; then
    sudo -n rm -f "$LEGACY_SNIPPET"
fi

if ! sudo -n "$CADDY_BIN" validate --config "$CADDYFILE" --adapter caddyfile >"$STAGE_DIR/caddy-validate.log" 2>&1; then
    echo "ERROR: Caddy configuration validation failed; restoring previous configuration" >&2
    # Print the validation log only after redacting the exact proxy token;
    # raw validation output may otherwise echo the secret-bearing route.
    sudo -n "$PYTHON_BIN" - /etc/scribe/.env "$STAGE_DIR/caddy-validate.log" <<'REDACT_PY' || true
import sys
from pathlib import Path

KEY = "SCRIBE_PROXY_TOKEN"
env_text = Path(sys.argv[1]).read_text()
token = ""
for line in env_text.splitlines():
    stripped = line.strip()
    if stripped.startswith(KEY + "="):
        # The last assignment wins — the same token view the backend sees.
        raw = stripped[len(KEY) + 1:].strip()
        if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
            raw = raw[1:-1]
        token = raw
log_text = Path(sys.argv[2]).read_text(errors="replace")
if token:
    log_text = log_text.replace(token, "[redacted]")
sys.stderr.write(log_text)
REDACT_PY
    rollback_caddy
    exit 1
fi
CADDY_DIRTY=0

sudo -n systemctl reload caddy
echo "caddy: reloaded"

sudo -n systemctl enable scribe.service >/dev/null
sudo -n systemctl restart scribe.service

if ! sudo -n systemctl is-active --quiet scribe.service; then
    echo "ERROR: scribe.service is not active after restart" >&2
    sudo -n systemctl --no-pager --lines=0 status scribe.service >&2 || true
    exit 1
fi

health_ok=0
attempt=0
while [ "$attempt" -lt 30 ]; do
    if HEALTH_BODY="$(curl -fsS --max-time 2 http://127.0.0.1:8765/api/healthz 2>/dev/null)"; then
        if printf '%s' "$HEALTH_BODY" | grep -Eq '"status"[[:space:]]*:[[:space:]]*"ok"'; then
            health_ok=1
            break
        fi
    fi
    attempt=$((attempt + 1))
    sleep 1
done
if [ "$health_ok" -ne 1 ]; then
    fail "local backend health check did not return status ok"
fi
echo "scribe.service: active"
echo "health: ok"
REMOTE_DEPLOY

REMOTE_STAGE_CREATED=0

if [ -n "$LLM_KEY_FILE" ]; then
    if cat "$LLM_KEY_FILE" | ssh "${SSH_OPTS[@]}" "$REMOTE" \
        "sudo -n -u scribe bash -c 'set -euo pipefail; set -a; . /etc/scribe/.env; set +a; cd \"$DEST/server\"; exec .venv/bin/scribe set-llm-key' >/dev/null"; then
        echo "llm key: installed from SCRIBE_LLM_KEY_FILE"
    else
        fail "failed to install the LLM key from SCRIBE_LLM_KEY_FILE (secret not shown)"
    fi
else
    echo "llm key: not installed (SCRIBE_LLM_KEY_FILE is not set)"
    echo "Install it later by piping the key through stdin, for example:"
    echo "  ssh $REMOTE \"sudo -n -u scribe bash -c 'set -a; . /etc/scribe/.env; set +a; cd $DEST/server; exec .venv/bin/scribe set-llm-key'\" < /path/to/keyfile"
fi

echo "Deployed Scribe to $REMOTE:$DEST"
