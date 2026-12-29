#!/usr/bin/env bash
# One-time, idempotent provisioning of the app server for Scribe.
# Creates the scribe system user, PostgreSQL role/databases, /etc/scribe/.env
# (secrets generated on the server), directories, and the systemd unit.
# It does not start Scribe or activate the Caddy route; deploy.sh does that.
set -euo pipefail
set -f

DEPLOY_DIR="$(cd "$(dirname "$0")" && pwd)"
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

derive_allowed_hosts() {
    local sites="$1"
    local result="127.0.0.1,localhost,::1"
    local item=""
    local old_ifs="$IFS"
    IFS=','
    for item in $sites; do
        IFS="$old_ifs"
        case ",$result," in
            *",$item,"*) ;;
            *) result="$result,$item" ;;
        esac
    done
    IFS="$old_ifs"
    printf '%s' "$result"
}

validate_allowed_hosts() {
    local value="$1"
    case "$value" in
        *[!A-Za-z0-9.,:_-]*) fail "SCRIBE_ALLOWED_HOSTS must be comma-separated hosts without spaces or unsupported characters" ;;
    esac
}

validate_env_value() {
    local name="$1"
    local value="$2"
    [ -n "$value" ] || return 0
    case "$value" in
        *[[:space:]]*|*\"*|*\'*|*\\*|*"<"*|*">"*)
            fail "$name must not contain whitespace, quotes, backslashes, or placeholder brackets"
            ;;
    esac
}

DEST="$(validate_dest "$DEST_INPUT")"
SITE_ADDRESSES="$(normalize_site_addresses "$SITE_ADDRESSES_RAW")"
TRUSTED_SUBNETS="$(normalize_trusted_subnets "$TRUSTED_SUBNETS_RAW")"

if [ -n "${SCRIBE_ALLOWED_HOSTS:-}" ]; then
    validate_allowed_hosts "$SCRIBE_ALLOWED_HOSTS"
    ALLOWED_HOSTS="$SCRIBE_ALLOWED_HOSTS"
else
    ALLOWED_HOSTS="$(derive_allowed_hosts "$SITE_ADDRESSES")"
fi

STT_BASE_URL="${SCRIBE_STT_BASE_URL:-}"
STT_MODEL="${SCRIBE_STT_MODEL:-gigaam-v4}"
LLM_BASE_URL="${SCRIBE_LLM_BASE_URL:-https://api.deepseek.com}"
LLM_MODEL="${SCRIBE_LLM_MODEL:-deepseek-v4-pro}"
validate_env_value "SCRIBE_STT_BASE_URL" "$STT_BASE_URL"
validate_env_value "SCRIBE_STT_MODEL" "$STT_MODEL"
validate_env_value "SCRIBE_LLM_BASE_URL" "$LLM_BASE_URL"
validate_env_value "SCRIBE_LLM_MODEL" "$LLM_MODEL"

# Local tooling and noninteractive SSH/sudo preflight.
command -v ssh >/dev/null 2>&1 || fail "ssh is required locally"
command -v scp >/dev/null 2>&1 || fail "scp is required locally"
command -v sed >/dev/null 2>&1 || fail "sed is required locally"

SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10)
if ! ssh "${SSH_OPTS[@]}" "$REMOTE" 'sudo -n true' </dev/null; then
    fail "cannot reach '$REMOTE' with noninteractive ssh and passwordless sudo. Check ~/.ssh/config, authenticate once interactively, and verify NOPASSWD sudo for the deploy user."
fi

STAGE="$(mktemp -d)"
REMOTE_STAGE="scribe-provision"
REMOTE_STAGE_CREATED=0
cleanup_local() {
    local rc=$?
    trap - EXIT
    rm -rf "$STAGE"
    if [ "${REMOTE_STAGE_CREATED:-0}" -eq 1 ]; then
        ssh "${SSH_OPTS[@]}" "$REMOTE" "rm -rf ~/$REMOTE_STAGE" </dev/null >/dev/null 2>&1 || true
    fi
    exit "$rc"
}
trap cleanup_local EXIT

# Render the service unit for the configured destination path.
sed -e "s|__SCRIBE_DEST__|${DEST}|g" "$DEPLOY_DIR/scribe.service" > "$STAGE/scribe.service"
if grep -Eq '__[A-Z0-9_]+__' "$STAGE/scribe.service"; then
    fail "unreplaced placeholder in rendered scribe.service"
fi

quote_conf() {
    printf "'%s'" "$1"
}
{
    printf 'DEST=%s\n' "$(quote_conf "$DEST")"
    printf 'SITE_ADDRESSES=%s\n' "$(quote_conf "$SITE_ADDRESSES")"
    printf 'TRUSTED_SUBNETS=%s\n' "$(quote_conf "$TRUSTED_SUBNETS")"
    printf 'ALLOWED_HOSTS=%s\n' "$(quote_conf "$ALLOWED_HOSTS")"
    printf 'STT_BASE_URL=%s\n' "$(quote_conf "$STT_BASE_URL")"
    printf 'STT_MODEL=%s\n' "$(quote_conf "$STT_MODEL")"
    printf 'LLM_BASE_URL=%s\n' "$(quote_conf "$LLM_BASE_URL")"
    printf 'LLM_MODEL=%s\n' "$(quote_conf "$LLM_MODEL")"
} > "$STAGE/provision.conf"

ssh "${SSH_OPTS[@]}" "$REMOTE" "rm -rf ~/$REMOTE_STAGE && mkdir -m 700 ~/$REMOTE_STAGE" </dev/null
REMOTE_STAGE_CREATED=1
scp "${SSH_OPTS[@]}" "$STAGE/scribe.service" "$STAGE/provision.conf" \
    "$REMOTE:$REMOTE_STAGE/" </dev/null

ssh "${SSH_OPTS[@]}" "$REMOTE" 'bash -s' <<'REMOTE_SCRIPT'
set -euo pipefail
set -f
umask 027

STAGE_DIR="$HOME/scribe-provision"
cleanup_remote() {
    local rc=$?
    trap - EXIT
    rm -rf "$STAGE_DIR" || true
    exit "$rc"
}
trap cleanup_remote EXIT

# shellcheck disable=SC1091
. "$STAGE_DIR/provision.conf"

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

sudo -n true || fail "passwordless sudo is required for the deploy user"

# Preflight PostgreSQL before creating anything.
systemctl is-active --quiet postgresql || fail "postgresql.service is not active"
sudo -n -u postgres psql -tAc 'SELECT 1' >/dev/null \
    || fail "cannot run psql as the postgres user via sudo -n -u postgres"

# Prefer an existing Python >=3.12; never let uv download Python into an
# inaccessible home.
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
[ -n "$PYTHON_BIN" ] \
    || fail "Python >=3.12 is required on the remote host; install it before provisioning (uv will not download Python into an inaccessible home)"
echo "python: $("$PYTHON_BIN" --version 2>&1)"

# Caddy binary and baseline validation preflight.
CADDY_BIN="$(command -v caddy 2>/dev/null || true)"
if [ -z "$CADDY_BIN" ]; then
    for p in /usr/sbin/caddy /usr/bin/caddy /sbin/caddy; do
        if sudo -n test -x "$p"; then
            CADDY_BIN="$p"
            break
        fi
    done
fi
[ -n "$CADDY_BIN" ] || fail "caddy binary not found; install Caddy before provisioning"
systemctl is-active --quiet caddy || fail "caddy.service is not active"
sudo -n test -f /etc/caddy/Caddyfile || fail "/etc/caddy/Caddyfile not found"
sudo -n "$CADDY_BIN" validate --config /etc/caddy/Caddyfile --adapter caddyfile >/dev/null 2>&1 \
    || fail "existing /etc/caddy/Caddyfile does not validate; fix Caddy before provisioning"

# The path-mounted deployment reuses the existing primary Caddy HTTPS site.
# No additional public port is opened or claimed by provisioning.
# Preflight uv; install for the SSH deploy user only if missing.
if command -v uv >/dev/null 2>&1; then
    UV_BIN="$(command -v uv)"
elif [ -x "$HOME/.local/bin/uv" ]; then
    UV_BIN="$HOME/.local/bin/uv"
else
    command -v curl >/dev/null 2>&1 || fail "uv is missing and curl is unavailable to install it"
    echo "uv: not found; installing into $HOME/.local/bin for $(id -un)"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    UV_BIN="$HOME/.local/bin/uv"
fi
[ -x "$UV_BIN" ] || fail "uv is not available after installation"
"$UV_BIN" --version
export UV_PYTHON="$PYTHON_BIN"
export UV_PYTHON_DOWNLOADS=never
export UV_PYTHON_PREFERENCE=only-system

# Dedicated system user (created once; never forcibly change an existing user).
if ! getent group scribe >/dev/null 2>&1; then
    sudo -n groupadd -r scribe
fi
if ! id -u scribe >/dev/null 2>&1; then
    NOLOGIN="$(command -v nologin || true)"
    [ -n "$NOLOGIN" ] || NOLOGIN=/sbin/nologin
    sudo -n useradd -r -M -d /srv/scribe -g scribe -s "$NOLOGIN" scribe
fi
id -u scribe >/dev/null 2>&1 || fail "could not create system user scribe"
if ! id -Gn scribe | tr ' ' '\n' | grep -qx scribe; then
    sudo -n usermod -a -G scribe scribe
fi
if ! sudo -n -u scribe "$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' >/dev/null 2>&1; then
    fail "selected Python ($PYTHON_BIN) is not executable by the scribe user; install system Python >=3.12 (do not rely on a Python under the deploy user's home)"
fi

DEPLOY_USER="$(id -un)"
sudo -n install -d -m 0700 -o scribe -g scribe /etc/scribe
sudo -n install -d -m 2750 -o "$DEPLOY_USER" -g scribe /srv/scribe
sudo -n install -d -m 2750 -o "$DEPLOY_USER" -g scribe "$DEST"
sudo -n install -d -m 2750 -o "$DEPLOY_USER" -g scribe \
    "$DEST/server" "$DEST/web" "$DEST/web/dist" "$DEST/deploy"
sudo -n install -d -m 0755 -o root -g root /etc/caddy/Caddyfile.d

# /etc/scribe/.env: create only if absent; preserve an existing file
# byte-for-byte except for the exactly-once SCRIBE_PROXY_TOKEN migration below.
ENV_FILE=/etc/scribe/.env
ENV_CREATED=0
DBPASS=""
if ! sudo -n test -f "$ENV_FILE"; then
    DBPASS="$("$PYTHON_BIN" -c 'import secrets; print(secrets.token_hex(24))')"
    FERNET_KEY="$("$PYTHON_BIN" -c 'import base64, os; print(base64.urlsafe_b64encode(os.urandom(32)).decode())')"
    {
        printf 'SCRIBE_DATABASE_URL=postgresql+asyncpg://scribe:%s@127.0.0.1:5432/scribe\n' "$DBPASS"
        printf 'SCRIBE_SECRET_KEY=%s\n' "$FERNET_KEY"
        printf 'SCRIBE_HOST=127.0.0.1\n'
        printf 'SCRIBE_PORT=8765\n'
        printf 'SCRIBE_ALLOWED_HOSTS=%s\n' "$ALLOWED_HOSTS"
        if [ -n "$STT_BASE_URL" ]; then
            printf 'SCRIBE_STT_BASE_URL=%s\n' "$STT_BASE_URL"
        fi
        printf 'SCRIBE_STT_MODEL=%s\n' "$STT_MODEL"
        printf 'SCRIBE_LLM_BASE_URL=%s\n' "$LLM_BASE_URL"
        printf 'SCRIBE_LLM_MODEL=%s\n' "$LLM_MODEL"
    } | sudo -n tee "$ENV_FILE" >/dev/null
    ENV_CREATED=1
    unset FERNET_KEY
fi
sudo -n chown scribe:scribe "$ENV_FILE"
sudo -n chmod 0600 "$ENV_FILE"
sudo -n chmod 0700 /etc/scribe

# SCRIBE_PROXY_TOKEN: generate exactly once, on creation or for legacy env
# files missing a non-empty value. Existing non-empty tokens are preserved
# byte-for-byte and the token is never printed or passed in argv.
sudo -n "$PYTHON_BIN" - "$ENV_FILE" <<'PROXY_TOKEN_PY'
import secrets
import sys
from pathlib import Path

KEY = "SCRIBE_PROXY_TOKEN"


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
text = env_path.read_text()
if effective_token(text):
    print("proxy token: present (not shown)")
else:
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
PROXY_TOKEN_PY

# PostgreSQL role and databases (idempotent). Password is generated only when
# /etc/scribe/.env is newly created; existing passwords are never rotated/printed.
ROLE_EXISTS="$(sudo -n -u postgres psql -tAc "SELECT 1 FROM pg_roles WHERE rolname = 'scribe'")"
if [ -z "$ROLE_EXISTS" ]; then
    if [ "$ENV_CREATED" -eq 1 ]; then
        ROLE_PASSWORD="$DBPASS"
    else
        ROLE_PASSWORD="$(sudo -n sed -n 's|^SCRIBE_DATABASE_URL=postgresql+asyncpg://scribe:\([^@]*\)@127\.0\.0\.1:5432/scribe$|\1|p' "$ENV_FILE")"
        [ -n "$ROLE_PASSWORD" ] \
            || fail "role scribe is missing and the password cannot be read from existing /etc/scribe/.env"
        case "$ROLE_PASSWORD" in
            *[!0-9a-f]*) fail "existing /etc/scribe/.env database password is not hex; cannot recreate the role safely" ;;
        esac
    fi
    sudo -n -u postgres psql -q -v ON_ERROR_STOP=1 >/dev/null <<SQL
SET password_encryption = 'scram-sha-256';
CREATE ROLE scribe LOGIN PASSWORD '${ROLE_PASSWORD}';
SQL
    unset ROLE_PASSWORD
elif [ "$ENV_CREATED" -eq 1 ]; then
    sudo -n -u postgres psql -q -v ON_ERROR_STOP=1 >/dev/null <<SQL
SET password_encryption = 'scram-sha-256';
ALTER ROLE scribe WITH LOGIN PASSWORD '${DBPASS}';
SQL
fi
unset DBPASS

sudo -n -u postgres psql -q -v ON_ERROR_STOP=1 >/dev/null <<'SQL'
SELECT 'CREATE DATABASE scribe OWNER scribe'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'scribe')\gexec
SELECT 'CREATE DATABASE scribe_test OWNER scribe'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'scribe_test')\gexec
SQL

# Host firewall detection. We do not invent nonpersistent rules or guess a
# firewalld zone; Caddy's remote_ip allowlist is always the enforced LAN gate.
if command -v firewall-cmd >/dev/null 2>&1 && systemctl is-active --quiet firewalld 2>/dev/null; then
    echo "WARNING: firewalld is active. No firewall rules were modified; Scribe reuses the existing HTTPS port and Caddy remote_ip remains its enforced LAN restriction." >&2
elif command -v nft >/dev/null 2>&1 && { systemctl is-active --quiet nftables 2>/dev/null || sudo -n test -s /etc/nftables.conf || sudo -n test -s /etc/nftables.nft; }; then
    echo "WARNING: nftables appears present/configured. No firewall rules were changed; Caddy remote_ip enforces the Scribe LAN restriction." >&2
elif command -v iptables >/dev/null 2>&1 && systemctl is-active --quiet iptables 2>/dev/null; then
    echo "WARNING: iptables service appears active. No firewall rules were changed; Caddy remote_ip enforces the Scribe LAN restriction." >&2
else
    echo "WARNING: no persistent host firewall mechanism detected (firewalld/nftables/iptables inactive or absent); LAN restriction for Scribe is Caddy-only via remote_ip." >&2
fi

# Install the unit template (rendered destination path) and enable, but do not
# start, the service. deploy.sh owns activation.
sudo -n install -m 644 "$STAGE_DIR/scribe.service" /etc/systemd/system/scribe.service
sudo -n systemctl daemon-reload
sudo -n systemctl enable scribe.service >/dev/null

echo "Provisioning complete. Service enabled (not started). Run deploy/deploy.sh to deploy and activate."
REMOTE_SCRIPT

REMOTE_STAGE_CREATED=0
echo "Provisioned $REMOTE. Next: deploy/deploy.sh"
