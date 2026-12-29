"""Secret-safe multi-provider verification CLI (stage 024).

Modes:
- ``direct``: reconstruct the newest edited speech replica from the current
  document and verify the editor contract plus a cheap proofread smoke for
  each provider. Performs no production mutation.
- ``full``: create one retained copy per provider, switch the global LLM
  settings/key sequentially, run real worker proofreading on each copy, then
  restore the original configuration (or leave a final provider). Requires
  ``--confirm-production-mutation``.
- ``restore``: compensating restore from a mode-0600 recovery state file.

Secret handling: provider key material is read from key files and injected
into LLM calls only. It is never printed, logged, or persisted. The JSON
report is recursively scanned for exact key strings before writing.

Optional operator cookie authentication: ``SCRIBE_VERIFY_USERNAME`` and
``SCRIBE_VERIFY_PASSWORD_FILE`` are a pair. The password is read only from
a mode-0600 secret file, sent once to ``/api/auth/login``, and included in
the same exact-string redaction scan; no password, cookie, or session
material is ever printed, logged, or persisted.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
from pydantic import ValidationError

from scribe.doc.blocks import Block
from scribe.llm import editor as editor_module
from scribe.llm import proofread as proofread_module
from scribe.services.auth import (
    AuthValidationError,
    canonicalize_username,
    validate_password,
)
from scribe.services.documents import parse_blocks, validate_title
from scribe.services.settings import (
    InvalidLlmKeyError,
    LlmCredentials,
    LlmSettings,
    normalize_base_url,
    url_origin,
    validate_llm_key,
)

MAX_ERROR_DETAIL_CHARS = 200
VERIFY_ENV_PREFIX = "SCRIBE_VERIFY_"
RESTORE_KEY_ENV = "SCRIBE_VERIFY_RESTORE_KEY_FILE"
VERIFY_USERNAME_ENV = "SCRIBE_VERIFY_USERNAME"
VERIFY_PASSWORD_FILE_ENV = "SCRIBE_VERIFY_PASSWORD_FILE"
# Same bounded-read shape as the CLI password stdin (policy max 1024 UTF-8
# bytes plus room for one trailing CRLF); a read this large is rejected.
VERIFY_PASSWORD_FILE_MAX_BYTES = 1027
SMOKE_BLOCK_ID = "bsmokeaa"
TERMINAL_UTTERANCE_STATUSES = frozenset({"applied", "noop", "failed"})
IN_FLIGHT_UTTERANCE_STATUSES = frozenset({"collecting", "pending", "processing"})
_PROVIDER_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")
_PROVIDER_SLUG_RE = re.compile(r"[^A-Za-z0-9]+")

SleepFn = Callable[[float], Awaitable[None]]


class ProviderSetupError(Exception):
    """Provider profile/key setup failed; no mutation has occurred."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class VerifySetupError(Exception):
    """Run-level setup failure (missing document, bad state file, ...)."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class RestoreError(Exception):
    """Restoration failed or was impossible."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


class ReportRedactionError(Exception):
    """A loaded key string was found in the report; refuse to write it."""


class VerifyApiError(Exception):
    """The Scribe API returned an error response."""

    def __init__(self, status: int, code: str) -> None:
        self.status = status
        self.code = code
        super().__init__(code)


@dataclass(frozen=True, slots=True)
class VerifyCredentials:
    """Operator cookie-authentication credentials for the Scribe API."""

    username: str
    password: str


def _read_verify_password_file(path: Path) -> str:
    """Read the verifier password from a secret file, bounded and validated.

    Follows the CLI password-stdin pattern: bounded read, exactly one
    trailing line ending stripped (CRLF first, then a single LF or CR),
    UTF-8 decode, and the existing password policy. The password is never
    printed or persisted.
    """
    try:
        with path.open("rb") as handle:
            raw = handle.read(VERIFY_PASSWORD_FILE_MAX_BYTES)
    except OSError as exc:
        raise VerifySetupError("verify_password_file_unreadable") from exc
    if len(raw) >= VERIFY_PASSWORD_FILE_MAX_BYTES:
        raise VerifySetupError("verify_password_file_invalid")
    if raw.endswith(b"\r\n"):
        raw = raw[:-2]
    elif raw.endswith(b"\n") or raw.endswith(b"\r"):
        raw = raw[:-1]
    try:
        password = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise VerifySetupError("verify_password_file_invalid") from exc
    try:
        validate_password(password)
    except AuthValidationError as exc:
        raise VerifySetupError("verify_password_file_invalid") from exc
    return password


def load_verify_credentials(
    env: Mapping[str, str],
) -> VerifyCredentials | None:
    """Load optional operator cookie-authentication credentials.

    ``SCRIBE_VERIFY_USERNAME`` and ``SCRIBE_VERIFY_PASSWORD_FILE`` are a
    pair: exactly one set/nonempty is a classified setup error before any
    API use. Neither set means no credentials (existing behavior). The
    username is validated with the canonical username rules and never
    printed; password material is never printed.
    """
    username_raw = env.get(VERIFY_USERNAME_ENV, "").strip()
    password_file_raw = env.get(VERIFY_PASSWORD_FILE_ENV, "").strip()
    if bool(username_raw) != bool(password_file_raw):
        raise VerifySetupError("verify_auth_env_incomplete")
    if not username_raw:
        return None
    try:
        username = canonicalize_username(username_raw)
    except AuthValidationError as exc:
        raise VerifySetupError("verify_username_invalid") from exc
    path = Path(password_file_raw).expanduser()
    if not path.is_file():
        raise VerifySetupError("verify_password_file_missing")
    if os.name == "posix":
        try:
            mode = path.stat().st_mode
        except OSError as exc:
            raise VerifySetupError("verify_password_file_unreadable") from exc
        if mode & 0o077:
            raise VerifySetupError("verify_password_file_permissions")
    password = _read_verify_password_file(path)
    return VerifyCredentials(username=username, password=password)


@dataclass(frozen=True, slots=True)
class ProviderProfile:
    name: str
    base_url: str
    model: str
    key_file: Path

    @property
    def origin(self) -> str:
        return url_origin(self.base_url)


def _env_name(provider: str, suffix: str) -> str:
    # Non-alphanumeric characters become ``_`` (documented slug shape), so a
    # provider named ``alpha-beta`` uses ``SCRIBE_VERIFY_ALPHA_BETA_*``.
    slug = _PROVIDER_SLUG_RE.sub("_", provider).strip("_").upper()
    return f"{VERIFY_ENV_PREFIX}{slug}_{suffix}"


def load_provider_profiles(
    names: Sequence[str], env: Mapping[str, str]
) -> list[ProviderProfile]:
    profiles: list[ProviderProfile] = []
    seen: set[str] = set()
    for raw_name in names:
        name = _PROVIDER_NAME_RE.sub("-", raw_name.strip()).strip("-")
        if not name or name.lower() in seen:
            raise ProviderSetupError("invalid_provider_name")
        seen.add(name.lower())
        base_url = env.get(_env_name(name, "BASE_URL"), "").strip()
        model = env.get(_env_name(name, "MODEL"), "").strip()
        key_file = env.get(_env_name(name, "KEY_FILE"), "").strip()
        if not base_url or not model or not key_file:
            raise ProviderSetupError("provider_profile_incomplete")
        try:
            normalized = normalize_base_url(base_url, required=True)
        except ValueError as exc:
            raise ProviderSetupError("provider_base_url_invalid") from exc
        path = Path(key_file).expanduser()
        if not path.is_file():
            raise ProviderSetupError("provider_key_file_missing")
        profiles.append(
            ProviderProfile(
                name=name,
                base_url=normalized,
                model=model,
                key_file=path,
            )
        )
    return profiles


def read_key_file(path: Path) -> str:
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ProviderSetupError("provider_key_file_unreadable") from exc
    try:
        return validate_llm_key(raw)
    except InvalidLlmKeyError as exc:
        raise ProviderSetupError("provider_key_invalid") from exc


def read_provider_key(profile: ProviderProfile) -> str:
    return read_key_file(profile.key_file)


def build_provider_settings(
    current: LlmSettings,
    profile: ProviderProfile,
    *,
    max_tokens: int,
    timeout_s: int,
) -> LlmSettings:
    """Override only endpoint/model/limits; preserve prompt/temperature/context."""
    data = current.model_dump()
    data["base_url"] = profile.base_url
    data["model"] = profile.model
    data["max_tokens"] = max_tokens
    data["timeout_s"] = timeout_s
    return LlmSettings.model_validate(data)


def _error_code(response: httpx.Response) -> str:
    try:
        data = response.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        return f"http_{response.status_code}"
    if isinstance(data, Mapping):
        detail = data.get("detail")
        if isinstance(detail, Mapping):
            code = detail.get("code")
            if isinstance(code, str) and code:
                return code
    return f"http_{response.status_code}"


class VerifyApiClient:
    """Minimal async client for the Scribe REST API used by the verifier."""

    def __init__(
        self,
        base_url: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=base_url, transport=transport, timeout=timeout_s, follow_redirects=False
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def login(self, username: str, password: str) -> None:
        """Authenticate once; the cookie jar retains ``scribe_session``.

        Non-GET handling in ``_request`` already sends ``X-Scribe: 1`` and
        the JSON content type; the normal httpx cookie jar reuses the
        session cookie on subsequent API calls.
        """
        await self._request(
            "POST",
            "/api/auth/login",
            json_body={"username": username, "password": password},
        )

    async def _request(
        self, method: str, path: str, *, json_body: Any | None = None
    ) -> httpx.Response:
        headers: dict[str, str] = {}
        if method != "GET":
            headers["X-Scribe"] = "1"
            headers["Content-Type"] = "application/json"
        response = await self._client.request(
            method, path, json=json_body, headers=headers
        )
        if response.status_code >= 400:
            raise VerifyApiError(response.status_code, _error_code(response))
        return response

    async def get_settings(self) -> dict[str, Any]:
        response = await self._request("GET", "/api/settings")
        data = response.json()
        if not isinstance(data, dict):
            raise VerifyApiError(response.status_code, "invalid_settings_payload")
        return data

    async def put_settings(self, llm: Mapping[str, Any]) -> dict[str, Any]:
        response = await self._request(
            "PUT", "/api/settings", json_body={"llm": dict(llm)}
        )
        data = response.json()
        if not isinstance(data, dict):
            raise VerifyApiError(response.status_code, "invalid_settings_payload")
        return data

    async def put_key(self, api_key: str) -> dict[str, Any]:
        response = await self._request(
            "PUT", "/api/settings/llm-key", json_body={"api_key": api_key}
        )
        data = response.json()
        if not isinstance(data, dict):
            raise VerifyApiError(response.status_code, "invalid_key_status")
        return data

    async def delete_key(self) -> dict[str, Any]:
        response = await self._request("DELETE", "/api/settings/llm-key")
        data = response.json()
        if not isinstance(data, dict):
            raise VerifyApiError(response.status_code, "invalid_key_status")
        return data

    async def list_documents(self) -> list[dict[str, Any]]:
        response = await self._request("GET", "/api/documents")
        data = response.json()
        if not isinstance(data, list):
            raise VerifyApiError(response.status_code, "invalid_documents_payload")
        return [row for row in data if isinstance(row, dict)]

    async def get_document(self, doc_id: int) -> dict[str, Any]:
        response = await self._request("GET", f"/api/documents/{doc_id}")
        data = response.json()
        if not isinstance(data, dict):
            raise VerifyApiError(response.status_code, "invalid_document_payload")
        return data

    async def export_markdown(self, doc_id: int) -> str:
        response = await self._request("GET", f"/api/documents/{doc_id}/export")
        return response.text

    async def import_document(
        self, *, filename: str, content: str, title: str
    ) -> dict[str, Any]:
        response = await self._request(
            "POST",
            "/api/documents/import",
            json_body={"filename": filename, "content": content, "title": title},
        )
        data = response.json()
        if not isinstance(data, dict):
            raise VerifyApiError(response.status_code, "invalid_document_payload")
        return data

    async def enqueue_proofread(self, doc_id: int) -> dict[str, Any]:
        response = await self._request("POST", f"/api/documents/{doc_id}/proofread")
        data = response.json()
        if not isinstance(data, dict):
            raise VerifyApiError(response.status_code, "invalid_document_payload")
        return data


async def find_in_flight_documents(api: VerifyApiClient) -> list[int]:
    """Return document ids that have any collecting/pending/processing utterance."""
    rows = await api.list_documents()
    in_flight: list[int] = []
    for row in rows:
        doc_id = row.get("id")
        if doc_id is None:
            continue
        detail = await api.get_document(int(doc_id))
        utterances = detail.get("utterances", [])
        if any(
            isinstance(utterance, Mapping)
            and utterance.get("status") in IN_FLIGHT_UTTERANCE_STATUSES
            for utterance in utterances
        ):
            in_flight.append(int(doc_id))
    return in_flight


async def select_document_id(
    client: VerifyApiClient, explicit: int | None
) -> int:
    if explicit is not None:
        return explicit
    rows = await client.list_documents()
    if not rows:
        raise VerifySetupError("no_documents")
    first = rows[0].get("id")
    if first is None:
        raise VerifySetupError("no_documents")
    return int(first)


@dataclass(frozen=True, slots=True)
class SourceReplica:
    utterance_id: int
    replica: str
    blocks: list[Block]
    recent: list[str]


def select_source_replica(
    detail: Mapping[str, Any], *, context_replicas: int
) -> SourceReplica | None:
    """Reconstruct the newest applied edited speech replica, worker-style."""
    utterances = [
        row for row in detail.get("utterances", []) if isinstance(row, Mapping)
    ]
    candidates = [
        row
        for row in utterances
        if row.get("kind") == "speech"
        and row.get("status") == "applied"
        and row.get("edits")
        and row.get("version_id") is not None
    ]
    if not candidates:
        return None
    chosen = max(
        candidates,
        key=lambda row: (int(row.get("seq", 0)), int(row.get("id", 0))),
    )
    versions = {
        int(row["id"]): row
        for row in detail.get("versions", [])
        if isinstance(row, Mapping) and row.get("id") is not None
    }
    version = versions.get(int(chosen["version_id"]))
    if version is None:
        return None
    parent_id = version.get("parent_id")
    if parent_id is None:
        return None
    parent = versions.get(int(parent_id))
    if parent is None:
        return None
    try:
        blocks = parse_blocks(parent["content"])
    except (ValidationError, KeyError, TypeError):
        return None
    seq = int(chosen.get("seq", 0))
    limit = max(0, min(context_replicas, 3))
    preceding = [
        row
        for row in utterances
        if row.get("kind") == "speech"
        and row.get("text")
        and int(row.get("seq", 0)) < seq
    ]
    preceding.sort(key=lambda row: int(row.get("seq", 0)), reverse=True)
    recent = [str(row["text"]) for row in preceding[:limit]]
    recent.reverse()
    return SourceReplica(
        utterance_id=int(chosen["id"]),
        replica=str(chosen.get("text", "")),
        blocks=blocks,
        recent=recent,
    )


class EditorRunner(Protocol):
    async def __call__(
        self,
        *,
        profile: ProviderProfile,
        api_key: str,
        settings: LlmSettings,
        source: SourceReplica,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> dict[str, Any]: ...


class ProofreadRunner(Protocol):
    async def __call__(
        self,
        *,
        api_key: str,
        settings: LlmSettings,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> dict[str, Any]: ...


def _cap_detail(detail: Any) -> str | None:
    if detail is None:
        return None
    return str(detail).replace("\x00", "")[:MAX_ERROR_DETAIL_CHARS]


def _fixed_credentials(api_key: str) -> LlmCredentials:
    return LlmCredentials(
        api_key=api_key, source="env", origin_matches=True, error_code=None
    )


async def run_direct_editor(
    *,
    profile: ProviderProfile,
    api_key: str,
    settings: LlmSettings,
    source: SourceReplica,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    outcome = await editor_module.run(
        source.blocks,
        source.replica,
        source.recent,
        settings,
        credentials=_fixed_credentials(api_key),
        transport=transport,
    )
    if outcome.error is not None:
        return {
            "status": "failed",
            "error_code": outcome.error.code,
            "error_detail": _cap_detail(outcome.error.detail),
            "op_count": 0,
        }
    non_noop = [op for op in outcome.ops if getattr(op, "op", None) != "noop"]
    if not non_noop:
        return {
            "status": "failed",
            "error_code": "editor_noop_unexpected",
            "error_detail": "replica originally produced edits",
            "op_count": 0,
        }
    return {
        "status": "passed",
        "error_code": None,
        "error_detail": None,
        "op_count": len(non_noop),
    }


def smoke_blocks() -> list[Block]:
    return [Block(id=SMOKE_BLOCK_ID, type="paragraph", md="Короткая проверка связи.")]


async def run_proofread_smoke(
    *,
    api_key: str,
    settings: LlmSettings,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    outcome = await proofread_module.proofread(
        smoke_blocks(),
        settings,
        credentials=_fixed_credentials(api_key),
        transport=transport,
    )
    if outcome.error is not None:
        return {
            "status": "failed",
            "error_code": outcome.error.code,
            "error_detail": _cap_detail(outcome.error.detail),
        }
    return {"status": "passed", "error_code": None, "error_detail": None}


def copy_title(provider: str, run_id: str) -> str:
    title = f"Scribe verify {provider} {run_id}"
    if len(title) > 200:
        title = title[:200]
    return validate_title(title)


def copy_filename(provider: str, run_id: str) -> str:
    return f"verify-{provider}-{run_id}.md"


@dataclass(frozen=True, slots=True)
class RecoveryState:
    api_base: str
    document_id: int | None
    llm: dict[str, Any]
    llm_key: dict[str, Any]
    restore_key_file: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "api_base": self.api_base,
            "document_id": self.document_id,
            "llm": self.llm,
            "llm_key": self.llm_key,
            "restore_key_file": self.restore_key_file,
        }


def write_recovery_state(path: Path, state: RecoveryState) -> None:
    payload = json.dumps(state.to_dict(), ensure_ascii=False, indent=2)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(payload)
        handle.write("\n")
    os.chmod(path, 0o600)


def load_recovery_state(path: Path) -> RecoveryState:
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise VerifySetupError("state_unreadable") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise VerifySetupError("state_invalid") from exc
    if not isinstance(data, dict) or data.get("version") != 1:
        raise VerifySetupError("state_invalid")
    llm = data.get("llm")
    llm_key = data.get("llm_key")
    if not isinstance(llm, dict) or not isinstance(llm_key, dict):
        raise VerifySetupError("state_invalid")
    document_id = data.get("document_id")
    restore_key_file = data.get("restore_key_file")
    return RecoveryState(
        api_base=str(data.get("api_base", "")),
        document_id=int(document_id) if document_id is not None else None,
        llm=dict(llm),
        llm_key=dict(llm_key),
        restore_key_file=(
            restore_key_file if isinstance(restore_key_file, str) else None
        ),
    )


def resolve_restore_key(
    llm: Mapping[str, Any],
    profiles: Sequence[ProviderProfile],
    explicit_key_file: str | None,
) -> str | None:
    candidates: list[Path] = []
    if explicit_key_file:
        candidates.append(Path(explicit_key_file).expanduser())
    try:
        origin = url_origin(str(llm.get("base_url", "")))
    except ValueError:
        origin = ""
    for profile in profiles:
        if origin and profile.origin == origin:
            candidates.append(profile.key_file)
    for path in candidates:
        if not path.is_file():
            continue
        try:
            return read_key_file(path)
        except ProviderSetupError:
            continue
    return None


async def restore_settings_and_key(
    api: VerifyApiClient,
    llm: Mapping[str, Any],
    key_status: Mapping[str, Any],
    restore_key: str | None,
) -> dict[str, Any]:
    """Restore settings first, then key (or delete key for env/none state)."""
    source = key_status.get("source")
    if source == "db" and restore_key is None:
        raise RestoreError("restore_key_unavailable")
    await api.put_settings(llm)
    if source == "db":
        await api.put_key(restore_key or "")
        return {"settings_restored": True, "key_action": "restored"}
    await api.delete_key()
    return {"settings_restored": True, "key_action": "deleted"}


def assert_no_key_leak(report: Any, keys: Sequence[str]) -> None:
    for key in keys:
        if not key:
            continue
        _scan_for_key(report, key)


def _scan_for_key(node: Any, key: str) -> None:
    if isinstance(node, str):
        if key in node:
            raise ReportRedactionError
    elif isinstance(node, Mapping):
        for name, value in node.items():
            if isinstance(name, str) and (name == key or key in name):
                raise ReportRedactionError
            _scan_for_key(value, key)
    elif isinstance(node, (list, tuple)):
        for item in node:
            _scan_for_key(item, key)


@dataclass(slots=True)
class VerifyOptions:
    api_base: str
    mode: Literal["direct", "full", "restore"]
    providers: list[str]
    document_id: int | None = None
    timeout_s: int = 60
    max_tokens: int = 8192
    report_path: Path | None = None
    state_path: Path | None = None
    final_provider: str | None = None
    restore_key_file: str | None = None
    poll_timeout_s: float | None = None
    poll_interval_s: float = 2.0
    allow_in_flight: bool = False


async def _poll_terminal(
    api: VerifyApiClient,
    doc_id: int,
    *,
    timeout_s: float,
    interval_s: float,
    sleep: SleepFn,
) -> dict[str, Any] | None:
    deadline = time.monotonic() + timeout_s
    while True:
        detail = await api.get_document(doc_id)
        rows = [
            row
            for row in detail.get("utterances", [])
            if isinstance(row, Mapping) and row.get("kind") == "proofread"
        ]
        if rows:
            newest = max(rows, key=lambda row: int(row.get("seq", 0)))
            status = newest.get("status")
            if status in TERMINAL_UTTERANCE_STATUSES:
                return {
                    "status": status,
                    "error_code": newest.get("error_code"),
                    "error_detail": newest.get("error_detail"),
                }
        if time.monotonic() >= deadline:
            return None
        await sleep(interval_s)


async def _run_provider_full(
    api: VerifyApiClient,
    profile: ProviderProfile,
    options: VerifyOptions,
    *,
    current_llm: LlmSettings,
    run_id: str,
    source_markdown: str,
    keys: list[str],
    sleep: SleepFn,
) -> dict[str, Any]:
    started = time.monotonic()
    result: dict[str, Any] = {
        "name": profile.name,
        "status": "failed",
        "copy_document_id": None,
        "copy_equal": None,
        "error_code": None,
        "error_detail": None,
        "terminal_outcome": None,
        "op_count": None,
    }
    try:
        api_key = read_provider_key(profile)
        keys.append(api_key)
    except ProviderSetupError as exc:
        result["error_code"] = exc.code
        result["error_detail"] = "provider_setup_failure"
        result["duration_s"] = round(time.monotonic() - started, 3)
        return result
    try:
        title = copy_title(profile.name, run_id)
        filename = copy_filename(profile.name, run_id)
        detail = await api.import_document(
            filename=filename, content=source_markdown, title=title
        )
        copy_id = int(detail["id"])
        result["copy_document_id"] = copy_id
        reexported = await api.export_markdown(copy_id)
        result["copy_equal"] = reexported == source_markdown
        if not result["copy_equal"]:
            result["error_code"] = "copy_fidelity"
            result["error_detail"] = "copy re-export differs from source export"
            return result
        settings = build_provider_settings(
            current_llm,
            profile,
            max_tokens=options.max_tokens,
            timeout_s=options.timeout_s,
        )
        await api.put_settings(settings.model_dump())
        key_status = await api.put_key(api_key)
        if not key_status.get("configured") or not key_status.get("origin_matches"):
            result["error_code"] = "key_origin_mismatch"
            result["error_detail"] = "key origin does not match provider base url"
            return result
        await api.enqueue_proofread(copy_id)
        poll_timeout = (
            options.poll_timeout_s
            if options.poll_timeout_s is not None
            else float(options.timeout_s)
        )
        terminal = await _poll_terminal(
            api,
            copy_id,
            timeout_s=poll_timeout,
            interval_s=options.poll_interval_s,
            sleep=sleep,
        )
        if terminal is None:
            result["error_code"] = "poll_timeout"
            result["error_detail"] = (
                "operational timeout waiting for worker terminal state"
            )
            return result
        outcome = terminal["status"]
        result["terminal_outcome"] = outcome
        if outcome == "failed":
            result["error_code"] = (
                _cap_detail(terminal.get("error_code")) or "worker_failed"
            )
            result["error_detail"] = _cap_detail(terminal.get("error_detail"))
            return result
        result["status"] = "passed"
        return result
    except VerifyApiError as exc:
        result["error_code"] = exc.code
        result["error_detail"] = f"api_error http_{exc.status}"
        return result
    finally:
        result["duration_s"] = round(time.monotonic() - started, 3)


KEY_STATUS_FIELDS = ("configured", "source", "origin_matches")
FINAL_PROVIDER_KEY_STATUS: dict[str, Any] = {
    "configured": True,
    "source": "db",
    "origin_matches": True,
}


def _expected_restored_key_status(
    original: Mapping[str, Any],
) -> dict[str, Any]:
    """Safe key-status semantics expected after a compensating restore.

    The expectation is the original snapshot's safe key status itself: after
    settings restoration plus DB-key restoration/deletion, a healthy original
    db/env/none state reproduces it (deleting the DB row reveals an env
    fallback when one exists, and none when no env key exists).
    """
    return {
        "configured": bool(original.get("configured", False)),
        "source": str(original.get("source", "none")),
        "origin_matches": bool(original.get("origin_matches", False)),
    }


def _mismatched_fields(
    expected: Mapping[str, Any], actual: Mapping[str, Any]
) -> list[str]:
    names = sorted(set(expected) | set(actual))
    return [name for name in names if expected.get(name) != actual.get(name)]


async def _verify_effective_state(
    api: VerifyApiClient,
    expected_llm: Mapping[str, Any],
    expected_key_status: Mapping[str, Any],
) -> dict[str, Any]:
    """Read back effective settings and compare safe end-state semantics.

    Only bounded, non-secret details are reported: mismatched field names and
    bounded error codes. Values (including prompts) are never reported.
    """
    try:
        snapshot = await api.get_settings()
    except VerifyApiError as exc:
        return {
            "verified": False,
            "error_code": exc.code,
            "mismatched_fields": [],
        }
    except Exception as exc:
        return {
            "verified": False,
            "error_code": f"internal_error:{type(exc).__name__}",
            "mismatched_fields": [],
        }
    actual_llm = snapshot.get("llm")
    actual_key = snapshot.get("llm_key")
    if not isinstance(actual_llm, Mapping) or not isinstance(
        actual_key, Mapping
    ):
        return {
            "verified": False,
            "error_code": "invalid_settings_payload",
            "mismatched_fields": [],
        }
    mismatched = _mismatched_fields(expected_llm, actual_llm)
    mismatched += [
        name
        for name in KEY_STATUS_FIELDS
        if expected_key_status.get(name) != actual_key.get(name)
    ]
    if mismatched:
        return {
            "verified": False,
            "error_code": "end_state_mismatch",
            "mismatched_fields": sorted(mismatched),
        }
    return {"verified": True, "error_code": None, "mismatched_fields": []}


async def _apply_provider_final(
    api: VerifyApiClient,
    profile: ProviderProfile,
    current_llm: LlmSettings,
    options: VerifyOptions,
    keys: list[str],
) -> LlmSettings | None:
    """Re-apply the deliberate final provider's settings and key.

    Returns the merged settings on API-level success, or ``None`` when the
    application failed; the caller then falls back to compensating restore.
    """
    try:
        api_key = read_provider_key(profile)
        keys.append(api_key)
        settings = build_provider_settings(
            current_llm,
            profile,
            max_tokens=options.max_tokens,
            timeout_s=options.timeout_s,
        )
        await api.put_settings(settings.model_dump())
        key_status = await api.put_key(api_key)
        if not (
            key_status.get("configured") and key_status.get("origin_matches")
        ):
            return None
        return settings
    except Exception:
        return None


async def _restore_after_run(
    api: VerifyApiClient,
    snapshot_llm: Mapping[str, Any],
    key_status: Mapping[str, Any],
    profiles: Sequence[ProviderProfile],
    options: VerifyOptions,
    keys: list[str],
    current_llm: LlmSettings,
) -> dict[str, Any]:
    final_provider_verification: dict[str, Any] | None = None
    if options.final_provider is not None:
        # Same normalization semantics as the pre-mutation membership
        # validation, so a name accepted at validation cannot silently miss
        # application here.
        final_name = (
            _PROVIDER_NAME_RE.sub("-", options.final_provider.strip())
            .strip("-")
            .lower()
        )
        profile = next(
            (p for p in profiles if p.name.lower() == final_name), None
        )
        if profile is not None:
            merged = await _apply_provider_final(
                api, profile, current_llm, options, keys
            )
            if merged is not None:
                verification = await _verify_effective_state(
                    api, merged.model_dump(), FINAL_PROVIDER_KEY_STATUS
                )
                if verification["verified"]:
                    return {
                        "state": "final_provider",
                        "final_provider": profile.name,
                        "settings_restored": False,
                        "final_provider_applied": True,
                        "verification": verification,
                    }
                final_provider_verification = verification
            # Final-provider application or end-state verification failed:
            # fall through to the compensating restoration path so production
            # is not left on an arbitrary provider.
    restore_key: str | None = None
    if key_status.get("source") == "db":
        restore_key = resolve_restore_key(
            snapshot_llm, profiles, options.restore_key_file
        )
        if restore_key is None:
            result: dict[str, Any] = {
                "state": "failed",
                "settings_restored": False,
                "error_code": "restore_key_unavailable",
            }
            if options.final_provider is not None:
                result["final_provider_applied"] = False
            return result
        keys.append(restore_key)
    try:
        outcome = await restore_settings_and_key(
            api, snapshot_llm, key_status, restore_key
        )
    except RestoreError as exc:
        result = {
            "state": "failed",
            "settings_restored": False,
            "error_code": exc.code,
        }
    except VerifyApiError as exc:
        result = {
            "state": "failed",
            "settings_restored": False,
            "error_code": exc.code,
        }
    except Exception as exc:
        result = {
            "state": "failed",
            "settings_restored": False,
            "error_code": f"internal_error:{type(exc).__name__}",
        }
    else:
        verification = await _verify_effective_state(
            api, snapshot_llm, _expected_restored_key_status(key_status)
        )
        if verification["verified"]:
            result = {
                "state": "restored",
                **outcome,
                "verification": verification,
            }
        else:
            result = {
                "state": "failed",
                "settings_restored": outcome["settings_restored"],
                "key_action": outcome["key_action"],
                "error_code": verification["error_code"],
                "mismatched_fields": verification["mismatched_fields"],
                "verification": verification,
            }
    if options.final_provider is not None:
        result["final_provider_applied"] = False
        if final_provider_verification is not None:
            result["final_provider_verification"] = final_provider_verification
    return result


async def _run_full(
    api: VerifyApiClient,
    profiles: Sequence[ProviderProfile],
    options: VerifyOptions,
    *,
    keys: list[str],
    sleep: SleepFn,
) -> dict[str, Any]:
    snapshot = await api.get_settings()
    snapshot_llm = dict(snapshot["llm"])
    key_status = dict(snapshot["llm_key"])
    current_llm = LlmSettings.model_validate(snapshot_llm)

    if not options.allow_in_flight:
        in_flight = await find_in_flight_documents(api)
        if in_flight:
            return {
                "mode": "full",
                "status": "aborted",
                "error_code": "in_flight_utterances",
                "providers": [],
                "in_flight_guard": {"override_used": False},
                "restoration": {
                    "state": "not_attempted",
                    "settings_restored": False,
                },
            }

    if key_status.get("source") == "db":
        precheck_key = resolve_restore_key(
            snapshot_llm, profiles, options.restore_key_file
        )
        if precheck_key is None:
            return {
                "mode": "full",
                "status": "aborted",
                "error_code": "restore_key_unavailable",
                "providers": [],
                "restoration": {
                    "state": "not_attempted",
                    "settings_restored": False,
                },
            }
        keys.append(precheck_key)

    if options.state_path is not None:
        write_recovery_state(
            options.state_path,
            RecoveryState(
                api_base=options.api_base,
                document_id=options.document_id,
                llm=snapshot_llm,
                llm_key=key_status,
                restore_key_file=options.restore_key_file,
            ),
        )

    doc_id = await select_document_id(api, options.document_id)
    source_markdown = await api.export_markdown(doc_id)
    run_id = time.strftime("%Y%m%d%H%M%S", time.gmtime())

    providers: list[dict[str, Any]] = []
    loop_error: dict[str, Any] | None = None
    try:
        for profile in profiles:
            providers.append(
                await _run_provider_full(
                    api,
                    profile,
                    options,
                    current_llm=current_llm,
                    run_id=run_id,
                    source_markdown=source_markdown,
                    keys=keys,
                    sleep=sleep,
                )
            )
    except Exception as exc:
        # Any unexpected failure after the first mutation must still reach the
        # compensating restore/final-provider path below. Record a bounded,
        # non-secret classification (exception class name only; messages may
        # contain URLs or key material).
        loop_error = {
            "error_code": "internal_error",
            "error_detail": type(exc).__name__,
        }

    restoration = await _restore_after_run(
        api, snapshot_llm, key_status, profiles, options, keys, current_llm
    )
    restoration_ok = restoration.get("state") in ("restored", "final_provider")
    if options.final_provider is not None:
        restoration_ok = restoration_ok and bool(
            restoration.get("final_provider_applied")
        )
    status = (
        "passed"
        if providers
        and all(entry["status"] == "passed" for entry in providers)
        and restoration_ok
        and loop_error is None
        else "failed"
    )
    report: dict[str, Any] = {
        "mode": "full",
        "status": status,
        "document_id": doc_id,
        "providers": providers,
        "restoration": restoration,
        "in_flight_guard": {"override_used": options.allow_in_flight},
    }
    if loop_error is not None:
        report["loop_error"] = loop_error
    return report


async def _run_direct(
    api: VerifyApiClient,
    profiles: Sequence[ProviderProfile],
    options: VerifyOptions,
    *,
    editor_runner: EditorRunner,
    proofread_runner: ProofreadRunner,
    keys: list[str],
) -> dict[str, Any]:
    snapshot = await api.get_settings()
    current_llm = LlmSettings.model_validate(snapshot["llm"])
    doc_id = await select_document_id(api, options.document_id)
    detail = await api.get_document(doc_id)
    source = select_source_replica(
        detail, context_replicas=current_llm.context_replicas
    )
    providers: list[dict[str, Any]] = []
    for profile in profiles:
        entry: dict[str, Any] = {
            "name": profile.name,
            "status": "failed",
            "error_code": None,
            "error_detail": None,
            "op_count": None,
            "direct": None,
            "smoke": None,
        }
        started = time.monotonic()
        try:
            api_key = read_provider_key(profile)
            keys.append(api_key)
        except ProviderSetupError as exc:
            entry["error_code"] = exc.code
            entry["error_detail"] = "provider_setup_failure"
            entry["duration_s"] = round(time.monotonic() - started, 3)
            providers.append(entry)
            continue
        if source is None:
            entry["error_code"] = "no_source_replica"
            entry["error_detail"] = "no edited speech replica available"
            entry["duration_s"] = round(time.monotonic() - started, 3)
            providers.append(entry)
            continue
        settings = build_provider_settings(
            current_llm,
            profile,
            max_tokens=options.max_tokens,
            timeout_s=options.timeout_s,
        )
        direct = await editor_runner(
            profile=profile,
            api_key=api_key,
            settings=settings,
            source=source,
            transport=None,
        )
        smoke = await proofread_runner(api_key=api_key, settings=settings, transport=None)
        entry["direct"] = direct
        entry["smoke"] = smoke
        entry["op_count"] = direct.get("op_count")
        entry["status"] = (
            "passed"
            if direct.get("status") == "passed" and smoke.get("status") == "passed"
            else "failed"
        )
        if entry["status"] == "failed":
            failed = direct if direct.get("status") != "passed" else smoke
            entry["error_code"] = failed.get("error_code")
            entry["error_detail"] = failed.get("error_detail")
        entry["duration_s"] = round(time.monotonic() - started, 3)
        providers.append(entry)
    return {
        "mode": "direct",
        "status": (
            "passed"
            if providers and all(entry["status"] == "passed" for entry in providers)
            else "failed"
        ),
        "document_id": doc_id,
        "providers": providers,
        "restoration": {"state": "not_attempted"},
    }


async def _run_restore(
    api: VerifyApiClient,
    options: VerifyOptions,
    *,
    env: Mapping[str, str],
    keys: list[str],
) -> dict[str, Any]:
    if options.state_path is None:
        raise VerifySetupError("state_required")
    state = load_recovery_state(options.state_path)
    profiles: list[ProviderProfile] = []
    if options.providers:
        profiles = load_provider_profiles(options.providers, env)
    explicit = options.restore_key_file or env.get(RESTORE_KEY_ENV)
    restore_key = resolve_restore_key(state.llm, profiles, explicit)
    if restore_key is not None:
        keys.append(restore_key)
    # Read-only auth/admin preflight before any mutation: without valid
    # credentials (or with a non-admin identity) the first protected call
    # fails as a classified VerifyApiError that propagates to main instead
    # of being swallowed into a failed report. Deliberately not caught here.
    await api.get_settings()
    try:
        outcome = await restore_settings_and_key(
            api, state.llm, state.llm_key, restore_key
        )
    except RestoreError as exc:
        return {
            "mode": "restore",
            "status": "failed",
            "restoration": {
                "state": "not_attempted",
                "settings_restored": False,
                "error_code": exc.code,
            },
        }
    except VerifyApiError as exc:
        return {
            "mode": "restore",
            "status": "failed",
            "restoration": {
                "state": "failed",
                "settings_restored": False,
                "error_code": exc.code,
            },
        }
    except Exception as exc:
        # Bounded classification for ordinary transport/JSON/unexpected
        # failures; KeyboardInterrupt/SystemExit are BaseException and are
        # deliberately not caught.
        return {
            "mode": "restore",
            "status": "failed",
            "restoration": {
                "state": "failed",
                "settings_restored": False,
                "error_code": f"internal_error:{type(exc).__name__}",
            },
        }
    verification = await _verify_effective_state(
        api, state.llm, _expected_restored_key_status(state.llm_key)
    )
    if verification["verified"]:
        return {
            "mode": "restore",
            "status": "passed",
            "restoration": {
                "state": "restored",
                **outcome,
                "verification": verification,
            },
        }
    return {
        "mode": "restore",
        "status": "failed",
        "restoration": {
            "state": "failed",
            "settings_restored": outcome["settings_restored"],
            "key_action": outcome["key_action"],
            "error_code": verification["error_code"],
            "mismatched_fields": verification["mismatched_fields"],
            "verification": verification,
        },
    }


async def _execute(
    options: VerifyOptions,
    *,
    env: Mapping[str, str],
    transport: httpx.AsyncBaseTransport | None = None,
    editor_runner: EditorRunner | None = None,
    proofread_runner: ProofreadRunner | None = None,
    sleep: SleepFn | None = None,
) -> dict[str, Any]:
    keys: list[str] = []
    sleep_fn: SleepFn = sleep if sleep is not None else asyncio.sleep
    api = VerifyApiClient(options.api_base, transport=transport)
    try:
        credentials = load_verify_credentials(env)
        if credentials is not None:
            keys.append(credentials.password)
            await api.login(credentials.username, credentials.password)
        if options.mode == "restore":
            report = await _run_restore(api, options, env=env, keys=keys)
        else:
            profiles = load_provider_profiles(options.providers, env)
            if (
                options.mode == "full"
                and options.final_provider is not None
            ):
                final_name = _PROVIDER_NAME_RE.sub(
                    "-", options.final_provider.strip()
                ).strip("-").lower()
                if final_name not in {profile.name.lower() for profile in profiles}:
                    raise ProviderSetupError("final_provider_not_in_providers")
            if options.mode == "direct":
                report = await _run_direct(
                    api,
                    profiles,
                    options,
                    editor_runner=editor_runner or run_direct_editor,
                    proofread_runner=proofread_runner or run_proofread_smoke,
                    keys=keys,
                )
            else:
                report = await _run_full(
                    api, profiles, options, keys=keys, sleep=sleep_fn
                )
    finally:
        await api.aclose()
    if options.report_path is not None:
        assert_no_key_leak(report, keys)
        payload = json.dumps(report, ensure_ascii=False, indent=2)
        options.report_path.write_text(payload + "\n", encoding="utf-8")
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scribe.provider_verify",
        description="Secret-safe multi-provider verification CLI.",
    )
    parser.add_argument("--api-base", required=True)
    parser.add_argument(
        "--mode", required=True, choices=["direct", "full", "restore"]
    )
    parser.add_argument("--providers", default="")
    parser.add_argument("--document-id", type=int, default=None)
    parser.add_argument("--timeout-s", type=int, default=60)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--report", default=None)
    parser.add_argument("--state", default=None)
    parser.add_argument("--final-provider", default=None)
    parser.add_argument("--restore-key-file", default=None)
    parser.add_argument(
        "--poll-timeout-s",
        type=float,
        default=None,
        help="Worker terminal-state poll timeout in seconds (default: --timeout-s)",
    )
    parser.add_argument(
        "--poll-interval-s",
        type=float,
        default=2.0,
        help="Worker terminal-state poll interval in seconds (default: 2)",
    )
    parser.add_argument(
        "--confirm-production-mutation", action="store_true"
    )
    parser.add_argument(
        "--allow-in-flight",
        action="store_true",
        help="Override the in-flight utterance refusal for full mode",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    providers = [
        item.strip() for item in (args.providers or "").split(",") if item.strip()
    ]
    mode: Literal["direct", "full", "restore"] = args.mode
    if mode in ("direct", "full") and not providers:
        print("providers_required", file=sys.stderr)
        return 2
    if mode == "full" and not args.confirm_production_mutation:
        print("confirmation_required", file=sys.stderr)
        return 2
    if mode in ("full", "restore") and not args.state:
        # Full mode mutates production and must always have a recovery-state
        # path; restore mode obviously needs the state file.
        print("state_required", file=sys.stderr)
        return 2
    if args.poll_timeout_s is not None and args.poll_timeout_s <= 0:
        print("invalid_poll_timeout_s", file=sys.stderr)
        return 2
    if args.poll_interval_s <= 0:
        print("invalid_poll_interval_s", file=sys.stderr)
        return 2
    options = VerifyOptions(
        api_base=args.api_base,
        mode=mode,
        providers=providers,
        document_id=args.document_id,
        timeout_s=args.timeout_s,
        max_tokens=args.max_tokens,
        report_path=Path(args.report) if args.report else None,
        state_path=Path(args.state) if args.state else None,
        final_provider=args.final_provider,
        restore_key_file=args.restore_key_file,
        poll_timeout_s=args.poll_timeout_s,
        poll_interval_s=args.poll_interval_s,
        allow_in_flight=args.allow_in_flight,
    )
    try:
        report = asyncio.run(_execute(options, env=os.environ))
    except ProviderSetupError as exc:
        print(f"provider_setup_failed code={exc.code}", file=sys.stderr)
        return 2
    except VerifySetupError as exc:
        print(f"setup_failed code={exc.code}", file=sys.stderr)
        return 2
    except RestoreError as exc:
        print(f"restore_failed code={exc.code}", file=sys.stderr)
        return 2
    except ReportRedactionError:
        print("report_redaction_failed", file=sys.stderr)
        return 2
    except VerifyApiError as exc:
        # Bounded classified surface for API failures (for example a
        # missing-cookie 401 ``authentication_required``, a non-admin 403
        # ``admin_required``, or a server-side 500); never a traceback,
        # never secret material.
        if exc.status in (401, 403):
            hint = (
                "hint: configure SCRIBE_VERIFY_USERNAME and "
                "SCRIBE_VERIFY_PASSWORD_FILE"
            )
        else:
            hint = (
                "hint: check server availability, API compatibility, and "
                "the reported error code"
            )
        print(
            f"api_error status={exc.status} code={exc.code} {hint}",
            file=sys.stderr,
        )
        return 2
    status = report.get("status")
    print(f"verification status={status}")
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())