"""Unit tests for the secret-safe provider verification CLI (stage 024).

No live network or credentials: the Scribe API is faked with
``httpx.MockTransport`` and LLM runners are injected.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import httpx
import pytest

from scribe.provider_verify import (
    ProviderSetupError,
    RecoveryState,
    ReportRedactionError,
    RestoreError,
    VerifyApiError,
    VerifyOptions,
    VerifySetupError,
    _execute,
    assert_no_key_leak,
    build_provider_settings,
    copy_filename,
    copy_title,
    load_provider_profiles,
    load_recovery_state,
    read_provider_key,
    restore_settings_and_key,
    select_source_replica,
    write_recovery_state,
)
from scribe.services.documents import validate_title
from scribe.services.settings import LlmSettings

PROVIDER_KEY = "sk-test-provider-key"
VERIFY_USERNAME = "verify-admin"
VERIFY_PASSWORD = "verify-test-password-050"
SESSION_COOKIE_NAME = "scribe_session"
SESSION_TOKEN = "fake-session-token-050"


def _llm_snapshot(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-v4-pro",
        "temperature": 0.2,
        "max_tokens": 8192,
        "timeout_s": 60,
        "system_prompt": "prompt",
        "context_replicas": 3,
    }
    base.update(overrides)
    return base


def _settings_payload(llm_key: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "llm": _llm_snapshot(),
        "llm_key": llm_key
        or {"configured": True, "source": "db", "origin_matches": True},
    }


def _doc_detail(doc_id: int, proofread_status: str | None = None) -> dict[str, Any]:
    utterances: list[dict[str, Any]] = [
        {
            "id": 1,
            "seq": 1,
            "kind": "import",
            "status": "applied",
            "text": "import",
            "version_id": 1,
            "edits": [],
        }
    ]
    if proofread_status is not None:
        failed = proofread_status == "failed"
        utterances.append(
            {
                "id": 2,
                "seq": 2,
                "kind": "proofread",
                "status": proofread_status,
                "text": "Вычитка документа",
                "version_id": None,
                "edits": [],
                "error_code": "llm_bad_request" if failed else None,
                "error_detail": "x" * 500 if failed else None,
            }
        )
    return {
        "id": doc_id,
        "title": "T",
        "head_version_id": 1,
        "versions": [
            {
                "id": 1,
                "parent_id": None,
                "utterance_id": 1,
                "content": {
                    "schema": 1,
                    "blocks": [
                        {"id": "baaaaaaa", "type": "paragraph", "md": "text"}
                    ],
                },
            }
        ],
        "utterances": utterances,
    }


class FakeApi:
    """Scripted Scribe REST API served through httpx.MockTransport."""

    def __init__(
        self,
        *,
        llm_key: dict[str, Any] | None = None,
        proofread_status: str | None = "applied",
        enqueue_status: int = 200,
        enqueue_code: str = "enqueue_failed",
        key_put_status: int = 200,
        corrupt_exports: bool = False,
        document_detail: dict[str, Any] | None = None,
    ) -> None:
        self.calls: list[tuple[str, str]] = []
        self.settings = _settings_payload(llm_key)
        # Server-faithful DELETE: deleting the DB row re-inspects secrets and
        # reveals an env fallback when the fixture scenario has one.
        self._initial_llm_key = dict(self.settings["llm_key"])
        self.document_detail = document_detail
        self.proofread_status = proofread_status
        self.enqueue_status = enqueue_status
        self.enqueue_code = enqueue_code
        self.key_put_status = key_put_status
        self.corrupt_exports = corrupt_exports
        self.imported: list[dict[str, Any]] = []
        self.proofread_enqueued: list[int] = []
        self.login_calls: list[dict[str, Any]] = []
        self.session_cookie_seen: list[str | None] = []
        self._next_doc_id = 100

    def handler(self, request: httpx.Request) -> httpx.Response:
        method = request.method
        path = request.url.path
        self.calls.append((method, path))
        if method != "GET":
            assert request.headers.get("x-scribe") == "1"
        if path == "/api/auth/login" and method == "POST":
            self.login_calls.append(
                {
                    "x_scribe": request.headers.get("x-scribe"),
                    "content_type": request.headers.get("content-type"),
                    "cookie": _request_cookie(request, SESSION_COOKIE_NAME),
                }
            )
            return httpx.Response(
                200,
                json={"id": 1, "username": "verify-admin", "is_admin": True},
                headers={
                    "Set-Cookie": (
                        f"{SESSION_COOKIE_NAME}={SESSION_TOKEN}; "
                        "Path=/; HttpOnly; SameSite=lax"
                    )
                },
            )
        self.session_cookie_seen.append(_request_cookie(request, SESSION_COOKIE_NAME))
        if path == "/api/settings" and method == "GET":
            return httpx.Response(200, json=self.settings)
        if path == "/api/settings" and method == "PUT":
            body = json.loads(request.content)
            self.settings["llm"] = body["llm"]
            return httpx.Response(200, json=self.settings)
        if path == "/api/settings/llm-key" and method == "PUT":
            if self.key_put_status != 200:
                return httpx.Response(
                    self.key_put_status,
                    json={"detail": {"code": "key_put_failed"}},
                )
            status = {
                "configured": True,
                "source": "db",
                "origin_matches": True,
            }
            self.settings["llm_key"] = status
            return httpx.Response(200, json=status)
        if path == "/api/settings/llm-key" and method == "DELETE":
            if self._initial_llm_key.get("source") == "env":
                # DB row deleted; env fallback is revealed (server-faithful)
                status = dict(self._initial_llm_key)
            else:
                status = {
                    "configured": False,
                    "source": "none",
                    "origin_matches": False,
                }
            self.settings["llm_key"] = status
            return httpx.Response(200, json=status)
        if path == "/api/documents" and method == "GET":
            return httpx.Response(
                200, json=[{"id": 7, "title": "T", "head_version_id": 32}]
            )
        if path == "/api/documents/import" and method == "POST":
            body = json.loads(request.content)
            doc_id = self._next_doc_id
            self._next_doc_id += 1
            self.imported.append({"id": doc_id, **body})
            return httpx.Response(200, json=_doc_detail(doc_id))
        if path.endswith("/export") and method == "GET":
            doc_id = int(path.split("/")[3])
            if self.corrupt_exports and any(
                row["id"] == doc_id for row in self.imported
            ):
                return httpx.Response(200, text="# Corrupted\n")
            return httpx.Response(200, text="# Source\n")
        if path.endswith("/proofread") and method == "POST":
            doc_id = int(path.split("/")[3])
            if self.enqueue_status != 200:
                return httpx.Response(
                    self.enqueue_status,
                    json={"detail": {"code": self.enqueue_code}},
                )
            self.proofread_enqueued.append(doc_id)
            return httpx.Response(200, json=_doc_detail(doc_id))
        if method == "GET" and path.startswith("/api/documents/"):
            doc_id = int(path.split("/")[3])
            if self.document_detail is not None:
                return httpx.Response(200, json=self.document_detail)
            proofread_status = (
                self.proofread_status
                if doc_id in self.proofread_enqueued
                else None
            )
            return httpx.Response(
                200, json=_doc_detail(doc_id, proofread_status=proofread_status)
            )
        return httpx.Response(404, json={"detail": {"code": "not_found"}})

    def client(self) -> Any:
        from scribe.provider_verify import VerifyApiClient

        return VerifyApiClient(
            "http://testserver", transport=httpx.MockTransport(self.handler)
        )


def _request_cookie(request: httpx.Request, name: str) -> str | None:
    """Parse one cookie from the raw Cookie header (httpx 0.29 has no
    ``Request.cookies``)."""
    for part in request.headers.get("cookie", "").split(";"):
        key, _, value = part.strip().partition("=")
        if key == name:
            return value
    return None


def _auth_env(
    tmp_path: Path, *, username: str = VERIFY_USERNAME
) -> dict[str, str]:
    password_file = tmp_path / "verify-password"
    password_file.write_text(VERIFY_PASSWORD + "\n")
    password_file.chmod(0o600)
    return {
        "SCRIBE_VERIFY_USERNAME": username,
        "SCRIBE_VERIFY_PASSWORD_FILE": str(password_file),
    }


def _profile_env(
    tmp_path: Path,
    name: str = "gigachat",
    base_url: str = "https://provider.example.com/v1",
    model: str = "Model-1",
    key: str = PROVIDER_KEY,
) -> dict[str, str]:
    key_file = tmp_path / f"{name}-key"
    key_file.write_text(key)
    return {
        f"SCRIBE_VERIFY_{name.upper()}_BASE_URL": base_url,
        f"SCRIBE_VERIFY_{name.upper()}_MODEL": model,
        f"SCRIBE_VERIFY_{name.upper()}_KEY_FILE": str(key_file),
    }


def _options(tmp_path: Path, **overrides: Any) -> VerifyOptions:
    base: dict[str, Any] = {
        "api_base": "http://testserver",
        "mode": "full",
        "providers": ["gigachat"],
        "timeout_s": 60,
        "max_tokens": 8192,
        "poll_timeout_s": 5.0,
        "poll_interval_s": 0.0,
    }
    base.update(overrides)
    return VerifyOptions(**base)


async def _noop_sleep(_seconds: float) -> None:
    return None


def _speech_detail() -> dict[str, Any]:
    return {
        "id": 7,
        "title": "T",
        "head_version_id": 32,
        "versions": [
            {
                "id": 30,
                "parent_id": None,
                "utterance_id": None,
                "content": {
                    "schema": 1,
                    "blocks": [
                        {"id": "baaaaaaa", "type": "paragraph", "md": "v30"}
                    ],
                },
            },
            {
                "id": 31,
                "parent_id": 30,
                "utterance_id": 20,
                "content": {
                    "schema": 1,
                    "blocks": [
                        {"id": "baaaaaaa", "type": "paragraph", "md": "v31"}
                    ],
                },
            },
            {
                "id": 32,
                "parent_id": 31,
                "utterance_id": 21,
                "content": {
                    "schema": 1,
                    "blocks": [
                        {"id": "baaaaaaa", "type": "paragraph", "md": "v32"}
                    ],
                },
            },
        ],
        "utterances": [
            {
                "id": 19,
                "seq": 1,
                "kind": "speech",
                "status": "applied",
                "text": "first",
                "version_id": 30,
                "edits": [],
            },
            {
                "id": 20,
                "seq": 2,
                "kind": "speech",
                "status": "applied",
                "text": "second edited",
                "version_id": 31,
                "edits": [
                    {"ord": 0, "op": {"op": "replace", "id": "baaaaaaa", "md": "v31"}}
                ],
            },
            {
                "id": 21,
                "seq": 3,
                "kind": "speech",
                "status": "pending",
                "text": "third",
                "version_id": None,
                "edits": [],
            },
            {
                "id": 22,
                "seq": 4,
                "kind": "speech",
                "status": "applied",
                "text": "fourth edited",
                "version_id": 32,
                "edits": [
                    {"ord": 0, "op": {"op": "replace", "id": "baaaaaaa", "md": "v32"}}
                ],
            },
        ],
    }


# --- source replica selection ------------------------------------------------


def test_source_replica_selector_chooses_newest_applied_edited_speech() -> None:
    source = select_source_replica(_speech_detail(), context_replicas=3)
    assert source is not None
    assert source.utterance_id == 22
    assert source.replica == "fourth edited"


def test_parent_version_reconstruction_and_recent_order() -> None:
    source = select_source_replica(_speech_detail(), context_replicas=3)
    assert source is not None
    # blocks come from the parent version (31) of the chosen version (32)
    assert [block.md for block in source.blocks] == ["v31"]
    # recent matches WorkerManager._load_context: seq desc limit, then reversed
    assert source.recent == ["first", "second edited", "third"]


def test_no_suitable_speech_row_produces_setup_error() -> None:
    detail = _speech_detail()
    detail["utterances"] = [
        row
        for row in detail["utterances"]
        if not (row["kind"] == "speech" and row["edits"])
    ]
    assert select_source_replica(detail, context_replicas=3) is None


# --- provider settings merge -------------------------------------------------


def test_provider_settings_preserve_prompt_temperature_context() -> None:
    current = LlmSettings.model_validate(
        _llm_snapshot(
            temperature=0.7,
            system_prompt="custom prompt",
            context_replicas=2,
            max_tokens=4096,
            timeout_s=30,
        )
    )
    from scribe.provider_verify import ProviderProfile

    profile = ProviderProfile(
        name="gigachat",
        base_url="https://provider.example.com/v1",
        model="Model-1",
        key_file=Path("/nonexistent"),
    )
    merged = build_provider_settings(
        current, profile, max_tokens=8192, timeout_s=60
    )
    assert merged.base_url == "https://provider.example.com/v1"
    assert merged.model == "Model-1"
    assert merged.max_tokens == 8192
    assert merged.timeout_s == 60
    assert merged.temperature == 0.7
    assert merged.system_prompt == "custom prompt"
    assert merged.context_replicas == 2


# --- recovery state ----------------------------------------------------------


def test_recovery_state_contains_no_key_material(tmp_path: Path) -> None:
    state = RecoveryState(
        api_base="http://testserver",
        document_id=7,
        llm=_llm_snapshot(),
        llm_key={"configured": True, "source": "db", "origin_matches": True},
        restore_key_file=None,
    )
    path = tmp_path / "state.json"
    write_recovery_state(path, state)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    raw = path.read_text()
    assert "api_key" not in raw
    assert PROVIDER_KEY not in raw
    reloaded = load_recovery_state(path)
    assert reloaded.llm == state.llm
    assert reloaded.llm_key == state.llm_key


def test_interrupted_state_file_reloads_without_key_material(
    tmp_path: Path,
) -> None:
    path = tmp_path / "state.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "api_base": "http://testserver",
                "document_id": 7,
                "llm": _llm_snapshot(),
                "llm_key": {"configured": True, "source": "db", "origin_matches": True},
                "restore_key_file": None,
            }
        )
    )
    state = load_recovery_state(path)
    assert state.llm["base_url"] == "https://api.deepseek.com"
    assert "api_key" not in state.to_dict()


# --- report redaction --------------------------------------------------------


def test_report_redaction_detects_planted_key() -> None:
    report = {"providers": [{"error_detail": f"leak {PROVIDER_KEY}"}]}
    with pytest.raises(ReportRedactionError):
        assert_no_key_leak(report, [PROVIDER_KEY])


def test_report_redaction_allows_clean_report() -> None:
    report = {"providers": [{"error_detail": "safe"}]}
    assert_no_key_leak(report, [PROVIDER_KEY])


# --- copy naming -------------------------------------------------------------


def test_copy_title_valid_and_bounded() -> None:
    title = copy_title("gigachat", "20261223")
    assert len(title) <= 200
    validate_title(title)
    long_title = copy_title("x" * 300, "20261223")
    assert len(long_title) <= 200
    validate_title(long_title)
    assert copy_filename("gigachat", "20261223") == "verify-gigachat-20261223.md"


# --- restore ordering --------------------------------------------------------


async def test_restore_order_settings_first_key_second() -> None:
    fake = FakeApi()
    outcome = await restore_settings_and_key(
        fake.client(),
        _llm_snapshot(),
        {"configured": True, "source": "db", "origin_matches": True},
        PROVIDER_KEY,
    )
    assert outcome == {"settings_restored": True, "key_action": "restored"}
    methods = [method for method, _ in fake.calls]
    assert methods == ["PUT", "PUT"]
    assert fake.calls[0][1] == "/api/settings"
    assert fake.calls[1][1] == "/api/settings/llm-key"


async def test_restore_db_key_unavailable_raises_before_mutation() -> None:
    fake = FakeApi()
    with pytest.raises(RestoreError) as exc_info:
        await restore_settings_and_key(
            fake.client(),
            _llm_snapshot(),
            {"configured": True, "source": "db", "origin_matches": True},
            None,
        )
    assert exc_info.value.code == "restore_key_unavailable"
    assert fake.calls == []


# --- full-run failure/compensation paths -------------------------------------


async def test_full_run_key_failure_restore_attempted(tmp_path: Path) -> None:
    fake = FakeApi(key_put_status=500)
    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    report = await _execute(
        _options(tmp_path),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "failed"
    assert report["providers"][0]["status"] == "failed"
    # compensating restore attempted: provider settings PUT + restore settings PUT
    put_paths = [path for method, path in fake.calls if method == "PUT"]
    assert put_paths.count("/api/settings") >= 2


async def test_settings_put_ok_key_put_fail_restore_attempted(
    tmp_path: Path,
) -> None:
    fake = FakeApi(key_put_status=500)
    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    report = await _execute(
        _options(tmp_path),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "failed"
    # restore attempted (settings PUT again) even though key store is broken
    put_paths = [path for method, path in fake.calls if method == "PUT"]
    assert put_paths.count("/api/settings") >= 2


async def test_env_fallback_end_state_passes_verification(
    tmp_path: Path,
) -> None:
    # F-024-005 regression: original env key state; the compensating restore
    # deletes the DB key and the server reveals the env fallback. A correct
    # restoration must pass end-state verification, not false-fail.
    fake = FakeApi(
        llm_key={"configured": True, "source": "env", "origin_matches": True}
    )
    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    report = await _execute(
        _options(tmp_path),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "passed"
    restoration = report["restoration"]
    assert restoration["key_action"] == "deleted"
    assert restoration["verification"]["verified"] is True
    assert fake.settings["llm_key"] == {
        "configured": True,
        "source": "env",
        "origin_matches": True,
    }


async def test_divergent_env_key_end_state_fails_verification(
    tmp_path: Path,
) -> None:
    # A genuinely divergent key state after restore still fails truthfully.
    fake = FakeApi(
        llm_key={"configured": True, "source": "env", "origin_matches": True}
    )
    original = fake.handler
    settings_puts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal settings_puts
        if request.method == "PUT" and request.url.path == "/api/settings":
            settings_puts += 1
        if (
            settings_puts >= 2
            and request.method == "GET"
            and request.url.path == "/api/settings"
        ):
            payload = json.loads(json.dumps(fake.settings))
            payload["llm_key"] = {
                "configured": False,
                "source": "none",
                "origin_matches": False,
            }
            return httpx.Response(200, json=payload)
        return original(request)

    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    report = await _execute(
        _options(tmp_path),
        env=env,
        transport=httpx.MockTransport(handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "failed"
    restoration = report["restoration"]
    assert restoration["state"] == "failed"
    assert restoration["verification"]["verified"] is False
    assert "configured" in restoration["verification"]["mismatched_fields"]
    assert "source" in restoration["verification"]["mismatched_fields"]


async def test_final_provider_lookup_uses_membership_normalization(
    tmp_path: Path,
) -> None:
    # A provider name with punctuation is normalized identically at membership
    # validation and at final-provider application lookup.
    fake = FakeApi()
    key_file = tmp_path / "alpha-beta-key"
    key_file.write_text(PROVIDER_KEY)
    env = {
        "SCRIBE_VERIFY_ALPHA_BETA_BASE_URL": "https://alpha.example.com/v1",
        "SCRIBE_VERIFY_ALPHA_BETA_MODEL": "Model-1",
        "SCRIBE_VERIFY_ALPHA_BETA_KEY_FILE": str(key_file),
    }
    report = await _execute(
        _options(
            tmp_path,
            providers=["alpha.beta"],
            final_provider="alpha.beta",
            restore_key_file=str(key_file),
        ),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "passed"
    assert report["restoration"]["state"] == "final_provider"
    assert report["restoration"]["final_provider"] == "alpha-beta"
    assert report["restoration"]["final_provider_applied"] is True


async def test_original_env_state_maps_to_key_deletion(tmp_path: Path) -> None:
    fake = FakeApi(
        llm_key={"configured": True, "source": "env", "origin_matches": True}
    )
    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    report = await _execute(
        _options(tmp_path),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "passed"
    assert report["restoration"]["key_action"] == "deleted"
    assert ("DELETE", "/api/settings/llm-key") in fake.calls


async def test_original_db_key_unrestorable_aborts_before_mutation(
    tmp_path: Path,
) -> None:
    fake = FakeApi()
    # profile origin does not match snapshot origin and no explicit key file
    env = _profile_env(tmp_path, base_url="https://other.example.com/v1")
    report = await _execute(
        _options(tmp_path),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "aborted"
    assert report["error_code"] == "restore_key_unavailable"
    assert not any(method == "PUT" for method, _ in fake.calls)


async def test_import_ok_enqueue_fail_restore_attempted(tmp_path: Path) -> None:
    fake = FakeApi(enqueue_status=409)
    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    report = await _execute(
        _options(tmp_path),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "failed"
    assert report["providers"][0]["error_code"] == "enqueue_failed"
    assert report["restoration"]["state"] == "restored"


async def test_poll_timeout_operational_and_restore_occurs(
    tmp_path: Path,
) -> None:
    fake = FakeApi(proofread_status=None)
    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    report = await _execute(
        _options(tmp_path, poll_timeout_s=0.0),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "failed"
    assert report["providers"][0]["error_code"] == "poll_timeout"
    assert report["restoration"]["state"] == "restored"


async def test_copy_fidelity_failure_blocks_pass(tmp_path: Path) -> None:
    fake = FakeApi(corrupt_exports=True)
    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    report = await _execute(
        _options(tmp_path),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "failed"
    provider = report["providers"][0]
    assert provider["error_code"] == "copy_fidelity"
    assert provider["copy_equal"] is False
    assert not fake.proofread_enqueued


async def test_origin_mismatch_blocks_enqueue(tmp_path: Path) -> None:
    fake = FakeApi()
    # make put_key report origin mismatch
    original_handler = fake.handler

    def handler(request: httpx.Request) -> httpx.Response:
        response = original_handler(request)
        if request.method == "PUT" and request.url.path == "/api/settings/llm-key":
            return httpx.Response(
                200,
                json={"configured": True, "source": "db", "origin_matches": False},
            )
        return response

    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    report = await _execute(
        _options(tmp_path),
        env=env,
        transport=httpx.MockTransport(handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "failed"
    assert report["providers"][0]["error_code"] == "key_origin_mismatch"
    assert not fake.proofread_enqueued


async def test_terminal_failed_capped_code_detail(tmp_path: Path) -> None:
    fake = FakeApi(proofread_status="failed")
    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    report = await _execute(
        _options(tmp_path),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        sleep=_noop_sleep,
    )
    provider = report["providers"][0]
    assert provider["status"] == "failed"
    assert provider["terminal_outcome"] == "failed"
    assert provider["error_code"] == "llm_bad_request"
    assert provider["error_detail"] is not None
    assert len(provider["error_detail"]) <= 200


async def test_terminal_noop_is_valid_pass(tmp_path: Path) -> None:
    fake = FakeApi(proofread_status="noop")
    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    report = await _execute(
        _options(tmp_path),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "passed"
    assert report["providers"][0]["terminal_outcome"] == "noop"


async def test_doc_too_large_enqueue_maps_without_cap_increase(
    tmp_path: Path,
) -> None:
    fake = FakeApi(enqueue_status=422, enqueue_code="doc_too_large")
    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    report = await _execute(
        _options(tmp_path),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "failed"
    assert report["providers"][0]["error_code"] == "doc_too_large"
    # the verifier never raises proofread.max_doc_chars
    assert report["restoration"]["state"] == "restored"


async def test_final_provider_reapplied_as_deliberate_state(tmp_path: Path) -> None:
    fake = FakeApi()
    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    report = await _execute(
        _options(tmp_path, final_provider="gigachat"),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "passed"
    assert report["restoration"]["state"] == "final_provider"
    assert report["restoration"]["final_provider_applied"] is True
    # provider switch PUT + deliberate final-provider re-apply PUT
    assert sum(1 for m, p in fake.calls if m == "PUT" and p == "/api/settings") == 2
    assert fake.settings["llm"]["base_url"] == "https://api.deepseek.com"


async def test_final_provider_alpha_ends_on_alpha_after_beta(
    tmp_path: Path,
) -> None:
    fake = FakeApi()
    env: dict[str, str] = {}
    env.update(_profile_env(tmp_path, name="alpha", base_url="https://alpha.example.com/v1"))
    env.update(_profile_env(tmp_path, name="beta", base_url="https://beta.example.com/v1"))
    restore_key_file = tmp_path / "restore-key"
    restore_key_file.write_text(PROVIDER_KEY)
    report = await _execute(
        _options(
            tmp_path,
            providers=["alpha", "beta"],
            final_provider="alpha",
            restore_key_file=str(restore_key_file),
        ),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "passed"
    assert report["restoration"]["state"] == "final_provider"
    assert report["restoration"]["final_provider"] == "alpha"
    # beta ran last in the loop, but the deliberate final state is alpha
    assert fake.settings["llm"]["base_url"] == "https://alpha.example.com/v1"


async def test_post_restore_divergence_fails_overall(tmp_path: Path) -> None:
    # Reproduction: exact restore API calls all succeed, but the effective
    # settings afterwards diverge (concurrent/lost update). The run must fail
    # truthfully instead of reporting a false pass.
    fake = FakeApi()
    original = fake.handler
    settings_puts = 0
    diverged = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal settings_puts, diverged
        if request.method == "PUT" and request.url.path == "/api/settings":
            settings_puts += 1
            if settings_puts >= 2:  # compensating restore PUT
                diverged = True
            return original(request)
        if (
            diverged
            and request.method == "GET"
            and request.url.path == "/api/settings"
        ):
            payload = json.loads(json.dumps(fake.settings))
            payload["llm"]["base_url"] = "https://diverged.example.com/v1"
            return httpx.Response(200, json=payload)
        return original(request)

    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    report = await _execute(
        _options(tmp_path),
        env=env,
        transport=httpx.MockTransport(handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "failed"
    restoration = report["restoration"]
    assert restoration["state"] == "failed"
    assert restoration["verification"]["verified"] is False
    assert restoration["verification"]["error_code"] == "end_state_mismatch"
    assert "base_url" in restoration["verification"]["mismatched_fields"]


async def test_post_final_provider_divergence_fails(
    tmp_path: Path,
) -> None:
    # Reproduction: --final-provider API calls all succeed, but the effective
    # settings afterwards are still the original provider. No false
    # final_provider_applied=true and no false overall pass.
    fake = FakeApi()
    original = fake.handler
    original_snapshot = json.loads(json.dumps(fake.settings))
    settings_puts = 0
    diverged = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal settings_puts, diverged
        if request.method == "PUT" and request.url.path == "/api/settings":
            settings_puts += 1
            if settings_puts >= 2:  # final-provider re-apply PUT
                diverged = True
            return original(request)
        if (
            diverged
            and request.method == "GET"
            and request.url.path == "/api/settings"
        ):
            # effective state is stuck on the original (beta) configuration
            return httpx.Response(200, json=original_snapshot)
        return original(request)

    env = _profile_env(tmp_path, base_url="https://alpha.example.com/v1")
    restore_key_file = tmp_path / "restore-key"
    restore_key_file.write_text(PROVIDER_KEY)
    report = await _execute(
        _options(
            tmp_path,
            final_provider="gigachat",
            restore_key_file=str(restore_key_file),
        ),
        env=env,
        transport=httpx.MockTransport(handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "failed"
    restoration = report["restoration"]
    assert restoration["final_provider_applied"] is False
    assert restoration["final_provider_verification"]["verified"] is False
    assert "base_url" in restoration["final_provider_verification"]["mismatched_fields"]
    # fell back to the compensating restoration path and verified it
    assert restoration["state"] == "restored"
    assert restoration["verification"]["verified"] is True


@pytest.mark.parametrize("failure", ["http", "connect"])
async def test_end_state_readback_failure_fails_truthfully(
    tmp_path: Path, failure: str
) -> None:
    fake = FakeApi()
    original = fake.handler
    settings_puts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal settings_puts
        if request.method == "PUT" and request.url.path == "/api/settings":
            settings_puts += 1
        if (
            settings_puts >= 2
            and request.method == "GET"
            and request.url.path == "/api/settings"
        ):
            if failure == "http":
                return httpx.Response(
                    503, json={"detail": {"code": "settings_unavailable"}}
                )
            raise httpx.ConnectError("connection refused")
        return original(request)

    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    report = await _execute(
        _options(tmp_path),
        env=env,
        transport=httpx.MockTransport(handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "failed"
    restoration = report["restoration"]
    assert restoration["state"] == "failed"
    assert restoration["verification"]["verified"] is False
    if failure == "http":
        assert restoration["verification"]["error_code"] == "settings_unavailable"
    else:
        assert restoration["verification"]["error_code"] == "internal_error:ConnectError"


async def test_restore_mode_end_state_mismatch_fails(tmp_path: Path) -> None:
    fake = FakeApi()
    state_path = tmp_path / "state.json"
    write_recovery_state(
        state_path,
        RecoveryState(
            api_base="http://testserver",
            document_id=7,
            llm=_llm_snapshot(),
            llm_key={"configured": True, "source": "db", "origin_matches": True},
            restore_key_file=None,
        ),
    )
    key_file = tmp_path / "restore-key"
    key_file.write_text(PROVIDER_KEY)
    original = fake.handler
    puts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal puts
        if request.method == "PUT":
            puts += 1
        if (
            puts >= 2
            and request.method == "GET"
            and request.url.path == "/api/settings"
        ):
            payload = json.loads(json.dumps(fake.settings))
            payload["llm"]["model"] = "wrong-model"
            return httpx.Response(200, json=payload)
        return original(request)

    report = await _execute(
        _options(
            tmp_path,
            mode="restore",
            providers=[],
            state_path=state_path,
            restore_key_file=str(key_file),
        ),
        env={},
        transport=httpx.MockTransport(handler),
    )
    assert report["status"] == "failed"
    restoration = report["restoration"]
    assert restoration["state"] == "failed"
    assert restoration["verification"]["verified"] is False
    assert "model" in restoration["verification"]["mismatched_fields"]


async def test_keyerror_after_mutation_triggers_restore(
    tmp_path: Path,
) -> None:
    # Data KeyError injection after the first mutation (settings PUT): the
    # broad compensation path and bounded non-secret classification must still
    # occur.
    fake = FakeApi()
    original = fake.handler
    key_puts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal key_puts
        if request.method == "PUT" and request.url.path == "/api/settings/llm-key":
            key_puts += 1
            if key_puts == 1:
                raise KeyError("api_key")
        return original(request)

    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    report = await _execute(
        _options(tmp_path),
        env=env,
        transport=httpx.MockTransport(handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "failed"
    assert report["loop_error"]["error_code"] == "internal_error"
    assert report["loop_error"]["error_detail"] == "KeyError"
    # compensating restore still ran and verified the end state
    assert report["restoration"]["state"] == "restored"
    put_paths = [p for m, p in fake.calls if m == "PUT"]
    assert put_paths.count("/api/settings") >= 2


async def test_final_provider_application_failure_falls_back(
    tmp_path: Path,
) -> None:
    fake = FakeApi()
    original = fake.handler
    key_puts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal key_puts
        if request.method == "PUT" and request.url.path == "/api/settings/llm-key":
            key_puts += 1
            if key_puts == 2:  # final-provider re-apply key PUT fails
                return httpx.Response(
                    500, json={"detail": {"code": "key_put_failed"}}
                )
        return original(request)

    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    report = await _execute(
        _options(tmp_path, final_provider="gigachat"),
        env=env,
        transport=httpx.MockTransport(handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "failed"
    restoration = report["restoration"]
    assert restoration["state"] == "restored"
    assert restoration["final_provider_applied"] is False


def test_provider_env_slug_replaces_punctuation(tmp_path: Path) -> None:
    key_file = tmp_path / "alpha-beta-key"
    key_file.write_text(PROVIDER_KEY)
    env = {
        "SCRIBE_VERIFY_ALPHA_BETA_BASE_URL": "https://alpha-beta.example.com/v1",
        "SCRIBE_VERIFY_ALPHA_BETA_MODEL": "Model-1",
        "SCRIBE_VERIFY_ALPHA_BETA_KEY_FILE": str(key_file),
    }
    profiles = load_provider_profiles(["alpha-beta"], env)
    assert profiles[0].name == "alpha-beta"
    # planned alphanumeric names remain unchanged
    assert load_provider_profiles(["gigachat"], _profile_env(tmp_path))[0].name == "gigachat"


def test_full_mode_requires_state_at_cli(capsys: pytest.CaptureFixture[str]) -> None:
    from scribe.provider_verify import main

    rc = main(
        [
            "--api-base",
            "http://testserver",
            "--mode",
            "full",
            "--providers",
            "gigachat",
            "--confirm-production-mutation",
        ]
    )
    assert rc == 2
    assert "state_required" in capsys.readouterr().err


def test_poll_option_validation_at_cli(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scribe.provider_verify import main

    base = [
        "--api-base",
        "http://testserver",
        "--mode",
        "full",
        "--providers",
        "gigachat",
        "--confirm-production-mutation",
        "--state",
        "state.json",
    ]
    assert main([*base, "--poll-timeout-s", "0"]) == 2
    assert "invalid_poll_timeout_s" in capsys.readouterr().err
    assert main([*base, "--poll-interval-s", "-1"]) == 2
    assert "invalid_poll_interval_s" in capsys.readouterr().err


async def test_invalid_final_provider_causes_no_mutation(
    tmp_path: Path,
) -> None:
    fake = FakeApi()
    env: dict[str, str] = {}
    env.update(_profile_env(tmp_path, name="alpha", base_url="https://alpha.example.com/v1"))
    env.update(_profile_env(tmp_path, name="beta", base_url="https://beta.example.com/v1"))
    with pytest.raises(ProviderSetupError) as exc_info:
        await _execute(
            _options(tmp_path, providers=["alpha", "beta"], final_provider="gamma"),
            env=env,
            transport=httpx.MockTransport(fake.handler),
            sleep=_noop_sleep,
        )
    assert exc_info.value.code == "final_provider_not_in_providers"
    assert not any(method in ("PUT", "POST", "DELETE") for method, _ in fake.calls)


# --- Finding 1: non-API exceptions must not bypass compensation --------------


async def test_connect_error_after_mutation_triggers_restore(
    tmp_path: Path,
) -> None:
    fake = FakeApi()
    original = fake.handler

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/proofread"):
            raise httpx.ConnectError("connection refused")
        return original(request)

    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    report_path = tmp_path / "report.json"
    report = await _execute(
        _options(tmp_path, report_path=report_path),
        env=env,
        transport=httpx.MockTransport(handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "failed"
    assert report["loop_error"]["error_code"] == "internal_error"
    assert report["loop_error"]["error_detail"] == "ConnectError"
    # compensating restore still ran and the redacted report was written
    put_paths = [p for m, p in fake.calls if m == "PUT"]
    assert put_paths.count("/api/settings") >= 2
    assert report["restoration"]["state"] == "restored"
    assert report_path.is_file()
    json.loads(report_path.read_text())


async def test_json_decode_failure_after_mutation_triggers_restore(
    tmp_path: Path,
) -> None:
    fake = FakeApi()
    original = fake.handler

    def handler(request: httpx.Request) -> httpx.Response:
        # break only the polled copy document (first import -> id 100) so the
        # failure happens inside the provider loop, after the first mutation
        if request.method == "GET" and request.url.path == "/api/documents/100":
            return httpx.Response(200, text="not-json{{{")
        return original(request)

    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    report = await _execute(
        _options(tmp_path),
        env=env,
        transport=httpx.MockTransport(handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "failed"
    assert report["loop_error"]["error_code"] == "internal_error"
    put_paths = [p for m, p in fake.calls if m == "PUT"]
    assert put_paths.count("/api/settings") >= 2


# --- Finding 3: in-flight utterance refusal ----------------------------------


def _in_flight_detail(status: str) -> dict[str, Any]:
    detail = _doc_detail(7)
    detail["utterances"].append(
        {
            "id": 50,
            "seq": 50,
            "kind": "speech",
            "status": status,
            "text": "in flight",
            "version_id": None,
            "edits": [],
        }
    )
    detail["utterances"].append(
        {
            "id": 51,
            "seq": 51,
            "kind": "proofread",
            "status": "applied",
            "text": "Вычитка",
            "version_id": None,
            "edits": [],
            "error_code": None,
            "error_detail": None,
        }
    )
    return detail


@pytest.mark.parametrize("status", ["collecting", "pending", "processing"])
async def test_in_flight_utterances_refuse_before_mutation(
    tmp_path: Path, status: str
) -> None:
    fake = FakeApi(document_detail=_in_flight_detail(status))
    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    report = await _execute(
        _options(tmp_path),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "aborted"
    assert report["error_code"] == "in_flight_utterances"
    assert report["in_flight_guard"]["override_used"] is False
    assert not any(method in ("PUT", "POST", "DELETE") for method, _ in fake.calls)


async def test_allow_in_flight_override_permits_run(tmp_path: Path) -> None:
    fake = FakeApi(document_detail=_in_flight_detail("pending"))
    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    report = await _execute(
        _options(tmp_path, allow_in_flight=True),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "passed"
    assert report["in_flight_guard"]["override_used"] is True
    assert fake.proofread_enqueued


async def test_direct_mode_ignores_in_flight_guard(tmp_path: Path) -> None:
    fake = FakeApi(document_detail=_in_flight_detail("pending"))
    env = _profile_env(tmp_path)
    await _execute(
        _options(tmp_path, mode="direct"),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        editor_runner=_fake_editor_pass,
        proofread_runner=_fake_smoke_pass,
    )
    # direct mode is non-mutating and does not run the in-flight guard
    assert not any(method in ("PUT", "POST", "DELETE") for method, _ in fake.calls)


# --- provider setup failures -------------------------------------------------


def test_missing_key_file_provider_setup_failure(tmp_path: Path) -> None:
    env = {
        "SCRIBE_VERIFY_GIGACHAT_BASE_URL": "https://provider.example.com/v1",
        "SCRIBE_VERIFY_GIGACHAT_MODEL": "Model-1",
        "SCRIBE_VERIFY_GIGACHAT_KEY_FILE": str(tmp_path / "missing"),
    }
    with pytest.raises(ProviderSetupError) as exc_info:
        load_provider_profiles(["gigachat"], env)
    assert exc_info.value.code == "provider_key_file_missing"


async def test_missing_key_file_no_settings_mutation(tmp_path: Path) -> None:
    fake = FakeApi()
    env = {
        "SCRIBE_VERIFY_GIGACHAT_BASE_URL": "https://api.deepseek.com",
        "SCRIBE_VERIFY_GIGACHAT_MODEL": "Model-1",
        "SCRIBE_VERIFY_GIGACHAT_KEY_FILE": str(tmp_path / "missing"),
    }
    with pytest.raises(ProviderSetupError):
        await _execute(
            _options(tmp_path),
            env=env,
            transport=httpx.MockTransport(fake.handler),
            sleep=_noop_sleep,
        )
    assert not any(method == "PUT" for method, _ in fake.calls)


def test_read_provider_key_never_echoes(tmp_path: Path) -> None:
    key_file = tmp_path / "key"
    key_file.write_text(PROVIDER_KEY)
    from scribe.provider_verify import ProviderProfile

    profile = ProviderProfile(
        name="gigachat",
        base_url="https://provider.example.com/v1",
        model="Model-1",
        key_file=key_file,
    )
    assert read_provider_key(profile) == PROVIDER_KEY


# --- direct mode -------------------------------------------------------------


async def _fake_editor_pass(**_kwargs: Any) -> dict[str, Any]:
    return {"status": "passed", "error_code": None, "error_detail": None, "op_count": 2}


async def _fake_editor_noop(**_kwargs: Any) -> dict[str, Any]:
    return {
        "status": "failed",
        "error_code": "editor_noop_unexpected",
        "error_detail": "replica originally produced edits",
        "op_count": 0,
    }


async def _fake_smoke_pass(**_kwargs: Any) -> dict[str, Any]:
    return {"status": "passed", "error_code": None, "error_detail": None}


async def test_direct_mode_passes_with_non_noop_ops(tmp_path: Path) -> None:
    fake = FakeApi(document_detail=_speech_detail())
    env = _profile_env(tmp_path)
    report = await _execute(
        _options(tmp_path, mode="direct"),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        editor_runner=_fake_editor_pass,
        proofread_runner=_fake_smoke_pass,
    )
    assert report["status"] == "passed"
    assert report["providers"][0]["op_count"] == 2
    assert not any(method in ("PUT", "POST", "DELETE") for method, _ in fake.calls)


async def test_direct_mode_noop_is_semantic_failure(tmp_path: Path) -> None:
    fake = FakeApi(document_detail=_speech_detail())
    env = _profile_env(tmp_path)
    report = await _execute(
        _options(tmp_path, mode="direct"),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        editor_runner=_fake_editor_noop,
        proofread_runner=_fake_smoke_pass,
    )
    assert report["status"] == "failed"
    assert report["providers"][0]["error_code"] == "editor_noop_unexpected"


async def test_direct_mode_no_source_replica(tmp_path: Path) -> None:
    detail = _speech_detail()
    detail["utterances"] = [
        row
        for row in detail["utterances"]
        if not (row["kind"] == "speech" and row["edits"])
    ]
    fake = FakeApi(document_detail=detail)
    env = _profile_env(tmp_path)
    report = await _execute(
        _options(tmp_path, mode="direct"),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        editor_runner=_fake_editor_pass,
        proofread_runner=_fake_smoke_pass,
    )
    assert report["status"] == "failed"
    assert report["providers"][0]["error_code"] == "no_source_replica"


# --- restore mode ------------------------------------------------------------


async def test_restore_mode_restores_from_state_file(tmp_path: Path) -> None:
    fake = FakeApi()
    state_path = tmp_path / "state.json"
    write_recovery_state(
        state_path,
        RecoveryState(
            api_base="http://testserver",
            document_id=7,
            llm=_llm_snapshot(),
            llm_key={"configured": True, "source": "db", "origin_matches": True},
            restore_key_file=None,
        ),
    )
    key_file = tmp_path / "restore-key"
    key_file.write_text(PROVIDER_KEY)
    report = await _execute(
        _options(
            tmp_path,
            mode="restore",
            providers=[],
            state_path=state_path,
            restore_key_file=str(key_file),
        ),
        env={},
        transport=httpx.MockTransport(fake.handler),
    )
    assert report["status"] == "passed"
    assert report["restoration"]["key_action"] == "restored"
    assert report["restoration"]["verification"]["verified"] is True
    methods = [method for method, _ in fake.calls]
    # read-only auth preflight GET, settings PUT, key PUT, then
    # effective-settings readback verification
    assert methods == ["GET", "PUT", "PUT", "GET"]


async def test_restore_mode_db_key_unavailable_aborts(tmp_path: Path) -> None:
    fake = FakeApi()
    state_path = tmp_path / "state.json"
    write_recovery_state(
        state_path,
        RecoveryState(
            api_base="http://testserver",
            document_id=7,
            llm=_llm_snapshot(),
            llm_key={"configured": True, "source": "db", "origin_matches": True},
            restore_key_file=None,
        ),
    )
    report = await _execute(
        _options(tmp_path, mode="restore", providers=[], state_path=state_path),
        env={},
        transport=httpx.MockTransport(fake.handler),
    )
    assert report["status"] == "failed"
    assert report["restoration"]["error_code"] == "restore_key_unavailable"
    assert not any(method == "PUT" for method, _ in fake.calls)


# --- API client security headers ---------------------------------------------


async def test_api_client_sends_csrf_headers_on_non_get() -> None:
    seen: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.headers))
        return httpx.Response(200, json={"ok": True})

    from scribe.provider_verify import VerifyApiClient

    client = VerifyApiClient("http://testserver", transport=httpx.MockTransport(handler))
    await client.delete_key()
    await client.aclose()
    assert seen[0].get("x-scribe") == "1"
    assert seen[0].get("content-type") == "application/json"


async def test_verify_api_client_redirect_not_followed() -> None:
    """Redirect responses are not followed; exactly one transport request."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            302,
            headers={"Location": "http://internal.example.com/api/settings"},
            json={"detail": {"code": "redirect_not_followed"}},
        )

    from scribe.provider_verify import VerifyApiClient

    client = VerifyApiClient("http://testserver", transport=httpx.MockTransport(handler))
    # 302 is not >= 400, so no VerifyApiError is raised; the response is returned
    response = await client._request("GET", "/api/settings")
    await client.aclose()

    assert response.status_code == 302
    assert len(requests) == 1


# --- stage 050: operator cookie authentication --------------------------------


async def test_cookie_auth_login_once_before_mode_endpoints(
    tmp_path: Path,
) -> None:
    fake = FakeApi()
    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    env.update(_auth_env(tmp_path))
    report = await _execute(
        _options(tmp_path),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "passed"
    # login is the first API call and happens exactly once
    assert fake.calls[0] == ("POST", "/api/auth/login")
    assert sum(1 for method, path in fake.calls if path == "/api/auth/login") == 1
    login = fake.login_calls[0]
    assert login["x_scribe"] == "1"
    assert login["content_type"] == "application/json"
    assert login["cookie"] is None
    # every subsequent API call carries the retained session cookie
    assert fake.session_cookie_seen
    assert all(cookie == SESSION_TOKEN for cookie in fake.session_cookie_seen)
    # the cookie-authenticated mutation path succeeded
    assert fake.proofread_enqueued


async def test_restore_mode_logs_in_once_before_restore(tmp_path: Path) -> None:
    fake = FakeApi()
    state_path = tmp_path / "state.json"
    write_recovery_state(
        state_path,
        RecoveryState(
            api_base="http://testserver",
            document_id=7,
            llm=_llm_snapshot(),
            llm_key={"configured": True, "source": "db", "origin_matches": True},
            restore_key_file=None,
        ),
    )
    key_file = tmp_path / "restore-key"
    key_file.write_text(PROVIDER_KEY)
    report = await _execute(
        _options(
            tmp_path,
            mode="restore",
            providers=[],
            state_path=state_path,
            restore_key_file=str(key_file),
        ),
        env=_auth_env(tmp_path),
        transport=httpx.MockTransport(fake.handler),
    )
    assert report["status"] == "passed"
    assert fake.calls[0] == ("POST", "/api/auth/login")
    assert sum(1 for method, path in fake.calls if path == "/api/auth/login") == 1
    # login first, then the read-only preflight, then the mutation
    assert fake.calls[1] == ("GET", "/api/settings")
    assert ("PUT", "/api/settings") in fake.calls


@pytest.mark.parametrize(
    ("status", "code"),
    [(401, "authentication_required"), (403, "admin_required")],
)
async def test_restore_mode_unauthenticated_preflight_raises_before_mutation(
    tmp_path: Path,
    status: int,
    code: str,
) -> None:
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        return httpx.Response(status, json={"detail": {"code": code}})

    state_path = tmp_path / "state.json"
    write_recovery_state(
        state_path,
        RecoveryState(
            api_base="http://testserver",
            document_id=7,
            llm=_llm_snapshot(),
            llm_key={"configured": True, "source": "db", "origin_matches": True},
            restore_key_file=None,
        ),
    )
    with pytest.raises(VerifyApiError) as exc_info:
        await _execute(
            _options(tmp_path, mode="restore", providers=[], state_path=state_path),
            env={},
            transport=httpx.MockTransport(handler),
        )
    assert exc_info.value.status == status
    assert exc_info.value.code == code
    # the only mode-specific probe is the read-only settings GET; no mutation
    assert seen == [("GET", "/api/settings")]


def test_main_restore_preflight_auth_failure_reaches_exit_2_surface(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import scribe.provider_verify as provider_verify_module

    class PreflightFailingClient:
        def __init__(self, api_base: str, transport: Any = None) -> None:
            self.calls: list[tuple[str, str]] = []

        async def login(self, username: str, password: str) -> None:
            self.calls.append(("POST", "/api/auth/login"))

        async def get_settings(self) -> dict[str, Any]:
            self.calls.append(("GET", "/api/settings"))
            raise VerifyApiError(401, "authentication_required")

        async def aclose(self) -> None:
            pass

    monkeypatch.setattr(
        provider_verify_module, "VerifyApiClient", PreflightFailingClient
    )
    auth_env = _auth_env(tmp_path)
    monkeypatch.setenv("SCRIBE_VERIFY_USERNAME", auth_env["SCRIBE_VERIFY_USERNAME"])
    monkeypatch.setenv(
        "SCRIBE_VERIFY_PASSWORD_FILE", auth_env["SCRIBE_VERIFY_PASSWORD_FILE"]
    )
    state_path = tmp_path / "state.json"
    write_recovery_state(
        state_path,
        RecoveryState(
            api_base="http://testserver",
            document_id=7,
            llm=_llm_snapshot(),
            llm_key={"configured": True, "source": "none", "origin_matches": True},
            restore_key_file=None,
        ),
    )
    rc = provider_verify_module.main(
        [
            "--api-base",
            "http://testserver",
            "--mode",
            "restore",
            "--state",
            str(state_path),
        ]
    )
    assert rc == 2
    captured = capsys.readouterr()
    assert "api_error status=401 code=authentication_required" in captured.err
    assert "SCRIBE_VERIFY_USERNAME" in captured.err
    assert "SCRIBE_VERIFY_PASSWORD_FILE" in captured.err
    assert "Traceback" not in captured.err
    assert VERIFY_PASSWORD not in captured.err
    assert VERIFY_PASSWORD not in captured.out


async def test_password_file_content_is_redaction_scanned_and_absent_from_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scribe.provider_verify as provider_verify_module

    fake = FakeApi()
    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    env.update(_auth_env(tmp_path))
    report_path = tmp_path / "report.json"
    captured_keys: list[list[str]] = []
    original = provider_verify_module.assert_no_key_leak

    def spy(report: Any, keys: list[str]) -> None:
        captured_keys.append(list(keys))
        original(report, keys)

    monkeypatch.setattr(provider_verify_module, "assert_no_key_leak", spy)
    report = await _execute(
        _options(tmp_path, report_path=report_path),
        env=env,
        transport=httpx.MockTransport(fake.handler),
        sleep=_noop_sleep,
    )
    assert report["status"] == "passed"
    assert captured_keys
    assert any(VERIFY_PASSWORD in keys for keys in captured_keys)
    raw = report_path.read_text()
    assert VERIFY_PASSWORD not in raw
    assert SESSION_TOKEN not in raw


def test_report_redaction_detects_planted_verify_password() -> None:
    report = {"providers": [{"error_detail": f"leak {VERIFY_PASSWORD}"}]}
    with pytest.raises(ReportRedactionError):
        assert_no_key_leak(report, [VERIFY_PASSWORD])


@pytest.mark.parametrize("missing", ["username", "password_file"])
async def test_verify_auth_env_incomplete_fails_before_api_use(
    tmp_path: Path, missing: str
) -> None:
    fake = FakeApi()
    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    if missing == "username":
        password_file = tmp_path / "verify-password"
        password_file.write_text(VERIFY_PASSWORD + "\n")
        password_file.chmod(0o600)
        env["SCRIBE_VERIFY_PASSWORD_FILE"] = str(password_file)
    else:
        env["SCRIBE_VERIFY_USERNAME"] = VERIFY_USERNAME
    with pytest.raises(VerifySetupError) as exc_info:
        await _execute(
            _options(tmp_path),
            env=env,
            transport=httpx.MockTransport(fake.handler),
            sleep=_noop_sleep,
        )
    assert exc_info.value.code == "verify_auth_env_incomplete"
    assert fake.calls == []


async def test_verify_username_invalid_fails_before_api_use(
    tmp_path: Path,
) -> None:
    fake = FakeApi()
    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    env.update(_auth_env(tmp_path, username="INVALID USER"))
    with pytest.raises(VerifySetupError) as exc_info:
        await _execute(
            _options(tmp_path),
            env=env,
            transport=httpx.MockTransport(fake.handler),
            sleep=_noop_sleep,
        )
    assert exc_info.value.code == "verify_username_invalid"
    assert fake.calls == []


async def test_verify_password_file_missing_fails_before_api_use(
    tmp_path: Path,
) -> None:
    fake = FakeApi()
    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    env["SCRIBE_VERIFY_USERNAME"] = VERIFY_USERNAME
    env["SCRIBE_VERIFY_PASSWORD_FILE"] = str(tmp_path / "missing-pw")
    with pytest.raises(VerifySetupError) as exc_info:
        await _execute(
            _options(tmp_path),
            env=env,
            transport=httpx.MockTransport(fake.handler),
            sleep=_noop_sleep,
        )
    assert exc_info.value.code == "verify_password_file_missing"
    assert fake.calls == []


@pytest.mark.skipif(os.name != "posix", reason="POSIX mode bits required")
async def test_verify_password_file_insecure_permissions_fail_before_api_use(
    tmp_path: Path,
) -> None:
    fake = FakeApi()
    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    password_file = tmp_path / "verify-password"
    password_file.write_text(VERIFY_PASSWORD + "\n")
    password_file.chmod(0o644)
    env["SCRIBE_VERIFY_USERNAME"] = VERIFY_USERNAME
    env["SCRIBE_VERIFY_PASSWORD_FILE"] = str(password_file)
    with pytest.raises(VerifySetupError) as exc_info:
        await _execute(
            _options(tmp_path),
            env=env,
            transport=httpx.MockTransport(fake.handler),
            sleep=_noop_sleep,
        )
    assert exc_info.value.code == "verify_password_file_permissions"
    assert fake.calls == []


@pytest.mark.skipif(
    os.name != "posix" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="POSIX mode bits and a non-root user required",
)
async def test_verify_password_file_unreadable_fails_before_api_use(
    tmp_path: Path,
) -> None:
    fake = FakeApi()
    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    password_file = tmp_path / "verify-password"
    password_file.write_text(VERIFY_PASSWORD + "\n")
    password_file.chmod(0o000)
    env["SCRIBE_VERIFY_USERNAME"] = VERIFY_USERNAME
    env["SCRIBE_VERIFY_PASSWORD_FILE"] = str(password_file)
    with pytest.raises(VerifySetupError) as exc_info:
        await _execute(
            _options(tmp_path),
            env=env,
            transport=httpx.MockTransport(fake.handler),
            sleep=_noop_sleep,
        )
    assert exc_info.value.code == "verify_password_file_unreadable"
    assert fake.calls == []


async def test_verify_password_file_invalid_content_fails_before_api_use(
    tmp_path: Path,
) -> None:
    fake = FakeApi()
    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    password_file = tmp_path / "verify-password"
    password_file.write_text("short\n")
    password_file.chmod(0o600)
    env["SCRIBE_VERIFY_USERNAME"] = VERIFY_USERNAME
    env["SCRIBE_VERIFY_PASSWORD_FILE"] = str(password_file)
    with pytest.raises(VerifySetupError) as exc_info:
        await _execute(
            _options(tmp_path),
            env=env,
            transport=httpx.MockTransport(fake.handler),
            sleep=_noop_sleep,
        )
    assert exc_info.value.code == "verify_password_file_invalid"
    assert fake.calls == []


async def test_login_401_raises_verify_api_error_without_mode_work(
    tmp_path: Path,
) -> None:
    fake = FakeApi()
    original = fake.handler

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/api/auth/login":
            return httpx.Response(
                401, json={"detail": {"code": "invalid_credentials"}}
            )
        return original(request)

    env = _profile_env(tmp_path, base_url="https://api.deepseek.com")
    env.update(_auth_env(tmp_path))
    with pytest.raises(VerifyApiError) as exc_info:
        await _execute(
            _options(tmp_path),
            env=env,
            transport=httpx.MockTransport(handler),
            sleep=_noop_sleep,
        )
    assert exc_info.value.status == 401
    assert exc_info.value.code == "invalid_credentials"
    # no mode-specific API work happened after the failed login
    assert fake.calls == []


@pytest.mark.parametrize(
    ("status", "code"),
    [(401, "invalid_credentials"), (403, "admin_required")],
)
def test_main_surfaces_api_auth_errors_as_classified_exit_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status: int,
    code: str,
) -> None:
    import scribe.provider_verify as provider_verify_module

    async def failing_execute(options: Any, **kwargs: Any) -> dict[str, Any]:
        raise VerifyApiError(status, code)

    monkeypatch.setattr(provider_verify_module, "_execute", failing_execute)
    password_file = tmp_path / "verify-password"
    password_file.write_text(VERIFY_PASSWORD + "\n")
    password_file.chmod(0o600)
    monkeypatch.setenv("SCRIBE_VERIFY_USERNAME", VERIFY_USERNAME)
    monkeypatch.setenv("SCRIBE_VERIFY_PASSWORD_FILE", str(password_file))
    rc = provider_verify_module.main(
        [
            "--api-base",
            "http://testserver",
            "--mode",
            "full",
            "--providers",
            "gigachat",
            "--confirm-production-mutation",
            "--state",
            "state.json",
        ]
    )
    assert rc == 2
    captured = capsys.readouterr()
    assert f"status={status}" in captured.err
    assert code in captured.err
    assert "SCRIBE_VERIFY_USERNAME" in captured.err
    assert "SCRIBE_VERIFY_PASSWORD_FILE" in captured.err
    assert "Traceback" not in captured.err
    assert VERIFY_PASSWORD not in captured.err
    assert VERIFY_PASSWORD not in captured.out


def test_main_surfaces_api_non_auth_errors_with_neutral_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import scribe.provider_verify as provider_verify_module

    async def failing_execute(options: Any, **kwargs: Any) -> dict[str, Any]:
        raise VerifyApiError(500, "http_500")

    monkeypatch.setattr(provider_verify_module, "_execute", failing_execute)
    password_file = tmp_path / "verify-password"
    password_file.write_text(VERIFY_PASSWORD + "\n")
    password_file.chmod(0o600)
    monkeypatch.setenv("SCRIBE_VERIFY_USERNAME", VERIFY_USERNAME)
    monkeypatch.setenv("SCRIBE_VERIFY_PASSWORD_FILE", str(password_file))
    rc = provider_verify_module.main(
        [
            "--api-base",
            "http://testserver",
            "--mode",
            "full",
            "--providers",
            "gigachat",
            "--confirm-production-mutation",
            "--state",
            "state.json",
        ]
    )
    assert rc == 2
    captured = capsys.readouterr()
    assert "status=500" in captured.err
    assert "http_500" in captured.err
    assert "check server availability" in captured.err
    assert "SCRIBE_VERIFY_USERNAME" not in captured.err
    assert "SCRIBE_VERIFY_PASSWORD_FILE" not in captured.err
    assert "Traceback" not in captured.err
    assert VERIFY_PASSWORD not in captured.err
    assert VERIFY_PASSWORD not in captured.out
