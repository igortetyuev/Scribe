"""Stage 5.2 cross-stage integration tests for the security-remediation release.

These rows prove cross-module seams that the focused boundary suites cannot
reach because they share one in-memory StaticPool connection or use
hand-crafted fixed session cookies:

1. ADR-0001 durable throttling across a genuine full engine/process restart
   on a file-backed scratch database (the default suite's shared in-memory
   connection can mask missing commits).
2. The cross-endpoint shared pair budget: durable login failures and durable
   password-change failures are the same (ip, username) budget.
3. The full password-change lifecycle through chained real HTTP logins.
4. Idle-session expiry and activity touch through the real HTTP dependency
   seam with a login-issued cookie.
5. Sharing x quota actor attribution: an accepted editor's explicit LLM
   action on a shared document is charged to the acting editor, never to
   the document owner.

No external infrastructure is required, so this runs in the default suite.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from conftest import (
    AUTH_COOKIE_NAME,
    TEST_PASSWORD,
    TEST_PASSWORD_HASH,
    seeded_user_id,
)
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import create_async_engine

from scribe import db
from scribe.app import create_app
from scribe.db import Base, utcnow
from scribe.models import AuthLoginFailure, AuthSession, User, Utterance
from scribe.services import documents as documents_service
from scribe.services import worker as worker_service
from scribe.services.auth import SESSION_IDLE_TIMEOUT, token_digest
from scribe.services.costs import CostLimiter

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}
TOO_MANY_BODY = {"detail": {"code": "too_many_attempts"}}
QUOTA_BODY = {"detail": {"code": "quota_exceeded"}}

# Harness-internal scratch credentials only; never real secrets.
NEW_PASSWORD = "integration-Newpass-9271"
WRONG_PASSWORD = "integration-wrong-pass"


async def _seed_password_user(username: str) -> int:
    async with db.get_sessionmaker()() as session:
        user = User(username=username, password_hash=TEST_PASSWORD_HASH)
        session.add(user)
        await session.commit()
        return int(user.id)


async def _login(
    client: AsyncClient, username: str, password: str
) -> Any:
    return await client.post(
        "/api/auth/login",
        headers=JSON_HEADERS,
        json={"username": username, "password": password},
    )


async def _real_login(client: AsyncClient, username: str) -> None:
    response = await _login(client, username, TEST_PASSWORD)
    assert response.status_code == 200, response.text


async def _failure_count(username: str) -> int:
    async with db.get_sessionmaker()() as session:
        count = await session.scalar(
            select(func.count())
            .select_from(AuthLoginFailure)
            .where(AuthLoginFailure.username == username)
        )
        return int(count or 0)


# --- 1. ADR-0001 durability across a genuine restart -------------------------


async def test_durable_login_throttle_survives_full_engine_restart(
    tmp_path: Path,
) -> None:
    """Five failed logins through one engine/app; dispose the engine entirely
    (simulated process restart); a brand-new engine/app on the same file must
    still block the sixth attempt. The default suite's shared in-memory
    StaticPool connection cannot prove this cross-connection commit
    durability."""
    username = "restart-throttle-user"
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'restart.sqlite'}"

    engine1 = create_async_engine(db_url)
    async with engine1.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    db.set_engine(engine1)
    await _seed_password_user(username)

    app1 = create_app()
    transport1 = ASGITransport(app=app1)
    async with AsyncClient(transport=transport1, base_url="http://127.0.0.1") as c1:
        for _ in range(5):
            response = await _login(c1, username, WRONG_PASSWORD)
            assert response.status_code == 401

    # Full teardown: every connection of the first "process" is closed.
    await db.dispose_engine()

    engine2 = create_async_engine(db_url)
    db.set_engine(engine2)
    try:
        # The committed rows are visible from a genuinely independent
        # connection, proving they were durably committed rather than only
        # visible inside one shared in-memory connection.
        assert await _failure_count(username) == 5

        app2 = create_app()
        transport2 = ASGITransport(app=app2)
        async with AsyncClient(
            transport=transport2, base_url="http://127.0.0.1"
        ) as c2:
            blocked = await _login(c2, username, WRONG_PASSWORD)
            assert blocked.status_code == 429
            assert blocked.json() == TOO_MANY_BODY
            # A different username is not pair-blocked after restart.
            other = await _login(c2, "restart-other-user", WRONG_PASSWORD)
            assert other.status_code == 401
    finally:
        await db.dispose_engine()


# --- 2. Cross-endpoint shared durable pair budget ----------------------------


async def test_login_and_password_failures_share_durable_pair_budget(
    engine: Any,
) -> None:
    """Failures from POST /api/auth/login and POST /api/auth/password write
    the same durable (ip, username) budget: 3 failed logins plus 2 failed
    current-password verifications reach the pair limit of 5, after which
    both endpoints return 429 before any verification."""
    _ = engine
    username = "cross-endpoint-user"
    await _seed_password_user(username)
    app = create_app()
    transport = ASGITransport(app=app)
    async with (
        AsyncClient(transport=transport, base_url="http://127.0.0.1") as authed,
        AsyncClient(transport=transport, base_url="http://127.0.0.1") as anon,
    ):
        await _real_login(authed, username)

        # Three durable login failures for the same pair.
        for _ in range(3):
            response = await _login(anon, username, WRONG_PASSWORD)
            assert response.status_code == 401

        # Two durable wrong-current-password failures for the same pair.
        for _ in range(2):
            response = await authed.post(
                "/api/auth/password",
                headers=JSON_HEADERS,
                json={
                    "current_password": WRONG_PASSWORD,
                    "new_password": NEW_PASSWORD,
                },
            )
            assert response.status_code == 401
            assert response.json() == {"detail": {"code": "invalid_current_password"}}

        assert await _failure_count(username) == 5

        # The pair budget of 5 is now exhausted for BOTH endpoints.
        sixth_password = await authed.post(
            "/api/auth/password",
            headers=JSON_HEADERS,
            json={"current_password": WRONG_PASSWORD, "new_password": NEW_PASSWORD},
        )
        assert sixth_password.status_code == 429
        assert sixth_password.json() == TOO_MANY_BODY
        sixth_login = await _login(anon, username, WRONG_PASSWORD)
        assert sixth_login.status_code == 429
        assert sixth_login.json() == TOO_MANY_BODY
        # Throttle rejection happens before verification: no new failure rows.
        assert await _failure_count(username) == 5


# --- 3. Password-change lifecycle through chained real logins ----------------


async def test_password_change_lifecycle_through_chained_real_logins(
    engine: Any,
) -> None:
    """Real login on two independent clients; password change on the first;
    then the exact login-issued sessions and passwords behave per policy:
    current session retained, other session revoked, old password rejected,
    new password accepted at a fresh real login."""
    _ = engine
    username = "lifecycle-user"
    await _seed_password_user(username)
    app = create_app()
    transport = ASGITransport(app=app)
    async with (
        AsyncClient(transport=transport, base_url="http://127.0.0.1") as client_a,
        AsyncClient(transport=transport, base_url="http://127.0.0.1") as client_b,
        AsyncClient(transport=transport, base_url="http://127.0.0.1") as fresh,
    ):
        await _real_login(client_a, username)
        await _real_login(client_b, username)

        changed = await client_a.post(
            "/api/auth/password",
            headers=JSON_HEADERS,
            json={"current_password": TEST_PASSWORD, "new_password": NEW_PASSWORD},
        )
        assert changed.status_code == 204, changed.text

        # The changing session is retained; the other session is revoked.
        assert (await client_a.get("/api/auth/me")).status_code == 200
        revoked = await client_b.get("/api/auth/me")
        assert revoked.status_code == 401
        assert revoked.json() == {"detail": {"code": "authentication_required"}}

        # The old password no longer logs in; the new one does.
        old_login = await _login(fresh, username, TEST_PASSWORD)
        assert old_login.status_code == 401
        new_login = await _login(fresh, username, NEW_PASSWORD)
        assert new_login.status_code == 200
        assert new_login.json()["username"] == username


# --- 4. Idle expiry and activity touch through the HTTP seam -----------------


async def test_idle_expiry_and_touch_through_http_with_issued_cookie(
    engine: Any,
) -> None:
    """A real login-issued cookie is rejected once the session is idle beyond
    12h, and activity inside the idle window touches last_seen_at through the
    real HTTP dependency path."""
    _ = engine
    username = "idle-http-user"
    user_id = await _seed_password_user(username)
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        await _real_login(client, username)
        token = client.cookies.get(AUTH_COOKIE_NAME)
        assert token
        digest = token_digest(token)

        async def set_last_seen(age: timedelta) -> None:
            async with db.get_sessionmaker()() as session:
                row = await session.scalar(
                    select(AuthSession).where(AuthSession.token_digest == digest)
                )
                assert row is not None
                row.last_seen_at = utcnow() - age
                await session.commit()

        async def read_last_seen() -> Any:
            async with db.get_sessionmaker()() as session:
                row = await session.scalar(
                    select(AuthSession).where(AuthSession.token_digest == digest)
                )
                assert row is not None
                return row.last_seen_at

        # Inside the idle window the session is valid and the dependency
        # touches last_seen_at back to ~now.
        await set_last_seen(timedelta(hours=11))
        active = await client.get("/api/auth/me")
        assert active.status_code == 200
        assert active.json()["id"] == user_id
        seen_at = await read_last_seen()
        now = utcnow()
        if seen_at.tzinfo is None:
            seen_at = seen_at.replace(tzinfo=now.tzinfo)
        assert now - seen_at < timedelta(minutes=5)

        # Beyond the idle timeout the very same cookie is indistinguishable
        # from an absent session.
        await set_last_seen(SESSION_IDLE_TIMEOUT + timedelta(seconds=61))
        expired = await client.get("/api/auth/me")
        assert expired.status_code == 401
        assert expired.json() == {"detail": {"code": "authentication_required"}}


# --- 5. Sharing x quota actor attribution ------------------------------------

OWNER_USERNAME = "quota-owner"
OWNER_TOKEN = "quota-owner-token-0000000000000000000000000000000"
EDITOR_USERNAME = "quota-editor"
EDITOR_TOKEN = "quota-editor-token-00000000000000000000000000000"


def _fill_quota(limiter: CostLimiter, user_id: int) -> None:
    while limiter.try_admit_llm(user_id):
        pass


async def test_shared_document_editor_action_charges_editor_not_owner(
    engine: Any, monkeypatch: pytest.MonkeyPatch, client_factory: Any
) -> None:
    """Explicit LLM actions on a shared document are charged to the acting
    user (stage 073) even when that actor is not the owner: an exhausted
    owner budget must not block the editor, and an exhausted editor budget
    rejects the editor's admission before any utterance row exists."""
    _ = engine
    limiter = CostLimiter()
    monkeypatch.setattr(worker_service.worker_manager, "_cost_limiter", limiter)
    monkeypatch.setattr(documents_service, "_default_cost_limiter", limiter)
    documents_service.edit_leases.clear()
    try:
        owner = await client_factory(username=OWNER_USERNAME, token=OWNER_TOKEN)
        editor = await client_factory(username=EDITOR_USERNAME, token=EDITOR_TOKEN)
        owner_id = await seeded_user_id(db.get_sessionmaker(), OWNER_USERNAME)
        editor_id = await seeded_user_id(db.get_sessionmaker(), EDITOR_USERNAME)
        assert owner_id is not None and editor_id is not None

        imported = await owner.post(
            "/api/documents/import",
            headers=JSON_HEADERS,
            json={"filename": "quota-shared.md", "content": "Alpha\n\nBeta\n"},
        )
        assert imported.status_code == 200, imported.text
        doc_id = imported.json()["id"]
        invited = await owner.post(
            f"/api/documents/{doc_id}/shares",
            headers=JSON_HEADERS,
            json={"username": EDITOR_USERNAME, "permission": "edit"},
        )
        assert invited.status_code == 200, invited.text
        accepted = await editor.post(
            f"/api/shares/{invited.json()['id']}/accept", headers=JSON_HEADERS
        )
        assert accepted.status_code == 200, accepted.text

        # The owner's budget is completely exhausted; if the action were
        # mischarged to the owner it would be rejected here.
        _fill_quota(limiter, owner_id)
        charged_to_editor = await editor.post(
            f"/api/documents/{doc_id}/utterances",
            headers=JSON_HEADERS,
            json={"text": "editor typed replica"},
        )
        assert charged_to_editor.status_code == 200, charged_to_editor.text

        # That admission consumed exactly one unit of the editor's budget:
        # after topping up the editor, one more admission must be rejected
        # before any row is created.
        async def speech_row_count() -> int:
            async with db.get_sessionmaker()() as session:
                count = await session.scalar(
                    select(func.count())
                    .select_from(Utterance)
                    .where(
                        Utterance.document_id == doc_id,
                        Utterance.kind == "speech",
                    )
                )
                return int(count or 0)

        assert await speech_row_count() == 1
        _fill_quota(limiter, editor_id)
        rejected = await editor.post(
            f"/api/documents/{doc_id}/utterances",
            headers=JSON_HEADERS,
            json={"text": "editor second replica"},
        )
        assert rejected.status_code == 429
        assert rejected.json()["detail"] == QUOTA_BODY["detail"]
        assert await speech_row_count() == 1

        await owner.aclose()
        await editor.aclose()
    finally:
        documents_service.edit_leases.clear()
