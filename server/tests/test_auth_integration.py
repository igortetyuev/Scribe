"""Cross-stage auth integration: real HTTP login chained into ownership,
configured-admin settings enforcement, session revocation, and WebSocket
authorization.

The focused boundary suites (test_auth_api, test_ownership_*,
test_scribe_ws) inject fixed pre-seeded session cookies. These tests instead
exercise the real cross-stage seam: POST /api/auth/login with the actual
password issues the session cookie, and exactly that issued cookie must then
authorize the document/folder/settings/websocket surfaces — proving the
login-issued session (not a hand-crafted token) is what downstream ownership
and admin enforcement binds to. No external infrastructure is required, so
this runs in the default suite.
"""

from __future__ import annotations

from typing import Any

import pytest
from conftest import (
    AUTH_COOKIE_NAME,
    TEST_ADMIN_USERNAME,
    TEST_PASSWORD,
    TEST_PASSWORD_HASH,
)
from httpx import ASGITransport, AsyncClient
from test_scribe_ws import FakeSttServer, WSClient, open_ws

from scribe import db
from scribe.app import create_app
from scribe.models import User
from scribe.services import scribing
from scribe.services.scribing import ScribingService

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}
REGULAR_USERNAME = "integration-regular"
DOC_NOT_FOUND_BODY = {"detail": {"code": "document_not_found"}}
FOLDER_NOT_FOUND_BODY = {"detail": {"code": "folder_not_found"}}
INVALID_FOLDER_BODY = {"detail": {"code": "invalid_folder"}}
AUTH_REQUIRED_BODY = {"detail": {"code": "authentication_required"}}
ADMIN_REQUIRED_BODY = {"detail": {"code": "admin_required"}}


async def seed_password_user(username: str) -> int:
    """Insert a user row with the test password hash and no session rows."""
    async with db.get_sessionmaker()() as session:
        user = User(username=username, password_hash=TEST_PASSWORD_HASH)
        session.add(user)
        await session.commit()
        return int(user.id)


async def real_login(client: AsyncClient, username: str) -> dict[str, Any]:
    """Log in through the real HTTP endpoint; the client jar keeps the cookie."""
    response = await client.post(
        "/api/auth/login",
        headers=JSON_HEADERS,
        json={"username": username, "password": TEST_PASSWORD},
    )
    assert response.status_code == 200, response.text
    return response.json()


async def test_real_login_drives_ownership_and_admin_enforcement(engine: Any) -> None:
    _ = engine
    await seed_password_user(TEST_ADMIN_USERNAME)
    await seed_password_user(REGULAR_USERNAME)
    app = create_app()
    transport = ASGITransport(app=app)

    async with (
        AsyncClient(transport=transport, base_url="http://127.0.0.1") as anonymous,
        AsyncClient(transport=transport, base_url="http://127.0.0.1") as admin,
        AsyncClient(transport=transport, base_url="http://127.0.0.1") as regular,
    ):
        # Anonymous callers are rejected before any login happens.
        pre_login = await anonymous.get("/api/documents")
        assert pre_login.status_code == 401
        assert pre_login.json() == AUTH_REQUIRED_BODY

        # Real HTTP login for both users; no pre-injected cookies anywhere.
        admin_me = await real_login(admin, TEST_ADMIN_USERNAME)
        assert admin_me["username"] == TEST_ADMIN_USERNAME
        assert admin_me["is_admin"] is True
        regular_me = await real_login(regular, REGULAR_USERNAME)
        assert regular_me["username"] == REGULAR_USERNAME
        assert regular_me["is_admin"] is False
        regular_token = regular.cookies.get(AUTH_COOKIE_NAME)
        assert regular_token

        # The issued admin cookie authenticates /api/auth/me as the admin.
        me = await admin.get("/api/auth/me")
        assert me.status_code == 200
        assert me.json()["username"] == TEST_ADMIN_USERNAME
        assert me.json()["is_admin"] is True

        # Each user creates a document and a folder with the issued cookie.
        admin_doc = (
            await admin.post(
                "/api/documents", headers=JSON_HEADERS, json={"title": "Admin doc"}
            )
        ).json()
        regular_doc = (
            await regular.post(
                "/api/documents", headers=JSON_HEADERS, json={"title": "Regular doc"}
            )
        ).json()
        admin_folder = (
            await admin.post(
                "/api/folders", headers=JSON_HEADERS, json={"name": "Admin folder"}
            )
        ).json()
        regular_folder = (
            await regular.post(
                "/api/folders", headers=JSON_HEADERS, json={"name": "Regular folder"}
            )
        ).json()

        # List isolation in both directions through the issued sessions.
        admin_docs = (await admin.get("/api/documents")).json()
        regular_docs = (await regular.get("/api/documents")).json()
        assert [doc["id"] for doc in admin_docs] == [admin_doc["id"]]
        assert [doc["id"] for doc in regular_docs] == [regular_doc["id"]]
        admin_folders = (await admin.get("/api/folders")).json()
        regular_folders = (await regular.get("/api/folders")).json()
        # Each user also owns exactly one lazily created «Общие» system root.
        assert sum(f["name"] == "Общие" for f in admin_folders) == 1
        assert sum(f["name"] == "Общие" for f in regular_folders) == 1
        assert [
            folder["id"] for folder in admin_folders if folder["name"] != "Общие"
        ] == [admin_folder["id"]]
        assert [
            folder["id"] for folder in regular_folders if folder["name"] != "Общие"
        ] == [regular_folder["id"]]

        # Cross-user access is an indistinguishable 404 in both directions.
        foreign_doc = await regular.get(f"/api/documents/{admin_doc['id']}")
        assert foreign_doc.status_code == 404
        assert foreign_doc.json() == DOC_NOT_FOUND_BODY
        foreign_folder = await admin.patch(
            f"/api/folders/{regular_folder['id']}",
            headers=JSON_HEADERS,
            json={"name": "renamed"},
        )
        assert foreign_folder.status_code == 404
        assert foreign_folder.json() == FOLDER_NOT_FOUND_BODY

        # A cross-user folder is not a valid move target.
        move = await regular.patch(
            f"/api/documents/{regular_doc['id']}",
            headers=JSON_HEADERS,
            json={"folder_id": admin_folder["id"]},
        )
        assert move.status_code == 422
        assert move.json() == INVALID_FOLDER_BODY

        # Configured-admin-vs-non-admin settings enforcement.
        non_admin_get = await regular.get("/api/settings")
        assert non_admin_get.status_code == 403
        assert non_admin_get.json() == ADMIN_REQUIRED_BODY
        non_admin_put = await regular.put(
            "/api/settings", headers=JSON_HEADERS, json={}
        )
        assert non_admin_put.status_code == 403
        assert non_admin_put.json() == ADMIN_REQUIRED_BODY
        admin_get = await admin.get("/api/settings")
        assert admin_get.status_code == 200

        # Real logout revokes the exact issued token server-side: replaying
        # that very token afterwards is indistinguishable from no session.
        logout = await regular.post("/api/auth/logout", headers=JSON_HEADERS)
        assert logout.status_code == 204
        replayed = await anonymous.get(
            "/api/documents",
            headers={"Cookie": f"{AUTH_COOKIE_NAME}={regular_token}"},
        )
        assert replayed.status_code == 401
        assert replayed.json() == AUTH_REQUIRED_BODY
        # The admin session is unaffected by the other user's logout.
        still_admin = await admin.get("/api/auth/me")
        assert still_admin.status_code == 200


async def test_real_login_cookie_authorizes_websocket_owned_vs_foreign(
    engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = engine
    await seed_password_user(TEST_ADMIN_USERNAME)
    await seed_password_user(REGULAR_USERNAME)
    fake_stt = FakeSttServer()
    service = ScribingService(stt_client_factory=fake_stt.factory)
    monkeypatch.setattr(scribing, "scribing_service", service)
    app = create_app()
    transport = ASGITransport(app=app)
    try:
        async with (
            AsyncClient(transport=transport, base_url="http://127.0.0.1") as admin,
            AsyncClient(transport=transport, base_url="http://127.0.0.1") as regular,
        ):
            await real_login(admin, TEST_ADMIN_USERNAME)
            await real_login(regular, REGULAR_USERNAME)
            admin_token = admin.cookies.get(AUTH_COOKIE_NAME)
            assert admin_token

            admin_doc = (
                await admin.post(
                    "/api/documents", headers=JSON_HEADERS, json={"title": "Admin doc"}
                )
            ).json()
            regular_doc = (
                await regular.post(
                    "/api/documents",
                    headers=JSON_HEADERS,
                    json={"title": "Regular doc"},
                )
            ).json()

            # The exact login-issued cookie opens a websocket on the owned doc.
            owned, ready = await open_ws(app, admin_doc["id"], cookie=admin_token)
            assert ready["type"] == "ready"
            await owned.disconnect()

            # The same valid cookie on a foreign document closes identically
            # to a missing document (4404), and a garbage cookie is 4401.
            foreign = WSClient(
                app, f"/api/documents/{regular_doc['id']}/ws", cookie=admin_token
            )
            assert await foreign.expect_close() == 4404
            await foreign.finish()

            garbage = WSClient(
                app, f"/api/documents/{admin_doc['id']}/ws", cookie="not-a-session"
            )
            assert await garbage.expect_close() == 4401
            await garbage.finish()
    finally:
        await service.shutdown()
