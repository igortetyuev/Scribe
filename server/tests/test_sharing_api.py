"""Stage 060 sharing REST API: owner management, recipient center, error matrix."""

from __future__ import annotations

from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import func, select

from scribe import db
from scribe.models import DocumentShare, DocumentShareBlock
from scribe.services import scribing as scribing_module

JSON_HEADERS = {"X-Scribe": "1", "Content-Type": "application/json"}

OWNER_USERNAME = "share-owner"
OWNER_TOKEN = "sharing-token-owner-0000000000000000000000000000"
RECIPIENT_USERNAME = "share-recipient"
RECIPIENT_TOKEN = "sharing-token-recipient-0000000000000000000000000"
THIRD_USERNAME = "share-third"
THIRD_TOKEN = "sharing-token-third-000000000000000000000000000"
MISSING_DOC_ID = 999_999
MISSING_SHARE_ID = 999_999
SHARE_KEYS = {
    "id",
    "document_id",
    "recipient_username",
    "permission",
    "status",
    "folder_id",
    "created_at",
    "updated_at",
}
UNAVAILABLE_BODY = {"detail": {"code": "share_recipient_unavailable"}}
FORBIDDEN_SECRET_MARKERS = (
    "password",
    "token",
    "hash",
    "session",
    "secret",
    "argon2",
)


@pytest.fixture
async def owner(client_factory: Any) -> AsyncClient:
    return await client_factory(username=OWNER_USERNAME, token=OWNER_TOKEN)


@pytest.fixture
async def recipient(client_factory: Any) -> AsyncClient:
    return await client_factory(username=RECIPIENT_USERNAME, token=RECIPIENT_TOKEN)


@pytest.fixture
async def third(client_factory: Any) -> AsyncClient:
    return await client_factory(username=THIRD_USERNAME, token=THIRD_TOKEN)


class _HubSpy:
    """Records hub.publish calls; stands in for the scribing hub."""

    def __init__(self) -> None:
        self.published: list[tuple[int, dict[str, Any]]] = []

    def publish(self, doc_id: int, event: dict[str, Any]) -> int:
        self.published.append((doc_id, event))
        return 1


class _FakeScribingService:
    def __init__(self, hub: _HubSpy) -> None:
        self.hub = hub


@pytest.fixture
def hub_spy(monkeypatch: pytest.MonkeyPatch) -> _HubSpy:
    spy = _HubSpy()
    monkeypatch.setattr(
        scribing_module, "scribing_service", _FakeScribingService(spy)
    )
    return spy


def _sharing_access_event(doc_id: int) -> dict[str, Any]:
    return {
        "type": "document_changed",
        "document_id": doc_id,
        "reason": "sharing_access",
    }


async def _create_doc(client: AsyncClient, title: str = "Shared doc") -> dict[str, Any]:
    response = await client.post(
        "/api/documents", headers=JSON_HEADERS, json={"title": title}
    )
    assert response.status_code == 200, response.text
    return response.json()


async def _invite(
    client: AsyncClient, doc_id: int, username: str, permission: str = "view"
):
    return await client.post(
        f"/api/documents/{doc_id}/shares",
        headers=JSON_HEADERS,
        json={"username": username, "permission": permission},
    )


async def _share_count() -> int:
    async with db.get_sessionmaker()() as session:
        return int(
            await session.scalar(select(func.count()).select_from(DocumentShare)) or 0
        )


async def _block_count() -> int:
    async with db.get_sessionmaker()() as session:
        return int(
            await session.scalar(
                select(func.count()).select_from(DocumentShareBlock)
            )
            or 0
        )


# --- owner share management ------------------------------------------------


async def test_owner_share_lifecycle_list_update_revoke(
    owner: AsyncClient, recipient: AsyncClient
) -> None:
    doc = await _create_doc(owner)
    invited = await _invite(owner, doc["id"], RECIPIENT_USERNAME)
    assert invited.status_code == 200, invited.text
    share = invited.json()
    assert set(share) == SHARE_KEYS
    assert share["document_id"] == doc["id"]
    assert share["recipient_username"] == RECIPIENT_USERNAME
    assert share["permission"] == "view"
    assert share["status"] == "pending"
    assert share["folder_id"] is None

    listing = await owner.get(f"/api/documents/{doc['id']}/shares")
    assert listing.status_code == 200
    assert [row["id"] for row in listing.json()] == [share["id"]]

    patched = await owner.patch(
        f"/api/documents/{doc['id']}/shares/{share['id']}",
        headers=JSON_HEADERS,
        json={"permission": "edit"},
    )
    assert patched.status_code == 200, patched.text
    assert patched.json()["permission"] == "edit"

    revoked = await owner.delete(
        f"/api/documents/{doc['id']}/shares/{share['id']}", headers=JSON_HEADERS
    )
    assert revoked.status_code == 204
    empty = await owner.get(f"/api/documents/{doc['id']}/shares")
    assert empty.json() == []


async def test_invite_username_and_permission_validation(owner: AsyncClient) -> None:
    doc = await _create_doc(owner)
    for bad_username in ("", "   ", "a" * 65, "юзер"):
        response = await _invite(owner, doc["id"], bad_username)
        assert response.status_code == 422, bad_username
    invalid_permission = await _invite(owner, doc["id"], RECIPIENT_USERNAME, "manage")
    assert invalid_permission.status_code == 422
    assert invalid_permission.json()["detail"]["code"] == "invalid_permission"
    self_share = await _invite(owner, doc["id"], OWNER_USERNAME)
    assert self_share.status_code == 422
    assert self_share.json()["detail"]["code"] == "self_share"
    assert await _share_count() == 0


async def test_uppercase_username_canonicalized(
    owner: AsyncClient, recipient: AsyncClient
) -> None:
    doc = await _create_doc(owner)
    response = await _invite(owner, doc["id"], "SHARE-RECIPIENT")
    assert response.status_code == 200, response.text
    assert response.json()["recipient_username"] == RECIPIENT_USERNAME


async def test_unknown_and_blocked_recipient_indistinguishable(
    owner: AsyncClient, recipient: AsyncClient
) -> None:
    doc = await _create_doc(owner)
    unknown = await _invite(owner, doc["id"], "nobody-here")
    assert unknown.status_code == 422
    assert unknown.json() == UNAVAILABLE_BODY

    invited = await _invite(owner, doc["id"], RECIPIENT_USERNAME)
    assert invited.status_code == 200, invited.text
    blocked = await recipient.post(
        f"/api/shares/{invited.json()['id']}/block", headers=JSON_HEADERS
    )
    assert blocked.status_code == 200, blocked.text

    reinvite = await _invite(owner, doc["id"], RECIPIENT_USERNAME)
    assert reinvite.status_code == 422
    assert reinvite.json() == UNAVAILABLE_BODY


async def test_duplicate_invite_idempotent_and_permission_conflict(
    owner: AsyncClient, recipient: AsyncClient
) -> None:
    doc = await _create_doc(owner)
    first = await _invite(owner, doc["id"], RECIPIENT_USERNAME, "view")
    assert first.status_code == 200, first.text
    second = await _invite(owner, doc["id"], RECIPIENT_USERNAME, "view")
    assert second.status_code == 200
    assert second.json()["id"] == first.json()["id"]
    assert await _share_count() == 1

    conflict = await _invite(owner, doc["id"], RECIPIENT_USERNAME, "edit")
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["code"] == "permission_conflict"
    assert await _share_count() == 1


async def test_accept_decline_idempotency_and_conflicts(
    owner: AsyncClient, recipient: AsyncClient
) -> None:
    doc = await _create_doc(owner)
    invited = await _invite(owner, doc["id"], RECIPIENT_USERNAME)
    share_id = invited.json()["id"]

    first_accept = await recipient.post(
        f"/api/shares/{share_id}/accept", headers=JSON_HEADERS
    )
    assert first_accept.status_code == 200, first_accept.text
    assert first_accept.json()["status"] == "accepted"
    second_accept = await recipient.post(
        f"/api/shares/{share_id}/accept", headers=JSON_HEADERS
    )
    assert second_accept.status_code == 200
    assert second_accept.json()["id"] == share_id

    block_accepted = await recipient.post(
        f"/api/shares/{share_id}/block", headers=JSON_HEADERS
    )
    assert block_accepted.status_code == 409
    assert block_accepted.json()["detail"]["code"] == "must_leave_first"

    declined = await recipient.post(
        f"/api/shares/{share_id}/decline", headers=JSON_HEADERS
    )
    assert declined.status_code == 409
    assert declined.json()["detail"]["code"] == "share_not_pending"


async def test_decline_twice_idempotent_and_accept_after_decline_conflicts(
    owner: AsyncClient, recipient: AsyncClient
) -> None:
    doc = await _create_doc(owner)
    invited = await _invite(owner, doc["id"], RECIPIENT_USERNAME)
    share_id = invited.json()["id"]

    first = await recipient.post(
        f"/api/shares/{share_id}/decline", headers=JSON_HEADERS
    )
    assert first.status_code == 200, first.text
    assert first.json()["status"] == "declined"
    second = await recipient.post(
        f"/api/shares/{share_id}/decline", headers=JSON_HEADERS
    )
    assert second.status_code == 200
    assert second.json()["id"] == share_id

    accept_after_decline = await recipient.post(
        f"/api/shares/{share_id}/accept", headers=JSON_HEADERS
    )
    assert accept_after_decline.status_code == 409
    assert accept_after_decline.json()["detail"]["code"] == "share_not_pending"


async def test_foreign_missing_document_and_nested_share_404(
    owner: AsyncClient, recipient: AsyncClient, third: AsyncClient
) -> None:
    foreign = await _create_doc(third, "Foreign")
    doc_a = await _create_doc(owner, "Doc A")
    doc_b = await _create_doc(owner, "Doc B")
    invited = await _invite(owner, doc_a["id"], RECIPIENT_USERNAME)
    assert invited.status_code == 200, invited.text
    share_id = invited.json()["id"]

    foreign_invite = await _invite(owner, foreign["id"], RECIPIENT_USERNAME)
    assert foreign_invite.status_code == 404
    assert foreign_invite.json()["detail"]["code"] == "document_not_found"
    missing_invite = await _invite(owner, MISSING_DOC_ID, RECIPIENT_USERNAME)
    assert missing_invite.status_code == 404
    assert missing_invite.json()["detail"]["code"] == "document_not_found"

    # Nested share id under the wrong (owned) document id: 404 before mutation.
    before = await owner.get(f"/api/documents/{doc_a['id']}/shares")
    assert before.json()[0]["permission"] == "view"
    mismatched = await owner.patch(
        f"/api/documents/{doc_b['id']}/shares/{share_id}",
        headers=JSON_HEADERS,
        json={"permission": "edit"},
    )
    assert mismatched.status_code == 404
    assert mismatched.json()["detail"]["code"] == "share_not_found"
    mismatched_delete = await owner.delete(
        f"/api/documents/{doc_b['id']}/shares/{share_id}", headers=JSON_HEADERS
    )
    assert mismatched_delete.status_code == 404
    assert mismatched_delete.json()["detail"]["code"] == "share_not_found"
    after = await owner.get(f"/api/documents/{doc_a['id']}/shares")
    assert after.json()[0]["permission"] == "view"

    missing_share = await owner.patch(
        f"/api/documents/{doc_a['id']}/shares/{MISSING_SHARE_ID}",
        headers=JSON_HEADERS,
        json={"permission": "edit"},
    )
    assert missing_share.status_code == 404
    assert missing_share.json()["detail"]["code"] == "share_not_found"


async def test_recipient_cannot_manage_shares(
    owner: AsyncClient, recipient: AsyncClient
) -> None:
    doc = await _create_doc(owner)
    invited = await _invite(owner, doc["id"], RECIPIENT_USERNAME)
    share_id = invited.json()["id"]
    accepted = await recipient.post(
        f"/api/shares/{share_id}/accept", headers=JSON_HEADERS
    )
    assert accepted.status_code == 200, accepted.text

    listing = await recipient.get(f"/api/documents/{doc['id']}/shares")
    assert listing.status_code == 403
    assert listing.json()["detail"]["code"] == "owner_access_required"
    patched = await recipient.patch(
        f"/api/documents/{doc['id']}/shares/{share_id}",
        headers=JSON_HEADERS,
        json={"permission": "edit"},
    )
    assert patched.status_code == 403
    revoked = await recipient.delete(
        f"/api/documents/{doc['id']}/shares/{share_id}", headers=JSON_HEADERS
    )
    assert revoked.status_code == 403


# --- recipient sharing center ----------------------------------------------


async def test_overview_pending_accepted_declined_and_blocks(
    owner: AsyncClient, recipient: AsyncClient
) -> None:
    doc_one = await _create_doc(owner, "First")
    doc_two = await _create_doc(owner, "Second")
    invited_one = await _invite(owner, doc_one["id"], RECIPIENT_USERNAME, "view")
    invited_two = await _invite(owner, doc_two["id"], RECIPIENT_USERNAME, "edit")

    overview = await recipient.get("/api/sharing/overview")
    assert overview.status_code == 200
    data = overview.json()
    assert set(data) == {"invitations", "shared_documents", "blocked_senders"}
    assert len(data["invitations"]) == 2
    assert len(data["shared_documents"]) == 0
    invitation = next(
        row for row in data["invitations"] if row["share_id"] == invited_one.json()["id"]
    )
    assert invitation["document_title"] == "First"
    assert invitation["owner_username"] == OWNER_USERNAME
    assert invitation["permission"] == "view"
    assert "content" not in invitation
    assert "versions" not in invitation
    assert "utterances" not in invitation

    accepted = await recipient.post(
        f"/api/shares/{invited_one.json()['id']}/accept", headers=JSON_HEADERS
    )
    assert accepted.status_code == 200, accepted.text
    declined = await recipient.post(
        f"/api/shares/{invited_two.json()['id']}/decline", headers=JSON_HEADERS
    )
    assert declined.status_code == 200, declined.text

    overview = (await recipient.get("/api/sharing/overview")).json()
    assert overview["invitations"] == []
    assert len(overview["shared_documents"]) == 1
    shared = overview["shared_documents"][0]
    assert shared["share_id"] == invited_one.json()["id"]
    assert shared["document_title"] == "First"
    assert shared["owner_username"] == OWNER_USERNAME
    assert shared["folder_id"] is not None

    # Declined rows stay hidden; blocking the sender records the block.
    blocked = await recipient.post(
        f"/api/shares/{invited_two.json()['id']}/block", headers=JSON_HEADERS
    )
    assert blocked.status_code == 200, blocked.text
    overview = (await recipient.get("/api/sharing/overview")).json()
    assert overview["invitations"] == []
    assert len(overview["blocked_senders"]) == 1
    block = overview["blocked_senders"][0]
    assert block["sender_username"] == OWNER_USERNAME
    assert set(block) == {"block_id", "sender_username", "created_at"}

    unblocked = await recipient.delete(
        f"/api/sharing/blocks/{block['block_id']}", headers=JSON_HEADERS
    )
    assert unblocked.status_code == 204
    overview = (await recipient.get("/api/sharing/overview")).json()
    assert overview["blocked_senders"] == []
    # Unblock does not resurrect the declined invitation.
    assert overview["invitations"] == []

    foreign_block = await recipient.delete(
        f"/api/sharing/blocks/{block['block_id']}", headers=JSON_HEADERS
    )
    assert foreign_block.status_code == 404


async def test_leave_accepted_share(owner: AsyncClient, recipient: AsyncClient) -> None:
    doc = await _create_doc(owner)
    invited = await _invite(owner, doc["id"], RECIPIENT_USERNAME)
    share_id = invited.json()["id"]
    accepted = await recipient.post(
        f"/api/shares/{share_id}/accept", headers=JSON_HEADERS
    )
    assert accepted.status_code == 200, accepted.text

    left = await recipient.delete(f"/api/shares/{share_id}", headers=JSON_HEADERS)
    assert left.status_code == 204
    again = await recipient.delete(f"/api/shares/{share_id}", headers=JSON_HEADERS)
    assert again.status_code == 404
    assert again.json()["detail"]["code"] == "share_not_found"


async def test_sharing_responses_contain_no_secret_material(
    owner: AsyncClient, recipient: AsyncClient
) -> None:
    doc = await _create_doc(owner, "Scan doc")
    invited = await _invite(owner, doc["id"], RECIPIENT_USERNAME)
    share_id = invited.json()["id"]
    await recipient.post(f"/api/shares/{share_id}/accept", headers=JSON_HEADERS)

    responses = [
        await owner.get(f"/api/documents/{doc['id']}/shares"),
        await recipient.get("/api/sharing/overview"),
    ]
    for response in responses:
        assert response.status_code == 200
        lowered = response.text.lower()
        for marker in FORBIDDEN_SECRET_MARKERS:
            assert marker not in lowered, marker


async def _share_snapshot(share_id: int) -> dict[str, Any] | None:
    async with db.get_sessionmaker()() as session:
        share = await session.get(DocumentShare, share_id)
        if share is None:
            return None
        return {
            "status": share.status,
            "permission": share.permission,
            "folder_id": share.folder_id,
        }


async def test_foreign_recipient_cannot_act_on_share(
    owner: AsyncClient, recipient: AsyncClient, third: AsyncClient
) -> None:
    doc = await _create_doc(owner, "Foreign share target")
    invited = await _invite(owner, doc["id"], RECIPIENT_USERNAME, "view")
    share_id = invited.json()["id"]
    before = await _share_snapshot(share_id)
    assert before == {"status": "pending", "permission": "view", "folder_id": None}
    blocks_before = await _block_count()

    missing_accept = await third.post(
        f"/api/shares/{MISSING_SHARE_ID}/accept", headers=JSON_HEADERS
    )
    assert missing_accept.status_code == 404
    missing_body = missing_accept.json()
    assert missing_body == {"detail": {"code": "share_not_found"}}

    actions = [
        ("accept", lambda: third.post(f"/api/shares/{share_id}/accept", headers=JSON_HEADERS)),
        ("decline", lambda: third.post(f"/api/shares/{share_id}/decline", headers=JSON_HEADERS)),
        ("block", lambda: third.post(f"/api/shares/{share_id}/block", headers=JSON_HEADERS)),
        ("leave", lambda: third.delete(f"/api/shares/{share_id}", headers=JSON_HEADERS)),
    ]
    for name, action in actions:
        response = await action()
        assert response.status_code == 404, name
        assert response.json() == missing_body, name

    assert await _share_snapshot(share_id) == before
    assert await _block_count() == blocks_before


# --- sharing_access document_changed invalidation -------------------------


async def test_sharing_access_event_on_permission_update_revoke_and_leave(
    owner: AsyncClient, recipient: AsyncClient, hub_spy: _HubSpy
) -> None:
    doc = await _create_doc(owner)
    doc_id = int(doc["id"])
    invited = await _invite(owner, doc_id, RECIPIENT_USERNAME)
    share_id = invited.json()["id"]
    # Invite itself must not publish.
    assert hub_spy.published == []

    patched = await owner.patch(
        f"/api/documents/{doc_id}/shares/{share_id}",
        headers=JSON_HEADERS,
        json={"permission": "edit"},
    )
    assert patched.status_code == 200, patched.text
    assert hub_spy.published == [(doc_id, _sharing_access_event(doc_id))]
    hub_spy.published.clear()

    revoked = await owner.delete(
        f"/api/documents/{doc_id}/shares/{share_id}", headers=JSON_HEADERS
    )
    assert revoked.status_code == 204
    assert hub_spy.published == [(doc_id, _sharing_access_event(doc_id))]
    hub_spy.published.clear()

    # Re-invite and accept for the leave path; accept must not publish.
    invited_again = await _invite(owner, doc_id, RECIPIENT_USERNAME)
    share_id_again = invited_again.json()["id"]
    accepted = await recipient.post(
        f"/api/shares/{share_id_again}/accept", headers=JSON_HEADERS
    )
    assert accepted.status_code == 200, accepted.text
    assert hub_spy.published == []

    left = await recipient.delete(
        f"/api/shares/{share_id_again}", headers=JSON_HEADERS
    )
    assert left.status_code == 204
    assert hub_spy.published == [(doc_id, _sharing_access_event(doc_id))]


async def test_no_sharing_access_event_on_rejected_or_missing_mutations(
    owner: AsyncClient, recipient: AsyncClient, hub_spy: _HubSpy
) -> None:
    doc = await _create_doc(owner)
    doc_id = int(doc["id"])
    invited = await _invite(owner, doc_id, RECIPIENT_USERNAME)
    share_id = invited.json()["id"]

    invalid_permission = await owner.patch(
        f"/api/documents/{doc_id}/shares/{share_id}",
        headers=JSON_HEADERS,
        json={"permission": "bogus"},
    )
    assert invalid_permission.status_code == 422
    missing_patch = await owner.patch(
        f"/api/documents/{doc_id}/shares/{MISSING_SHARE_ID}",
        headers=JSON_HEADERS,
        json={"permission": "edit"},
    )
    assert missing_patch.status_code == 404
    missing_revoke = await owner.delete(
        f"/api/documents/{doc_id}/shares/{MISSING_SHARE_ID}",
        headers=JSON_HEADERS,
    )
    assert missing_revoke.status_code == 404
    missing_leave = await recipient.delete(
        f"/api/shares/{MISSING_SHARE_ID}", headers=JSON_HEADERS
    )
    assert missing_leave.status_code == 404
    # A pending share cannot be left (conflict), and must not publish.
    pending_leave = await recipient.delete(
        f"/api/shares/{share_id}", headers=JSON_HEADERS
    )
    assert pending_leave.status_code == 409
    # Rejected and not-found mutations must not publish any invalidation.
    assert hub_spy.published == []

    # Successful non-access-invalidating lifecycle operations also stay silent:
    # accept, recipient placement, decline, block, and unblock.
    accepted = await recipient.post(
        f"/api/shares/{share_id}/accept", headers=JSON_HEADERS
    )
    assert accepted.status_code == 200, accepted.text
    root_folder_id = accepted.json()["folder_id"]
    inner_folder = await recipient.post(
        "/api/folders",
        headers=JSON_HEADERS,
        json={"name": "Placement evidence", "parent_id": root_folder_id},
    )
    assert inner_folder.status_code == 200, inner_folder.text
    placement = await recipient.patch(
        f"/api/documents/{doc_id}",
        headers=JSON_HEADERS,
        json={"folder_id": inner_folder.json()["id"]},
    )
    assert placement.status_code == 200, placement.text
    assert placement.json()["folder_id"] == inner_folder.json()["id"]

    doc_two = await _create_doc(owner, "Decline target")
    invited_two = await _invite(owner, doc_two["id"], RECIPIENT_USERNAME)
    declined = await recipient.post(
        f"/api/shares/{invited_two.json()['id']}/decline", headers=JSON_HEADERS
    )
    assert declined.status_code == 200, declined.text

    doc_three = await _create_doc(owner, "Block target")
    invited_three = await _invite(owner, doc_three["id"], RECIPIENT_USERNAME)
    blocked = await recipient.post(
        f"/api/shares/{invited_three.json()['id']}/block", headers=JSON_HEADERS
    )
    assert blocked.status_code == 200, blocked.text
    overview = await recipient.get("/api/sharing/overview")
    assert overview.status_code == 200
    block_id = overview.json()["blocked_senders"][0]["block_id"]
    unblocked = await recipient.delete(
        f"/api/sharing/blocks/{block_id}", headers=JSON_HEADERS
    )
    assert unblocked.status_code == 204

    assert hub_spy.published == []
