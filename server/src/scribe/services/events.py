"""In-memory per-document event hub for live clients (used by WebSocket later)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from typing import Any, cast

from scribe.models import Edit, Utterance, Version
from scribe.services.documents import EditOut, UtteranceOut

Event = dict[str, Any]

_CLOSED = object()
_DOCUMENT_CHANGED_REASONS = frozenset(
    {"metadata", "manual_edit", "restore", "utterance_delete", "sharing_access"}
)


def document_changed_event(document_id: int, reason: str) -> Event:
    """Serialize a fixed-shape, content-free committed mutation notification."""
    if reason not in _DOCUMENT_CHANGED_REASONS:
        raise ValueError("unknown document_changed reason")
    return {
        "type": "document_changed",
        "document_id": document_id,
        "reason": reason,
    }


def utterance_event(utterance: Utterance, edits: Sequence[Edit] = ()) -> Event:
    """Serialize an utterance as a document-API-compatible row plus event type."""
    edit_rows = [
        EditOut(
            ord=edit.ord,
            op=cast(dict[str, Any], edit.op) if isinstance(edit.op, dict) else {},
        )
        for edit in edits
    ]
    row = UtteranceOut(
        id=utterance.id,
        document_id=utterance.document_id,
        seq=utterance.seq,
        kind=utterance.kind,
        status=utterance.status,
        text=utterance.text,
        started_at=utterance.started_at,
        ended_at=utterance.ended_at,
        understanding=utterance.understanding,
        reasoning=utterance.reasoning,
        error_code=utterance.error_code,
        error_detail=utterance.error_detail,
        version_id=utterance.version_id,
        created_at=utterance.created_at,
        edits=edit_rows,
    ).model_dump(mode="json")
    return {"type": "utterance", **row}


def version_event(version: Version) -> Event:
    """Serialize a version notification without document content."""
    return {
        "type": "version",
        "id": version.id,
        "seq": version.seq,
        "utterance_id": version.utterance_id,
    }


def document_state_event(
    recording: bool,
    paused: bool,
    active_sessions: int | None = None,
    paused_sessions: int | None = None,
) -> Event:
    """Serialize document-level recording state without owner identity.

    ``active_sessions``/``paused_sessions`` are additive counts. Legacy
    ``paused`` remains true only when every active session is paused.
    """
    if active_sessions is None:
        active_sessions = 1 if recording else 0
    if paused_sessions is None:
        paused_sessions = active_sessions if recording and paused else 0
    if not recording or active_sessions <= 0:
        paused_sessions = 0
        paused_out = False
    else:
        paused_out = paused_sessions >= active_sessions
    return {
        "type": "document_state",
        "recording": bool(recording and active_sessions > 0),
        "paused": paused_out,
        "active_sessions": active_sessions,
        "paused_sessions": paused_sessions,
    }


class Subscription:
    """A bounded per-subscriber queue with a close sentinel."""

    def __init__(
        self,
        hub: Hub,
        doc_id: int,
        max_queue_size: int,
    ) -> None:
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be positive")
        self._hub = hub
        self._doc_id = doc_id
        self._queue: asyncio.Queue[Event | object] = asyncio.Queue(
            maxsize=max_queue_size
        )
        self._closed = False
        self.dropped = 0

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def doc_id(self) -> int:
        return self._doc_id

    @property
    def size(self) -> int:
        return self._queue.qsize()

    def _push(self, event: Event) -> bool:
        if self._closed:
            return False
        if self._queue.full():
            try:
                self._queue.get_nowait()
                self.dropped += 1
            except asyncio.QueueEmpty:  # pragma: no cover - full implies non-empty
                pass
        self._queue.put_nowait(event)
        return True

    def _close_from_hub(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._queue.full():
            try:
                self._queue.get_nowait()
                self.dropped += 1
            except asyncio.QueueEmpty:  # pragma: no cover
                pass
        self._queue.put_nowait(_CLOSED)

    def close(self) -> None:
        if self._closed:
            return
        self._hub.unsubscribe(self._doc_id, self)

    async def get(self) -> Event:
        item = await self._queue.get()
        if item is _CLOSED:
            raise StopAsyncIteration
        return cast(Event, item)

    def __aiter__(self) -> AsyncIterator[Event]:
        return self

    async def __anext__(self) -> Event:
        item = await self._queue.get()
        if item is _CLOSED:
            raise StopAsyncIteration
        return cast(Event, item)

    async def __aenter__(self) -> Subscription:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self.close()


class Hub:
    """Per-document broadcast hub; publishing never awaits a subscriber."""

    def __init__(self, *, max_queue_size: int = 64) -> None:
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be positive")
        self.max_queue_size = max_queue_size
        self._subscribers: dict[int, set[Subscription]] = {}

    def subscribe(
        self, doc_id: int, *, max_queue_size: int | None = None
    ) -> Subscription:
        subscription = Subscription(
            self,
            doc_id,
            self.max_queue_size if max_queue_size is None else max_queue_size,
        )
        self._subscribers.setdefault(doc_id, set()).add(subscription)
        return subscription

    def unsubscribe(self, doc_id: int, subscription: Subscription) -> None:
        subscribers = self._subscribers.get(doc_id)
        if subscribers is None:
            return
        subscribers.discard(subscription)
        if not subscribers:
            self._subscribers.pop(doc_id, None)
        subscription._close_from_hub()

    def publish(self, doc_id: int, event: Event) -> int:
        """Publish without blocking; slow subscribers drop their oldest events."""
        subscribers = self._subscribers.get(doc_id)
        if not subscribers:
            return 0
        delivered = 0
        for subscription in list(subscribers):
            if subscription._push(event):
                delivered += 1
        return delivered

    def broadcast(self, doc_id: int, event: Event) -> int:
        return self.publish(doc_id, event)

    def subscriber_count(self, doc_id: int) -> int:
        return len(self._subscribers.get(doc_id, ()))

    def clear(self) -> None:
        for subscribers in list(self._subscribers.values()):
            for subscription in list(subscribers):
                subscription._close_from_hub()
        self._subscribers.clear()


hub = Hub()

__all__ = [
    "Event",
    "Hub",
    "Subscription",
    "document_changed_event",
    "document_state_event",
    "hub",
    "utterance_event",
    "version_event",
]
