"""Exception-safe post-commit wakeups for semantic indexing."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable

logger = logging.getLogger(__name__)

Listener = Callable[[int], None]

_listeners: list[Listener] = []


def register_listener(listener: Listener) -> Callable[[], None]:
    """Register an additive listener and return an idempotent unregister function."""
    _listeners.append(listener)

    def _unregister() -> None:
        with contextlib.suppress(ValueError):
            _listeners.remove(listener)

    return _unregister


def set_listener(listener: Listener | None) -> None:
    """Replace all listeners with one listener (or clear when ``None``)."""
    _listeners.clear()
    if listener is not None:
        _listeners.append(listener)


def listener_count() -> int:
    return len(_listeners)


def reset_listeners() -> None:
    _listeners.clear()


def document_changed(doc_id: int) -> None:
    """Notify listeners after commit; listener failure never escapes."""
    for listener in list(_listeners):
        try:
            listener(doc_id)
        except Exception as exc:
            logger.warning(
                "semantic_notify_listener_failed code=%s", type(exc).__name__
            )


__all__ = [
    "Listener",
    "document_changed",
    "listener_count",
    "register_listener",
    "reset_listeners",
    "set_listener",
]
