"""Stable error type for semantic HTTP clients."""

from __future__ import annotations


class SemanticError(Exception):
    """Typed semantic-client failure with a stable code and no sensitive text."""

    def __init__(self, code: str, status: int | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.status = status


__all__ = ["SemanticError"]
