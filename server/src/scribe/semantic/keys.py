"""Env-only API key gating for semantic HTTP clients."""

from __future__ import annotations

from scribe.config import get_settings
from scribe.services.settings import SemanticSettings, url_origin


def _origin(value: str) -> str | None:
    if not value or not value.strip():
        return None
    try:
        return url_origin(value)
    except ValueError:
        return None


def _origin_gated_key(
    runtime_url: str,
    env_default_url: str,
    env_key: str,
) -> str | None:
    key = env_key.strip()
    if not key:
        return None
    runtime_origin = _origin(runtime_url)
    default_origin = _origin(env_default_url)
    if runtime_origin is None or default_origin is None:
        return None
    if runtime_origin != default_origin:
        return None
    return key


def qdrant_key_for(url: str) -> str | None:
    """Return the env Qdrant key only when the runtime origin matches the env origin."""
    settings = get_settings()
    return _origin_gated_key(
        url,
        settings.semantic_qdrant_url,
        settings.qdrant_api_key,
    )


def embedding_key_for(url: str) -> str | None:
    """Return the env embedding key only when runtime and env origins match."""
    settings = get_settings()
    return _origin_gated_key(
        url,
        settings.semantic_embedding_base_url,
        settings.embedding_api_key,
    )


def resolve_semantic_keys(
    semantic: SemanticSettings,
) -> tuple[str | None, str | None]:
    """Return ``(qdrant_key, embedding_key)`` for the effective runtime URLs."""
    return (
        qdrant_key_for(semantic.qdrant_url),
        embedding_key_for(semantic.embedding_base_url),
    )


__all__ = [
    "embedding_key_for",
    "qdrant_key_for",
    "resolve_semantic_keys",
]
