"""Settings defaults, validation, persistence, and LLM credential resolution."""

import logging
import re
from dataclasses import dataclass
from importlib.resources import files as resource_files
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

from cryptography.fernet import InvalidToken
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from scribe.config import get_settings
from scribe.crypto import (
    SECRET_FIELD,
    SecretKeyNotConfiguredError,
    unwrap_secret,
    wrap_secret,
)
from scribe.egress import assert_egress_allowed
from scribe.models import AppSetting
from scribe.text import contains_surrogate, reject_surrogates

logger = logging.getLogger(__name__)

LLM_SUFFIXES = ("/chat/completions",)
STT_SUFFIXES = (
    "/v1/audio/transcriptions/stream",
    "/v1/audio/transcriptions",
    "/audio/transcriptions",
)
SEMANTIC_EMBEDDING_SUFFIXES = (
    "/api/embed",
    "/api/embeddings",
    "/embeddings",
)
_SEMANTIC_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")


def _load_default_system_prompt() -> str:
    return (
        resource_files("scribe")
        .joinpath("default_system_prompt.txt")
        .read_text(encoding="utf-8")
        .strip()
    )


DEFAULT_SYSTEM_PROMPT = _load_default_system_prompt()


class InvalidLlmKeyError(ValueError):
    """Invalid LLM key input; the message intentionally contains no key material."""


def normalize_base_url(
    value: str,
    *,
    required: bool,
    strip_suffixes: tuple[str, ...] = (),
) -> str:
    raw = value.strip()
    if contains_surrogate(value):
        raise ValueError("base_url_invalid")
    if not raw:
        if required:
            raise ValueError("base_url_required")
        return ""
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ValueError("base_url_invalid")
    try:
        parts = urlsplit(raw)
        port = parts.port
        host = parts.hostname
    except ValueError as exc:
        raise ValueError("base_url_invalid") from exc
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"} or not host:
        raise ValueError("base_url_invalid")
    if parts.username is not None or parts.password is not None:
        raise ValueError("base_url_invalid")
    if parts.query or parts.fragment:
        raise ValueError("base_url_invalid")

    host_lower = host.lower()
    host_repr = f"[{host_lower}]" if ":" in host_lower else host_lower
    default_port = 443 if scheme == "https" else 80
    netloc = host_repr if port in (None, default_port) else f"{host_repr}:{port}"

    path = parts.path.rstrip("/")
    for suffix in strip_suffixes:
        if path.endswith(suffix):
            path = path[: -len(suffix)].rstrip("/")
            break
    return urlunsplit((scheme, netloc, path, "", ""))


def url_origin(url: str) -> str:
    normalized = normalize_base_url(url, required=True)
    parts = urlsplit(normalized)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    host_repr = f"[{host}]" if ":" in host else host
    port = parts.port
    default_port = 443 if scheme == "https" else 80
    netloc = host_repr if port in (None, default_port) else f"{host_repr}:{port}"
    return f"{scheme}://{netloc}"


def validate_llm_key(raw_key: str) -> str:
    value = raw_key.strip()
    if not 1 <= len(value) <= 512:
        raise InvalidLlmKeyError("invalid_api_key")
    if any(not 33 <= ord(ch) <= 126 for ch in value):
        raise InvalidLlmKeyError("invalid_api_key")
    return value


class SttSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str = ""
    model: str = Field(default="gigaam-v4", min_length=1, max_length=200)
    language: str = Field(default="ru", min_length=2, max_length=20)
    chunk_ms: int = Field(default=320, ge=80, le=2000)
    streaming: Literal["auto", "on", "off"] = "auto"

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        return normalize_base_url(value, required=False, strip_suffixes=STT_SUFFIXES)

    @field_validator("model", "language")
    @classmethod
    def _validate_text(cls, value: str) -> str:
        return reject_surrogates(value)


class LlmSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str = "https://api.deepseek.com"
    model: str = Field(default="deepseek-v4-pro", min_length=1, max_length=200)
    temperature: float = Field(default=0.2, ge=0, le=2)
    max_tokens: int = Field(default=8192, ge=1, le=131072)
    timeout_s: int = Field(default=60, ge=1, le=600)
    system_prompt: str = Field(default=DEFAULT_SYSTEM_PROMPT, max_length=50000)
    context_replicas: int = Field(default=3, ge=0, le=3)

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        return normalize_base_url(value, required=True, strip_suffixes=LLM_SUFFIXES)

    @field_validator("model", "system_prompt")
    @classmethod
    def _validate_text(cls, value: str) -> str:
        return reject_surrogates(value)


class VadSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pause_s: float = Field(default=5.0, ge=1, le=60)
    segment_silence_ms: int = Field(default=700, ge=50, le=10000)
    max_segment_s: int = Field(default=25, ge=1, le=300)
    max_utterance_s: int = Field(default=120, ge=1, le=600)


class ProofreadSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    auto_pause_s: int = Field(default=60, strict=True)
    max_doc_chars: int = Field(
        default=60_000, ge=1_000, le=200_000, strict=True
    )

    @field_validator("auto_pause_s")
    @classmethod
    def _validate_auto_pause_s(cls, value: int) -> int:
        if value != 0 and not 10 <= value <= 3600:
            raise ValueError("auto_pause_s_out_of_range")
        return value


class SttUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str = ""
    model: str = Field(default="gigaam-v4", min_length=1, max_length=200)
    language: str = Field(default="ru", min_length=2, max_length=20)
    chunk_ms: int = Field(default=320, ge=80, le=2000)
    streaming: Literal["auto", "on", "off"] = "auto"

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        return normalize_base_url(value, required=False, strip_suffixes=STT_SUFFIXES)

    @field_validator("model", "language")
    @classmethod
    def _validate_text(cls, value: str) -> str:
        return reject_surrogates(value)


class LlmUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str = "https://api.deepseek.com"
    model: str = Field(default="deepseek-v4-pro", min_length=1, max_length=200)
    temperature: float = Field(default=0.2, ge=0, le=2)
    max_tokens: int = Field(default=8192, ge=1, le=131072)
    timeout_s: int = Field(default=60, ge=1, le=600)
    system_prompt: str = Field(default=DEFAULT_SYSTEM_PROMPT, max_length=50000)
    context_replicas: int = Field(default=3, ge=0, le=3)

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        return normalize_base_url(value, required=True, strip_suffixes=LLM_SUFFIXES)

    @field_validator("model", "system_prompt")
    @classmethod
    def _validate_text(cls, value: str) -> str:
        return reject_surrogates(value)


class VadUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pause_s: float = Field(default=5.0, ge=1, le=60)
    segment_silence_ms: int = Field(default=700, ge=50, le=10000)
    max_segment_s: int = Field(default=25, ge=1, le=300)
    max_utterance_s: int = Field(default=120, ge=1, le=600)


class ProofreadUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    auto_pause_s: int = Field(default=60, strict=True)
    max_doc_chars: int = Field(
        default=60_000, ge=1_000, le=200_000, strict=True
    )

    @field_validator("auto_pause_s")
    @classmethod
    def _validate_auto_pause_s(cls, value: int) -> int:
        if value != 0 and not 10 <= value <= 3600:
            raise ValueError("auto_pause_s_out_of_range")
        return value


def _validate_semantic_name(value: str) -> str:
    reject_surrogates(value)
    if value.startswith(".") or _SEMANTIC_NAME_RE.fullmatch(value) is None:
        raise ValueError("invalid_semantic_name")
    return value


def _validate_embedding_model(value: str) -> str:
    reject_surrogates(value)
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError("embedding_model_invalid")
    return value


def _normalize_semantic_url(
    value: str, *, strip_suffixes: tuple[str, ...] = ()
) -> str:
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError("base_url_invalid")
    return normalize_base_url(
        value,
        required=False,
        strip_suffixes=strip_suffixes,
    )


class SearchCollection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    collection: str
    vector_name: str
    enabled: bool = Field(default=True, strict=True)

    @field_validator("collection", "vector_name")
    @classmethod
    def _validate_names(cls, value: str) -> str:
        return _validate_semantic_name(value)


class _SemanticFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=False, strict=True)
    retrieval_enabled: bool = Field(default=False, strict=True)
    indexing_enabled: bool = Field(default=False, strict=True)
    qdrant_url: str = ""
    embedding_api: Literal["ollama", "openai"] = "ollama"
    embedding_base_url: str = ""
    embedding_model: str = Field(default="bge-m3", min_length=1, max_length=200)
    embedding_timeout_s: int = Field(default=10, ge=1, le=120, strict=True)
    search_collections: list[SearchCollection] = Field(
        default_factory=list, max_length=8
    )
    index_collection: str = "scribe_documents__bgem3"
    index_vector_name: str = "ollama-bge-m3"
    top_k: int = Field(default=5, ge=1, le=20, strict=True)
    max_context_chars: int = Field(default=4000, ge=500, le=20000, strict=True)
    index_debounce_s: int = Field(default=10, ge=1, le=600, strict=True)

    @field_validator("qdrant_url")
    @classmethod
    def _validate_qdrant_url(cls, value: str) -> str:
        return _normalize_semantic_url(value)

    @field_validator("embedding_base_url")
    @classmethod
    def _validate_embedding_base_url(cls, value: str) -> str:
        return _normalize_semantic_url(
            value,
            strip_suffixes=SEMANTIC_EMBEDDING_SUFFIXES,
        )

    @field_validator("embedding_model")
    @classmethod
    def _validate_model(cls, value: str) -> str:
        return _validate_embedding_model(value)

    @field_validator("index_collection", "index_vector_name")
    @classmethod
    def _validate_index_names(cls, value: str) -> str:
        return _validate_semantic_name(value)

    @field_validator("search_collections")
    @classmethod
    def _validate_unique_collections(
        cls, value: list[SearchCollection]
    ) -> list[SearchCollection]:
        names = [item.collection for item in value]
        if len(names) != len(set(names)):
            raise ValueError("duplicate_search_collection")
        return value


class SemanticSettings(_SemanticFields):
    @model_validator(mode="after")
    def _validate_enabled_constraints(self) -> "SemanticSettings":
        if not self.enabled:
            return self
        has_urls = bool(self.qdrant_url and self.embedding_base_url)
        if self.retrieval_enabled:
            if not has_urls:
                raise ValueError("semantic_retrieval_urls_required")
            if not any(item.enabled for item in self.search_collections):
                raise ValueError("semantic_retrieval_collection_required")
        if self.indexing_enabled:
            if not has_urls:
                raise ValueError("semantic_indexing_urls_required")
            if not (self.index_collection and self.index_vector_name):
                raise ValueError("semantic_index_names_required")
        return self


class SemanticUpdate(_SemanticFields):
    pass


class SettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stt: SttUpdate | None = None
    llm: LlmUpdate | None = None
    vad: VadUpdate | None = None
    proofread: ProofreadUpdate | None = None
    semantic: SemanticUpdate | None = None


class KeyStatus(BaseModel):
    configured: bool
    source: Literal["db", "env", "none"]
    origin_matches: bool


class EffectiveSettings(BaseModel):
    stt: SttSettings
    llm: LlmSettings
    vad: VadSettings
    proofread: ProofreadSettings
    semantic: SemanticSettings
    llm_key: KeyStatus


class LlmKeyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key: str

    @field_validator("api_key")
    @classmethod
    def _validate_api_key(cls, value: str) -> str:
        return validate_llm_key(value)


@dataclass(slots=True)
class LlmCredentials:
    api_key: str | None
    source: Literal["db", "env", "none"]
    origin_matches: bool
    error_code: str | None


@dataclass(slots=True)
class _SecretState:
    status: KeyStatus
    api_key: str | None
    error_code: str | None


def _default_stt() -> dict[str, Any]:
    settings = get_settings()
    return {
        "base_url": settings.stt_base_url,
        "model": settings.stt_model,
        "language": "ru",
        "chunk_ms": 320,
        "streaming": "auto",
    }


def _default_llm() -> dict[str, Any]:
    settings = get_settings()
    return {
        "base_url": settings.llm_base_url,
        "model": settings.llm_model,
        "temperature": 0.2,
        "max_tokens": 8192,
        "timeout_s": settings.llm_timeout_s,
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "context_replicas": 3,
    }


def _default_vad() -> dict[str, Any]:
    return {
        "pause_s": 5.0,
        "segment_silence_ms": 700,
        "max_segment_s": 25,
        "max_utterance_s": 120,
    }


def _default_proofread() -> dict[str, Any]:
    return {
        "auto_pause_s": 60,
        "max_doc_chars": 60_000,
    }


def _default_semantic() -> dict[str, Any]:
    settings = get_settings()
    return {
        "enabled": False,
        "retrieval_enabled": False,
        "indexing_enabled": False,
        "qdrant_url": settings.semantic_qdrant_url,
        "embedding_api": settings.semantic_embedding_api,
        "embedding_base_url": settings.semantic_embedding_base_url,
        "embedding_model": settings.semantic_embedding_model,
        "embedding_timeout_s": 10,
        "search_collections": [],
        "index_collection": settings.semantic_index_collection,
        "index_vector_name": settings.semantic_index_vector_name,
        "top_k": 5,
        "max_context_chars": 4000,
        "index_debounce_s": 10,
    }


def _merged(defaults: dict[str, Any], stored: Any) -> dict[str, Any]:
    if isinstance(stored, dict):
        return {**defaults, **stored}
    return dict(defaults)


async def _load_rows(session: AsyncSession) -> dict[str, Any]:
    result = await session.execute(
        select(AppSetting).where(
            AppSetting.key.in_(
                ("stt", "llm", "vad", "proofread", "semantic", "llm_secret")
            )
        )
    )
    return {row.key: row.value for row in result.scalars()}


def _build_stt(rows: dict[str, Any]) -> SttSettings:
    return SttSettings.model_validate(_merged(_default_stt(), rows.get("stt")))


def _build_llm(rows: dict[str, Any]) -> LlmSettings:
    return LlmSettings.model_validate(_merged(_default_llm(), rows.get("llm")))


def _build_vad(rows: dict[str, Any]) -> VadSettings:
    return VadSettings.model_validate(_merged(_default_vad(), rows.get("vad")))


def _build_proofread(rows: dict[str, Any]) -> ProofreadSettings:
    return ProofreadSettings.model_validate(
        _merged(_default_proofread(), rows.get("proofread"))
    )


def _build_semantic(rows: dict[str, Any]) -> SemanticSettings:
    stored = rows.get("semantic")
    if stored is not None and not isinstance(stored, dict):
        logger.warning("semantic_settings_invalid")
        return SemanticSettings()
    try:
        return SemanticSettings.model_validate(
            _merged(_default_semantic(), stored)
        )
    except ValidationError:
        logger.warning("semantic_settings_invalid")
        return SemanticSettings()


def _inspect_secret(rows: dict[str, Any], current_origin: str) -> _SecretState:
    row = rows.get("llm_secret")
    if isinstance(row, dict) and isinstance(row.get(SECRET_FIELD), str):
        stored_origin = row.get("origin")
        if stored_origin != current_origin:
            return _SecretState(
                status=KeyStatus(configured=True, source="db", origin_matches=False),
                api_key=None,
                error_code="llm_key_missing",
            )
        try:
            api_key = unwrap_secret(row)
        except (SecretKeyNotConfiguredError, InvalidToken):
            logger.warning("llm_secret_unreadable")
            return _SecretState(
                status=KeyStatus(configured=False, source="none", origin_matches=False),
                api_key=None,
                error_code="llm_key_unreadable",
            )
        if not api_key:
            return _SecretState(
                status=KeyStatus(configured=False, source="none", origin_matches=False),
                api_key=None,
                error_code="llm_key_unreadable",
            )
        return _SecretState(
            status=KeyStatus(configured=True, source="db", origin_matches=True),
            api_key=api_key,
            error_code=None,
        )

    env_key = get_settings().llm_api_key.strip()
    if env_key:
        return _SecretState(
            status=KeyStatus(configured=True, source="env", origin_matches=True),
            api_key=env_key,
            error_code=None,
        )
    return _SecretState(
        status=KeyStatus(configured=False, source="none", origin_matches=False),
        api_key=None,
        error_code="llm_key_missing",
    )


async def is_semantic_indexing_enabled(session: AsyncSession) -> bool:
    """Return effective enabled && indexing_enabled using only the semantic row."""
    result = await session.execute(
        select(AppSetting.value).where(AppSetting.key == "semantic")
    )
    stored = result.scalar_one_or_none()
    if stored is None:
        return False
    semantic = _build_semantic({"semantic": stored})
    return semantic.enabled and semantic.indexing_enabled


async def get_effective_settings(session: AsyncSession) -> EffectiveSettings:
    rows = await _load_rows(session)
    llm = _build_llm(rows)
    secret_state = _inspect_secret(rows, url_origin(llm.base_url))
    return EffectiveSettings(
        stt=_build_stt(rows),
        llm=llm,
        vad=_build_vad(rows),
        proofread=_build_proofread(rows),
        semantic=_build_semantic(rows),
        llm_key=secret_state.status,
    )


async def _upsert(session: AsyncSession, key: str, value: Any) -> None:
    row = await session.get(AppSetting, key)
    if row is None:
        session.add(AppSetting(key=key, value=value))
    else:
        row.value = value


async def update_settings(session: AsyncSession, update: SettingsUpdate) -> EffectiveSettings:
    rows = await _load_rows(session)

    # Phase 1: Build and validate all merged section models BEFORE any upsert.
    validated_semantic: SemanticSettings | None = None
    validated_stt: SttSettings | None = None
    validated_llm: LlmSettings | None = None
    validated_vad: VadSettings | None = None
    validated_proofread: ProofreadSettings | None = None

    if "semantic" in update.model_fields_set and update.semantic is not None:
        merged_semantic = _build_semantic(rows).model_dump()
        merged_semantic.update(update.semantic.model_dump(exclude_unset=True))
        validated_semantic = SemanticSettings.model_validate(merged_semantic)

    if "stt" in update.model_fields_set and update.stt is not None:
        merged_stt = _build_stt(rows).model_dump()
        merged_stt.update(update.stt.model_dump(exclude_unset=True))
        validated_stt = SttSettings.model_validate(merged_stt)

    if "llm" in update.model_fields_set and update.llm is not None:
        merged_llm = _build_llm(rows).model_dump()
        merged_llm.update(update.llm.model_dump(exclude_unset=True))
        validated_llm = LlmSettings.model_validate(merged_llm)

    if "vad" in update.model_fields_set and update.vad is not None:
        merged_vad = _build_vad(rows).model_dump()
        merged_vad.update(update.vad.model_dump(exclude_unset=True))
        validated_vad = VadSettings.model_validate(merged_vad)

    if "proofread" in update.model_fields_set and update.proofread is not None:
        merged_proofread = _build_proofread(rows).model_dump()
        merged_proofread.update(update.proofread.model_dump(exclude_unset=True))
        validated_proofread = ProofreadSettings.model_validate(merged_proofread)

    # Phase 2: Validate egress for all non-empty URLs in included sections.
    # Only validate sections present in the update; skip empty URLs.
    if validated_stt is not None and validated_stt.base_url:
        await assert_egress_allowed(validated_stt.base_url)

    if validated_llm is not None:
        # LLM base_url is required, always validate.
        await assert_egress_allowed(validated_llm.base_url)

    if validated_semantic is not None:
        if validated_semantic.qdrant_url:
            await assert_egress_allowed(validated_semantic.qdrant_url)
        if validated_semantic.embedding_base_url:
            await assert_egress_allowed(validated_semantic.embedding_base_url)

    # Phase 3: All validations passed — perform upserts and commit.
    if validated_semantic is not None:
        await _upsert(session, "semantic", validated_semantic.model_dump())

    if validated_stt is not None:
        await _upsert(session, "stt", validated_stt.model_dump())

    if validated_llm is not None:
        await _upsert(session, "llm", validated_llm.model_dump())

    if validated_vad is not None:
        await _upsert(session, "vad", validated_vad.model_dump())

    if validated_proofread is not None:
        await _upsert(session, "proofread", validated_proofread.model_dump())

    await session.commit()
    return await get_effective_settings(session)


async def set_llm_key(session: AsyncSession, raw_key: str) -> KeyStatus:
    api_key = validate_llm_key(raw_key)
    rows = await _load_rows(session)
    llm = _build_llm(rows)
    wrapped = wrap_secret(api_key)
    stored = {**wrapped, "origin": url_origin(llm.base_url)}
    await _upsert(session, "llm_secret", stored)
    await session.commit()
    return KeyStatus(configured=True, source="db", origin_matches=True)


async def delete_llm_key(session: AsyncSession) -> KeyStatus:
    row = await session.get(AppSetting, "llm_secret")
    if row is not None:
        await session.delete(row)
        await session.commit()
    rows = await _load_rows(session)
    llm = _build_llm(rows)
    return _inspect_secret(rows, url_origin(llm.base_url)).status


async def resolve_llm_credentials(
    session: AsyncSession,
    *,
    expected_base_url: str | None = None,
) -> LlmCredentials:
    rows = await _load_rows(session)
    target_base_url = (
        expected_base_url
        if expected_base_url is not None
        else _build_llm(rows).base_url
    )
    secret_state = _inspect_secret(rows, url_origin(target_base_url))
    source: Literal["db", "env", "none"] = (
        secret_state.status.source if secret_state.api_key is not None else "none"
    )
    return LlmCredentials(
        api_key=secret_state.api_key,
        source=source,
        origin_matches=secret_state.status.origin_matches,
        error_code=secret_state.error_code,
    )
