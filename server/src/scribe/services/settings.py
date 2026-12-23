"""Settings defaults, validation, persistence, and LLM credential resolution."""

import logging
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

from cryptography.fernet import InvalidToken
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from scribe.config import get_settings
from scribe.crypto import (
    SECRET_FIELD,
    SecretKeyNotConfiguredError,
    unwrap_secret,
    wrap_secret,
)
from scribe.models import AppSetting
from scribe.text import contains_surrogate, reject_surrogates

logger = logging.getLogger(__name__)

LLM_SUFFIXES = ("/chat/completions",)
STT_SUFFIXES = (
    "/v1/audio/transcriptions/stream",
    "/v1/audio/transcriptions",
    "/audio/transcriptions",
)

DEFAULT_SYSTEM_PROMPT = (
    "Ты — невидимый редактор документа. Перед тобой текущий текст документа и новая "
    "реплика из обсуждения. Если в реплике есть новая мысль, решение, аргумент или "
    "команда изменить текст — обнови документ. Если это просто светская болтовня или "
    "сомнения без вывода — оставь документ без изменений"
)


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


class SettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stt: SttUpdate | None = None
    llm: LlmUpdate | None = None
    vad: VadUpdate | None = None
    proofread: ProofreadUpdate | None = None


class KeyStatus(BaseModel):
    configured: bool
    source: Literal["db", "env", "none"]
    origin_matches: bool


class EffectiveSettings(BaseModel):
    stt: SttSettings
    llm: LlmSettings
    vad: VadSettings
    proofread: ProofreadSettings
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


def _merged(defaults: dict[str, Any], stored: Any) -> dict[str, Any]:
    if isinstance(stored, dict):
        return {**defaults, **stored}
    return dict(defaults)


async def _load_rows(session: AsyncSession) -> dict[str, Any]:
    result = await session.execute(
        select(
            AppSetting
        ).where(AppSetting.key.in_(("stt", "llm", "vad", "proofread", "llm_secret")))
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


async def get_effective_settings(session: AsyncSession) -> EffectiveSettings:
    rows = await _load_rows(session)
    llm = _build_llm(rows)
    secret_state = _inspect_secret(rows, url_origin(llm.base_url))
    return EffectiveSettings(
        stt=_build_stt(rows),
        llm=llm,
        vad=_build_vad(rows),
        proofread=_build_proofread(rows),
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

    if "stt" in update.model_fields_set and update.stt is not None:
        merged_stt = _build_stt(rows).model_dump()
        merged_stt.update(update.stt.model_dump(exclude_unset=True))
        validated_stt = SttSettings.model_validate(merged_stt)
        await _upsert(session, "stt", validated_stt.model_dump())

    if "llm" in update.model_fields_set and update.llm is not None:
        merged_llm = _build_llm(rows).model_dump()
        merged_llm.update(update.llm.model_dump(exclude_unset=True))
        validated_llm = LlmSettings.model_validate(merged_llm)
        await _upsert(session, "llm", validated_llm.model_dump())

    if "vad" in update.model_fields_set and update.vad is not None:
        merged_vad = _build_vad(rows).model_dump()
        merged_vad.update(update.vad.model_dump(exclude_unset=True))
        validated_vad = VadSettings.model_validate(merged_vad)
        await _upsert(session, "vad", validated_vad.model_dump())

    if "proofread" in update.model_fields_set and update.proofread is not None:
        merged_proofread = _build_proofread(rows).model_dump()
        merged_proofread.update(update.proofread.model_dump(exclude_unset=True))
        validated_proofread = ProofreadSettings.model_validate(merged_proofread)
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
