"""Fernet-based encryption for secrets stored in app_settings."""

from typing import Any

from cryptography.fernet import Fernet, InvalidToken

from scribe.config import get_settings

SECRET_FIELD = "$secret"
SECRET_MASK = "********"


class SecretKeyNotConfiguredError(RuntimeError):
    """Raised when SCRIBE_SECRET_KEY is missing or empty."""


def _fernet() -> Fernet:
    key = get_settings().secret_key.strip()
    if not key:
        raise SecretKeyNotConfiguredError("secret_key_not_configured")
    try:
        return Fernet(key.encode("ascii"))
    except (UnicodeEncodeError, ValueError) as exc:
        raise SecretKeyNotConfiguredError("secret_key_not_configured") from exc


def wrap_secret(plaintext: str) -> dict[str, str]:
    token = _fernet().encrypt(plaintext.encode("utf-8")).decode("ascii")
    return {SECRET_FIELD: token}


def unwrap_secret(stored: dict[str, Any]) -> str:
    token = stored.get(SECRET_FIELD)
    if not isinstance(token, str) or not token:
        raise InvalidToken()
    try:
        token_bytes = token.encode("ascii")
    except UnicodeEncodeError as exc:
        raise InvalidToken() from exc
    try:
        plaintext = _fernet().decrypt(token_bytes)
        return plaintext.decode("utf-8")
    except (ValueError, UnicodeDecodeError) as exc:
        raise InvalidToken() from exc


def is_secret(value: Any) -> bool:
    return isinstance(value, dict) and isinstance(value.get(SECRET_FIELD), str)


def mask_value(value: Any) -> Any:
    if is_secret(value):
        return SECRET_MASK
    if isinstance(value, dict):
        return {key: mask_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [mask_value(item) for item in value]
    return value
