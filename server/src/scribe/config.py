import ipaddress
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_WEB_DIST = _REPO_ROOT / "web" / "dist"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SCRIBE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "sqlite+aiosqlite:///./scribe.db"
    host: str = "127.0.0.1"
    port: int = 8765

    # Fernet key for encrypting secrets stored in app_settings.
    secret_key: str = ""

    # Comma-separated TrustedHost allowlist (loopback by default).
    allowed_hosts: str = "127.0.0.1,localhost,::1"

    # Single configured admin username (canonical lowercase form); empty means
    # no admin and settings/semantic endpoints fail closed for everyone.
    admin_username: str = ""

    # Session cookie Secure attribute: auto follows the request transport,
    # always/never force it.
    cookie_secure: Literal["auto", "always", "never"] = "auto"

    # Shared secret for trusted proxy forwarding; empty means fail closed.
    proxy_token: str = ""

    # Comma-separated exact IP literals of trusted proxies (loopback by default).
    trusted_proxy_ips: str = "127.0.0.1,::1"

    llm_api_key: str = ""
    stt_api_key: str = ""

    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-v4-pro"
    llm_timeout_s: int = 60

    stt_base_url: str = "http://127.0.0.1:8300"
    stt_model: str = "gigaam-v4"
    stt_timeout_s: int = 60

    semantic_qdrant_url: str = ""
    semantic_embedding_api: str = "ollama"
    semantic_embedding_base_url: str = ""
    semantic_embedding_model: str = "bge-m3"
    semantic_index_collection: str = "scribe_documents__bgem3"
    semantic_index_vector_name: str = "ollama-bge-m3"
    qdrant_api_key: str = ""
    embedding_api_key: str = ""

    # Comma-separated CIDRs allowed for egress even if non-global.
    egress_allowed_private_cidrs: str = "127.0.0.0/8,::1/128,192.168.1.0/24"

    web_dist: Path = _DEFAULT_WEB_DIST

    @field_validator("web_dist", mode="before")
    @classmethod
    def _normalize_web_dist(cls, value: Any) -> Any:
        if value is None or (isinstance(value, str) and not value.strip()):
            return _DEFAULT_WEB_DIST
        if isinstance(value, str):
            return Path(value).expanduser()
        return value

    @field_validator("egress_allowed_private_cidrs")
    @classmethod
    def _validate_egress_cidrs(cls, value: str) -> str:
        for entry in value.split(","):
            entry = entry.strip()
            if not entry:
                continue
            try:
                ipaddress.ip_network(entry, strict=False)
            except ValueError as exc:
                raise ValueError(f"Invalid CIDR in egress_allowed_private_cidrs: {entry}") from exc
        return value

    @property
    def allowed_host_list(self) -> list[str]:
        return [item.strip() for item in self.allowed_hosts.split(",") if item.strip()]

    @property
    def trusted_proxy_ip_list(self) -> list[str]:
        return [item.strip() for item in self.trusted_proxy_ips.split(",") if item.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
