"""Origin validation for WebSocket and REST CSRF protection."""

from urllib.parse import urlsplit

LOOPBACK_VITE_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
LOOPBACK_VITE_PORT = 5173


def origin_allowed(origin: str | None, host_header: str | None) -> bool:
    """Validate a WebSocket Origin against Host or loopback Vite dev origins."""
    if origin is None or not origin.strip():
        return True
    try:
        parts = urlsplit(origin.strip())
        scheme = parts.scheme.lower()
        if scheme not in {"http", "https"} or not parts.hostname:
            return False
        if parts.username is not None or parts.password is not None:
            return False
        if parts.path not in {"", "/"} or parts.query or parts.fragment:
            return False
        origin_host = parts.hostname.lower()
        origin_port = parts.port
        if origin_port is None:
            origin_port = 443 if scheme == "https" else 80
    except ValueError:
        return False

    if origin_host in LOOPBACK_VITE_HOSTS and origin_port == LOOPBACK_VITE_PORT:
        return True

    if not host_header or not host_header.strip():
        return False
    try:
        host_parts = urlsplit("//" + host_header.strip())
        if host_parts.username is not None or host_parts.password is not None:
            return False
        if host_parts.path not in {"", "/"} or host_parts.query or host_parts.fragment:
            return False
        host = host_parts.hostname
        host_port = host_parts.port
        if host is None:
            return False
    except ValueError:
        return False
    if host.lower() != origin_host:
        return False
    if host_port is None:
        return origin_port in {80, 443}
    return origin_port == host_port