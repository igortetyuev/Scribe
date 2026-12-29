"""Egress policy for outbound provider requests."""

import asyncio
import ipaddress
import socket
from typing import Any, NoReturn
from urllib.parse import urlsplit

import httpx

from scribe.config import get_settings

EGRESS_BLOCKED_CODE = "base_url_egress_blocked"


class EgressBlockedError(ValueError):
    def __init__(self) -> None:
        super().__init__(EGRESS_BLOCKED_CODE)
        self.code = EGRESS_BLOCKED_CODE


def _blocked() -> NoReturn:
    raise EgressBlockedError()


async def _resolve_host(host: str, port: int) -> list[tuple[Any, ...]]:
    loop = asyncio.get_running_loop()
    return await loop.getaddrinfo(host, port, type=socket.SOCK_STREAM)


_IPV6_UNSPECIFIED = ipaddress.IPv6Address("::")
_IPV6_LOOPBACK = ipaddress.IPv6Address("::1")
_IPV4_COMPATIBLE_NETWORK = ipaddress.IPv6Network("::/96")
_NAT64_WKP_NETWORK = ipaddress.IPv6Network("64:ff9b::/96")
_IPV6_SITE_LOCAL_NETWORK = ipaddress.IPv6Network("fec0::/10")


def _canonicalize_ip(
    addr: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
        return addr.ipv4_mapped
    return addr


def _embedded_transition_ipv4(
    addr: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> ipaddress.IPv4Address | None:
    if not isinstance(addr, ipaddress.IPv6Address):
        return None
    if addr in (_IPV6_UNSPECIFIED, _IPV6_LOOPBACK):
        return None
    if addr in _IPV4_COMPATIBLE_NETWORK or addr in _NAT64_WKP_NETWORK:
        return ipaddress.IPv4Address(addr.packed[-4:])
    return None


def _is_directly_forbidden(
    addr: ipaddress.IPv4Address | ipaddress.IPv6Address,
    approved: list[ipaddress.IPv4Network | ipaddress.IPv6Network],
) -> bool:
    if any(addr in net for net in approved):
        return False
    if addr.is_multicast or addr.is_reserved:
        return True
    if isinstance(addr, ipaddress.IPv6Address) and addr in _IPV6_SITE_LOCAL_NETWORK:
        return True
    return not addr.is_global


def _is_forbidden(
    addr: ipaddress.IPv4Address | ipaddress.IPv6Address,
    approved: list[ipaddress.IPv4Network | ipaddress.IPv6Network],
) -> bool:
    embedded_ipv4 = _embedded_transition_ipv4(addr)
    if embedded_ipv4 is None:
        return _is_directly_forbidden(addr, approved)
    return _is_directly_forbidden(addr, approved) or _is_directly_forbidden(
        embedded_ipv4, approved
    )


async def assert_egress_allowed(url: str) -> None:
    try:
        parts = urlsplit(url)
        _ = parts.port  # force port validation
    except Exception:
        _blocked()

    if parts.scheme not in ("http", "https"):
        _blocked()
    hostname = parts.hostname
    if not hostname:
        _blocked()
    if parts.username or parts.password or parts.query or parts.fragment:
        _blocked()

    try:
        host = httpx.URL(url).raw_host.decode("ascii")
    except Exception:
        _blocked()
    if not host or "%" in host:
        _blocked()

    port = parts.port or (443 if parts.scheme == "https" else 80)

    try:
        approved = [
            ipaddress.ip_network(entry.strip(), strict=False)
            for entry in get_settings().egress_allowed_private_cidrs.split(",")
            if entry.strip()
        ]
    except Exception:
        _blocked()

    try:
        literal = ipaddress.ip_address(host)
        addrs = [_canonicalize_ip(literal)]
    except ValueError:
        try:
            results = await _resolve_host(host, port)
        except Exception:
            _blocked()
        if not results:
            _blocked()
        addrs = []
        for r in results:
            ip_str = r[4][0]
            try:
                addrs.append(_canonicalize_ip(ipaddress.ip_address(ip_str)))
            except ValueError:
                _blocked()

    if any(_is_forbidden(a, approved) for a in addrs):
        _blocked()


__all__ = ["EGRESS_BLOCKED_CODE", "EgressBlockedError", "assert_egress_allowed"]