"""Exhaustive unit tests for the egress module."""

import socket
from typing import Any

import pytest

from scribe.config import Settings, get_settings
from scribe.egress import EGRESS_BLOCKED_CODE, EgressBlockedError, assert_egress_allowed


@pytest.fixture(autouse=True)
def clear_settings_cache() -> Any:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class TestDefaults:
    """Test 1: Default CIDR allowlist behavior."""

    @pytest.mark.parametrize(
        "url",
        [
            "http://127.0.0.1:8300",
            "http://[::1]:8300",
            "http://192.168.1.1:8300",
        ],
    )
    async def test_allowed_by_default(self, url: str) -> None:
        await assert_egress_allowed(url)

    async def test_localhost_allowed_by_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Hostname localhost resolves to loopback and is allowed by default."""

        async def fake_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
            return [
                (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", port, 0, 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port)),
            ]

        monkeypatch.setattr("scribe.egress._resolve_host", fake_resolve)
        await assert_egress_allowed("http://localhost")

    @pytest.mark.parametrize(
        "url",
        [
            "http://192.168.2.1",
            "http://10.0.0.1",
            "http://172.16.0.1",
            "http://[fc00::1]",
            "http://[fe80::1]",
            "http://0.0.0.0",
            "http://[::]",
            "http://224.0.0.1",
            "http://192.0.2.1",
            "http://198.51.100.1",
            "http://203.0.113.1",
            "http://100.64.0.1",
        ],
    )
    async def test_blocked_by_default(self, url: str) -> None:
        with pytest.raises(EgressBlockedError) as exc_info:
            await assert_egress_allowed(url)
        assert str(exc_info.value) == EGRESS_BLOCKED_CODE


class TestEmptyExceptions:
    """Test 2: Empty CIDR list blocks loopback, allows global."""

    async def test_loopback_blocked_empty_exceptions(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SCRIBE_EGRESS_ALLOWED_PRIVATE_CIDRS", "")
        get_settings.cache_clear()
        with pytest.raises(EgressBlockedError):
            await assert_egress_allowed("http://127.0.0.1")
        with pytest.raises(EgressBlockedError):
            await assert_egress_allowed("http://[::1]")

    async def test_localhost_blocked_empty_exceptions(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Hostname localhost is blocked when CIDR exceptions are empty."""
        monkeypatch.setenv("SCRIBE_EGRESS_ALLOWED_PRIVATE_CIDRS", "")
        get_settings.cache_clear()

        async def fake_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
            return [
                (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", port, 0, 0)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port)),
            ]

        monkeypatch.setattr("scribe.egress._resolve_host", fake_resolve)
        with pytest.raises(EgressBlockedError):
            await assert_egress_allowed("http://localhost")

    async def test_global_allowed_empty_exceptions(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SCRIBE_EGRESS_ALLOWED_PRIVATE_CIDRS", "")
        get_settings.cache_clear()
        await assert_egress_allowed("http://9.9.9.9")
        await assert_egress_allowed("http://[2606:4700:4700::1111]")

    async def test_multicast_blocked_by_default(self) -> None:
        """Multicast address is blocked under default CIDR settings."""
        with pytest.raises(EgressBlockedError):
            await assert_egress_allowed("http://224.0.0.1")

    async def test_multicast_allowed_with_explicit_cidr(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Multicast address is allowed when its CIDR is explicitly approved."""
        monkeypatch.setenv("SCRIBE_EGRESS_ALLOWED_PRIVATE_CIDRS", "224.0.0.0/24")
        get_settings.cache_clear()
        await assert_egress_allowed("http://224.0.0.1")


class TestIPv4Mapped:
    """Test 3: IPv4-mapped loopback canonicalization."""

    async def test_mapped_loopback_allowed_defaults(self) -> None:
        await assert_egress_allowed("http://[::ffff:127.0.0.1]")

    async def test_mapped_loopback_blocked_empty_exceptions(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SCRIBE_EGRESS_ALLOWED_PRIVATE_CIDRS", "")
        get_settings.cache_clear()
        with pytest.raises(EgressBlockedError):
            await assert_egress_allowed("http://[::ffff:127.0.0.1]")


class TestTransitionAndReservedLiterals:
    """Transition, site-local, and reserved literals are blocked by default."""

    @pytest.mark.parametrize(
        "url",
        [
            "http://[64:ff9b::10.0.0.1]",
            "http://[64:ff9b::169.254.169.254]",
            "http://[64:ff9b::127.0.0.1]",
        ],
    )
    async def test_nat64_embedded_forbidden_ips_blocked_by_default(
        self, url: str
    ) -> None:
        with pytest.raises(EgressBlockedError):
            await assert_egress_allowed(url)

    @pytest.mark.parametrize(
        "url",
        [
            "http://[::127.0.0.1]",
            "http://[::10.0.0.1]",
        ],
    )
    async def test_ipv4_compatible_embedded_ips_blocked_by_default(
        self, url: str
    ) -> None:
        with pytest.raises(EgressBlockedError):
            await assert_egress_allowed(url)

    @pytest.mark.parametrize(
        "url",
        [
            "http://[fec0::1]",
            "http://[64:ff9b::8.8.8.8]",
            "http://[::8.8.8.8]",
        ],
    )
    async def test_site_local_and_global_reserved_literals_blocked_by_default(
        self, url: str
    ) -> None:
        with pytest.raises(EgressBlockedError):
            await assert_egress_allowed(url)


class TestTransitionAndReservedResolution:
    """DNS answers in transition/site-local/reserved ranges are blocked."""

    @pytest.mark.parametrize(
        "answer",
        [
            "64:ff9b::10.0.0.1",
            "::10.0.0.1",
            "fec0::1",
            "64:ff9b::8.8.8.8",
        ],
        ids=[
            "nat64-private",
            "ipv4-compatible-private",
            "site-local",
            "reserved-public",
        ],
    )
    async def test_transition_site_local_reserved_dns_answers_blocked(
        self, answer: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def fake_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
            return [
                (socket.AF_INET6, socket.SOCK_STREAM, 6, "", (answer, port, 0, 0))
            ]

        monkeypatch.setattr("scribe.egress._resolve_host", fake_resolve)
        with pytest.raises(EgressBlockedError):
            await assert_egress_allowed("http://answer.example")


class TestTransitionExplicitExceptions:
    """Transition exceptions require independent outer and embedded approval."""

    @pytest.mark.parametrize(
        ("cidrs", "url"),
        [
            ("64:ff9b::/96", "http://[64:ff9b::10.0.0.1]"),
            ("::/96", "http://[::10.0.0.1]"),
        ],
        ids=["nat64", "ipv4-compatible"],
    )
    async def test_outer_exception_alone_does_not_approve_embedded_private(
        self, cidrs: str, url: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SCRIBE_EGRESS_ALLOWED_PRIVATE_CIDRS", cidrs)
        get_settings.cache_clear()
        with pytest.raises(EgressBlockedError):
            await assert_egress_allowed(url)

    @pytest.mark.parametrize(
        ("cidrs", "url"),
        [
            ("64:ff9b::/96,10.0.0.0/8", "http://[64:ff9b::10.0.0.1]"),
            ("::/96,10.0.0.0/8", "http://[::10.0.0.1]"),
        ],
        ids=["nat64", "ipv4-compatible"],
    )
    async def test_outer_and_embedded_exceptions_allow_transition_address(
        self, cidrs: str, url: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SCRIBE_EGRESS_ALLOWED_PRIVATE_CIDRS", cidrs)
        get_settings.cache_clear()
        await assert_egress_allowed(url)

    @pytest.mark.parametrize(
        ("cidrs", "url"),
        [
            ("fec0::/10", "http://[fec0::1]"),
            ("64:ff9b::/96", "http://[64:ff9b::8.8.8.8]"),
        ],
        ids=["site-local", "reserved"],
    )
    async def test_site_local_reserved_explicit_cidrs_allowed(
        self, cidrs: str, url: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SCRIBE_EGRESS_ALLOWED_PRIVATE_CIDRS", cidrs)
        get_settings.cache_clear()
        await assert_egress_allowed(url)


class TestNonstandardIPForms:
    """Test 4: Decimal/hex IPv4 forms are canonicalized before policy check."""

    async def test_decimal_loopback_allowed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def fake_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

        monkeypatch.setattr("scribe.egress._resolve_host", fake_resolve)
        await assert_egress_allowed("http://2130706433")

    async def test_hex_loopback_allowed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def fake_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

        monkeypatch.setattr("scribe.egress._resolve_host", fake_resolve)
        await assert_egress_allowed("http://0x7f000001")

    async def test_decimal_loopback_blocked_empty_exceptions(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SCRIBE_EGRESS_ALLOWED_PRIVATE_CIDRS", "")
        get_settings.cache_clear()

        async def fake_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

        monkeypatch.setattr("scribe.egress._resolve_host", fake_resolve)
        with pytest.raises(EgressBlockedError):
            await assert_egress_allowed("http://2130706433")


class TestHostnameNormalization:
    """Test 5: Hostname normalization and IDNA encoding."""

    async def test_hostname_normalized(self, monkeypatch: pytest.MonkeyPatch) -> None:
        recorded: list[tuple[str, int]] = []

        async def fake_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
            recorded.append((host, port))
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("9.9.9.9", port))]

        monkeypatch.setattr("scribe.egress._resolve_host", fake_resolve)
        await assert_egress_allowed("HTTP://EXAMPLE.COM./")
        assert recorded == [("example.com.", 80)]

    async def test_idna_hostname_normalized(self, monkeypatch: pytest.MonkeyPatch) -> None:
        recorded: list[tuple[str, int]] = []

        async def fake_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
            recorded.append((host, port))
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("9.9.9.9", port))]

        monkeypatch.setattr("scribe.egress._resolve_host", fake_resolve)
        await assert_egress_allowed("http://bücher.de.")
        assert recorded == [("xn--bcher-kva.de.", 80)]

    async def test_idna2008_divergent_hostname_normalized(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorded: list[tuple[str, int]] = []

        async def fake_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
            recorded.append((host, port))
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("9.9.9.9", port))]

        monkeypatch.setattr("scribe.egress._resolve_host", fake_resolve)
        await assert_egress_allowed("http://faß.de.")
        assert recorded == [("xn--fa-hia.de.", 80)]


class TestPrivateResolution:
    """Test 6: Hostname resolving to private IP blocked/allowed by CIDR."""

    async def test_private_resolution_blocked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def fake_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.2.10", port))]

        monkeypatch.setattr("scribe.egress._resolve_host", fake_resolve)
        with pytest.raises(EgressBlockedError):
            await assert_egress_allowed("http://private.example")

    async def test_private_resolution_allowed_with_cidr(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SCRIBE_EGRESS_ALLOWED_PRIVATE_CIDRS", "192.168.2.0/24")
        get_settings.cache_clear()

        async def fake_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.2.10", port))]

        monkeypatch.setattr("scribe.egress._resolve_host", fake_resolve)
        await assert_egress_allowed("http://private.example")


class TestMixedAnswers:
    """Test 7: Mixed public + private answers blocked."""

    async def test_mixed_public_private_blocked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def fake_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
            return [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("9.9.9.9", port)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.2.10", port)),
            ]

        monkeypatch.setattr("scribe.egress._resolve_host", fake_resolve)
        with pytest.raises(EgressBlockedError):
            await assert_egress_allowed("http://mixed.example")


class TestResolutionFailures:
    """Test 8: Resolution failures fail closed."""

    async def test_gaierror_blocked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def fake_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
            raise socket.gaierror("DNS failure")

        monkeypatch.setattr("scribe.egress._resolve_host", fake_resolve)
        with pytest.raises(EgressBlockedError):
            await assert_egress_allowed("http://fail.example")

    async def test_empty_results_blocked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def fake_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
            return []

        monkeypatch.setattr("scribe.egress._resolve_host", fake_resolve)
        with pytest.raises(EgressBlockedError):
            await assert_egress_allowed("http://empty.example")

    async def test_unparseable_address_blocked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def fake_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("not-an-ip", port))]

        monkeypatch.setattr("scribe.egress._resolve_host", fake_resolve)
        with pytest.raises(EgressBlockedError):
            await assert_egress_allowed("http://badip.example")

    async def test_scoped_address_blocked(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def fake_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
            return [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("fe80::1%eth0", port, 0, 0))]

        monkeypatch.setattr("scribe.egress._resolve_host", fake_resolve)
        with pytest.raises(EgressBlockedError):
            await assert_egress_allowed("http://scoped.example")


class TestMalformedInputs:
    """Test 9: Malformed inputs rejected."""

    @pytest.mark.parametrize(
        "url",
        [
            "ftp://example.com",
            "http://",
            "http://example.com:99999",
            "http://user@example.com",
            "http://user:pass@example.com",
            "http://example.com?query=1",
            "http://example.com#fragment",
            "",
            "not-a-url",
        ],
    )
    async def test_malformed_blocked(self, url: str) -> None:
        with pytest.raises(EgressBlockedError):
            await assert_egress_allowed(url)


class TestErrorObject:
    """Test 10: Error object/string/code is exact and does not leak secrets."""

    async def test_error_code_exact(self) -> None:
        with pytest.raises(EgressBlockedError) as exc_info:
            await assert_egress_allowed("http://192.168.2.1")
        assert exc_info.value.code == EGRESS_BLOCKED_CODE
        assert str(exc_info.value) == "base_url_egress_blocked"
        assert "192.168.2.1" not in str(exc_info.value)

    async def test_error_no_hostname_leak(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def fake_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.2.10", port))]

        monkeypatch.setattr("scribe.egress._resolve_host", fake_resolve)
        with pytest.raises(EgressBlockedError) as exc_info:
            await assert_egress_allowed("http://secret.example")
        assert "secret.example" not in str(exc_info.value)
        assert "192.168.2.10" not in str(exc_info.value)


class TestConfigValidation:
    """Test 11: Config validation for egress_allowed_private_cidrs."""

    def test_empty_string_valid(self) -> None:
        settings = Settings(egress_allowed_private_cidrs="")
        assert settings.egress_allowed_private_cidrs == ""

    def test_valid_entries(self) -> None:
        settings = Settings(egress_allowed_private_cidrs="10.0.0.0/8,192.168.0.0/16")
        assert settings.egress_allowed_private_cidrs == "10.0.0.0/8,192.168.0.0/16"

    def test_malformed_entry_raises(self) -> None:
        with pytest.raises(Exception) as exc_info:
            Settings(egress_allowed_private_cidrs="10.0.0.0/8,not-a-cidr")
        assert "not-a-cidr" in str(exc_info.value)


class TestNoResolverForLiterals:
    """Test 12: No resolver call for standard IP literals."""

    async def test_literal_no_resolver_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def fail_resolve(host: str, port: int) -> list[tuple[Any, ...]]:
            raise AssertionError("resolver should not be called for IP literals")

        monkeypatch.setattr("scribe.egress._resolve_host", fail_resolve)
        await assert_egress_allowed("http://127.0.0.1")
        await assert_egress_allowed("http://[::1]")
        await assert_egress_allowed("http://9.9.9.9")