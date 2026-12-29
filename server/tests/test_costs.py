"""Unit tests for process-local cost-control primitives."""

from __future__ import annotations

import asyncio

import pytest

from scribe.services.costs import (
    LLM_QUOTA_UNITS_PER_USER_PER_HOUR,
    MAX_CONCURRENT_LLM_OPERATIONS,
    STT_QUOTA_BYTES_PER_USER_PER_DAY,
    CostLimiter,
    QuotaExceededError,
)


class FakeClock:
    """Controllable monotonic clock for deterministic quota tests."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = start

    def __call__(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


async def test_llm_operation_limits_overlap_and_releases() -> None:
    limiter = CostLimiter()
    active = 0
    peak = 0
    started = 0
    cap_started = asyncio.Event()
    release = asyncio.Event()

    async def unit() -> None:
        nonlocal active, peak, started
        async with limiter.llm_operation():
            started += 1
            active += 1
            peak = max(peak, active)
            if started == MAX_CONCURRENT_LLM_OPERATIONS:
                cap_started.set()
            try:
                await release.wait()
            finally:
                active -= 1

    tasks = [
        asyncio.create_task(unit())
        for _ in range(MAX_CONCURRENT_LLM_OPERATIONS + 1)
    ]
    await asyncio.wait_for(cap_started.wait(), timeout=1.0)
    await asyncio.sleep(0.02)
    assert started == MAX_CONCURRENT_LLM_OPERATIONS
    assert peak == MAX_CONCURRENT_LLM_OPERATIONS
    release.set()
    await asyncio.gather(*tasks)
    assert started == MAX_CONCURRENT_LLM_OPERATIONS + 1
    assert peak == MAX_CONCURRENT_LLM_OPERATIONS


async def test_quota_exact_cap_boundary() -> None:
    """240 one-unit admissions accepted, 241st rejected."""
    clock = FakeClock(start=1000.0)
    limiter = CostLimiter(clock=clock)

    # Admit exactly 240 units.
    for _ in range(LLM_QUOTA_UNITS_PER_USER_PER_HOUR):
        assert limiter.try_admit_llm(user_id=1)

    # 241st rejected.
    assert not limiter.try_admit_llm(user_id=1)


async def test_quota_exact_expiry_boundary() -> None:
    """At start + 3599.999 still rejected, at start + 3600 only the oldest expires.

    The first unit is admitted at t0 and the remaining 239 units one second
    later, so expiring exactly one entry must admit exactly one new unit while
    the next unit is still rejected.
    """
    clock = FakeClock(start=1000.0)
    limiter = CostLimiter(clock=clock)

    # Oldest unit at t0.
    assert limiter.try_admit_llm(user_id=1)

    # Remaining 239 units admitted one second later.
    clock.advance(1.0)
    for _ in range(LLM_QUOTA_UNITS_PER_USER_PER_HOUR - 1):
        assert limiter.try_admit_llm(user_id=1)

    # Just before the oldest entry expires: still rejected.
    clock.advance(3598.999)  # now == t0 + 3599.999
    assert not limiter.try_admit_llm(user_id=1)

    # At exact expiry of the oldest entry only that one entry expires (<= cutoff),
    # so exactly one new unit is admitted.
    clock.advance(0.001)  # now == t0 + 3600
    assert limiter.try_admit_llm(user_id=1)

    # The other 239 entries are still inside the window: cap reached again.
    assert not limiter.try_admit_llm(user_id=1)


async def test_quota_multi_unit_admission() -> None:
    """Multi-unit admission counts units correctly."""
    clock = FakeClock(start=1000.0)
    limiter = CostLimiter(clock=clock)

    # 200 + 40 = 240 accepted.
    assert limiter.try_admit_llm(user_id=1, units=200)
    assert limiter.try_admit_llm(user_id=1, units=40)

    # 1 rejected.
    assert not limiter.try_admit_llm(user_id=1, units=1)

    # After expiry, exact behavior.
    clock.advance(3600.0)
    assert limiter.try_admit_llm(user_id=1, units=1)


async def test_quota_rejection_does_not_consume() -> None:
    """Rejected admissions do not consume quota."""
    clock = FakeClock(start=1000.0)
    limiter = CostLimiter(clock=clock)

    # Fill to cap.
    for _ in range(LLM_QUOTA_UNITS_PER_USER_PER_HOUR):
        assert limiter.try_admit_llm(user_id=1)

    # Rejected admission.
    assert not limiter.try_admit_llm(user_id=1)

    # After expiry, still exactly 240 units available.
    clock.advance(3600.0)
    assert limiter.try_admit_llm(user_id=1)


async def test_quota_user_isolation() -> None:
    """User A exhaustion does not consume user B quota."""
    clock = FakeClock(start=1000.0)
    limiter = CostLimiter(clock=clock)

    # Exhaust user A.
    for _ in range(LLM_QUOTA_UNITS_PER_USER_PER_HOUR):
        assert limiter.try_admit_llm(user_id=1)
    assert not limiter.try_admit_llm(user_id=1)

    # User B can still admit.
    assert limiter.try_admit_llm(user_id=2)


async def test_quota_invalid_units_raises() -> None:
    """Invalid units raises ValueError."""
    clock = FakeClock(start=1000.0)
    limiter = CostLimiter(clock=clock)

    with pytest.raises(ValueError):
        limiter.try_admit_llm(user_id=1, units=0)

    with pytest.raises(ValueError):
        limiter.try_admit_llm(user_id=1, units=-1)


async def test_quota_admit_llm_raises_on_exhaustion() -> None:
    """admit_llm raises QuotaExceededError on exhaustion."""
    clock = FakeClock(start=1000.0)
    limiter = CostLimiter(clock=clock)

    # Fill to cap.
    for _ in range(LLM_QUOTA_UNITS_PER_USER_PER_HOUR):
        limiter.admit_llm(user_id=1)

    # Raises on exhaustion.
    with pytest.raises(QuotaExceededError) as exc_info:
        limiter.admit_llm(user_id=1)

    assert exc_info.value.code == "quota_exceeded"
    assert str(exc_info.value) == "quota_exceeded"


async def test_stt_quota_exact_byte_cap_boundary() -> None:
    """Exactly 12 audio-hours fit; one byte over the cap is rejected."""
    assert STT_QUOTA_BYTES_PER_USER_PER_DAY == 1_382_400_000
    clock = FakeClock(start=1000.0)
    limiter = CostLimiter(clock=clock)

    assert limiter.try_admit_stt_bytes(
        user_id=1, byte_count=STT_QUOTA_BYTES_PER_USER_PER_DAY - 3200
    )
    assert limiter.try_admit_stt_bytes(user_id=1, byte_count=3200)
    assert not limiter.try_admit_stt_bytes(user_id=1, byte_count=1)


async def test_stt_quota_all_or_nothing_rejection_consumes_nothing() -> None:
    """A multi-byte frame crossing the cap leaves all remaining bytes available."""
    clock = FakeClock(start=1000.0)
    limiter = CostLimiter(clock=clock)

    assert limiter.try_admit_stt_bytes(
        user_id=1, byte_count=STT_QUOTA_BYTES_PER_USER_PER_DAY - 2
    )
    assert not limiter.try_admit_stt_bytes(user_id=1, byte_count=3)
    assert limiter.try_admit_stt_bytes(user_id=1, byte_count=2)
    assert not limiter.try_admit_stt_bytes(user_id=1, byte_count=1)


async def test_stt_quota_rolling_expiry_asymmetric_timestamps() -> None:
    """Only the oldest byte entry expires at the exact 24h boundary."""
    clock = FakeClock(start=1000.0)
    limiter = CostLimiter(clock=clock)

    assert limiter.try_admit_stt_bytes(user_id=1, byte_count=100)
    clock.advance(1.0)
    assert limiter.try_admit_stt_bytes(
        user_id=1, byte_count=STT_QUOTA_BYTES_PER_USER_PER_DAY - 100
    )

    clock.advance(86_398.999)  # now == oldest_timestamp + 86399.999
    assert not limiter.try_admit_stt_bytes(user_id=1, byte_count=1)

    clock.advance(0.001)  # now == oldest_timestamp + 86400
    assert limiter.try_admit_stt_bytes(user_id=1, byte_count=100)
    assert not limiter.try_admit_stt_bytes(user_id=1, byte_count=1)


async def test_stt_quota_user_isolation() -> None:
    """One user's STT exhaustion does not consume another user's quota."""
    clock = FakeClock(start=1000.0)
    limiter = CostLimiter(clock=clock)

    assert limiter.try_admit_stt_bytes(
        user_id=1, byte_count=STT_QUOTA_BYTES_PER_USER_PER_DAY
    )
    assert not limiter.try_admit_stt_bytes(user_id=1, byte_count=1)
    assert limiter.try_admit_stt_bytes(user_id=2, byte_count=1)


async def test_stt_quota_invalid_byte_counts_raise() -> None:
    """Non-positive and non-integer byte counts are invalid."""
    clock = FakeClock(start=1000.0)
    limiter = CostLimiter(clock=clock)

    for invalid in (0, -1, 1.5, "1", True):
        with pytest.raises(ValueError):
            limiter.try_admit_stt_bytes(user_id=1, byte_count=invalid)  # type: ignore[arg-type]
