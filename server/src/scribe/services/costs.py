"""Cost primitives for LLM/STT operation cost control.

Stage 072: process-local semaphore limiting simultaneous LLM operations.
Stage 073: rolling per-user LLM quotas using the injectable clock.
Stage 074: rolling per-user STT audio-byte quotas using the injectable clock.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

__all__ = [
    "LLM_QUOTA_UNITS_PER_USER_PER_HOUR",
    "MAX_CONCURRENT_LLM_OPERATIONS",
    "STT_QUOTA_BYTES_PER_USER_PER_DAY",
    "CostLimiter",
    "QuotaExceededError",
    "cost_limiter",
]

MAX_CONCURRENT_LLM_OPERATIONS = 2
LLM_QUOTA_UNITS_PER_USER_PER_HOUR = 240
LLM_QUOTA_WINDOW_SECONDS = 3600.0
STT_QUOTA_WINDOW_SECONDS = 24 * 3600.0
STT_QUOTA_BYTES_PER_USER_PER_DAY = 12 * 3600 * 32000


class QuotaExceededError(Exception):
    """Fixed-code quota exhaustion error with no user/content/provider detail."""

    code = "quota_exceeded"

    def __init__(self) -> None:
        super().__init__("quota_exceeded")


class CostLimiter:
    """Process-local cost limiter with injectable monotonic clock.

    Owns one asyncio semaphore initialized to MAX_CONCURRENT_LLM_OPERATIONS.
    Maintains per-user rolling-window LLM and STT quota state using the
    injected clock.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._semaphore = asyncio.Semaphore(MAX_CONCURRENT_LLM_OPERATIONS)
        self._quota_entries: dict[int, deque[float]] = {}
        self._stt_quota_entries: dict[int, deque[tuple[float, int]]] = {}
        self._stt_quota_bytes: dict[int, int] = {}

    @property
    def llm_concurrency_limit(self) -> int:
        """Maximum simultaneous LLM operations."""
        return MAX_CONCURRENT_LLM_OPERATIONS

    @property
    def llm_concurrency_available(self) -> int:
        """Current available semaphore slots (for testing/monitoring)."""
        return self._semaphore._value

    @asynccontextmanager
    async def llm_operation(self) -> AsyncIterator[None]:
        """Acquire the LLM concurrency semaphore for the full body.

        Use as:
            async with limiter.llm_operation():
                # LLM work here
        """
        async with self._semaphore:
            yield

    def try_admit_llm(self, user_id: int, units: int = 1) -> bool:
        """Check and record LLM quota admission atomically (no awaits).

        Returns True if admitted, False if rejected. Rejected admissions
        do not consume quota. Validates units >= 1.
        """
        if units < 1:
            raise ValueError("units must be >= 1")

        now = self._clock()
        cutoff = now - LLM_QUOTA_WINDOW_SECONDS

        if user_id not in self._quota_entries:
            self._quota_entries[user_id] = deque()

        entries = self._quota_entries[user_id]

        # Prune expired entries from the left.
        while entries and entries[0] <= cutoff:
            entries.popleft()

        # Count current units in window.
        current_units = len(entries)

        if current_units + units > LLM_QUOTA_UNITS_PER_USER_PER_HOUR:
            return False

        # Record admission.
        for _ in range(units):
            entries.append(now)

        return True

    def admit_llm(self, user_id: int, units: int = 1) -> None:
        """Convenience method that raises QuotaExceededError on rejection."""
        if not self.try_admit_llm(user_id, units):
            raise QuotaExceededError()

    def try_admit_stt_bytes(self, user_id: int, byte_count: int) -> bool:
        """Check and record STT byte admission atomically (no awaits).

        Admission is all-or-nothing: rejected frames consume no quota.
        Validates that byte_count is a positive integer.
        """
        if (
            not isinstance(byte_count, int)
            or isinstance(byte_count, bool)
            or byte_count < 1
        ):
            raise ValueError("byte_count must be a positive integer")

        now = self._clock()
        cutoff = now - STT_QUOTA_WINDOW_SECONDS

        if user_id not in self._stt_quota_entries:
            self._stt_quota_entries[user_id] = deque()

        entries = self._stt_quota_entries[user_id]
        current_bytes = self._stt_quota_bytes.get(user_id, 0)

        # Prune expired entries from the left.
        while entries and entries[0][0] <= cutoff:
            _, expired_bytes = entries.popleft()
            current_bytes -= expired_bytes

        if current_bytes + byte_count > STT_QUOTA_BYTES_PER_USER_PER_DAY:
            self._stt_quota_bytes[user_id] = current_bytes
            return False

        entries.append((now, byte_count))
        self._stt_quota_bytes[user_id] = current_bytes + byte_count
        return True


cost_limiter = CostLimiter()