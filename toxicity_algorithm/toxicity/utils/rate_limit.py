"""Async token-bucket rate limiter.

Smooths bursty API access to stay within venue limits. ``capacity`` tokens
refill at ``refill_rate`` tokens/second. ``acquire`` awaits until a token is
available (or raises on timeout).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

from toxicity.exceptions import RateLimitError


class AsyncRateLimiter:
    """Token-bucket limiter safe for concurrent coroutines."""

    def __init__(
        self,
        capacity: float,
        refill_rate: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if capacity <= 0 or refill_rate <= 0:
            raise ValueError("capacity and refill_rate must be positive")
        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self._tokens = float(capacity)
        self._clock = clock
        self._last = clock()
        self._lock = asyncio.Lock()

    def _refill(self) -> None:
        now = self._clock()
        elapsed = now - self._last
        if elapsed > 0:
            self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_rate)
            self._last = now

    @property
    def available(self) -> float:
        """Tokens currently available (after a refill tick)."""
        self._refill()
        return self._tokens

    async def acquire(self, tokens: float = 1.0, timeout: float | None = None) -> None:
        """Acquire ``tokens``, awaiting refill if necessary.

        Raises:
            RateLimitError: if ``timeout`` elapses before tokens are available.
        """
        if tokens > self.capacity:
            raise RateLimitError("requested tokens exceed bucket capacity")
        deadline = None if timeout is None else self._clock() + timeout
        while True:
            async with self._lock:
                self._refill()
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return
                deficit = tokens - self._tokens
                wait_s = deficit / self.refill_rate
            if deadline is not None and self._clock() + wait_s > deadline:
                raise RateLimitError("rate limit acquire timed out")
            await asyncio.sleep(wait_s)
