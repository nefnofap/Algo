"""Base async exchange client.

Provides the resilience scaffolding every venue client inherits:
  * exponential backoff with full jitter (deterministic when seeded)
  * a transport circuit breaker
  * a token-bucket rate limiter
  * structured logging and metrics

Concrete clients implement :meth:`_stream_impl` (an async generator yielding
domain objects). ``aiohttp`` is imported lazily so the package imports cleanly
without it; only live streaming requires it.
"""

from __future__ import annotations

import abc
import asyncio
import random
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

from toxicity.exceptions import ConnectionError_
from toxicity.utils.circuit_breaker import CircuitBreaker
from toxicity.utils.logger import get_logger
from toxicity.utils.metrics import MetricsRegistry
from toxicity.utils.rate_limit import AsyncRateLimiter

T = TypeVar("T")
_R = TypeVar("_R")


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Exponential-backoff-with-jitter retry policy."""

    max_attempts: int = 5
    base_delay: float = 0.5
    max_delay: float = 30.0
    jitter: bool = True

    def delay_for(self, attempt: int, rng: random.Random) -> float:
        """Backoff delay for a 1-indexed ``attempt``."""
        raw = min(self.max_delay, self.base_delay * (2 ** (attempt - 1)))
        if not self.jitter:
            return float(raw)
        return float(rng.uniform(0.0, raw))  # full jitter


class AsyncExchangeClient(abc.ABC, Generic[T]):
    """Abstract resilient async client.

    Subclasses provide :meth:`_stream_impl`. The public :meth:`stream` wraps it
    with reconnect/backoff so transient drops self-heal.
    """

    name: str = "exchange"

    def __init__(
        self,
        *,
        symbols: list[str],
        retry: RetryPolicy | None = None,
        rate_limit: AsyncRateLimiter | None = None,
        breaker: CircuitBreaker | None = None,
        metrics: MetricsRegistry | None = None,
        seed: int = 0,
    ) -> None:
        self.symbols = symbols
        self._retry = retry or RetryPolicy()
        self._limiter = rate_limit or AsyncRateLimiter(capacity=20, refill_rate=10)
        self._breaker = breaker or CircuitBreaker(name=self.name)
        self._metrics = metrics or MetricsRegistry()
        self._rng = random.Random(seed)
        self._log = get_logger(f"data.{self.name}")
        self._stop = asyncio.Event()

    @abc.abstractmethod
    def _stream_impl(self) -> AsyncIterator[T]:
        """Yield domain objects from the live transport. Subclasses override."""
        raise NotImplementedError

    async def _guarded(self, fn: Callable[[], Awaitable[_R]]) -> _R:
        """Run ``fn`` under rate-limit + circuit-breaker protection."""
        await self._limiter.acquire()
        return await self._breaker.call(fn)

    async def stream(self) -> AsyncIterator[T]:
        """Yield domain objects, transparently reconnecting on failure.

        Retries up to ``RetryPolicy.max_attempts`` consecutive *connection*
        failures before raising :class:`ConnectionError_`. A successful yield
        resets the attempt counter.
        """
        attempt = 0
        while not self._stop.is_set():
            try:
                async for item in self._stream_impl():
                    attempt = 0
                    self._metrics.inc(f"{self.name}_messages_total")
                    yield item
                    if self._stop.is_set():
                        break
                return  # graceful end of stream
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                attempt += 1
                self._metrics.inc(f"{self.name}_errors_total")
                if attempt >= self._retry.max_attempts:
                    self._log.error(
                        "stream failed permanently",
                        extra={"attempts": attempt, "error": str(exc)},
                    )
                    raise ConnectionError_(f"{self.name} stream failed: {exc}") from exc
                delay = self._retry.delay_for(attempt, self._rng)
                self._log.warning(
                    "stream error; backing off",
                    extra={"attempt": attempt, "delay_s": round(delay, 3)},
                )
                await asyncio.sleep(delay)

    def stop(self) -> None:
        """Signal the stream loop to terminate after the current item."""
        self._stop.set()
