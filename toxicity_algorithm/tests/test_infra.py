"""Tests for utilities and data buffering: ring buffer, cache, breaker, limiter."""

from __future__ import annotations

import pytest

from toxicity.data.cache import MarketDataCache, RingBuffer
from toxicity.exceptions import CircuitOpenError, RateLimitError
from toxicity.types import Trade
from toxicity.utils.circuit_breaker import CircuitBreaker, CircuitState
from toxicity.utils.metrics import MetricsRegistry
from toxicity.utils.rate_limit import AsyncRateLimiter


# --- ring buffer / cache ----------------------------------------------------
def test_ring_buffer_evicts_oldest() -> None:
    rb: RingBuffer[int] = RingBuffer(3)
    rb.extend([1, 2, 3, 4])
    assert rb.to_list() == [2, 3, 4]
    assert rb.is_full()


def test_cache_columns_roundtrip() -> None:
    cache = MarketDataCache(capacity=100)
    for i in range(10):
        cache.add_trade(Trade(timestamp=i, price=100.0 + i, size=1.0, symbol="X"))
    prices, sizes, ts = cache.columns("X")
    assert prices.tolist() == [100.0 + i for i in range(10)]
    assert sizes.tolist() == [1.0] * 10
    assert cache.trade_count("X") == 10


# --- metrics ----------------------------------------------------------------
def test_metrics_counter_gauge_histogram() -> None:
    m = MetricsRegistry()
    m.inc("c", 2)
    m.inc("c")
    m.set_gauge("g", 5.0)
    m.observe("h", 12.0)
    snap = m.snapshot()
    assert snap["c"] == 3.0
    assert snap["g"] == 5.0
    assert snap["h_count"] == 1.0
    text = m.render()
    assert "# TYPE c counter" in text
    assert "h_bucket" in text


# --- circuit breaker (transport) -------------------------------------------
async def test_circuit_breaker_opens_then_half_opens() -> None:
    clock = {"t": 0.0}
    cb = CircuitBreaker(failure_threshold=2, reset_timeout=10.0, clock=lambda: clock["t"])

    async def boom() -> int:
        raise ValueError("nope")

    for _ in range(2):
        with pytest.raises(ValueError):
            await cb.call(boom)
    assert cb.state is CircuitState.OPEN

    # Calls short-circuit while open.
    with pytest.raises(CircuitOpenError):
        await cb.call(boom)

    # Advance past the reset timeout -> HALF_OPEN.
    clock["t"] = 11.0
    assert cb.state is CircuitState.HALF_OPEN

    async def ok() -> int:
        return 42

    assert await cb.call(ok) == 42
    assert cb.state is CircuitState.CLOSED


# --- rate limiter -----------------------------------------------------------
async def test_rate_limiter_allows_within_capacity() -> None:
    rl = AsyncRateLimiter(capacity=5, refill_rate=1000)
    for _ in range(5):
        await rl.acquire()
    # Should still be usable after refill (high rate).
    await rl.acquire()


async def test_rate_limiter_timeout_when_exhausted() -> None:
    clock = {"t": 0.0}
    rl = AsyncRateLimiter(capacity=1, refill_rate=0.001, clock=lambda: clock["t"])
    await rl.acquire()
    with pytest.raises(RateLimitError):
        await rl.acquire(timeout=0.0)


async def test_rate_limiter_rejects_oversized_request() -> None:
    rl = AsyncRateLimiter(capacity=2, refill_rate=1)
    with pytest.raises(RateLimitError):
        await rl.acquire(tokens=5)
