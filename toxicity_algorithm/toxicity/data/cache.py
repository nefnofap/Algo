"""In-memory buffering for the hot path.

:class:`RingBuffer` is a fixed-capacity, O(1)-append circular buffer used to
hold the most recent N trades/bars without unbounded memory growth.
:class:`MarketDataCache` aggregates per-symbol ring buffers and exposes the
NumPy column views the feature engine consumes.

A Redis-backed variant can be layered on top for cross-process sharing; it is
intentionally optional so the core runs with zero external services.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from typing import Generic, TypeVar

import numpy as np
import numpy.typing as npt

from toxicity.types import Trade

T = TypeVar("T")


class RingBuffer(Generic[T]):
    """Fixed-capacity FIFO ring buffer."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._capacity = capacity
        self._buf: deque[T] = deque(maxlen=capacity)

    def append(self, item: T) -> None:
        """Append one item, evicting the oldest when full."""
        self._buf.append(item)

    def extend(self, items: Iterable[T]) -> None:
        """Append many items."""
        self._buf.extend(items)

    def __len__(self) -> int:
        return len(self._buf)

    def __iter__(self) -> Iterator[T]:
        return iter(self._buf)

    @property
    def capacity(self) -> int:
        """Maximum number of retained items."""
        return self._capacity

    def is_full(self) -> bool:
        """True when the buffer is at capacity."""
        return len(self._buf) == self._capacity

    def to_list(self) -> list[T]:
        """Snapshot the contents oldest-first."""
        return list(self._buf)


class MarketDataCache:
    """Per-symbol trade buffers with NumPy column extraction."""

    def __init__(self, capacity: int = 5000) -> None:
        self._capacity = capacity
        self._trades: dict[str, RingBuffer[Trade]] = {}

    def _bucket(self, symbol: str) -> RingBuffer[Trade]:
        rb = self._trades.get(symbol)
        if rb is None:
            rb = RingBuffer(self._capacity)
            self._trades[symbol] = rb
        return rb

    def add_trade(self, trade: Trade) -> None:
        """Buffer a single trade under its symbol."""
        self._bucket(trade.symbol).append(trade)

    def add_trades(self, trades: Iterable[Trade]) -> None:
        """Buffer many trades (grouped lazily by symbol)."""
        for t in trades:
            self.add_trade(t)

    def trade_count(self, symbol: str) -> int:
        """Number of buffered trades for ``symbol``."""
        return len(self._bucket(symbol))

    def columns(
        self, symbol: str
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return ``(prices, sizes, timestamps)`` arrays oldest-first.

        Empty arrays are returned for an unknown/empty symbol.
        """
        trades = self._bucket(symbol).to_list()
        if not trades:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy(), empty.copy()
        prices = np.fromiter((t.price for t in trades), dtype=np.float64, count=len(trades))
        sizes = np.fromiter((t.size for t in trades), dtype=np.float64, count=len(trades))
        ts = np.fromiter((t.timestamp for t in trades), dtype=np.float64, count=len(trades))
        return prices, sizes, ts
