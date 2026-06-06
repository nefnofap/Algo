"""Feature engineering agent.

Drains trades from the input queue into the cache and, on a fixed cadence
(every ``batch_size`` trades), emits a windowed list of recent trades for the
toxicity agent to evaluate. Decoupling ingestion cadence from evaluation
cadence prevents per-trade recomputation on the hot path.
"""

from __future__ import annotations

import asyncio

from toxicity.agents.base import Agent
from toxicity.data.cache import MarketDataCache
from toxicity.types import Trade
from toxicity.utils.metrics import MetricsRegistry


class FeatureAgent(Agent):
    """Batches trades into evaluation windows."""

    def __init__(
        self,
        in_queue: asyncio.Queue[Trade],
        out_queue: asyncio.Queue[list[Trade]],
        cache: MarketDataCache,
        symbol: str,
        window: int = 500,
        batch_size: int = 50,
        metrics: MetricsRegistry | None = None,
    ) -> None:
        super().__init__("feature", metrics)
        self._in = in_queue
        self._out = out_queue
        self._cache = cache
        self._symbol = symbol
        self._window = window
        self._batch_size = batch_size
        self._since_emit = 0

    async def run(self) -> None:
        """Consume trades; emit a window every ``batch_size`` trades."""
        while self._running:
            try:
                trade = await asyncio.wait_for(self._in.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            self._cache.add_trade(trade)
            self._since_emit += 1
            if self._since_emit >= self._batch_size:
                self._since_emit = 0
                window = self._recent_window()
                if len(window) >= 2:
                    self._metrics.inc("feature_windows_total")
                    await self._out.put(window)

    def _recent_window(self) -> list[Trade]:
        prices, sizes, ts = self._cache.columns(self._symbol)
        n = prices.size
        if n == 0:
            return []
        start = max(0, n - self._window)
        return [
            Trade(
                timestamp=int(ts[i]),
                price=float(prices[i]),
                size=float(sizes[i]),
                symbol=self._symbol,
            )
            for i in range(start, n)
        ]
